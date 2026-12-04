package pathrag.storage

import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.serialization.KSerializer
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import pathrag.base.BaseGraphStorage
import pathrag.base.BaseKVStorage
import pathrag.base.BaseVectorStorage
import pathrag.utils.EmbeddingFunc
import pathrag.utils.WeightedGraphEdge
import pathrag.utils.computeMdHashId
import pathrag.utils.computePagerankLocal
import pathrag.utils.cosineSimilarity
import pathrag.utils.embedNode2Vec
import pathrag.utils.legacyRelationshipVectorId
import pathrag.utils.relationshipVectorId
import pathrag.utils.vectorSimilarityThreshold

/**
 * JSON key-value storage. File-backed stores use a codec for their declared value type.
 */
class JsonKVStorage<T : Any> private constructor(
    override val namespace: String,
    override val globalConfig: Map<String, Any?>,
    encode: (Map<String, T>) -> String,
    decode: (String) -> Map<String, T>,
) : BaseKVStorage<T>(namespace, globalConfig) {
    constructor(
        namespace: String,
        globalConfig: Map<String, Any?>,
        @Suppress("UnusedParameter") embeddingFunc: EmbeddingFunc?,
        serializer: KSerializer<T>? = null,
    ) : this(
        namespace,
        globalConfig,
        encode = { entries ->
            val entrySerializer = requireNotNull(serializer) { "A serializer is required for file-backed KV storage" }
            JsonObject(entries.mapValues { (_, entry) -> Json.encodeToJsonElement(entrySerializer, entry) }).toString()
        },
        decode = { text ->
            val entrySerializer = requireNotNull(serializer) { "A serializer is required for file-backed KV storage" }
            Json.parseToJsonElement(text).jsonObject.mapValues { (_, entry) -> Json.decodeFromJsonElement(entrySerializer, entry) }
        },
    ) {
        require(serializer != null || (globalConfig["working_dir"] as? String).isNullOrBlank()) {
            "A serializer is required for file-backed KV storage"
        }
    }

    private val snapshot = FileSnapshot(globalConfig, "kv-$namespace.json", emptyMap(), encode, decode)

    companion object {
        fun documents(
            namespace: String,
            globalConfig: Map<String, Any?>,
        ): JsonKVStorage<Map<String, Any>> =
            JsonKVStorage(
                namespace,
                globalConfig,
                encode = { storageJson(it).toString() },
                decode = { text ->
                    Json.parseToJsonElement(text).jsonObject.mapValues { (_, record) ->
                        record.jsonObject.mapValues { (_, value) -> requireNotNull(storageValue(value)) }
                    }
                },
            )
    }

    private val data get() = snapshot.value

    /**
     * Lists all stored keys.
     *
     * @return A list of all keys currently stored.
     */
    override suspend fun allKeys(): List<String> = data.keys.toList()

    /**
     * Retrieve the value associated with the given id.
     *
     * @return The value for `id` if present, or `null` if no entry exists.
     */
    override suspend fun getById(id: String): T? = data[id]

    /**
     * Retrieve stored values for the given ids in the same order as provided.
     *
     * @param ids The identifiers to fetch.
     * @param fields Optional set of field names to project; currently ignored and full objects are returned.
     * @return A list where each element is the value corresponding to the id at the same index, or `null` if that id is not present.
     */
    override suspend fun getByIds(
        ids: List<String>,
        fields: Set<String>?,
    ): List<T?> {
        val records = data
        return ids.map { records[it] }
    }

    /**
     * Determine which identifiers from the provided list are not present in storage.
     *
     * @param data The list of identifiers to check for presence in the store.
     * @return The set of identifiers from `data` that are not currently stored.
     */
    override suspend fun filterKeys(data: List<String>): Set<String> {
        if (data.isEmpty()) return emptySet()
        snapshot.update { it }
        val existing = this.data
        return data.filterNot { it in existing }.toSet()
    }

    /**
     * Inserts or updates the provided key-value pairs in the storage atomically.
     *
     * @param data Map of keys to values to insert or update.
     */
    override suspend fun upsert(data: Map<String, T>) {
        if (data.isNotEmpty()) snapshot.update { it + data }
    }

    /**
     * Clears all entries from the storage.
     */
    override suspend fun drop() {
        snapshot.update { emptyMap() }
    }
}

/**
 * File-backed vector store with in-memory cosine similarity search.
 */
class NanoVectorDBStorage(
    override val namespace: String,
    override val globalConfig: Map<String, Any?>,
    private val embeddingFunc: EmbeddingFunc,
    private val metaFields: Set<String> = setOf("entity_name", "full_doc_id", "source_id", "src_id", "tgt_id"),
) : BaseVectorStorage(namespace, globalConfig) {
    private val logger = KotlinLogging.logger("PathRAG-NanoVectorDBStorage")

    @Serializable
    private data class VectorRecord(
        val embedding: DoubleArray,
        val content: String,
        val meta: JsonObject,
    )

    private val snapshot =
        FileSnapshot<Map<String, StoredVector>>(
            globalConfig,
            "vector-$namespace.json",
            emptyMap(),
            encode = { entries ->
                Json.encodeToString(
                    entries.mapValues { (_, entry) ->
                        VectorRecord(entry.embedding, entry.content, storageJson(entry.meta).jsonObject)
                    },
                )
            },
            decode = { text ->
                Json.decodeFromString<Map<String, VectorRecord>>(text).mapValues { (_, record) ->
                    require(record.embedding.size == embeddingFunc.embeddingDim) {
                        "Vector dimension ${record.embedding.size} does not match configured dimension ${embeddingFunc.embeddingDim}"
                    }
                    StoredVector(record.embedding, record.content, record.meta.mapValues { storageValue(it.value) })
                }
            },
        )
    private val entries get() = snapshot.value

    /**
     * Stored vector entry with optional metadata.
     *
     * @property embedding vector values.
     * @property content raw content tied to the vector.
     * @property meta metadata persisted alongside the vector.
     */
    data class StoredVector(
        val embedding: DoubleArray,
        val content: String,
        val meta: Map<String, Any?> = emptyMap(),
    )

    /**
     * Finds stored vectors most similar to the provided text query.
     *
     * Returns an ordered list of up to `topK` result maps. Each result contains:
     * - `"content"`: the stored content string,
     * - `"score"`: the cosine similarity score as a `Double`,
     * - plus all key/value pairs from the stored metadata.
     *
     * Returns an empty list if there are no stored entries, if `query` is blank,
     * or if embedding generation produces no vectors.
     *
     * @param query Text to embed and use for similarity search.
     * @param topK Maximum number of results to return.
     * @return A list of result maps sorted by descending `"score"`.
     * @throws IllegalStateException If embedding generation fails.
     */
    @Suppress("TooGenericExceptionCaught")
    override suspend fun query(
        query: String,
        topK: Int,
    ): List<Map<String, Any?>> {
        if (entries.isEmpty() || topK <= 0) return emptyList()
        if (query.isBlank()) return emptyList()
        val queryEmbeddings =
            try {
                embeddingFunc(listOf(query))
            } catch (e: IllegalStateException) {
                logger.error(e) { "Embedding generation failed during query in namespace '$namespace'." }
                throw e
            }
        if (queryEmbeddings.isEmpty()) return emptyList()
        val queryEmbedding = queryEmbeddings.first()
        val threshold = vectorSimilarityThreshold(globalConfig)
        return entries.values
            .mapNotNull { stored ->
                val similarity = cosineSimilarity(queryEmbedding, stored.embedding)
                if (similarity < threshold || !similarity.isFinite()) return@mapNotNull null
                mapOf("content" to stored.content, "score" to similarity) + stored.meta
            }.sortedByDescending { it["score"] as Double }
            .take(topK)
    }

    /**
     * Insert or update vectors and their metadata into the vector store.
     *
     * Accepts a map of entry id to a property map that must include a "content" value; entries with missing or blank
     * "content" are ignored. For each kept entry this generates an embedding (via the storage's embedding function)
     * and stores the embedding, the content string, and the entry's metadata filtered by `metaFields`.
     *
     * @param data Map from entry id to a map of properties; the property "content" is used as the text to embed and other
     *             keys are considered metadata.
     * @throws IllegalStateException If embedding generation fails.
     */
    @Suppress("TooGenericExceptionCaught")
    override suspend fun upsert(data: Map<String, Map<String, Any?>>) {
        val items = data.entries.toList()
        val contents = items.map { it.value["content"]?.toString().orEmpty() }
        val validPairs = items.zip(contents).filter { it.second.isNotBlank() }
        if (validPairs.isEmpty()) return
        val embeddings =
            try {
                embeddingFunc(validPairs.map { it.second })
            } catch (e: IllegalStateException) {
                logger.error(e) { "Embedding generation failed during upsert in namespace '$namespace'." }
                throw e
            }
        check(embeddings.size == validPairs.size) { "Embedding count does not match vector count in '$namespace'" }
        val updated =
            validPairs.zip(embeddings).associate { (item, vector) ->
                val (entry, content) = item
                entry.key to StoredVector(vector, content, entry.value.filterKeys { it in metaFields })
            }
        snapshot.update { existing ->
            val legacyIds =
                updated.mapNotNull { (id, replacement) ->
                    val legacyId = legacyRelationshipVectorId(id, replacement.meta) ?: return@mapNotNull null
                    val previous = existing[legacyId] ?: return@mapNotNull null
                    legacyId.takeIf {
                        previous.meta["src_id"] == replacement.meta["src_id"] && previous.meta["tgt_id"] == replacement.meta["tgt_id"]
                    }
                }
            existing - legacyIds.toSet() + updated
        }
    }

    /**
     * Remove the stored vector entry associated with the given entity.
     *
     * @param entityName The entity identifier used to compute the stored entry key (prefixed with "ent-").
     */
    override suspend fun deleteEntity(entityName: String) {
        val entityId = computeMdHashId(entityName, prefix = "ent-")
        snapshot.update { it - entityId }
    }

    /**
     * Remove stored relation vectors whose metadata references the given entity.
     *
     * Matches entries where the metadata key "src_id" or "tgt_id" equals the provided `entityName`
     * and removes those entries while holding the storage mutex.
     *
     * @param entityName The entity identifier to match against relation metadata (`src_id` or `tgt_id`).
     */
    override suspend fun deleteRelation(entityName: String) {
        snapshot.update { entries ->
            entries.filterValues { stored ->
                stored.meta["src_id"] != entityName && stored.meta["tgt_id"] != entityName
            }
        }
    }

    /**
     * Remove the stored vector representing a relation between two entities.
     *
     * @param srcId Identifier of the source entity participating in the relation.
     * @param tgtId Identifier of the target entity participating in the relation.
     */
    override suspend fun deleteRelationBetween(
        srcId: String,
        tgtId: String,
    ) {
        val relId = relationshipVectorId(srcId, tgtId)
        val legacyId = computeMdHashId(srcId + tgtId, prefix = "rel-")
        snapshot.update { records ->
            val legacy = records[legacyId]?.meta
            if (legacy?.get("src_id") == srcId && legacy["tgt_id"] == tgtId) {
                records - relId - legacyId
            } else {
                records - relId
            }
        }
    }

    /**
     * Remove all stored vectors and associated metadata from this namespace.
     */
    override suspend fun drop() {
        snapshot.update { emptyMap() }
    }
}

/**
 * File-backed graph storage that mirrors NetworkX behavior for small graphs.
 */
class NetworkXStorage(
    override val namespace: String,
    override val globalConfig: Map<String, Any?>,
    private val embeddingFunc: EmbeddingFunc?,
) : BaseGraphStorage(namespace, globalConfig) {
    private data class GraphState(
        val nodes: Map<String, Map<String, Any?>> = emptyMap(),
        val edges: Map<Pair<String, String>, Map<String, Any?>> = emptyMap(),
    ) {
        val pagerank by lazy { computePagerankLocal(nodes.keys.toList(), edges.keys.toList()) }
    }

    @Serializable
    private data class GraphRecord(
        val nodes: Map<String, JsonObject>,
        val edges: List<EdgeRecord>,
    )

    @Serializable
    private data class EdgeRecord(
        val source: String,
        val target: String,
        val properties: JsonObject,
    )

    private val snapshot =
        FileSnapshot(
            globalConfig,
            "graph-$namespace.json",
            GraphState(),
            encode = { state ->
                val nodes = state.nodes.mapValues { storageJson(it.value).jsonObject }
                val edges =
                    state.edges.map { (endpoints, properties) ->
                        EdgeRecord(endpoints.first, endpoints.second, storageJson(properties).jsonObject)
                    }
                Json.encodeToString(GraphRecord(nodes, edges))
            },
            decode = { text ->
                val record = Json.decodeFromString<GraphRecord>(text)
                GraphState(
                    record.nodes.mapValues { (_, props) -> props.mapValues { storageValue(it.value) } },
                    record.edges.associate { edge ->
                        (edge.source to edge.target) to edge.properties.mapValues { storageValue(it.value) }
                    },
                )
            },
        )
    private val nodes get() = snapshot.value.nodes
    private val edges get() = snapshot.value.edges

    /**
     * Determine whether a node with the given identifier exists in the graph.
     *
     * @param nodeId The node identifier to check.
     * @return `true` if a node with the given identifier exists, `false` otherwise.
     */
    override suspend fun hasNode(nodeId: String): Boolean = nodes.containsKey(nodeId)

    /**
     * Determine whether an edge from one node to another exists.
     *
     * @param sourceNodeId Identifier of the source node.
     * @param targetNodeId Identifier of the target node.
     * @return `true` if an edge from `sourceNodeId` to `targetNodeId` exists, `false` otherwise.
     */
    override suspend fun hasEdge(
        sourceNodeId: String,
        targetNodeId: String,
    ): Boolean = edges.containsKey(sourceNodeId to targetNodeId)

    /**
     * Get the number of edges connected to the given node.
     *
     * @return The count of edges where the node is either the source or the target.
     */
    override suspend fun nodeDegree(nodeId: String): Int {
        val keys = edges.keys
        return keys.count { it.first == nodeId } + keys.count { it.second == nodeId }
    }

    /**
     * Retrieve a copy of the properties for the node with the given id.
     *
     * @param nodeId Identifier of the node to fetch.
     * @return A map containing the node's properties if the node exists, or `null` if it does not.
     */
    override suspend fun getNode(nodeId: String): Map<String, Any?>? = nodes[nodeId]?.toMap()

    /**
     * Retrieve a copy of properties for the edge from sourceNodeId to targetNodeId.
     *
     * @param sourceNodeId Source node identifier.
     * @param targetNodeId Target node identifier.
     * @return A map of edge properties, or `null` if the edge does not exist.
     */
    override suspend fun getEdge(
        sourceNodeId: String,
        targetNodeId: String,
    ): Map<String, Any?>? = edges[sourceNodeId to targetNodeId]?.toMap()

    /**
     * List all edges that include the given node.
     *
     * @param sourceNodeId The node identifier to search for.
     * @return A list of pairs `(sourceId, targetId)` for each edge where the node is either the source or the target.
     */
    override suspend fun getNodeEdges(sourceNodeId: String): List<Pair<String, String>> =
        edges.keys.filter { it.first == sourceNodeId || it.second == sourceNodeId }

    override suspend fun getNodeOutEdges(nodeId: String): List<Pair<String, String>> = edges.keys.filter { it.first == nodeId }

    /**
     * Upserts a node's properties into the graph and invalidates the cached PageRank.
     *
     * Merges the provided properties into any existing properties for the node; keys in `nodeData`
     * overwrite existing keys. Also clears the stored PageRank cache so it will be recomputed when needed.
     *
     * @param nodeId The identifier of the node to insert or update.
     * @param nodeData A map of properties to merge into the node; values may be `null` to represent absent properties.
     */
    override suspend fun upsertNode(
        nodeId: String,
        nodeData: Map<String, Any?>,
    ) {
        snapshot.update { state ->
            state.copy(nodes = state.nodes + (nodeId to (state.nodes[nodeId].orEmpty() + nodeData)))
        }
    }

    /**
     * Insert or update properties for the edge from sourceNodeId to targetNodeId.
     *
     * Merges the provided `edgeData` into existing edge properties (overwriting any matching keys) or creates the edge if
     * it does not exist. Resets the cached PageRank so ranks will be recomputed on next request.
     *
     * @param sourceNodeId Identifier of the source node.
     * @param targetNodeId Identifier of the target node.
     * @param edgeData Map of edge property names to values; existing properties with the same keys are overwritten.
     */
    override suspend fun upsertEdge(
        sourceNodeId: String,
        targetNodeId: String,
        edgeData: Map<String, Any?>,
    ) {
        val key = sourceNodeId to targetNodeId
        snapshot.update { state ->
            state.copy(edges = state.edges + (key to (state.edges[key].orEmpty() + edgeData)))
        }
    }

    internal suspend fun <V> mergeNode(
        nodeId: String,
        merge: suspend (Map<String, Any?>?) -> Map<String, V>,
    ): Map<String, V> =
        mergeRecord(
            read = { it.nodes[nodeId] },
            write = { state, data -> state.copy(nodes = state.nodes + (nodeId to data)) },
            merge = merge,
        )

    internal suspend fun mergeEdge(
        sourceNodeId: String,
        targetNodeId: String,
        merge: suspend (Map<String, Any?>?) -> Map<String, Any?>,
    ): Map<String, Any?> {
        val key = sourceNodeId to targetNodeId
        return mergeRecord(
            read = { it.edges[key] },
            write = { state, data -> state.copy(edges = state.edges + (key to data)) },
            merge = { previous -> previous.orEmpty() + merge(previous) },
        )
    }

    private suspend fun <V> mergeRecord(
        read: (GraphState) -> Map<String, Any?>?,
        write: (GraphState, Map<String, Any?>) -> GraphState,
        merge: suspend (Map<String, Any?>?) -> Map<String, V>,
    ): Map<String, V> {
        snapshot.update { it }
        while (true) {
            val previous = read(snapshot.value)
            val merged = merge(previous)
            var committed = false
            snapshot.update { state ->
                // The merge can call the LLM. Retry if another writer changed the record while the lock was released.
                if (read(state) == previous) {
                    committed = true
                    write(state, previous.orEmpty() + merged)
                } else {
                    state
                }
            }
            if (committed) return merged
        }
    }

    /**
     * Remove the node identified by [nodeId] and all edges connected to it, and invalidate cached PageRank.
     *
     * @param nodeId Identifier of the node to remove.
     */
    override suspend fun deleteNode(nodeId: String) {
        snapshot.update { state ->
            state.copy(
                nodes = state.nodes - nodeId,
                edges = state.edges.filterKeys { (source, target) -> source != nodeId && target != nodeId },
            )
        }
    }

    /**
     * Removes the directed edge from sourceNodeId to targetNodeId and invalidates the cached PageRank.
     *
     * @param sourceNodeId Identifier of the source node.
     * @param targetNodeId Identifier of the target node.
     */
    override suspend fun deleteEdge(
        sourceNodeId: String,
        targetNodeId: String,
    ) {
        snapshot.update { state -> state.copy(edges = state.edges - (sourceNodeId to targetNodeId)) }
    }

    /**
     * Retrieves all node identifiers present in the graph.
     *
     * @return A list of node identifiers.
     */
    override suspend fun nodes(): List<String> = nodes.keys.toList()

    /**
     * Return all stored edges as a list of (sourceNodeId, targetNodeId) pairs.
     *
     * @return A list containing a pair for each edge where the first element is the source node id and the second is the target node id.
     */
    override suspend fun edges(): List<Pair<String, String>> = edges.keys.toList()

    /**
     * Get the PageRank score for a node.
     *
     * Uses a cached PageRank mapping when available; computes and caches PageRank otherwise.
     *
     * @return The PageRank score for the given node identifier, or `0.0` if the node is not present.
     */
    override suspend fun getPagerank(nodeId: String): Double = snapshot.value.pagerank[nodeId] ?: 0.0

    /**
     * Produce embeddings for all nodes using the specified algorithm.
     *
     * If `algorithm` equals `"node2vec"` (case-insensitive) Node2Vec-based embeddings are produced; any other value
     * falls back to metadata-based embeddings.
     *
     * @param algorithm The embedding algorithm name (`"node2vec"` or other to select metadata embedding).
     * @return A pair where the first element is a flattened DoubleArray of embeddings (concatenated per-node vectors)
     *         and the second element is the list of node IDs in the same order as the embeddings.
     */
    override suspend fun embedNodes(algorithm: String): Pair<DoubleArray, List<String>> {
        if (algorithm.equals("node2vec", ignoreCase = true)) {
            val state = snapshot.value
            val weightedEdges =
                state.edges.map { (endpoints, properties) ->
                    WeightedGraphEdge(endpoints.first, endpoints.second, (properties["weight"] as? Number)?.toDouble() ?: 1.0)
                }
            return embedNode2Vec(state.nodes.keys.toList(), weightedEdges, globalConfig)
        }
        val labels = nodes()
        return if (labels.isEmpty()) DoubleArray(0) to emptyList() else runMetadataEmbedding(labels)
    }

    private suspend fun runMetadataEmbedding(labels: List<String>): Pair<DoubleArray, List<String>> {
        val func = embeddingFunc
        return if (func != null) {
            val texts =
                labels.map { id ->
                    val n = nodes[id] ?: emptyMap()
                    val desc = n["description"]?.toString().orEmpty()
                    "$id ${n["entity_type"] ?: ""} $desc"
                }
            val vectors = func(texts)
            val flat = vectors.flatMap { it.asIterable() }.toDoubleArray()
            flat to labels
        } else {
            val ranks = snapshot.value.pagerank
            val degs = labels.map { nodeDegree(it).toDouble() }
            val vecs =
                labels.mapIndexed { idx, id ->
                    doubleArrayOf(ranks[id] ?: 0.0, degs[idx])
                }
            val flat = vecs.flatMap { it.asIterable() }.toDoubleArray()
            flat to labels
        }
    }

    override suspend fun drop() {
        snapshot.update { GraphState() }
    }
}
