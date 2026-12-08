package pathrag.operate

import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.decodeFromJsonElement
import kotlinx.serialization.json.doubleOrNull
import org.jsoup.parser.Parser
import pathrag.base.BaseGraphStorage
import pathrag.base.BaseKVStorage
import pathrag.base.BaseVectorStorage
import pathrag.base.QueryParam
import pathrag.prompt.Prompts
import pathrag.storage.NetworkXStorage
import pathrag.utils.ResponseCache
import pathrag.utils.Tokenizer
import pathrag.utils.computeArgsHash
import pathrag.utils.computeMdHashId
import pathrag.utils.relationshipVectorId
import kotlin.math.min

private val logger = KotlinLogging.logger("PathRAG-Operate")
private val llmJson = Json { ignoreUnknownKeys = true }
private typealias LlmFunc =
    suspend (
        prompt: String,
        systemPrompt: String?,
        historyMessages: List<Map<String, String>>,
        keywordExtraction: Boolean,
        stream: Boolean,
        maxTokens: Int?,
        hashingKv: Any?,
    ) -> String

@Serializable
private data class LlmEntity(
    @SerialName("entity_name") val entityName: String = "",
    @SerialName("entity_type") val entityType: String = "UNKNOWN",
    val description: String = "",
    @SerialName("source_id") val sourceId: String? = null,
)

@Serializable
private data class LlmRelationship(
    @SerialName("src_id") val srcId: String = "",
    @SerialName("tgt_id") val tgtId: String = "",
    val description: String = "",
    val keywords: String = "",
    val weight: JsonElement? = null,
    @SerialName("source_id") val sourceId: String? = null,
)

@Serializable
private data class ExtractionPayload(
    val entities: List<LlmEntity> = emptyList(),
    val relationships: List<LlmRelationship> = emptyList(),
)

@Serializable
private data class KeywordPayload(
    @SerialName("high_level_keywords") val highLevel: List<String> = emptyList(),
    @SerialName("low_level_keywords") val lowLevel: List<String> = emptyList(),
)

/**
 * Split text into overlapping token-based chunks suitable for token-limited processing.
 *
 * @param content The source text to split.
 * @param overlapTokenSize Number of tokens that each chunk should overlap with the previous chunk.
 * @param maxTokenSize Maximum number of tokens per chunk; must be greater than `overlapTokenSize`.
 * @param tiktokenModel Tokenizer model identifier used to encode/decode the text.
 * @return A list of maps, each containing:
 *   - "tokens": Int — the token count for the chunk,
 *   - "content": String — the decoded text of the chunk,
 *   - "chunk_order_index": Int — the zero-based sequence index of the chunk.
 */
fun chunkingByTokenSize(
    content: String,
    overlapTokenSize: Int = 128,
    maxTokenSize: Int = 1024,
    tiktokenModel: String = "gpt-4o-mini",
): List<Map<String, Any>> {
    require(maxTokenSize > overlapTokenSize) {
        "maxTokenSize ($maxTokenSize) must be greater than overlapTokenSize ($overlapTokenSize)"
    }
    val tokens = Tokenizer.encode(content, tiktokenModel)
    val chunks = mutableListOf<Map<String, Any>>()
    var index = 0
    var start = 0
    while (start < tokens.size) {
        val end = min(start + maxTokenSize, tokens.size)
        val slice = tokens.subList(start, end)
        val decoded = Tokenizer.decode(slice, tiktokenModel).trim()
        chunks.add(
            mapOf(
                "tokens" to slice.size,
                "content" to decoded,
                "chunk_order_index" to index,
            ),
        )
        index += 1
        start += maxTokenSize - overlapTokenSize
    }
    return chunks
}

/**
 * Basic entity/relationship extraction that mirrors the Python flow shape:
 * - Uses LLM to parse entities/relationships from text chunks
 * - Merges entities by name, ensures graph + VDB consistency
 */
suspend fun extractEntities(
    chunks: Map<String, Map<String, Any>>,
    knowledgeGraphInst: BaseGraphStorage,
    entityVdb: BaseVectorStorage,
    relationshipsVdb: BaseVectorStorage,
    globalConfig: Map<String, Any?>,
): BaseGraphStorage {
    val failedChunks = extractAndIndexEntities(chunks, knowledgeGraphInst, entityVdb, relationshipsVdb, globalConfig)
    check(failedChunks.isEmpty()) { "Entity extraction failed for chunks: ${failedChunks.joinToString()}" }
    return knowledgeGraphInst
}

@Suppress("TooGenericExceptionCaught")
internal suspend fun extractAndIndexEntities(
    chunks: Map<String, Map<String, Any>>,
    knowledgeGraphInst: BaseGraphStorage,
    entityVdb: BaseVectorStorage,
    relationshipsVdb: BaseVectorStorage,
    globalConfig: Map<String, Any?>,
    pendingExtractions: Map<String, String> = emptyMap(),
    savePendingExtractions: suspend (Map<String, String>) -> Unit = {},
): Set<String> {
    logger.info { "Extracting entities for ${chunks.size} chunks via LLM." }

    @Suppress("UNCHECKED_CAST")
    val llm = globalConfig["llm_model_func"] as? LlmFunc ?: error("An LLM is required for entity extraction")

    @Suppress("UNCHECKED_CAST")
    val addonParams = globalConfig["addon_params"] as? Map<String, Any?> ?: emptyMap()

    val language =
        addonParams["language"]?.toString()?.takeIf { it.isNotBlank() } ?: Prompts.DEFAULT_LANGUAGE
    val entityTypes =
        (addonParams["entity_types"] as? List<*>)
            ?.mapNotNull { it?.toString() }
            ?.filter { it.isNotBlank() }
            ?.takeIf { it.isNotEmpty() }
            ?: Prompts.DEFAULT_ENTITY_TYPES
    val exampleNumber = (addonParams["example_number"] as? Number)?.toInt()
    val examples =
        if (exampleNumber != null && exampleNumber > 0 && exampleNumber < Prompts.ENTITY_EXTRACTION_EXAMPLES.size) {
            Prompts.ENTITY_EXTRACTION_EXAMPLES.take(exampleNumber).joinToString("\n")
        } else {
            Prompts.ENTITY_EXTRACTION_EXAMPLES.joinToString("\n")
        }
    val entityExtractMaxGleaning = (globalConfig["entity_extract_max_gleaning"] as? Number)?.toInt() ?: 1

    val orderedChunks = chunks.entries.toList()
    val maxTokensForExtraction = (globalConfig["max_tokens_for_extraction"] as? Number)?.toInt()

    val concurrencyLimit = (globalConfig["max_concurrent_extractions"] as? Number)?.toInt() ?: 16
    val semaphore = kotlinx.coroutines.sync.Semaphore(concurrencyLimit)

    val results =
        coroutineScope {
            orderedChunks
                .map { entry ->
                    async(Dispatchers.Default) {
                        semaphore.withPermit {
                            val (chunkId, chunk) = entry
                            pendingExtractions[chunkId]?.let { return@withPermit llmJson.decodeFromString<ExtractionPayload>(it) }
                            val content = chunk["content"]?.toString().orEmpty()
                            if (content.isBlank()) return@withPermit ExtractionPayload(emptyList(), emptyList())
                            val prompt =
                                Prompts.render(
                                    Prompts.ENTITY_REL_JSON,
                                    mapOf(
                                        "text" to content,
                                        "language" to language,
                                        "entity_types" to entityTypes.joinToString(", "),
                                        "examples" to examples,
                                    ),
                                )
                            val response = llm(prompt, null, emptyList(), false, false, maxTokensForExtraction, null)

                            fun decodePayload(raw: String): ExtractionPayload? =
                                decodeExtractionPayload(raw).also {
                                    if (it == null) logger.warn { "Invalid LLM extraction for chunk $chunkId" }
                                }

                            fun appendHistory(
                                history: MutableList<Map<String, String>>,
                                role: String,
                                message: String,
                            ) {
                                history.add(mapOf("role" to role, "content" to message))
                            }

                            var payload = decodePayload(response) ?: return@withPermit null
                            val history = mutableListOf<Map<String, String>>()
                            appendHistory(history, "user", prompt)
                            appendHistory(history, "assistant", response)
                            try {
                                for (gleanIndex in 0 until entityExtractMaxGleaning) {
                                    val gleanResponse =
                                        llm(
                                            Prompts.ENTITY_CONTINUE_JSON,
                                            null,
                                            history,
                                            false,
                                            false,
                                            maxTokensForExtraction,
                                            null,
                                        )
                                    appendHistory(history, "user", Prompts.ENTITY_CONTINUE_JSON)
                                    appendHistory(history, "assistant", gleanResponse)
                                    val gleanPayload = decodePayload(gleanResponse)
                                    if (gleanPayload != null) {
                                        payload =
                                            ExtractionPayload(
                                                entities = payload.entities + gleanPayload.entities,
                                                relationships = payload.relationships + gleanPayload.relationships,
                                            )
                                    }

                                    if (gleanIndex == entityExtractMaxGleaning - 1) break
                                    val ifLoopResponse =
                                        llm(
                                            Prompts.ENTITY_IF_LOOP_JSON,
                                            null,
                                            history,
                                            false,
                                            false,
                                            maxTokensForExtraction,
                                            null,
                                        ).trim().trim('"', '\'').lowercase()
                                    if (ifLoopResponse != "yes") break
                                }
                            } catch (e: CancellationException) {
                                throw e
                            } catch (e: Exception) {
                                logger.warn(e) { "Optional extraction continuation failed for chunk $chunkId" }
                            }

                            payload
                        }
                    }
                }.awaitAll()
        }

    val extractedChunks =
        orderedChunks
            .zip(results)
            .mapNotNull { (entry, result) ->
                result?.let { entry.key to it }
            }.toMap()
    if (extractedChunks.isNotEmpty()) {
        savePendingExtractions(extractedChunks.mapValues { (_, payload) -> llmJson.encodeToString(payload) })
    }

    val maybeNodes = mutableMapOf<String, MutableList<Map<String, String>>>()
    val maybeEdges = mutableMapOf<Pair<String, String>, MutableList<Map<String, Any?>>>()
    for ((chunkId, extracted) in extractedChunks) {
        for (entity in extracted.entities) {
            val name = normalizeGraphId(cleanExtractionField(entity.entityName))
            val entityType = normalizeGraphId(cleanExtractionField(entity.entityType)).ifBlank { "UNKNOWN" }
            maybeNodes.getOrPut(name) { mutableListOf() }.add(
                mapOf(
                    "entity_type" to entityType,
                    "description" to cleanExtractionField(entity.description),
                    "source_id" to chunkId,
                    "entity_name" to name,
                ),
            )
        }
        for (relationship in extracted.relationships) {
            val src = normalizeGraphId(cleanExtractionField(relationship.srcId))
            val tgt = normalizeGraphId(cleanExtractionField(relationship.tgtId))
            val weight = (relationship.weight as? JsonPrimitive)?.doubleOrNull?.takeIf { it.isFinite() } ?: 1.0
            maybeEdges.getOrPut(src to tgt) { mutableListOf() }.add(
                mapOf(
                    "src_id" to src,
                    "tgt_id" to tgt,
                    "weight" to weight,
                    "description" to cleanExtractionField(relationship.description),
                    "keywords" to cleanExtractionField(relationship.keywords),
                    "source_id" to chunkId,
                ),
            )
        }
    }

    val allEntitiesData =
        coroutineScope {
            maybeNodes
                .map { (name, data) ->
                    async(Dispatchers.Default) {
                        mergeNodesThenUpsert(name, data, knowledgeGraphInst, globalConfig, llm, language)
                    }
                }.awaitAll()
        }

    val placeholderDescriptions = mutableMapOf<String, MutableList<String>>()
    val placeholderSourceIds = mutableMapOf<String, MutableList<String>>()
    for ((key, data) in maybeEdges) {
        val descriptions =
            data
                .mapNotNull { it["description"]?.toString() }
                .filter { it.isNotBlank() }
        val sourceIds =
            data
                .mapNotNull { it["source_id"]?.toString() }
                .filter { it.isNotBlank() }
        for (nodeId in listOf(key.first, key.second)) {
            placeholderDescriptions.getOrPut(nodeId) { mutableListOf() }.addAll(descriptions)
            placeholderSourceIds.getOrPut(nodeId) { mutableListOf() }.addAll(sourceIds)
        }
    }

    val placeholderNodeIds = (placeholderDescriptions.keys + placeholderSourceIds.keys).toSet()
    for (nodeId in placeholderNodeIds) {
        if (knowledgeGraphInst.getNode(nodeId) != null) continue
        val description =
            placeholderDescriptions
                .getOrDefault(nodeId, mutableListOf())
                .filter { it.isNotBlank() }
                .toSortedSet()
                .joinToString(Prompts.GRAPH_FIELD_SEP)
        val sourceId =
            placeholderSourceIds
                .getOrDefault(nodeId, mutableListOf())
                .filter { it.isNotBlank() }
                .toSet()
                .joinToString(Prompts.GRAPH_FIELD_SEP)
        val placeholder =
            mapOf(
                "source_id" to sourceId,
                "description" to description,
                "entity_type" to "UNKNOWN",
            )
        if (knowledgeGraphInst is NetworkXStorage) {
            knowledgeGraphInst.mergeNode(nodeId) { current -> if (current == null) placeholder else emptyMap() }
        } else {
            knowledgeGraphInst.upsertNode(nodeId, placeholder)
        }
    }

    val allRelationshipsData =
        coroutineScope {
            maybeEdges
                .map { (key, data) ->
                    async(Dispatchers.Default) {
                        mergeEdgesThenUpsert(key.first, key.second, data, knowledgeGraphInst, globalConfig, llm, language)
                    }
                }.awaitAll()
        }

    if (allEntitiesData.isNotEmpty()) {
        val toStore =
            allEntitiesData
                .mapNotNull { ent ->
                    val entityName = ent["entity_name"] ?: return@mapNotNull null
                    val id = computeMdHashId(entityName, prefix = "ent-")
                    id to
                        mapOf(
                            "content" to (entityName + ent["description"].orEmpty()),
                            "entity_name" to entityName,
                            "source_id" to (ent["source_id"] ?: ""),
                        )
                }.toMap()
        entityVdb.upsert(toStore)
    }

    if (allRelationshipsData.isNotEmpty()) {
        val toStore =
            allRelationshipsData
                .mapNotNull { edge ->
                    val src = edge["src_id"]?.toString() ?: return@mapNotNull null
                    val tgt = edge["tgt_id"]?.toString() ?: return@mapNotNull null
                    val description = edge["description"]?.toString() ?: ""
                    val keywords = edge["keywords"]?.toString() ?: ""
                    val id = relationshipVectorId(src, tgt)
                    id to
                        mapOf(
                            "src_id" to src,
                            "tgt_id" to tgt,
                            "content" to (keywords + src + tgt + description),
                            "keywords" to keywords,
                            "description" to description,
                            "source_id" to (edge["source_id"]?.toString() ?: ""),
                        )
                }.toMap()
        relationshipsVdb.upsert(toStore)
    }

    return chunks.keys - extractedChunks.keys
}

private suspend fun mergeNodesThenUpsert(
    entityName: String,
    nodesData: List<Map<String, String>>,
    knowledgeGraphInst: BaseGraphStorage,
    globalConfig: Map<String, Any?>,
    llm: LlmFunc,
    language: String,
): Map<String, String> {
    suspend fun merge(alreadyNode: Map<String, Any?>?): Map<String, String> {
        val previousType = alreadyNode?.get("entity_type")?.toString()
        val previousDescription = alreadyNode?.get("description")?.toString().orEmpty()
        val previousSources = splitBySep(alreadyNode?.get("source_id")?.toString().orEmpty(), Prompts.GRAPH_FIELD_SEP)
        val existingSources = previousSources.toSet()
        val newNodes = nodesData.filterNot { it["source_id"] in existingSources && previousType != "UNKNOWN" }
        val entityType =
            (newNodes.mapNotNull { it["entity_type"] } + listOfNotNull(previousType))
                .groupingBy { it }
                .eachCount()
                .maxByOrNull { it.value }
                ?.key
                ?: "UNKNOWN"
        val description =
            mergeDescriptions(
                entityName,
                newNodes.mapNotNull { it["description"] },
                previousDescription,
                globalConfig,
                llm,
                language,
            )
        val sourceId =
            (previousSources + nodesData.mapNotNull { it["source_id"] })
                .distinct()
                .joinToString(Prompts.GRAPH_FIELD_SEP)

        return mapOf(
            "entity_type" to entityType,
            "description" to description,
            "source_id" to sourceId,
        )
    }

    val nodeData =
        if (knowledgeGraphInst is NetworkXStorage) {
            knowledgeGraphInst.mergeNode(entityName, ::merge)
        } else {
            merge(knowledgeGraphInst.getNode(entityName)).also { knowledgeGraphInst.upsertNode(entityName, it) }
        }
    return nodeData + mapOf("entity_name" to entityName)
}

private suspend fun mergeEdgesThenUpsert(
    srcId: String,
    tgtId: String,
    edgesData: List<Map<String, Any?>>,
    knowledgeGraphInst: BaseGraphStorage,
    globalConfig: Map<String, Any?>,
    llm: LlmFunc,
    language: String,
): Map<String, Any?> {
    suspend fun merge(alreadyEdge: Map<String, Any?>?): Map<String, Any?> {
        val previousSources = splitBySep(alreadyEdge?.get("source_id")?.toString().orEmpty(), Prompts.GRAPH_FIELD_SEP)
        val existingSources = previousSources.toSet()
        val newEdges = edgesData.filterNot { it["source_id"] in existingSources }
        val weight =
            ((alreadyEdge?.get("weight") as? Number)?.toDouble() ?: 0.0) +
                newEdges.distinctBy { it["source_id"] }.sumOf { (it["weight"] as Number).toDouble() }
        val description =
            mergeDescriptions(
                "($srcId, $tgtId)",
                newEdges.mapNotNull { it["description"]?.toString() },
                alreadyEdge?.get("description")?.toString().orEmpty(),
                globalConfig,
                llm,
                language,
            )
        val previousKeywords = splitBySep(alreadyEdge?.get("keywords")?.toString().orEmpty(), Prompts.GRAPH_FIELD_SEP)
        val keywords =
            (newEdges.flatMap { splitBySep(it["keywords"]?.toString().orEmpty(), Prompts.GRAPH_FIELD_SEP) } + previousKeywords)
                .toSortedSet()
                .joinToString(Prompts.GRAPH_FIELD_SEP)
        val sourceId =
            (previousSources + edgesData.mapNotNull { it["source_id"]?.toString() })
                .distinct()
                .joinToString(Prompts.GRAPH_FIELD_SEP)

        return mapOf(
            "description" to description,
            "keywords" to keywords,
            "source_id" to sourceId,
            "weight" to weight,
        )
    }

    val edgeData =
        if (knowledgeGraphInst is NetworkXStorage) {
            knowledgeGraphInst.mergeEdge(srcId, tgtId, ::merge)
        } else {
            merge(knowledgeGraphInst.getEdge(srcId, tgtId)).also { knowledgeGraphInst.upsertEdge(srcId, tgtId, it) }
        }
    return edgeData + mapOf("src_id" to srcId, "tgt_id" to tgtId)
}

private suspend fun mergeDescriptions(
    name: String,
    incoming: List<String>,
    previous: String,
    config: Map<String, Any?>,
    llm: LlmFunc,
    language: String,
): String {
    val previousDescriptions = splitBySep(previous, Prompts.GRAPH_FIELD_SEP)
    val descriptions = (previousDescriptions + incoming.flatMap { splitBySep(it, Prompts.GRAPH_FIELD_SEP) }).toSortedSet()
    if (descriptions == previousDescriptions.toSet()) return previous
    return handleEntityRelationSummary(name, descriptions.joinToString(Prompts.GRAPH_FIELD_SEP), config, llm, language)
}

private suspend fun handleEntityRelationSummary(
    entityOrRelationName: String,
    description: String,
    globalConfig: Map<String, Any?>,
    llm: LlmFunc,
    language: String,
): String {
    if (description.isBlank()) return description
    val llmMaxTokens = (globalConfig["llm_model_max_token_size"] as? Number)?.toInt() ?: 32768
    val tiktokenModelName = globalConfig["tiktoken_model_name"]?.toString()?.ifBlank { "gpt-4o-mini" } ?: "gpt-4o-mini"
    val summaryMaxTokens = (globalConfig["entity_summary_to_max_tokens"] as? Number)?.toInt() ?: 500

    val tokens = Tokenizer.encode(description, tiktokenModelName)
    if (tokens.size < summaryMaxTokens) return description
    val useDescription = Tokenizer.decode(tokens.take(llmMaxTokens), tiktokenModelName)
    val context =
        mapOf(
            "entity_name" to entityOrRelationName,
            "description_list" to splitBySep(useDescription, Prompts.GRAPH_FIELD_SEP).toString(),
            "language" to language,
        )
    val prompt = Prompts.render(Prompts.SUMMARIZE_ENTITY_DESCRIPTIONS, context)
    logger.debug { "Trigger summary: $entityOrRelationName" }
    val summary = llm(prompt, null, emptyList(), false, false, summaryMaxTokens, null).trim()
    return summary.takeIf { it.isNotEmpty() && it != Prompts.FAIL_RESPONSE } ?: description
}

private fun splitBySep(
    value: String,
    sep: String,
): List<String> =
    value
        .split(sep)
        .map { it.trim() }
        .filter { it.isNotBlank() }

private fun extractJsonPayload(response: String): String {
    val trimmed = response.trim()
    val fencedRegex = Regex("```(?:json)?\\s*([\\s\\S]*?)\\s*```", setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL))
    val fencedMatch = fencedRegex.find(trimmed)
    if (fencedMatch != null) {
        return fencedMatch.groupValues[1].trim()
    }
    val firstBrace = trimmed.indexOf('{')
    val lastBrace = trimmed.lastIndexOf('}')
    if (firstBrace != -1 && lastBrace > firstBrace) {
        return trimmed.substring(firstBrace, lastBrace + 1).trim()
    }
    return trimmed
}

private inline fun <reified T> decodeExtractionRows(rows: JsonArray?): List<T> =
    rows.orEmpty().mapNotNull { row ->
        runCatching { llmJson.decodeFromJsonElement<T>(row) }.getOrNull()
    }

private fun decodeExtractionPayload(raw: String): ExtractionPayload? {
    val root = runCatching { llmJson.parseToJsonElement(extractJsonPayload(raw)) as? JsonObject }.getOrNull() ?: return null
    val entities = root["entities"] as? JsonArray
    val relationships = root["relationships"] as? JsonArray
    if (entities == null && relationships == null) return null
    if (("entities" in root && entities == null) || ("relationships" in root && relationships == null)) return null
    val decodedEntities =
        decodeExtractionRows<LlmEntity>(entities).filter { normalizeGraphId(cleanExtractionField(it.entityName)).isNotBlank() }
    val decodedRelationships =
        decodeExtractionRows<LlmRelationship>(relationships).filter {
            normalizeGraphId(cleanExtractionField(it.srcId)).isNotBlank() &&
                normalizeGraphId(cleanExtractionField(it.tgtId)).isNotBlank()
        }
    if (entities.orEmpty().size + relationships.orEmpty().size > 0 &&
        decodedEntities.isEmpty() && decodedRelationships.isEmpty()
    ) {
        return null
    }
    return ExtractionPayload(decodedEntities, decodedRelationships)
}

private fun String.withoutControlCharacters(): String = filterNot { it in '\u0000'..'\u001f' || it in '\u007f'..'\u009f' }

private fun cleanExtractionField(value: String): String = Parser.unescapeEntities(value.trim(), false).withoutControlCharacters()

internal fun normalizeGraphId(id: String): String = id.withoutControlCharacters().trim { it.isWhitespace() || it == '"' }.uppercase()

/**
 * Run a retrieval-augmented generation (RAG) query backed by the knowledge graph using the configured mode.
 *
 * Extracts keywords, retrieves the sections for the requested mode, and caches generated answers
 * when a response cache is provided.
 *
 * @param query The user's query text.
 * @param knowledgeGraphInst Graph storage instance used for node/edge lookups and path computations.
 * @param entitiesVdb Vector database storing entity embeddings and metadata.
 * @param relationshipsVdb Vector database storing relationship embeddings and metadata.
 * @param textChunksDb Key-value storage containing text chunks referenced by source IDs.
 * @param queryParam Parameters controlling retrieval and response behavior (mode, topK, streaming, etc.).
 * @param globalConfig Global configuration map used for keyword extraction and other runtime options.
 * @param llmModel LLM call function used to generate keywords and final responses. It receives prompt, optional system prompt,
 *                 conversation history, keywordExtraction flag, streaming flag, optional maxTokens, and an optional hashingKv.
 * @param hashingKv Optional response cache used to read/write cached responses keyed by the query and mode.
 *
 * @return The generated response string for the query.
 * @throws IllegalArgumentException If `queryParam.mode` is not one of "local", "global", or "hybrid".
 */
suspend fun kgQuery(
    query: String,
    knowledgeGraphInst: BaseGraphStorage,
    entitiesVdb: BaseVectorStorage,
    relationshipsVdb: BaseVectorStorage,
    textChunksDb: BaseKVStorage<Map<String, Any>>,
    queryParam: QueryParam,
    globalConfig: Map<String, Any?>,
    llmModel: suspend (
        prompt: String,
        systemPrompt: String?,
        historyMessages: List<Map<String, String>>,
        keywordExtraction: Boolean,
        stream: Boolean,
        maxTokens: Int?,
        hashingKv: Any?,
    ) -> String,
    hashingKv: ResponseCache? = null,
): String =
    withContext(Dispatchers.Default) {
        val cacheGeneration = hashingKv?.generation
        val answerOnly = !queryParam.onlyNeedContext && !queryParam.onlyNeedPrompt && !queryParam.stream
        val similarityScope = computeArgsHash("rag-context-v2", queryParam)
        val argsHash = computeArgsHash(similarityScope, query)
        if (answerOnly) {
            val cached = hashingKv?.handleCache(argsHash, query, queryParam.mode, similarityScope = similarityScope)
            if (!cached.isNullOrBlank() && hashingKv.generation == cacheGeneration) return@withContext cached
        }

        val mode = queryParam.mode.lowercase()
        require(mode in setOf("local", "global", "hybrid")) { "Unknown query mode: ${queryParam.mode}" }
        val (llKeywords, hlKeywords) = extractKeywords(llmModel, query, globalConfig, mode)
        val searchLocal = mode != "global" && llKeywords.isNotBlank()
        val searchGlobal = mode != "local" && hlKeywords.isNotBlank()
        if (!searchLocal && !searchGlobal) {
            return@withContext Prompts.FAIL_RESPONSE
        }

        val tiktokenModel = globalConfig["tiktoken_model_name"]?.toString()?.ifBlank { "gpt-4o-mini" } ?: "gpt-4o-mini"
        val (llEntities, llRelations, llText) =
            if (searchLocal) {
                getNodeData(llKeywords, knowledgeGraphInst, entitiesVdb, textChunksDb, queryParam, tiktokenModel)
            } else {
                Triple("", "", emptyList())
            }
        val (hlEntities, hlRelations, hlText) =
            if (searchGlobal) {
                getEdgeData(hlKeywords, knowledgeGraphInst, relationshipsVdb, textChunksDb, queryParam, tiktokenModel)
            } else {
                Triple("", "", emptyList())
            }
        val context =
            buildQueryContext(
                mode,
                llEntities,
                llRelations,
                llText,
                hlEntities,
                hlRelations,
                hlText,
                queryParam.maxTokenForTextUnit,
                tiktokenModel,
            )
        if (queryParam.onlyNeedContext) return@withContext context
        if (llEntities.isEmpty() && hlRelations.isEmpty()) return@withContext Prompts.FAIL_RESPONSE

        val systemPrompt =
            Prompts.render(
                Prompts.RAG_RESPONSE,
                mapOf("context_data" to context, "response_type" to queryParam.responseType),
            )
        if (queryParam.onlyNeedPrompt) return@withContext systemPrompt

        val completion = llmModel(query, systemPrompt, emptyList(), false, queryParam.stream, null, hashingKv)
        val response = stripPromptEcho(completion, systemPrompt, query)
        if (answerOnly && response != Prompts.FAIL_RESPONSE && hashingKv != null && cacheGeneration != null) {
            hashingKv.upsert(queryParam.mode, argsHash, response, query, similarityScope, cacheGeneration)
        }
        response
    }

private fun buildQueryContext(
    mode: String,
    localEntities: String,
    localRelations: String,
    localText: List<String>,
    globalEntities: String,
    globalRelations: String,
    globalText: List<String>,
    maxTokenForTextUnit: Int,
    tiktokenModel: String = "gpt-4o-mini",
): String {
    // High-level evidence takes precedence when both retrieval branches return the same text.
    val combinedText = truncateByToken((globalText + localText).distinct(), maxTokenForTextUnit, tiktokenModel) { it }
    val sourceRows =
        combinedText.mapIndexed { index, content ->
            listOf((index + 1).toString(), content)
        }
    val sources = if (sourceRows.isEmpty()) "" else toCsv(listOf("id", "content"), sourceRows)
    return buildString {
        if (mode == "hybrid") appendLine()
        if (mode != "local") {
            appendLine("-----global-information-----")
            appendCsvSection("high-level entity information", globalEntities)
            appendCsvSection("high-level relationship information", globalRelations)
            appendCsvSection("Sources", sources)
        }
        if (mode != "global") {
            // Place Sources before local relational paths so the ascending-reliability paths stay at the end of the prompt.
            if (mode == "local") appendCsvSection("Sources", sources)
            appendLine("-----local-information-----")
            appendCsvSection("low-level entity information", localEntities)
            appendCsvSection("low-level relationship information", localRelations)
        }
    }
}

private val backtickRuns = Regex("`+")

private fun StringBuilder.appendCsvSection(
    title: String,
    csv: String,
) {
    val fence = "`".repeat(maxOf(3, (backtickRuns.findAll(csv).maxOfOrNull { it.value.length } ?: 0) + 1))
    appendLine("-----$title-----")
    appendLine("${fence}csv")
    appendLine(csv)
    appendLine(fence)
}

private fun stripPromptEcho(
    completion: String,
    systemPrompt: String,
    query: String,
): String {
    if (completion.isBlank()) return Prompts.FAIL_RESPONSE
    val text = completion.trimStart()
    val prompt = systemPrompt.trim()
    val wrapped = text.removePrefix("<system>").trimStart()
    if (!wrapped.startsWith(prompt)) return completion

    var answer =
        wrapped
            .removePrefix(prompt)
            .trimStart()
            .removePrefix("</system>")
            .trimStart()
    val userTurn = Regex("""\A(?:user[ \t]*:?\s+)?${Regex.escape(query)}(?=\s|\z)""", RegexOption.IGNORE_CASE)
    val echoedQuery = userTurn.find(answer)
    if (echoedQuery != null) {
        answer = answer.substring(echoedQuery.range.last + 1).trimStart()
        answer = answer.replaceFirst(Regex("""\A(?:assistant|model)[ \t]*(?::[ \t]*|\r?\n)""", RegexOption.IGNORE_CASE), "")
    }
    return answer.trim().ifEmpty { Prompts.FAIL_RESPONSE }
}

private suspend fun getNodeData(
    keywords: String,
    knowledgeGraphInst: BaseGraphStorage,
    entitiesVdb: BaseVectorStorage,
    textChunksDb: BaseKVStorage<Map<String, Any>>,
    queryParam: QueryParam,
    tiktokenModel: String = "gpt-4o-mini",
): Triple<String, String, List<String>> {
    val results = entitiesVdb.query(keywords, topK = queryParam.topK)
    val nodeDatas =
        results.mapNotNull { res ->
            val name = res["entity_name"]?.toString()
            if (name != null) {
                val node = knowledgeGraphInst.getNode(name) ?: return@mapNotNull null
                val degree = knowledgeGraphInst.nodeDegree(name)
                mapOf(
                    "entity_name" to name,
                    "entity_type" to (node["entity_type"] ?: "UNKNOWN"),
                    "description" to (node["description"] ?: "UNKNOWN"),
                    "rank" to degree,
                    "source_id" to (node["source_id"] ?: ""),
                )
            } else {
                null
            }
        }

    if (nodeDatas.isEmpty()) return Triple("", "", emptyList())

    val textUnits = findMostRelatedTextUnitFromEntities(nodeDatas, queryParam, textChunksDb, knowledgeGraphInst, tiktokenModel)
    val relations = buildPathRelations(nodeDatas, knowledgeGraphInst, queryParam, tiktokenModel) // Explore paths between entities

    val entitiesCsv =
        toCsv(
            listOf("id", "entity", "type", "description", "rank"),
            nodeDatas.mapIndexed { idx, n ->
                listOf(
                    idx.toString(),
                    n["entity_name"].toString(),
                    n["entity_type"].toString(),
                    n["description"].toString(),
                    n["rank"].toString(),
                )
            },
        )
    val relationsCsv =
        toCsv(
            listOf("id", "context"),
            relations.mapIndexed { index, relation -> listOf(index.toString(), relation) },
        )
    return Triple(entitiesCsv, relationsCsv, textUnits)
}

private suspend fun findMostRelatedTextUnitFromEntities(
    nodeDatas: List<Map<String, Any>>,
    queryParam: QueryParam,
    textChunksDb: BaseKVStorage<Map<String, Any>>,
    graph: BaseGraphStorage,
    tiktokenModel: String = "gpt-4o-mini",
): List<String> {
    val firstRank = linkedMapOf<String, Int>()
    val relationCounts = mutableMapOf<String, Int>()
    val neighborSources = mutableMapOf<String, Set<String>>()
    for ((rank, node) in nodeDatas.withIndex()) {
        val ids = sourceIds(node["source_id"])
        if (ids.isEmpty()) continue
        ids.forEach { firstRank.putIfAbsent(it, rank) }
        val name = node.getValue("entity_name").toString()
        for ((_, neighbor) in graph.getNodeOutEdges(name).orEmpty()) {
            val sharedSources =
                neighborSources.getOrPut(neighbor) {
                    sourceIds(graph.getNode(neighbor)?.get("source_id")).toSet()
                }
            for (id in ids) {
                if (id in sharedSources) relationCounts.merge(id, 1, Int::plus)
            }
        }
    }
    val orderedIds =
        firstRank.keys.sortedWith(
            compareBy<String> { firstRank.getValue(it) }.thenByDescending { relationCounts[it] ?: 0 },
        )
    return retrieveTextUnits(orderedIds, textChunksDb, queryParam.maxTokenForTextUnit, tiktokenModel)
}

private fun sourceIds(value: Any?): List<String> =
    value
        ?.toString()
        .orEmpty()
        .split(Prompts.GRAPH_FIELD_SEP, ",")
        .map(String::trim)
        .filter(String::isNotEmpty)

private suspend fun retrieveTextUnits(
    ids: List<String>,
    textChunksDb: BaseKVStorage<Map<String, Any>>,
    budget: Int,
    tiktokenModel: String = "gpt-4o-mini",
): List<String> {
    if (ids.isEmpty() || budget <= 0) return emptyList()
    val contents =
        textChunksDb.getByIds(ids).mapNotNull { chunk ->
            (chunk?.get("content") as? String)?.takeIf { it.isNotBlank() }
        }
    return truncateByToken(contents, budget, tiktokenModel) { it }
}

private suspend fun buildPathRelations(
    nodeDatas: List<Map<String, Any>>,
    knowledgeGraphInst: BaseGraphStorage,
    queryParam: QueryParam,
    tiktokenModel: String = "gpt-4o-mini",
): List<String> {
    val pathLimit = queryParam.pathTopK
    if (pathLimit <= 0) return emptyList()
    val targetNodes = nodeDatas.mapNotNull { it["entity_name"]?.toString() }.distinct()
    if (targetNodes.size < 2) return emptyList()

    val edgesList = knowledgeGraphInst.edges()
    val adjacency = mutableMapOf<String, MutableSet<String>>()
    edgesList.forEach { (u, v) ->
        adjacency.computeIfAbsent(u) { sortedSetOf() }.add(v)
        adjacency.computeIfAbsent(v) { sortedSetOf() }.add(u)
    }
    if (adjacency.isEmpty()) return emptyList()

    val maxHops = queryParam.maxPathHops

    fun collectTransitionSubgraph(
        source: String,
        target: String,
    ): Map<String, Set<String>> {
        if (source == target) return emptyMap()
        val targetNeighbors = adjacency[target] ?: return emptyMap()
        val follow = mutableMapOf<String, MutableSet<String>>()
        val currentPath = ArrayList<String>(maxHops + 1)
        val inPath = HashSet<String>(maxHops + 1)

        fun recordCurrentPath(endNode: String) {
            for (i in 0 until currentPath.lastIndex) {
                follow.computeIfAbsent(currentPath[i]) { sortedSetOf() }.add(currentPath[i + 1])
            }
            follow.computeIfAbsent(currentPath.last()) { sortedSetOf() }.add(endNode)
        }

        fun dfs(
            current: String,
            depth: Int,
        ) {
            if (depth == maxHops - 1) {
                if (current in targetNeighbors) recordCurrentPath(target)
                return
            }
            for (next in adjacency[current].orEmpty()) {
                if (next in inPath) continue
                if (next == target) {
                    recordCurrentPath(target)
                    continue
                }
                currentPath.add(next)
                inPath.add(next)
                dfs(next, depth + 1)
                inPath.remove(next)
                currentPath.removeAt(currentPath.lastIndex)
            }
        }

        currentPath.add(source)
        inPath.add(source)
        dfs(source, 0)
        return follow
    }

    /**
     * Flow-based pruning with distance awareness (PathRAG, arXiv:2502.14902 Section 3.2):
     * - Initialize S(v_start) = 1 and S(v_i) = 0 for v_i != v_start.
     * - Propagate resource across outgoing transitions: S(v_i) += alpha * flow(v_j) / |N(v_j, .)|.
     * - Prune expansion from intermediate nodes whose per-neighbor share flow(v_i) / |N(v_i, .)| < theta.
     * - Score each surviving path P = (V_P, E_P) as S(P) = (1 / |E_P|) * sum_{v in V_P} S(v).
     */
    fun scorePaths(
        source: String,
        target: String,
        threshold: Double,
        alpha: Double,
        accept: (List<String>, Double) -> Unit,
    ) {
        val follow = collectTransitionSubgraph(source, target)
        if (follow[source].isNullOrEmpty()) return

        val resource = mutableMapOf(source to 1.0)
        var currentFlow = mapOf(source to 1.0)
        var activePaths = mapOf(source to listOf(listOf(source)))
        val survivingPaths = mutableListOf<List<String>>()

        for (hop in 0 until maxHops) {
            val nextFlow = mutableMapOf<String, Double>()
            val nextPaths = mutableMapOf<String, MutableList<List<String>>>()
            for ((node, flow) in currentFlow) {
                val paths = activePaths[node].orEmpty()
                val neighbors = follow[node].orEmpty()
                if (paths.isEmpty() || neighbors.isEmpty()) continue

                val share = flow / neighbors.size
                // Early stopping (Eq. 2): prune low-resource intermediate branches before further expansion.
                if (hop > 0 && share < threshold) continue

                val propagated = alpha * share
                for (next in neighbors) {
                    if (hop == maxHops - 1 && next != target) continue
                    val extended = paths.mapNotNull { path -> if (next in path) null else path + next }
                    if (extended.isEmpty()) continue

                    resource[next] = (resource[next] ?: 0.0) + propagated
                    if (next == target) {
                        survivingPaths.addAll(extended)
                    } else if (hop + 1 < maxHops) {
                        nextFlow[next] = (nextFlow[next] ?: 0.0) + propagated
                        nextPaths.computeIfAbsent(next) { mutableListOf() }.addAll(extended)
                    }
                }
            }
            if (nextFlow.isEmpty()) break
            currentFlow = nextFlow
            activePaths = nextPaths
        }

        for (path in survivingPaths) {
            val reliability = path.sumOf { node -> resource[node] ?: 0.0 } / path.lastIndex
            accept(path, reliability)
        }
    }

    val directedEdges = edgesList.toSet()
    val bestPaths = mutableListOf<Pair<List<String>, Double>>()
    for (source in targetNodes) {
        for (target in targetNodes) {
            scorePaths(
                source = source,
                target = target,
                threshold = queryParam.pathPruningThreshold,
                alpha = queryParam.pathDecayAlpha,
            ) { path, score ->
                if (bestPaths.size == pathLimit && score <= bestPaths.last().second) return@scorePaths

                // Reverse traversals are equivalent unless they can describe reciprocal edges.
                val reverse = path.asReversed()
                val duplicate = bestPaths.indexOfFirst { it.first == reverse }
                if (duplicate >= 0 &&
                    path.zipWithNext().none { (src, tgt) -> (src to tgt) in directedEdges && (tgt to src) in directedEdges }
                ) {
                    if (score <= bestPaths[duplicate].second) return@scorePaths
                    bestPaths.removeAt(duplicate)
                }

                val before = bestPaths.indexOfFirst { it.second < score }
                bestPaths.add(if (before < 0) bestPaths.size else before, path to score)
                if (bestPaths.size > pathLimit) bestPaths.removeAt(pathLimit)
            }
        }
    }
    val finalPaths = bestPaths.map { it.first }

    val nodeDescriptions = mutableMapOf<String, String>()

    suspend fun nodeDescription(id: String): String =
        nodeDescriptions.getOrPut(id) {
            val node = knowledgeGraphInst.getNode(id) ?: return@getOrPut "The entity $id"
            val type = node["entity_type"] ?: "UNKNOWN"
            val description = node["description"]?.toString().orEmpty()
            "The entity $id is a $type with the description($description)"
        }

    suspend fun describePath(path: List<String>): String? {
        val edgePrefix = if (path.size == 4) "through edge (" else "through edge("
        return buildString {
            for ((index, pair) in path.zipWithNext().withIndex()) {
                val (source, target) = pair
                val edge =
                    knowledgeGraphInst.getEdge(source, target)
                        ?: knowledgeGraphInst.getEdge(target, source)
                        ?: return null
                if (index > 0) append("and")
                append(nodeDescription(source))
                append(edgePrefix)
                append(edge["keywords"]?.toString().orEmpty())
                append(") to connect to $source and $target.")
                append(nodeDescription(target))
            }
        }
    }

    val described = mutableListOf<String>()
    for (p in finalPaths) {
        val d = describePath(p)
        if (d != null) described.add(d)
    }

    // Reverse after top-K token truncation so paths appear in ascending reliability order (highest reliability last).
    return truncateByToken(described, queryParam.maxTokenForLocalContext, tiktokenModel) { it }.asReversed()
}

private fun <T> truncateByToken(
    items: List<T>,
    maxToken: Int,
    tiktokenModel: String = "gpt-4o-mini",
    text: (T) -> String,
): List<T> {
    if (maxToken <= 0) return emptyList()
    var remaining = maxToken
    return items.takeWhile {
        remaining -= Tokenizer.encode(text(it), tiktokenModel).size
        remaining >= 0
    }
}

private fun toCsv(
    headers: List<String>,
    rows: List<List<String>>,
): String {
    val allRows = listOf(headers) + rows
    return allRows.joinToString("\r\n", postfix = "\r\n") { row -> row.joinToString(",") { escapeCsvField(it) } }
}

private fun escapeCsvField(value: String): String {
    val needsQuotes = value.contains(',') || value.contains('\n') || value.contains('\r') || value.contains('"')
    if (!needsQuotes) return value
    val escaped = value.replace("\"", "\"\"")
    return "\"$escaped\""
}

private suspend fun extractKeywords(
    llmModel: suspend (
        prompt: String,
        systemPrompt: String?,
        historyMessages: List<Map<String, String>>,
        keywordExtraction: Boolean,
        stream: Boolean,
        maxTokens: Int?,
        hashingKv: Any?,
    ) -> String,
    query: String,
    globalConfig: Map<String, Any?>,
    mode: String,
): Pair<String, String> {
    val configuredHigh =
        (globalConfig["fixed_high_level_keywords"] as? Collection<*>)
            ?.mapNotNull { it?.toString()?.takeIf { s -> s.isNotBlank() } }
            ?: emptyList()
    val configuredLow =
        (globalConfig["fixed_low_level_keywords"] as? Collection<*>)
            ?.mapNotNull { it?.toString()?.takeIf { s -> s.isNotBlank() } }
            ?: emptyList()
    val hasRequiredOverrides =
        (mode == "global" || configuredLow.isNotEmpty()) &&
            (mode == "local" || configuredHigh.isNotEmpty())
    if (hasRequiredOverrides) return configuredLow.joinToString(", ") to configuredHigh.joinToString(", ")

    val addon = globalConfig["addon_params"] as? Map<*, *>
    val count = (addon?.get("example_number") as? Number)?.toInt()
    val defaultExamples = Prompts.KEYWORDS_EXTRACTION_EXAMPLES
    val examples =
        (globalConfig["keywords_examples"] as? String)?.takeIf { it.isNotBlank() }
            ?: defaultExamples.take(count?.takeIf { it > 0 } ?: defaultExamples.size).joinToString("\n")
    val prompt = Prompts.renderKeywordExtraction(query, examples)
    val raw = llmModel(prompt, null, emptyList(), true, false, null, null)
    val parsed =
        runCatching { llmJson.decodeFromString<KeywordPayload>(extractJsonPayload(raw)) }
            .getOrElse { KeywordPayload() }
    val hl =
        configuredHigh
            .ifEmpty { parsed.highLevel }
            .map(String::trim)
            .filter(String::isNotEmpty)
            .joinToString(", ")
    val ll =
        configuredLow
            .ifEmpty { parsed.lowLevel }
            .map(String::trim)
            .filter(String::isNotEmpty)
            .joinToString(", ")
    return ll to hl
}

private suspend fun getEdgeData(
    keywords: String,
    knowledgeGraphInst: BaseGraphStorage,
    relationshipsVdb: BaseVectorStorage,
    textChunksDb: BaseKVStorage<Map<String, Any>>,
    queryParam: QueryParam,
    tiktokenModel: String = "gpt-4o-mini",
): Triple<String, String, List<String>> {
    val results = relationshipsVdb.query(keywords, topK = queryParam.topK)
    val rankedEdges =
        results.mapNotNull { res ->
            val src = res["src_id"]?.toString()
            val tgt = res["tgt_id"]?.toString()
            if (src != null && tgt != null) {
                val edge = knowledgeGraphInst.getEdge(src, tgt)
                if (edge != null) {
                    edge + mapOf("src_id" to src, "tgt_id" to tgt, "rank" to knowledgeGraphInst.edgeDegree(src, tgt))
                } else {
                    null
                }
            } else {
                null
            }
        }

    val edges =
        truncateByToken(
            rankedEdges.sortedWith(
                compareByDescending<Map<String, Any?>> { (it["rank"] as Number).toInt() }
                    .thenByDescending { (it["weight"] as? Number)?.toDouble() ?: 1.0 },
            ),
            queryParam.maxTokenForGlobalContext,
            tiktokenModel,
        ) { it["description"]?.toString().orEmpty() }

    if (edges.isEmpty()) return Triple("", "", emptyList())

    val entities =
        edges
            .flatMap { e ->
                listOfNotNull(
                    e["src_id"]?.toString(),
                    e["tgt_id"]?.toString(),
                )
            }.distinct()
    val nodeDatas =
        entities.mapNotNull { name ->
            val node = knowledgeGraphInst.getNode(name)
            val degree = knowledgeGraphInst.nodeDegree(name)
            node?.let {
                mapOf(
                    "entity_name" to name,
                    "entity_type" to (it["entity_type"] ?: "UNKNOWN"),
                    "description" to (it["description"] ?: ""),
                    "rank" to degree,
                    "source_id" to (it["source_id"] ?: ""),
                )
            }
        }

    val limitedNodes =
        truncateByToken(nodeDatas, queryParam.maxTokenForLocalContext, tiktokenModel) {
            it["description"].toString()
        }
    val textUnits =
        retrieveTextUnits(
            edges.flatMap { sourceIds(it["source_id"]) }.distinct(),
            textChunksDb,
            queryParam.maxTokenForTextUnit,
            tiktokenModel,
        )

    val entitiesCsv =
        toCsv(
            listOf("id", "entity", "type", "description", "rank"),
            limitedNodes.mapIndexed { idx, n ->
                listOf(
                    idx.toString(),
                    n["entity_name"].toString(),
                    n["entity_type"].toString(),
                    n["description"].toString(),
                    n["rank"].toString(),
                )
            },
        )

    val relationsCsv =
        toCsv(
            listOf("id", "source", "target", "description", "keywords", "weight", "rank"),
            edges.mapIndexed { idx, e ->
                listOf(
                    idx.toString(),
                    e["src_id"].toString(),
                    e["tgt_id"].toString(),
                    e["description"]?.toString() ?: "",
                    e["keywords"]?.toString() ?: "",
                    e["weight"]?.toString() ?: "1.0",
                    e["rank"].toString(),
                )
            },
        )

    return Triple(entitiesCsv, relationsCsv, textUnits)
}
