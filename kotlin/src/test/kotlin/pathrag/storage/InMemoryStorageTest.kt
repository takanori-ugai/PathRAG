package pathrag.storage

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.builtins.SetSerializer
import kotlinx.serialization.builtins.serializer
import pathrag.utils.EmbeddingFunc
import pathrag.utils.computeMdHashId
import pathrag.utils.relationshipVectorId
import kotlin.io.path.createTempDirectory
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

private fun stubEmbeddingFunc(dim: Int = 3): EmbeddingFunc =
    EmbeddingFunc(
        embeddingDim = dim,
        maxTokenSize = 16,
        func = { inputs ->
            inputs.map { text ->
                DoubleArray(dim) { idx -> (text.length + idx).toDouble() }
            }
        },
    )

class InMemoryStorageTest {
    @Test
    fun jsonStoragePreservesUpdatesAcrossInstancesAndRejectsMalformedFiles() =
        runBlocking {
            val dir = createTempDirectory("pathrag-storage").toFile()
            try {
                val config = mapOf("working_dir" to dir.path)
                val first = JsonKVStorage.documents("documents", config)
                val second = JsonKVStorage.documents("documents", config)
                first.upsert(mapOf("a" to mapOf("content" to "日本語", "tokens" to 3)))
                assertEquals(setOf("b"), second.filterKeys(listOf("a", "b")))
                second.upsert(mapOf("b" to mapOf("content" to "other")))
                val reopened = JsonKVStorage.documents("documents", config)
                assertEquals(setOf("a", "b"), reopened.allKeys().toSet())
                assertEquals(mapOf("content" to "日本語", "tokens" to 3), reopened.getById("a"))

                val file = dir.resolve("pathrag-kotlin/kv-documents.json")
                file.writeText("broken")
                assertFailsWith<IllegalStateException> {
                    reopened.upsert(mapOf("c" to mapOf("content" to "third")))
                }
                assertEquals(setOf("a", "b"), reopened.allKeys().toSet())
                assertEquals("broken", file.readText())
            } finally {
                dir.deleteRecursively()
            }
        }

    @Test
    fun jsonStoragePreservesSetValuesAcrossReloads() =
        runBlocking {
            val dir = createTempDirectory("pathrag-storage").toFile()
            try {
                val config = mapOf("working_dir" to dir.path)
                val serializer = SetSerializer(String.serializer())
                val store = JsonKVStorage("sets", config, null, serializer)
                store.upsert(mapOf("first" to setOf("a")))
                store.upsert(mapOf("second" to setOf("b")))
                assertEquals(setOf("a"), store.getById("first"))
                assertEquals(setOf("a"), JsonKVStorage("sets", config, null, serializer).getById("first"))
            } finally {
                dir.deleteRecursively()
            }
        }

    @Test
    fun concurrentFileBackedEdgeMergesRetainBothSources() =
        runBlocking {
            val dir = createTempDirectory("pathrag-storage").toFile()
            try {
                val config = mapOf("working_dir" to dir.path)
                val first = NetworkXStorage("graph", config, null)
                val second = NetworkXStorage("graph", config, null)
                val firstRead = CompletableDeferred<Unit>()
                val firstCanWrite = CompletableDeferred<Unit>()
                val pending =
                    async {
                        first.mergeEdge("A", "B") { previous ->
                            firstRead.complete(Unit)
                            firstCanWrite.await()
                            mapOf("source_id" to listOfNotNull(previous?.get("source_id"), "one").joinToString("<SEP>"))
                        }
                    }
                firstRead.await()
                second.mergeEdge("A", "B") { mapOf("source_id" to "two") }
                firstCanWrite.complete(Unit)
                assertEquals("two<SEP>one", pending.await()["source_id"])
                assertEquals("two<SEP>one", NetworkXStorage("graph", config, null).getEdge("A", "B")?.get("source_id"))
            } finally {
                dir.deleteRecursively()
            }
        }

    @Test
    fun jsonKvStorage_persistsAndListsKeys() =
        runBlocking {
            val kv = JsonKVStorage<Map<String, Any>>("kv", emptyMap(), null)
            val payload =
                mapOf(
                    "id1" to mapOf("value" to 1),
                    "id2" to mapOf("value" to 2),
                )

            kv.upsert(payload)
            assertEquals(setOf("id1", "id2"), kv.allKeys().toSet())
            assertEquals(mapOf("value" to 1), kv.getById("id1"))

            val batch = kv.getByIds(listOf("id1", "missing", "id2"))
            assertEquals(listOf(mapOf("value" to 1), null, mapOf("value" to 2)), batch)

            val missing = kv.filterKeys(listOf("id1", "id3"))
            assertEquals(setOf("id3"), missing)

            kv.drop()
            assertTrue(kv.allKeys().isEmpty())
        }

    @Test
    fun nanoVectorDbStorage_upsertQueryAndDelete() =
        runBlocking {
            val embed = stubEmbeddingFunc()
            val store = NanoVectorDBStorage("vec", emptyMap(), embed, metaFields = setOf("entity_name", "src_id", "tgt_id"))
            val entKey = computeMdHashId("ALPHA", prefix = "ent-")
            store.upsert(mapOf(entKey to mapOf("content" to "alpha", "entity_name" to "ALPHA")))

            val results = store.query("alpha", topK = 5)
            assertEquals(1, results.size)
            assertEquals("ALPHA", results.first()["entity_name"])

            store.deleteEntity("ALPHA")
            assertTrue(store.query("alpha", topK = 5).isEmpty())

            val relKey = computeMdHashId("SRC" + "TGT", prefix = "rel-")
            store.upsert(mapOf(relKey to mapOf("content" to "relation", "src_id" to "SRC", "tgt_id" to "TGT")))
            assertTrue(store.query("relation", topK = 5).isNotEmpty())
            store.deleteRelationBetween("SRC", "TGT")
            assertTrue(store.query("relation", topK = 5).isEmpty())
        }

    @Test
    fun relationshipIdsKeepCollidingLegacyEndpointPairsIndependent() =
        runBlocking {
            val store = NanoVectorDBStorage("relationships", emptyMap(), stubEmbeddingFunc())
            val legacyId = computeMdHashId("ABC", prefix = "rel-")

            fun relation(
                src: String,
                tgt: String,
            ) = mapOf("content" to "relation", "src_id" to src, "tgt_id" to tgt)

            store.upsert(mapOf(legacyId to relation("AB", "C")))
            store.upsert(mapOf(relationshipVectorId("A", "BC") to relation("A", "BC")))
            assertEquals(setOf("A", "AB"), store.query("relation", 5).map { it["src_id"] }.toSet())

            store.deleteRelationBetween("A", "BC")
            assertEquals("AB", store.query("relation", 5).single()["src_id"])
            store.upsert(mapOf(relationshipVectorId("AB", "C") to relation("AB", "C")))
            assertEquals("AB", store.query("relation", 5).single()["src_id"])
            store.deleteRelationBetween("AB", "C")
            assertTrue(store.query("relation", 5).isEmpty())
        }

    @Test
    fun node2vecTrainsFromWeightedGraphAndKeepsNodeOrder() =
        runBlocking {
            val graph =
                NetworkXStorage(
                    "node2vec",
                    mapOf(
                        "node2vec_dim" to 2,
                        "node2vec_params" to
                            mapOf(
                                "dimensions" to 8,
                                "num_walks" to 4,
                                "walk_length" to 12,
                                "random_seed" to 3,
                                "interpolate_walk_lengths_by_node_degree" to false,
                            ),
                    ),
                    embeddingFunc = null,
                )
            assertTrue(graph.embedNodes("node2vec").first.isEmpty())
            for (node in listOf("C", "isolated", "B", "A")) graph.upsertNode(node, emptyMap())
            graph.upsertEdge("A", "B", mapOf("weight" to 1.0))
            graph.upsertEdge("A", "C", mapOf("weight" to 2.0))
            graph.upsertEdge("B", "A", mapOf("weight" to 1.0))
            val (vectors, labels) = graph.embedNodes("node2vec")
            assertEquals(listOf("A", "B", "C"), labels)
            assertEquals(24, vectors.size)
            assertTrue(vectors.all { it.isFinite() })
            assertContentEquals(vectors, graph.embedNodes("NODE2VEC").first)

            graph.upsertEdge("A", "C", mapOf("weight" to 0.0))
            val (updated, updatedLabels) = graph.embedNodes("node2vec")
            assertEquals(labels, updatedLabels)
            assertFalse(vectors.contentEquals(updated))
        }

    @Test
    fun networkXStorage_handlesGraphOperationsAndPagerank() =
        runBlocking {
            val graph = NetworkXStorage("g", emptyMap(), stubEmbeddingFunc(dim = 2))
            graph.upsertNode("A", mapOf("description" to "first"))
            graph.upsertNode("B", mapOf("description" to "second"))
            graph.upsertEdge("A", "B", mapOf("weight" to 1.0))

            assertTrue(graph.hasNode("A"))
            assertTrue(graph.hasEdge("A", "B"))
            assertEquals(1, graph.nodeDegree("A"))
            assertEquals(2, graph.edgeDegree("A", "B"))
            assertNotNull(graph.getNode("A"))
            assertEquals(listOf("A", "B").toSet(), graph.nodes().toSet())

            val rankA = graph.getPagerank("A")
            val rankB = graph.getPagerank("B")
            assertTrue(rankA > 0.0 && rankB > 0.0)

            val (emb, labels) = graph.embedNodes("metadata")
            assertEquals(2, labels.size)
            assertEquals(4, emb.size) // two nodes * dim 2

            graph.deleteEdge("A", "B")
            assertFalse(graph.hasEdge("A", "B"))
            graph.deleteNode("A")
            assertFalse(graph.hasNode("A"))
            graph.drop()
            assertTrue(graph.nodes().isEmpty())
        }
}
