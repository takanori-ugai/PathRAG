package pathrag

import kotlinx.coroutines.runBlocking
import pathrag.base.ExtraConfig
import pathrag.base.QueryParam
import pathrag.prompt.Prompts
import pathrag.storage.JsonKVStorage
import pathrag.storage.NanoVectorDBStorage
import pathrag.utils.EmbeddingFunc
import pathrag.utils.ResponseCache
import pathrag.utils.computeArgsHash
import pathrag.utils.computeMdHashId
import java.io.IOException
import kotlin.io.path.createTempDirectory
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class PathRAGIngestionTest {
    private val embedding = EmbeddingFunc(2, 128, { inputs -> inputs.map { doubleArrayOf(1.0, 0.0) } })
    private val testDirectory = createTempDirectory("pathrag-ingestion-test").toFile()

    @AfterTest
    fun cleanup() {
        testDirectory.deleteRecursively()
    }

    @Test
    fun insertCommitsValidEmptyAndSharedChunksAndRetriesOnlyFailedExtraction() =
        runBlocking {
            val good = "Valid extraction with empty arrays."
            val bad = "Extraction needs a retry."
            val shared = "Already indexed by custom KG."
            var goodCalls = 0
            var badCalls = 0
            val model: suspend (String, String?, List<Map<String, String>>, Boolean, Boolean, Int?, Any?) -> String =
                { prompt, _, _, _, _, _, _ ->
                    when {
                        prompt == Prompts.ENTITY_CONTINUE_JSON -> {
                            """{"entities":[],"relationships":[]}"""
                        }

                        good in prompt -> {
                            goodCalls++
                            """{"entities":[],"relationships":[]}"""
                        }

                        bad in prompt -> {
                            badCalls++
                            if (badCalls == 1) """{"entities":[{}]}""" else """{"entities":[{"entity_name":"RETRIED"}]}"""
                        }

                        else -> {
                            error("A stored chunk should not be extracted again")
                        }
                    }
                }
            PathRAG(
                workingDir = testDirectory.path,
                extraConfig =
                    ExtraConfig(
                        additional =
                            mapOf(
                                "llm_model_func" to model,
                                "entity_extract_max_gleaning" to 0,
                                "embedding_func" to embedding,
                            ),
                    ),
            ).use { rag ->
                rag.ainsertCustomKg(PathRAG.CustomKgPayload(chunks = listOf(PathRAG.CustomKgChunk(shared))))
                assertFailsWith<IllegalStateException> { rag.ainsert(listOf(good, bad, shared)) }

                val config = mapOf("working_dir" to testDirectory.path)
                val documents = JsonKVStorage.documents("full_docs", config)
                val chunks = JsonKVStorage.documents("text_chunks", config)
                assertEquals(setOf(good, shared).map { computeMdHashId(it, prefix = "doc-") }.toSet(), documents.allKeys().toSet())
                assertEquals(setOf(good, shared).map { computeMdHashId(it, prefix = "chunk-") }.toSet(), chunks.allKeys().toSet())

                rag.ainsert(listOf(good, bad, shared))
                assertTrue(rag.graph().hasNode("RETRIED"))
                assertEquals(1, goodCalls)
                assertEquals(2, badCalls)

                rag.adropGraph()
                rag.restoreGraphFromDocument(bad)
                assertTrue(rag.graph().hasNode("RETRIED"))
                assertEquals(3, badCalls)
            }
        }

    @Test
    fun storedGraphIdsCanBeReusedAsMutationInputs() =
        runBlocking {
            val model: suspend (String, String?, List<Map<String, String>>, Boolean, Boolean, Int?, Any?) -> String =
                { _, _, _, _, _, _, _ ->
                    """{"entities":[{"entity_name":"R&amp;#38;D"}],"relationships":[{"src_id":"R&amp;#38;D","tgt_id":"TEAM"}]}"""
                }
            PathRAG(
                workingDir = testDirectory.path,
                extraConfig =
                    ExtraConfig(
                        additional =
                            mapOf(
                                "llm_model_func" to model,
                                "entity_extract_max_gleaning" to 0,
                                "embedding_func" to embedding,
                            ),
                    ),
            ).use { rag ->
                rag.ainsert("Research and development.")
                val (source, target) = rag.graph().edges().single()
                assertEquals("R&#38;D", source)
                rag.adeleteEdge(source, target)
                assertFalse(rag.graph().hasEdge(source, target))
                rag.aupsertEdge(source, target, description = "restored")
                assertTrue(rag.graph().hasEdge(source, target))
                rag.graph().upsertNode(" $source ", mapOf("description" to "legacy key"))
                rag.graph().upsertEdge(" $source ", target, mapOf("description" to "legacy edge"))
                rag.adeleteEdge(" $source ", target)
                assertFalse(rag.graph().hasEdge(" $source ", target))
                assertTrue(rag.graph().hasEdge(source, target))
                rag.adeleteByEntity(" $source ")
                assertFalse(rag.graph().hasNode(" $source "))
                assertTrue(rag.graph().hasNode(source))
                rag.adeleteByEntity(source)
                assertFalse(rag.graph().hasNode(source))
                assertFalse(rag.graph().hasNode("R&D"))
            }
        }

    @Test
    fun resumesVectorIndexingFromSavedExtractionAfterRestart() =
        runBlocking {
            var extractionCalls = 0
            val model: suspend (String, String?, List<Map<String, String>>, Boolean, Boolean, Int?, Any?) -> String =
                { _, _, _, _, _, _, _ ->
                    extractionCalls++
                    if (extractionCalls == 1) {
                        """{"entities":[{"entity_name":"ALICE","description":"founder"}]}"""
                    } else {
                        """{"entities":[],"relationships":[]}"""
                    }
                }
            val failingEmbedding = EmbeddingFunc(2, 128, { error("Embedding unavailable") })

            fun open(embed: EmbeddingFunc): PathRAG =
                PathRAG(
                    workingDir = testDirectory.path,
                    extraConfig =
                        ExtraConfig(
                            additional = mapOf("llm_model_func" to model, "entity_extract_max_gleaning" to 0, "embedding_func" to embed),
                        ),
                )
            val content = "Alice founded Acme."
            open(failingEmbedding).use { rag ->
                assertFailsWith<IllegalStateException> { rag.ainsert(content) }
                assertTrue(rag.graph().hasNode("ALICE"))
            }

            open(embedding).use { rag ->
                rag.ainsert(content)
                val config = mapOf("working_dir" to testDirectory.path)
                val indexed = NanoVectorDBStorage("entities_vdb", config, embedding).query("Alice", 1)
                assertEquals("ALICE", indexed.single()["entity_name"])
                assertEquals(1, extractionCalls)
            }
        }

    @Test
    fun graphPreloadResumesRemainingDocumentsAfterRestart() =
        runBlocking {
            fun open(): PathRAG =
                PathRAG(workingDir = testDirectory.path, extraConfig = ExtraConfig(additional = mapOf("embedding_func" to embedding)))

            open().use { rag ->
                assertEquals(listOf(1, 2), rag.graphRestoreDocuments(listOf(1, 2)))
                rag.graph().upsertNode("FIRST", emptyMap())
                rag.markGraphRestoreComplete(1)
            }
            open().use { rag ->
                assertEquals(listOf(2), rag.graphRestoreDocuments(listOf(1, 2)))
                rag.markGraphRestoreComplete(2)
                assertTrue(rag.graphRestoreDocuments(listOf(1, 2)).isEmpty())
            }
        }

    @Test
    fun completedEmptyGraphRestoreSurvivesRestartUntilGraphDrop() =
        runBlocking {
            fun open(): PathRAG =
                PathRAG(workingDir = testDirectory.path, extraConfig = ExtraConfig(additional = mapOf("embedding_func" to embedding)))

            open().use { rag ->
                assertEquals(listOf(1), rag.graphRestoreDocuments(listOf(1)))
                rag.markGraphRestoreComplete(1)
            }
            open().use { rag ->
                assertTrue(rag.graph().nodes().isEmpty())
                assertTrue(rag.graphRestoreDocuments(listOf(1)).isEmpty())
                rag.adropGraph()
            }
            open().use { rag ->
                assertEquals(listOf(1), rag.graphRestoreDocuments(listOf(1)))
            }
        }

    @Test
    fun customEntityRetainsAllItsChunkSources() =
        runBlocking {
            PathRAG(
                workingDir = testDirectory.path,
                extraConfig = ExtraConfig(additional = mapOf("embedding_func" to embedding)),
            ).use { rag ->
                val first = computeMdHashId("first", prefix = "chunk-")
                val second = computeMdHashId("second", prefix = "chunk-")
                rag.ainsertCustomKg(
                    PathRAG.CustomKgPayload(
                        chunks = listOf(PathRAG.CustomKgChunk("first"), PathRAG.CustomKgChunk("second")),
                        entities = listOf(PathRAG.CustomKgEntityInput("ALICE", sourceId = "$first, $second")),
                    ),
                )
                assertEquals("${first}${Prompts.GRAPH_FIELD_SEP}$second", rag.graph().getNode("ALICE")?.get("source_id"))
            }
        }

    @Test
    fun cacheDeletionFailureStillDropsCorpus() =
        runBlocking {
            PathRAG(
                workingDir = testDirectory.path,
                extraConfig = ExtraConfig(additional = mapOf("embedding_func" to embedding)),
            ).use { rag ->
                rag.graph().upsertNode("ALICE", emptyMap())
                val cachePath = testDirectory.resolve("llm_cache.json")
                assertTrue(cachePath.mkdir())
                cachePath.resolve("entry").writeText("block cache directory deletion")
                assertFailsWith<IOException> { rag.adropAll() }
                assertTrue(rag.graph().nodes().isEmpty())
            }
        }

    @Test
    fun dropAllInvalidatesExactAndSimilarAnswersAcrossReopen() =
        runBlocking {
            val embeddingCacheConfig = mapOf("enabled" to true)
            val cache =
                ResponseCache(
                    mapOf(
                        "working_dir" to testDirectory.path,
                        "embedding_cache_config" to embeddingCacheConfig,
                        "embedding_func" to embedding,
                    ),
                )
            val query = "Who founded Acme?"
            val similarQuery = "Who started Acme?"
            val param = QueryParam(mode = "local")
            val scope = computeArgsHash("rag-context-v2", param)
            cache.upsert(param.mode, computeArgsHash(scope, query), "Old answer", query, scope)

            fun open(): PathRAG =
                PathRAG(
                    workingDir = testDirectory.path,
                    embeddingCacheConfig = embeddingCacheConfig,
                    lowLevelKeywords = listOf("Acme"),
                    extraConfig = ExtraConfig(additional = mapOf("embedding_func" to embedding)),
                )

            open().use { rag ->
                assertEquals("Old answer", rag.aquery(query, param))
                assertEquals("Old answer", rag.aquery(similarQuery, param))
                rag.adropAll()
                assertEquals(Prompts.FAIL_RESPONSE, rag.aquery(query, param))
                assertEquals(Prompts.FAIL_RESPONSE, rag.aquery(similarQuery, param))
            }
            open().use { rag ->
                assertEquals(Prompts.FAIL_RESPONSE, rag.aquery(query, param))
                assertEquals(Prompts.FAIL_RESPONSE, rag.aquery(similarQuery, param))
            }
        }
}
