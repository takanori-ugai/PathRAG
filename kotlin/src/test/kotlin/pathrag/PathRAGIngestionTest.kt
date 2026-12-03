package pathrag

import kotlinx.coroutines.runBlocking
import pathrag.base.ExtraConfig
import pathrag.storage.JsonKVStorage
import pathrag.utils.computeMdHashId
import kotlin.io.path.createTempDirectory
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class PathRAGIngestionTest {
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
                        good in prompt -> {
                            goodCalls++
                            """{"entities":[],"relationships":[]}"""
                        }

                        bad in prompt -> {
                            badCalls++
                            if (badCalls == 1) "truncated" else """{"entities":[{"entity_name":"RETRIED"}]}"""
                        }

                        else -> {
                            error("A stored chunk should not be extracted again")
                        }
                    }
                }
            PathRAG(
                workingDir = testDirectory.path,
                extraConfig = ExtraConfig(additional = mapOf("llm_model_func" to model, "entity_extract_max_gleaning" to 0)),
            ).use { rag ->
                rag.ainsertCustomKg(PathRAG.CustomKgPayload(chunks = listOf(PathRAG.CustomKgChunk(shared))))
                assertFailsWith<IllegalStateException> { rag.ainsert(listOf(good, bad, shared)) }

                val config = mapOf("working_dir" to testDirectory.path)
                val documents = JsonKVStorage<Map<String, Any>>("full_docs", config, null)
                val chunks = JsonKVStorage<Map<String, Any>>("text_chunks", config, null)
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
                extraConfig = ExtraConfig(additional = mapOf("llm_model_func" to model, "entity_extract_max_gleaning" to 0)),
            ).use { rag ->
                rag.ainsert("Research and development.")
                val (source, target) = rag.graph().edges().single()
                assertEquals("R&#38;D", source)
                rag.adeleteEdge(source, target)
                assertFalse(rag.graph().hasEdge(source, target))
                rag.aupsertEdge(source, target, description = "restored")
                assertTrue(rag.graph().hasEdge(source, target))
                rag.adeleteByEntity(source)
                assertFalse(rag.graph().hasNode(source))
                assertFalse(rag.graph().hasNode("R&D"))
            }
        }
}
