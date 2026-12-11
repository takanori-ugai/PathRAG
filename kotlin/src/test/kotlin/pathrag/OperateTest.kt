package pathrag

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.selects.select
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withTimeout
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import pathrag.base.BaseGraphStorage
import pathrag.base.BaseKVStorage
import pathrag.base.BaseVectorStorage
import pathrag.base.QueryParam
import pathrag.eval.RagasContextExtractor
import pathrag.llm.stubKeywordResponse
import pathrag.operate.chunkingByTokenSize
import pathrag.operate.extractEntities
import pathrag.operate.kgQuery
import pathrag.prompt.Prompts
import pathrag.storage.NetworkXStorage
import pathrag.utils.ResponseCache
import pathrag.utils.Tokenizer
import kotlin.io.path.createTempDirectory
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

private class FakeGraphStorage : BaseGraphStorage("test", emptyMap()) {
    private val nodes = mutableMapOf<String, MutableMap<String, Any?>>()
    private val edges = mutableMapOf<Pair<String, String>, MutableMap<String, Any?>>()
    private val lock = Mutex()

    override suspend fun hasNode(nodeId: String): Boolean = lock.withLock { nodes.containsKey(nodeId) }

    override suspend fun hasEdge(
        sourceNodeId: String,
        targetNodeId: String,
    ): Boolean = lock.withLock { edges.containsKey(sourceNodeId to targetNodeId) }

    override suspend fun nodeDegree(nodeId: String): Int =
        lock.withLock { edges.keys.count { it.first == nodeId } + edges.keys.count { it.second == nodeId } }

    override suspend fun getNode(nodeId: String): Map<String, Any?>? = lock.withLock { nodes[nodeId]?.toMap() }

    override suspend fun getEdge(
        sourceNodeId: String,
        targetNodeId: String,
    ): Map<String, Any?>? = lock.withLock { edges[sourceNodeId to targetNodeId]?.toMap() }

    override suspend fun getNodeEdges(sourceNodeId: String): List<Pair<String, String>> =
        lock.withLock { edges.keys.filter { it.first == sourceNodeId || it.second == sourceNodeId } }

    override suspend fun upsertNode(
        nodeId: String,
        nodeData: Map<String, Any?>,
    ) {
        lock.withLock {
            nodes[nodeId] = (nodes[nodeId] ?: mutableMapOf()).apply { putAll(nodeData) }
        }
    }

    override suspend fun upsertEdge(
        sourceNodeId: String,
        targetNodeId: String,
        edgeData: Map<String, Any?>,
    ) {
        lock.withLock {
            edges[sourceNodeId to targetNodeId] = (edges[sourceNodeId to targetNodeId] ?: mutableMapOf()).apply { putAll(edgeData) }
        }
    }

    override suspend fun deleteEdge(
        sourceNodeId: String,
        targetNodeId: String,
    ) {
        lock.withLock { edges.remove(sourceNodeId to targetNodeId) }
    }

    override suspend fun deleteNode(nodeId: String) {
        lock.withLock {
            nodes.remove(nodeId)
            edges.keys.filter { it.first == nodeId || it.second == nodeId }.forEach { edges.remove(it) }
        }
    }

    override suspend fun nodes(): List<String> = lock.withLock { nodes.keys.toList() }

    override suspend fun edges(): List<Pair<String, String>> = lock.withLock { edges.keys.toList() }
}

private class FakeVectorStorage(
    override val namespace: String,
    private val results: List<Map<String, Any?>>,
) : BaseVectorStorage(namespace, emptyMap()) {
    var lastQuery: String? = null
        private set

    override suspend fun query(
        query: String,
        topK: Int,
    ): List<Map<String, Any?>> {
        lastQuery = query
        return results.take(topK)
    }

    override suspend fun upsert(data: Map<String, Map<String, Any?>>): Unit = Unit
}

private class FakeKVStorage(
    override val namespace: String,
    private val records: Map<String, Map<String, Any>?>,
) : BaseKVStorage<Map<String, Any>>(namespace, emptyMap()) {
    override suspend fun allKeys(): List<String> = records.keys.toList()

    override suspend fun getById(id: String): Map<String, Any>? = records[id]

    override suspend fun getByIds(
        ids: List<String>,
        fields: Set<String>?,
    ): List<Map<String, Any>?> = ids.map { records[it] }

    override suspend fun filterKeys(data: List<String>): Set<String> = data.filterNot { records.containsKey(it) }.toSet()

    override suspend fun upsert(data: Map<String, Map<String, Any>>): Unit = Unit

    override suspend fun drop(): Unit = Unit
}

class OperateTest {
    @Test
    fun promptPreservesMultilineCsvAndUsesLocalEvidenceWhenGlobalIsEmpty() =
        runBlocking {
            val graph = FakeGraphStorage()
            graph.upsertNode("A", mapOf("source_id" to "doc"))
            val content = "Example, with \"quotes\" and {{response_type}}\n````csv\ninside,code\n````\nAfter the example."
            val entities = FakeVectorStorage("entities", listOf(mapOf("entity_name" to "A")))
            val relationships = FakeVectorStorage("relationships", emptyList())
            val chunks = FakeKVStorage("chunks", mapOf("doc" to mapOf("content" to content)))
            val config = mapOf("fixed_high_level_keywords" to listOf("theme"), "fixed_low_level_keywords" to listOf("A"))

            suspend fun query(param: QueryParam): String =
                kgQuery(
                    "original question",
                    graph,
                    entities,
                    relationships,
                    chunks,
                    param,
                    config,
                    { user, system, _, keywords, _, _, _ ->
                        assertFalse(keywords)
                        assertEquals("original question", user)
                        "<system>\n$system</system>\nuser: $user\nmodel:\nThe user model is intact."
                    },
                )
            val context = query(QueryParam(onlyNeedContext = true, onlyNeedPrompt = true))
            assertTrue(content in RagasContextExtractor.extractContexts(context))
            assertFalse("id,source,target" in context)
            assertTrue("`````csv" in context)
            val responseType = "One paragraph with {{context_data}}"
            val prompt = query(QueryParam(onlyNeedPrompt = true, responseType = responseType))
            assertTrue(context in prompt)
            assertTrue(responseType in prompt)
            assertEquals("The user model is intact.", query(QueryParam()))
        }

    @Test
    fun noGraphEvidenceSkipsPromptAndAnswerGeneration() =
        runBlocking {
            val config = mapOf("fixed_high_level_keywords" to listOf("theme"), "fixed_low_level_keywords" to listOf("A"))

            suspend fun query(param: QueryParam): String =
                kgQuery(
                    "unrelated",
                    FakeGraphStorage(),
                    FakeVectorStorage("entities", listOf(mapOf("entity_name" to "stale"))),
                    FakeVectorStorage("relationships", emptyList()),
                    FakeKVStorage("chunks", emptyMap()),
                    param,
                    config,
                    { _, _, _, _, _, _, _ -> error("Empty graph context should not trigger the LLM") },
                )
            assertTrue(RagasContextExtractor.extractContexts(query(QueryParam(onlyNeedContext = true))).isEmpty())
            assertEquals(Prompts.FAIL_RESPONSE, query(QueryParam(onlyNeedPrompt = true)))
            assertEquals(Prompts.FAIL_RESPONSE, query(QueryParam()))
        }

    @Test
    fun globalRerankingUsesDegreeThenWeightBeforeChoosingSources() =
        runBlocking {
            val graph = FakeGraphStorage()
            for (node in listOf("A", "B", "C", "D", "E", "F", "U", "V")) graph.upsertNode(node, emptyMap())
            graph.upsertEdge("A", "U", emptyMap())
            graph.upsertEdge("V", "A", emptyMap())
            graph.upsertEdge("C", "C", emptyMap())
            graph.upsertEdge("E", "F", mapOf("description" to "excluded", "source_id" to "ef", "weight" to 100))
            graph.upsertEdge("A", "B", mapOf("description" to "second", "source_id" to "ab", "weight" to 1))
            graph.upsertEdge("C", "D", mapOf("description" to "first", "source_id" to "cd", "weight" to 2))
            val relationships =
                FakeVectorStorage(
                    "rels",
                    listOf("E" to "F", "A" to "B", "C" to "D").map { (src, tgt) -> mapOf("src_id" to src, "tgt_id" to tgt) },
                )
            val chunks =
                FakeKVStorage(
                    "chunks",
                    mapOf(
                        "ab" to mapOf("content" to "Source A"),
                        "cd" to mapOf("content" to "Source C"),
                        "ef" to mapOf("content" to "Source E"),
                    ),
                )
            val budget = Tokenizer.encode("first").size + Tokenizer.encode("second").size
            val context =
                kgQuery(
                    "question",
                    graph,
                    FakeVectorStorage("entities", emptyList()),
                    relationships,
                    chunks,
                    QueryParam(mode = "global", onlyNeedContext = true, maxTokenForGlobalContext = budget),
                    mapOf("fixed_high_level_keywords" to listOf("relationships")),
                    { _, _, _, _, _, _, _ -> error("Fixed global keywords are sufficient") },
                )
            assertTrue(context.indexOf("0,C,D,first,,2,4") in 0 until context.indexOf("1,A,B,second,,1,4"))
            assertTrue(context.indexOf("Source C") in 0 until context.indexOf("Source A"))
            assertFalse("Source E" in context)
        }

    @Test
    fun localRerankingUsesPythonPathTextForExactTokenBudget() =
        runBlocking {
            val graph = FakeGraphStorage()
            graph.upsertNode("A", mapOf("entity_type" to "THING", "description" to "alpha"))
            graph.upsertNode("B", mapOf("entity_type" to "THING", "description" to "beta"))
            graph.upsertEdge("A", "B", mapOf("keywords" to "link"))
            val entities = FakeVectorStorage("entities", listOf(mapOf("entity_name" to "A"), mapOf("entity_name" to "B")))
            val expected =
                "The entity A is a THING with the description(alpha)through edge(link) to connect to A and B." +
                    "The entity B is a THING with the description(beta)"
            val budget = Tokenizer.encode(expected).size

            suspend fun context(limit: Int): String =
                kgQuery(
                    "question",
                    graph,
                    entities,
                    FakeVectorStorage("rels", emptyList()),
                    FakeKVStorage("chunks", emptyMap()),
                    QueryParam(mode = "local", onlyNeedContext = true, maxTokenForLocalContext = limit),
                    mapOf("fixed_low_level_keywords" to listOf("entities")),
                    { _, _, _, _, _, _, _ -> error("Fixed local keywords are sufficient") },
                )
            assertTrue(expected in context(budget))
            assertFalse(expected in context(budget - 1))
        }

    @Test
    fun hybridUsesFixedKeywordsForOneSideAndExtractsTheOther() =
        runBlocking {
            val entities = FakeVectorStorage("entities", emptyList())
            val relations = FakeVectorStorage("relationships", emptyList())
            val context =
                kgQuery(
                    "question",
                    FakeGraphStorage(),
                    entities,
                    relations,
                    FakeKVStorage("chunks", emptyMap()),
                    QueryParam(onlyNeedContext = true),
                    mapOf("fixed_low_level_keywords" to listOf("fixed entity")),
                    { _, _, _, keywordExtraction, _, _, _ ->
                        assertTrue(keywordExtraction)
                        """{"low_level_keywords":["unused"],"high_level_keywords":[" ", " extracted concept "]}"""
                    },
                )
            assertEquals("fixed entity", entities.lastQuery)
            assertEquals("extracted concept", relations.lastQuery)
            assertTrue(context.contains("Sources"))
        }

    @Test
    fun localPathsCanReachATargetThroughAnotherMatchedEntity() =
        runBlocking {
            val graph = FakeGraphStorage()
            for (id in listOf("A", "B", "X", "C")) graph.upsertNode(id, emptyMap())
            graph.upsertEdge("B", "A", mapOf("keywords" to "first leg"))
            graph.upsertEdge("B", "X", mapOf("keywords" to "second leg"))
            graph.upsertEdge("X", "C", mapOf("keywords" to "third leg"))
            val entities = FakeVectorStorage("entities", listOf("A", "B", "C").map { mapOf("entity_name" to it) })
            val context =
                kgQuery(
                    "question",
                    graph,
                    entities,
                    FakeVectorStorage("rels", emptyList()),
                    FakeKVStorage("chunks", emptyMap()),
                    QueryParam(mode = "local", onlyNeedContext = true),
                    mapOf("fixed_low_level_keywords" to listOf("entities")),
                    { _, _, _, _, _, _, _ -> error("Fixed local keywords are sufficient") },
                )
            assertTrue(
                context.lineSequence().any { line ->
                    listOf("first leg", "second leg", "third leg").all { it in line }
                },
            )
        }

    @Test
    fun localPathsKeepDifferentEdgeSequencesThroughTheSameNodes() =
        runBlocking {
            val graph = FakeGraphStorage()
            for (id in listOf("A", "B", "C", "D")) graph.upsertNode(id, emptyMap())
            graph.upsertEdge("A", "B", mapOf("keywords" to "AB link"))
            graph.upsertEdge("A", "C", mapOf("keywords" to "AC link"))
            graph.upsertEdge("B", "C", mapOf("keywords" to "BC link"))
            graph.upsertEdge("B", "D", mapOf("keywords" to "BD link"))
            graph.upsertEdge("C", "D", mapOf("keywords" to "CD link"))
            val context =
                kgQuery(
                    "question",
                    graph,
                    FakeVectorStorage("entities", listOf(mapOf("entity_name" to "A"), mapOf("entity_name" to "D"))),
                    FakeVectorStorage("rels", emptyList()),
                    FakeKVStorage("chunks", emptyMap()),
                    QueryParam(mode = "local", onlyNeedContext = true),
                    mapOf("fixed_low_level_keywords" to listOf("entities")),
                    { _, _, _, _, _, _, _ -> error("Context uses fixed keywords") },
                )
            assertTrue(context.lineSequence().any { line -> listOf("AB link", "BC link", "CD link").all { it in line } })
            assertTrue(context.lineSequence().any { line -> listOf("AC link", "BC link", "BD link").all { it in line } })
        }

    @Test
    fun denseLocalPathsKeepOnlyTheHighestRankedDirectedPaths() =
        runBlocking {
            val graph = FakeGraphStorage()
            val ids = listOf("A", "B", "C", "D", "E", "F")
            val directedLinks = ids.flatMap { source -> ids.filter { it != source }.map { target -> source to target } }
            for (id in ids) graph.upsertNode(id, emptyMap())
            for ((source, target) in directedLinks) {
                graph.upsertEdge(source, target, mapOf("keywords" to "$source-to-$target"))
            }
            val context =
                kgQuery(
                    "question",
                    graph,
                    FakeVectorStorage("entities", ids.map { mapOf("entity_name" to it) }),
                    FakeVectorStorage("rels", emptyList()),
                    FakeKVStorage("chunks", emptyMap()),
                    QueryParam(mode = "local", onlyNeedContext = true, maxTokenForLocalContext = 8_000),
                    mapOf("fixed_low_level_keywords" to listOf("entities")),
                    { _, _, _, _, _, _, _ -> error("Context uses fixed keywords") },
                )
            val links = Regex("[A-F]-to-[A-F]").findAll(context).map { it.value }.toList()
            assertEquals(directedLinks.take(15).asReversed().map { (source, target) -> "$source-to-$target" }, links)
        }

    @Test
    fun graphReadReturnsPythonFieldsAndDirectedEdgeValues() =
        runBlocking {
            val graph = FakeGraphStorage()
            graph.upsertNode("A", mapOf("entity_type" to "PERSON", "description" to "node A"))
            graph.upsertNode("B", emptyMap())
            graph.upsertEdge("A", "B", mapOf("description" to "knows", "weight" to 2.5))
            graph.upsertEdge("B", "missing", emptyMap())
            val result = readKnowledgeGraph(graph)
            val node = result.nodes.first { it.id == "A" }
            val edge = result.edges.single()
            assertEquals("A", node.label)
            assertEquals("PERSON", node.type)
            assertEquals("node A", node.description)
            assertEquals("A" to "B", edge.source to edge.target)
            assertEquals("knows", edge.label)
            assertEquals(2.5, edge.weight)
        }

    @Test
    fun extractionKeepsValidRowsAndMergesNewSourcesWithoutDuplicatingOldDescriptions() =
        runBlocking {
            val graph = FakeGraphStorage()
            val vectors = FakeVectorStorage("vectors", emptyList())
            val llm: suspend (String, String?, List<Map<String, String>>, Boolean, Boolean, Int?, Any?) -> String =
                { prompt, _, _, _, _, _, _ ->
                    val description =
                        when {
                            "document one" in prompt -> "First &amp; second"
                            "document two" in prompt -> "Another detail"
                            else -> "First &amp; second"
                        }
                    """
                    {"entities":[false,{"entity_name":"A&amp;B","entity_type":" person ","description":"$description"}],
                     "relationships":[{"src_id":"A&B","tgt_id":"C","description":"$description","weight":"2.5"},
                                      {"src_id":"C","tgt_id":"A&amp;B","weight":"invalid"}]}
                    """.trimIndent()
                }
            val config = mapOf("llm_model_func" to llm, "entity_extract_max_gleaning" to 0)
            val initial = mapOf("one" to mapOf("content" to "document one"), "two" to mapOf("content" to "document two"))
            extractEntities(initial, graph, vectors, vectors, config)
            extractEntities(mapOf("three" to mapOf("content" to "document three")), graph, vectors, vectors, config)
            val edge = assertNotNull(graph.getEdge("A&B", "C"))
            assertEquals("Another detail<SEP>First & second", edge["description"])
            assertEquals(7.5, edge["weight"])
            assertEquals(3.0, graph.getEdge("C", "A&B")?.get("weight"))
            assertEquals("PERSON", graph.getNode("A&B")?.get("entity_type"))
            assertEquals("UNKNOWN", graph.getNode("C")?.get("entity_type"))

            extractEntities(initial, graph, vectors, vectors, config)
            assertEquals(edge, graph.getEdge("A&B", "C"))
        }

    @Test
    fun malformedChunkReportsFailureAfterIndexingValidSiblings() =
        runBlocking {
            val graph = FakeGraphStorage()
            val vectors = FakeVectorStorage("vectors", emptyList())
            val llm: suspend (String, String?, List<Map<String, String>>, Boolean, Boolean, Int?, Any?) -> String =
                { prompt, _, _, _, _, _, _ ->
                    if ("malformed document" in prompt) "truncated response" else """{"entities":[{"entity_name":"A"}]}"""
                }
            val config = mapOf("llm_model_func" to llm, "entity_extract_max_gleaning" to 0)
            val chunks = mapOf("one" to mapOf("content" to "valid document"), "two" to mapOf("content" to "malformed document"))
            val error = assertFailsWith<IllegalStateException> { extractEntities(chunks, graph, vectors, vectors, config) }
            assertTrue("two" in error.message.orEmpty())
            assertEquals(listOf("A"), graph.nodes())
        }

    @Test
    fun concurrentEntityExtractionsKeepSourcesAndDescriptions() =
        runBlocking {
            val directory = createTempDirectory("pathrag-entity-merge").toFile()
            try {
                val config = mapOf("working_dir" to directory.path)
                val first = NetworkXStorage("graph", config, null)
                val second = NetworkXStorage("graph", config, null)
                val vectors = FakeVectorStorage("vectors", emptyList())
                val summaryStarted = CompletableDeferred<Unit>()
                val resumeSummary = CompletableDeferred<Unit>()

                suspend fun extract(
                    storage: NetworkXStorage,
                    source: String,
                ) {
                    val llm: suspend (String, String?, List<Map<String, String>>, Boolean, Boolean, Int?, Any?) -> String =
                        { prompt, _, _, _, _, _, _ ->
                            if (prompt.startsWith("You are a helpful assistant responsible for generating a comprehensive summary")) {
                                if (source == "first") {
                                    summaryStarted.complete(Unit)
                                    resumeSummary.await()
                                }
                                Prompts.FAIL_RESPONSE
                            } else {
                                """{"entities":[{"entity_name":"A","entity_type":"PERSON","description":"$source evidence"}]}"""
                            }
                        }
                    extractEntities(
                        mapOf(source to mapOf("content" to "$source document")),
                        storage,
                        vectors,
                        vectors,
                        mapOf("llm_model_func" to llm, "entity_extract_max_gleaning" to 0, "entity_summary_to_max_tokens" to 1),
                    )
                }

                withTimeout(10_000) {
                    val pending = async { extract(first, "first") }
                    summaryStarted.await()
                    extract(second, "second")
                    resumeSummary.complete(Unit)
                    pending.await()
                }
                val stored = assertNotNull(NetworkXStorage("graph", config, null).getNode("A"))
                assertEquals("second<SEP>first", stored["source_id"])
                assertEquals("first evidence<SEP>second evidence", stored["description"])
            } finally {
                directory.deleteRecursively()
            }
        }

    @Test
    fun gleaningCountsEachChunkOnceForAnEdge() =
        runBlocking {
            val graph = FakeGraphStorage()
            val vectors = FakeVectorStorage("vectors", emptyList())
            val llm: suspend (String, String?, List<Map<String, String>>, Boolean, Boolean, Int?, Any?) -> String =
                { prompt, _, _, _, _, _, _ ->
                    val keywords = if (prompt == Prompts.ENTITY_CONTINUE_JSON) "gleaned" else "initial"
                    """{"relationships":[{"src_id":"A","tgt_id":"B","weight":4,"keywords":"$keywords"}]}"""
                }
            val chunks = mapOf("one" to mapOf("content" to "first chunk"), "two" to mapOf("content" to "second chunk"))
            extractEntities(chunks, graph, vectors, vectors, mapOf("llm_model_func" to llm))
            val edge = assertNotNull(graph.getEdge("A", "B"))
            assertEquals(8.0, edge["weight"])
            assertEquals("gleaned<SEP>initial", edge["keywords"])
        }

    @Test
    fun failedContinuationKeepsInitialExtractionAndSuccessfulSiblings() =
        runBlocking {
            val graph = FakeGraphStorage()
            val vectors = FakeVectorStorage("vectors", emptyList())
            val llm: suspend (String, String?, List<Map<String, String>>, Boolean, Boolean, Int?, Any?) -> String =
                { prompt, _, history, _, _, _, _ ->
                    when {
                        prompt == Prompts.ENTITY_CONTINUE_JSON -> {
                            check("first chunk" !in history.first().getValue("content")) { "Continuation unavailable" }
                            """{"entities":[{"entity_name":"C"}]}"""
                        }

                        "first chunk" in prompt -> {
                            """{"entities":[{"entity_name":"A"}]}"""
                        }

                        else -> {
                            """{"entities":[{"entity_name":"B"}]}"""
                        }
                    }
                }
            val chunks = mapOf("one" to mapOf("content" to "first chunk"), "two" to mapOf("content" to "second chunk"))
            extractEntities(chunks, graph, vectors, vectors, mapOf("llm_model_func" to llm))
            assertEquals(setOf("A", "B", "C"), graph.nodes().toSet())
        }

    @Test
    fun keywordStubPreservesTheEntireQuery() {
        val query = "Tell me about:\nQuery: \"Alice\" founded Acme."
        val example = Prompts.renderKeywordExtraction("An example query", "")
        val prompt = Prompts.renderKeywordExtraction(query, example)
        val payload = Json.parseToJsonElement(stubKeywordResponse(prompt)).jsonObject
        for (key in listOf("high_level_keywords", "low_level_keywords")) {
            assertEquals(
                query,
                payload
                    .getValue(key)
                    .jsonArray
                    .single()
                    .jsonPrimitive.content,
            )
        }
    }

    @Test
    fun hybridUsesAvailableEvidenceAndRetriesBlankCompletions() =
        runBlocking {
            val graph = FakeGraphStorage()
            graph.upsertNode("A", emptyMap())
            val entities = FakeVectorStorage("entities", listOf(mapOf("entity_name" to "A")))
            val relationships = FakeVectorStorage("relationships", emptyList())
            val cache = ResponseCache(emptyMap())
            var answers = 0

            suspend fun query(): String =
                kgQuery(
                    "question",
                    graph,
                    entities,
                    relationships,
                    FakeKVStorage("chunks", emptyMap()),
                    QueryParam(),
                    mapOf("fixed_low_level_keywords" to listOf("A")),
                    { _, _, _, keywordExtraction, _, _, _ ->
                        if (keywordExtraction) {
                            """{"high_level_keywords":[]}"""
                        } else if (++answers == 1) {
                            " \n\t"
                        } else {
                            "Answer from local evidence"
                        }
                    },
                    cache,
                )

            assertEquals(Prompts.FAIL_RESPONSE, query())
            assertEquals("Answer from local evidence", query())
            assertEquals("Answer from local evidence", query())
            assertEquals(2, answers)
            assertEquals("A", entities.lastQuery)
            assertNull(relationships.lastQuery)
        }

    @Test
    fun hybridAppliesOneBudgetToDistinctSources() =
        runBlocking {
            val graph = FakeGraphStorage()
            graph.upsertNode("A", mapOf("source_id" to "local"))
            graph.upsertNode("B", emptyMap())
            graph.upsertEdge("A", "B", mapOf("source_id" to "global"))
            val global = "Global evidence"
            val local = "Local evidence"
            val context =
                kgQuery(
                    "question",
                    graph,
                    FakeVectorStorage("entities", listOf(mapOf("entity_name" to "A"))),
                    FakeVectorStorage("rels", listOf(mapOf("src_id" to "A", "tgt_id" to "B"))),
                    FakeKVStorage("chunks", mapOf("local" to mapOf("content" to local), "global" to mapOf("content" to global))),
                    QueryParam(onlyNeedContext = true, maxTokenForTextUnit = Tokenizer.encode(global, "gpt-4o-mini").size),
                    mapOf("fixed_low_level_keywords" to listOf("A"), "fixed_high_level_keywords" to listOf("relation")),
                    { _, _, _, _, _, _, _ -> error("Context uses fixed keywords") },
                )
            assertTrue(global in context)
            assertFalse(local in context)
        }

    @Test
    fun chunkingByTokenSize_splitsContent() {
        val text = "Kotlin ".repeat(300)
        val chunks = chunkingByTokenSize(text, overlapTokenSize = 10, maxTokenSize = 50, tiktokenModel = "gpt-4o-mini")
        assertTrue(chunks.size > 1)
        val indices = chunks.map { it["chunk_order_index"] as Int }
        assertEquals(indices.sorted(), indices)
        assertTrue(chunks.all { (it["tokens"] as Int) <= 50 })
    }

    @Test
    fun kgQuery_returnsLocalContext() =
        runBlocking {
            val graph = FakeGraphStorage()
            graph.upsertNode("NODE", mapOf("entity_type" to "THING", "description" to "desc", "source_id" to "doc1<SEP>doc2"))
            val entitiesVdb =
                FakeVectorStorage(
                    "entities",
                    listOf(mapOf("entity_name" to "NODE", "content" to "desc", "full_doc_id" to "doc1")),
                )
            val relationshipsVdb = FakeVectorStorage("rels", emptyList())
            val kv =
                FakeKVStorage(
                    "chunks",
                    mapOf("doc1" to mapOf("content" to "Document content"), "doc2" to mapOf("content" to "Second chunk")),
                )

            val context =
                kgQuery(
                    query = "question",
                    knowledgeGraphInst = graph,
                    entitiesVdb = entitiesVdb,
                    relationshipsVdb = relationshipsVdb,
                    textChunksDb = kv,
                    queryParam = QueryParam(mode = "local", onlyNeedContext = true, topK = 5),
                    globalConfig = emptyMap(),
                    llmModel = { _, _, _, _, _, _, _ -> """{"low_level_keywords":["node"]}""" },
                )
            assertTrue(context.contains("local-information"))
            assertTrue(context.contains("NODE"))
            assertTrue(context.contains("Document content"))
            assertTrue(context.contains("Second chunk"))
        }

    @Test
    fun kgQuery_hybridPromptCombinesSourcesAndAppliesGlobalBudget() =
        runBlocking {
            val graph = FakeGraphStorage()
            graph.upsertNode("A", mapOf("source_id" to "shared<SEP>local"))
            graph.upsertNode("B", emptyMap())
            graph.upsertEdge("A", "B", mapOf("description" to "Global edge", "source_id" to "shared<SEP>global"))
            val entities = FakeVectorStorage("entities", listOf(mapOf("entity_name" to "A")))
            val relationships = FakeVectorStorage("rels", listOf(mapOf("src_id" to "A", "tgt_id" to "B")))
            val chunks =
                FakeKVStorage(
                    "chunks",
                    mapOf(
                        "shared" to mapOf("content" to "Shared source"),
                        "local" to mapOf("content" to "Local source"),
                        "global" to mapOf("content" to "Global source"),
                    ),
                )

            suspend fun prompt(budget: Int): String =
                kgQuery(
                    "question",
                    graph,
                    entities,
                    relationships,
                    chunks,
                    QueryParam(onlyNeedPrompt = true, maxTokenForGlobalContext = budget),
                    emptyMap(),
                    { _, _, _, keywordExtraction, _, _, _ ->
                        assertTrue(keywordExtraction)
                        """{"high_level_keywords":["link"],"low_level_keywords":["a"]}"""
                    },
                )

            val full = prompt(100)
            assertTrue(full.contains("Global edge"))
            assertTrue(full.contains("Global source"))
            assertTrue(full.contains("Local source"))
            assertEquals(1, Regex("Shared source").findAll(full).count())
            val limited = prompt(0)
            assertFalse(limited.contains("Global edge"))
            assertFalse(limited.contains("Global source"))
            assertTrue(limited.contains("Local source"))
        }

    @Test
    fun kgQuery_hybridUsesCacheOnSecondCall() =
        runBlocking {
            val graph = FakeGraphStorage()
            graph.upsertNode("NODE", mapOf("entity_type" to "THING", "description" to "desc", "source_id" to "doc1"))
            graph.upsertEdge("NODE", "NODE2", mapOf("description" to "linked", "keywords" to "k"))
            val entitiesVdb =
                FakeVectorStorage(
                    "entities",
                    listOf(mapOf("entity_name" to "NODE", "content" to "desc", "full_doc_id" to "doc1")),
                )
            val relationshipsVdb =
                FakeVectorStorage(
                    "rels",
                    listOf(mapOf("src_id" to "NODE", "tgt_id" to "NODE2", "content" to "linked", "keywords" to "k", "weight" to 1.0)),
                )
            val kv = FakeKVStorage("chunks", mapOf("doc1" to mapOf("content" to "Document content")))
            var calls = 0
            val llm: suspend (
                String,
                String?,
                List<Map<String, String>>,
                Boolean,
                Boolean,
                Int?,
                Any?,
            ) -> String = { prompt, _, _, keywordExtraction, _, _, _ ->
                calls += 1
                if (keywordExtraction) """{"high_level_keywords":["link"],"low_level_keywords":["node"]}""" else "answer-$prompt"
            }

            val param = QueryParam(mode = "hybrid", topK = 5)
            val cache = ResponseCache()
            val first =
                kgQuery(
                    query = "question",
                    knowledgeGraphInst = graph,
                    entitiesVdb = entitiesVdb,
                    relationshipsVdb = relationshipsVdb,
                    textChunksDb = kv,
                    queryParam = param,
                    globalConfig = emptyMap(),
                    llmModel = llm,
                    hashingKv = cache,
                )
            assertEquals("answer-question", first)
            assertEquals(2, calls, "The first call should extract keywords and generate an answer")
            val callsAfterFirst = calls
            val second =
                kgQuery(
                    query = "question",
                    knowledgeGraphInst = graph,
                    entitiesVdb = entitiesVdb,
                    relationshipsVdb = relationshipsVdb,
                    textChunksDb = kv,
                    queryParam = param,
                    globalConfig = emptyMap(),
                    llmModel = llm,
                    hashingKv = cache,
                )
            assertEquals(callsAfterFirst, calls, "LLM should not be called again on cache hit")
            assertEquals(first, second)

            cache.clear()
            val answerStarted = CompletableDeferred<Unit>()
            val allowAnswer = CompletableDeferred<Unit>()
            val inFlight =
                async {
                    kgQuery(
                        query = "another question",
                        knowledgeGraphInst = graph,
                        entitiesVdb = entitiesVdb,
                        relationshipsVdb = relationshipsVdb,
                        textChunksDb = kv,
                        queryParam = param,
                        globalConfig = mapOf("keywords_examples" to Prompts.KEYWORD_QUERY_START + "Example"),
                        llmModel = { prompt, _, _, keywordExtraction, _, _, _ ->
                            if (keywordExtraction) {
                                stubKeywordResponse(prompt)
                            } else {
                                answerStarted.complete(Unit)
                                allowAnswer.await()
                                "old answer"
                            }
                        },
                        hashingKv = cache,
                    )
                }
            withTimeout(5_000) {
                select {
                    answerStarted.onAwait { }
                    inFlight.onAwait { error("Query returned before answer generation: $it") }
                }
            }
            cache.clear()
            allowAnswer.complete(Unit)
            assertEquals("old answer", inFlight.await())
            assertTrue(cache.getById(param.mode).isNullOrEmpty())
        }

    @Test
    fun flowBasedPruningEliminatesLowResourceHubBranches() =
        runBlocking {
            val graph = FakeGraphStorage()
            for (id in listOf("A", "C", "H", "T")) graph.upsertNode(id, emptyMap())
            graph.upsertEdge("A", "C", mapOf("keywords" to "clean-ac"))
            graph.upsertEdge("C", "T", mapOf("keywords" to "clean-ct"))
            graph.upsertEdge("A", "H", mapOf("keywords" to "hub-ah"))
            for (i in 1..20) {
                val mid = "M$i"
                graph.upsertNode(mid, emptyMap())
                graph.upsertEdge("H", mid, mapOf("keywords" to "hub-hm-$i"))
                graph.upsertEdge(mid, "T", mapOf("keywords" to "hub-mt-$i"))
            }
            val entities = FakeVectorStorage("entities", listOf(mapOf("entity_name" to "A"), mapOf("entity_name" to "T")))

            suspend fun context(param: QueryParam): String =
                kgQuery(
                    "question",
                    graph,
                    entities,
                    FakeVectorStorage("rels", emptyList()),
                    FakeKVStorage("chunks", emptyMap()),
                    param,
                    mapOf("fixed_low_level_keywords" to listOf("entities")),
                    { _, _, _, _, _, _, _ -> error("Fixed local keywords are sufficient") },
                )

            val pruned = context(QueryParam(mode = "local", onlyNeedContext = true))
            assertTrue("clean-ac" in pruned && "clean-ct" in pruned)
            assertFalse("hub-hm-" in pruned)

            val unpruned =
                context(
                    QueryParam(
                        mode = "local",
                        onlyNeedContext = true,
                        pathPruningThreshold = 0.0,
                        maxTokenForLocalContext = 20_000,
                    ),
                )
            assertTrue("clean-ac" in unpruned)
            assertTrue("hub-hm-" in unpruned)
        }

    @Test
    fun pathReliabilityOrdersAscendingAtEndAndRespectsPathParamLimits() =
        runBlocking {
            val graph = FakeGraphStorage()
            graph.upsertNode("A", mapOf("entity_type" to "THING", "description" to "alpha", "source_id" to "doc1"))
            graph.upsertNode("B", mapOf("entity_type" to "THING", "description" to "beta", "source_id" to "doc1"))
            graph.upsertNode("X", mapOf("entity_type" to "THING", "description" to "mid1"))
            graph.upsertNode("Y", mapOf("entity_type" to "THING", "description" to "mid2"))
            graph.upsertEdge("A", "B", mapOf("keywords" to "direct-link"))
            graph.upsertEdge("A", "X", mapOf("keywords" to "long-ax"))
            graph.upsertEdge("X", "Y", mapOf("keywords" to "long-xy"))
            graph.upsertEdge("Y", "B", mapOf("keywords" to "long-yb"))
            val entities = FakeVectorStorage("entities", listOf(mapOf("entity_name" to "A"), mapOf("entity_name" to "B")))
            val chunks = FakeKVStorage("chunks", mapOf("doc1" to mapOf("content" to "Shared evidence chunk")))

            suspend fun context(param: QueryParam): String =
                kgQuery(
                    "question",
                    graph,
                    entities,
                    FakeVectorStorage("rels", emptyList()),
                    chunks,
                    param,
                    mapOf("fixed_low_level_keywords" to listOf("entities")),
                    { _, _, _, _, _, _, _ -> error("Fixed local keywords are sufficient") },
                )

            val full = context(QueryParam(mode = "local", onlyNeedContext = true))
            assertTrue(full.indexOf("-----Sources-----") in 0 until full.indexOf("-----low-level relationship information-----"))
            val longIdx = full.indexOf("long-ax")
            val directIdx = full.indexOf("direct-link")
            assertTrue(longIdx in 0 until directIdx, "Expected lower-reliability 3-hop path before higher-reliability 1-hop path: $full")

            val topOne = context(QueryParam(mode = "local", onlyNeedContext = true, pathTopK = 1))
            assertTrue("direct-link" in topOne)
            assertFalse("long-ax" in topOne)

            val oneHopOnly = context(QueryParam(mode = "local", onlyNeedContext = true, maxPathHops = 1))
            assertTrue("direct-link" in oneHopOnly)
            assertFalse("long-ax" in oneHopOnly)
        }
}
