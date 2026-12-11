package pathrag.utils

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.random.Random

/**
 * Samples weighted, second-order walks over a directed graph and trains a skip-gram model
 * with negative sampling. The flattened vectors are ordered by the returned node IDs.
 */
internal suspend fun embedNode2Vec(
    nodes: List<String>,
    edges: List<WeightedGraphEdge>,
    config: Map<String, Any?>,
): Pair<DoubleArray, List<String>> =
    withContext(Dispatchers.Default) {
        val params = config["node2vec_params"] as? Map<*, *> ?: emptyMap<Any, Any>()

        fun intParam(
            name: String,
            default: Int,
        ): Int = ((params[name] as? Number)?.toInt() ?: default).also { require(it > 0) { "$name must be positive" } }

        fun bias(name: String): Double =
            ((params[name] as? Number)?.toDouble() ?: 1.0).also {
                require(it > 0 && it.isFinite()) { "$name must be finite and positive" }
            }

        val dimensions = intParam("dimensions", (config["node2vec_dim"] as? Number)?.toInt() ?: 1536)
        val walkCount = intParam("num_walks", 10)
        val walkLength = intParam("walk_length", 40)
        val window = intParam("window_size", 2)
        val iterations = intParam("iterations", 3)
        val returnBias = bias("return_hyperparameter")
        val outwardBias = bias("inout_hyperparameter")
        val logReturnBias = ln(returnBias)
        val logOutwardBias = ln(outwardBias)
        val seed = (params["random_seed"] as? Number)?.toLong() ?: 3L
        val random = Random(seed)

        val nodeSet = nodes.toSet()
        val usableEdges = edges.filter { it.source in nodeSet && it.target in nodeSet }
        val labels = usableEdges.flatMap { listOf(it.source, it.target) }.distinct().sorted()
        if (labels.isEmpty()) return@withContext DoubleArray(0) to emptyList()

        val ids = labels.withIndex().associate { it.value to it.index }
        val outgoing = Array(labels.size) { sortedMapOf<Int, Double>() }
        val degrees = nodes.associateWith { 0 }.toMutableMap()
        for ((source, target, weight) in usableEdges) {
            require(weight.isFinite() && weight >= 0.0) { "Invalid node2vec edge weight for $source -> $target: $weight" }
            outgoing[ids.getValue(source)][ids.getValue(target)] = weight
            degrees[source] = degrees.getValue(source) + 1
            degrees[target] = degrees.getValue(target) + 1
        }
        val interpolate = params["interpolate_walk_lengths_by_node_degree"] as? Boolean ?: true
        val lengths =
            if (interpolate) {
                interpolatedWalkLengths(labels.map { degrees.getValue(it) }, degrees.values.sorted(), walkLength)
            } else {
                IntArray(labels.size) { walkLength }
            }
        val transitions =
            Array(labels.size) { node ->
                outgoing[node].mapNotNull { (next, weight) ->
                    if (weight > 0.0) next to ln(weight) else null
                }
            }
        val frequencies = LongArray(labels.size)
        val walks =
            buildList {
                val order = labels.indices.toMutableList()
                repeat(walkCount) {
                    order.shuffle(random)
                    for (start in order) {
                        ensureActive()
                        val walk = IntArray(lengths[start])
                        walk[0] = start
                        var size = 1
                        while (size < walk.size) {
                            val previous = if (size > 1) walk[size - 2] else -1
                            val current = walk[size - 1]
                            val neighbors = transitions[current]
                            val logWeights =
                                neighbors.map { (next, logWeight) ->
                                    // The directed triangle test checks for an edge back to the previous node.
                                    val logBias =
                                        when {
                                            previous < 0 -> 0.0
                                            next == previous -> logReturnBias
                                            previous in outgoing[next] -> 0.0
                                            else -> logOutwardBias
                                        }
                                    logWeight - logBias
                                }
                            val maximum = logWeights.maxOrNull() ?: break
                            var totalWeight = 0.0
                            val cumulative =
                                DoubleArray(logWeights.size) { index ->
                                    totalWeight += exp(logWeights[index] - maximum)
                                    totalWeight
                                }
                            walk[size++] = neighbors[sampleCumulative(cumulative, random)].first
                        }
                        for (index in 0 until size) frequencies[walk[index]]++
                        add(walk.copyOf(size))
                    }
                }
            }

        val input = Array(labels.size) { DoubleArray(dimensions) { (random.nextDouble() - 0.5) / dimensions } }
        val output = Array(labels.size) { DoubleArray(dimensions) }
        var total = 0.0
        val negativeDistribution =
            DoubleArray(labels.size) { index ->
                total += frequencies[index].toDouble().pow(0.75)
                total
            }
        val walkTokens = walks.sumOf { it.size.toLong() }
        var trainedTokens = 0L
        repeat(iterations) {
            for (walk in walks) {
                ensureActive()
                for ((centerIndex, center) in walk.withIndex()) {
                    val rate = (0.025 * (1.0 - trainedTokens++ / (walkTokens.toDouble() * iterations))).coerceAtLeast(0.0001)
                    val radius = random.nextInt(window.coerceAtMost(walk.size)) + 1
                    val from = (centerIndex - radius).coerceAtLeast(0)
                    val end = (centerIndex + radius + 1).coerceAtMost(walk.size)
                    for (position in from until end) {
                        if (position == centerIndex) continue
                        val context = walk[position]
                        updateSkipGram(input[center], output[context], 1.0, rate)
                        repeat(5) {
                            val negative = sampleCumulative(negativeDistribution, random)
                            if (negative != context) updateSkipGram(input[center], output[negative], 0.0, rate)
                        }
                    }
                }
            }
        }

        val flat = DoubleArray(Math.multiplyExact(labels.size, dimensions))
        input.forEachIndexed { index, vector -> vector.copyInto(flat, index * dimensions) }
        flat to labels
    }

private fun interpolatedWalkLengths(
    degrees: List<Int>,
    sortedDegrees: List<Int>,
    maxLength: Int,
): IntArray {
    val cutoffs =
        (20..80 step 10).map { percentile ->
            val position = (sortedDegrees.lastIndex * percentile) / 100.0
            val lower = position.toInt()
            val upper = (lower + 1).coerceAtMost(sortedDegrees.lastIndex)
            sortedDegrees[lower] + (sortedDegrees[upper] - sortedDegrees[lower]) * (position - lower)
        }
    return IntArray(degrees.size) { index ->
        val degree = degrees[index]
        val bucket = cutoffs.indexOfFirst { degree <= it }
        when {
            degree < cutoffs.first() -> 1
            bucket < 0 -> maxLength
            else -> (maxLength * (20 + bucket * 10) / 100.0).toInt().coerceAtLeast(1)
        }
    }
}

private fun sampleCumulative(
    cumulative: DoubleArray,
    random: Random,
): Int {
    val value = random.nextDouble() * cumulative.last()
    var low = 0
    var high = cumulative.lastIndex
    while (low < high) {
        val middle = (low + high) ushr 1
        if (value < cumulative[middle]) high = middle else low = middle + 1
    }
    return low
}

private fun updateSkipGram(
    input: DoubleArray,
    output: DoubleArray,
    target: Double,
    rate: Double,
) {
    var dot = 0.0
    for (index in input.indices) dot += input[index] * output[index]
    val gradient = (target - 1.0 / (1.0 + exp(-dot))) * rate
    for (index in input.indices) {
        val value = input[index]
        input[index] += gradient * output[index]
        output[index] += gradient * value
    }
}
