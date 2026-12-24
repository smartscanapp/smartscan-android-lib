package com.fpf.smartscansdk.core.cluster

import android.util.Log
import com.fpf.smartscansdk.core.embeddings.Embedding
import com.fpf.smartscansdk.core.embeddings.HnswIndex
import com.fpf.smartscansdk.core.embeddings.dot
import com.fpf.smartscansdk.core.embeddings.toF32
import com.fpf.smartscansdk.core.embeddings.toF32Embed
import com.fpf.smartscansdk.core.embeddings.updatePrototypeEmbedding
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

class IncrementalClusterer(
    existingClusters: Map<ClusterId, Cluster>? = null,
    private val defaultThreshold: Float = 0.3f,
    private val minClusterSize: Int = 2,
    private val topK: Int = 5,
    private val similarityAlpha: Float = 1f,
    private val itemTimestamps: Map<ItemId, Long> = emptyMap(),
    private val temporalWeight: Float = 0.05f
) {

    companion object {
        private const val TAG = "IncrementalClusterer"
        private const val HALF_LIFE_MILLIS = 365.25 * 24 * 60 * 60 * 1000.0
    }

    private val clusters: MutableMap<ClusterId, Cluster> =
        existingClusters
            ?.apply { values.forEach { it.embedding = it.embedding.toF32Embed() } }
            ?.toMutableMap()
            ?: linkedMapOf()

    private val assignments: Assignments = linkedMapOf()

    private lateinit var annIndex: HnswIndex
    private var annInitialized: Boolean = false
    private val idMap: MutableMap<Int, ItemId> = linkedMapOf()
    private val revIdMap: MutableMap<ItemId, Int> = linkedMapOf()
    private var nextIntId: Int = 0

    fun cluster(items: Map<ItemId, Embedding>): ClusterResult {
        if (items.isEmpty()) return ClusterResult(clusters, assignments, null)

        val embedDim = items.values.first().size
        initAnn(embedDim)

        val effectiveMinClusterSize = computeMinClusterSize(items.size)

        for (itemId in items.keys) {
            val emb = items[itemId]?.toF32Embed() ?: continue

            if (clusters.isEmpty()) {
                setAndAssign(itemId, emb)
                addToAnn(itemId, emb)
                continue
            }

            val nnIds = queryAnn(emb)
            val temporalScores = computeTemporalSimilarity(itemId, nnIds)
            val (avgCohesion, _, _) = computeAverageClusterStats()

            val bestCid = selectBestEligibleCluster(
                embedding = emb,
                avgCohesion = avgCohesion,
                minClusterSize = effectiveMinClusterSize,
                temporalScores = temporalScores
            )

            if (bestCid != null) {
                updateAndAssign(itemId, emb, bestCid)
            } else {
                val chosenCid = assignByVotes(
                    emb = emb,
                    avgCohesion = avgCohesion,
                    minClusterSize = effectiveMinClusterSize,
                    nnIds = nnIds,
                    temporalScores = temporalScores
                )

                if (chosenCid != null) {
                    updateAndAssign(itemId, emb, chosenCid)
                } else {
                    setAndAssign(itemId, emb)
                }
            }

            addToAnn(itemId, emb)
        }

        val (avgCohesion, _, avgStd) = computeAverageClusterStats()
        val mergeThreshold = max(defaultThreshold, avgCohesion - avgStd)
        val clusterMerges = mergeSimilarClusters(clusters, mergeThreshold)

        return ClusterResult(clusters, assignments, clusterMerges)
    }

    fun clear() {
        clusters.clear()
        assignments.clear()
        annInitialized = false
        idMap.clear()
        revIdMap.clear()
        nextIntId = 0
    }

    private fun initAnn(dim: Int) {
        if (!annInitialized) {
            annIndex = HnswIndex(dim = dim)
            annIndex.init()
            annInitialized = true
            nextIntId = 0
        }
    }

    private fun addToAnn(itemId: ItemId, embedding: Embedding.F32) {
        annIndex.add(nextIntId, embedding.vector)
        idMap[nextIntId] = itemId
        revIdMap[itemId] = nextIntId
        nextIntId++
    }

    private fun queryAnn(embedding: Embedding.F32): List<ItemId> {
        if (!annInitialized || nextIntId == 0) return emptyList()

        val topKQuery = minOf(topK, nextIntId)
        val nnIntIds = annIndex.query(embedding.vector, topKQuery)

        return nnIntIds.mapNotNull { idMap[it] }
    }

    private fun selectBestEligibleCluster(
        embedding: Embedding.F32,
        avgCohesion: Float,
        minClusterSize: Int,
        temporalScores: Map<ClusterId, Float>
    ): ClusterId? {
        val eligibleScores = clusters.mapNotNull { (clusterId, cluster) ->
            val visualSimilarity = embedding.vector dot cluster.embedding.toF32()
            val threshold = getThreshold(cluster, avgCohesion, minClusterSize)

            if (visualSimilarity >= threshold) {
                val temporalSimilarity = temporalScores[clusterId] ?: 0f
                val combinedScore = visualSimilarity + temporalWeight * temporalSimilarity

                Triple(clusterId, combinedScore, visualSimilarity)
            } else {
                null
            }
        }

        return eligibleScores.maxByOrNull { it.second }?.first
    }

    private fun getThreshold(
        cluster: Cluster,
        avgCohesion: Float,
        minClusterSize: Int
    ): Float {
        val sizeFactor = 1f - exp(-cluster.metadata.prototypeSize.toFloat())
        val baseline = defaultThreshold * sizeFactor

        if (cluster.metadata.prototypeSize < minClusterSize || avgCohesion <= 0f) {
            return baseline
        }

        val x = (cluster.metadata.meanSimilarity - avgCohesion) /
                max(1e-6f, avgCohesion)

        val alpha = 1f / (1f + exp(-x))

        val threshold = (cluster.metadata.meanSimilarity - cluster.metadata.stdSimilarity) *
                similarityAlpha.coerceIn(0.9f, 1f)

        val adaptiveThreshold = alpha * threshold + (1f - alpha) * baseline

        return min(threshold, adaptiveThreshold)
    }

    private fun setAndAssign(itemId: ItemId, embedding: Embedding.F32) {
        val clusterId = generateId()

        val metadata = ClusterMetadata(
            prototypeSize = 1,
            meanSimilarity = defaultThreshold,
            stdSimilarity = 0f
        )

        val cluster = Cluster(
            clusterId = clusterId,
            embedding = embedding,
            metadata = metadata
        )

        clusters[clusterId] = cluster
        assignments[itemId] = clusterId
    }

    private fun updateAndAssign(
        itemId: ItemId,
        embedding: Embedding.F32,
        clusterId: ClusterId
    ) {
        val cluster = clusters[clusterId] ?: return

        val oldSize = cluster.metadata.prototypeSize
        val oldMeta = cluster.metadata

        val (updateEmbedding, updatedN) = updatePrototypeEmbedding(
            cluster.embedding,
            listOf(embedding),
            oldSize
        )

        val updateEmbeddingAsF32 = updateEmbedding.toF32Embed()
        val simNew = updateEmbeddingAsF32.vector dot embedding.vector

        val newMean = if (oldSize >= 1) {
            (oldMeta.meanSimilarity * oldSize + simNew) / (oldSize + 1)
        } else {
            simNew
        }

        val newStd = if (oldSize > 1) {
            sqrt(
                (
                        (oldSize - 1) * oldMeta.stdSimilarity.pow(2) +
                                (simNew - oldMeta.meanSimilarity) * (simNew - newMean)
                        ) / oldSize
            ).toFloat()
        } else {
            0f
        }

        cluster.embedding = updateEmbeddingAsF32
        cluster.metadata.prototypeSize = updatedN
        cluster.metadata.meanSimilarity = newMean
        cluster.metadata.stdSimilarity = newStd

        assignments[itemId] = clusterId
    }

    private fun assignByVotes(
        emb: Embedding.F32,
        avgCohesion: Float,
        minClusterSize: Int,
        nnIds: List<ItemId>,
        temporalScores: Map<ClusterId, Float>
    ): ClusterId? {
        val (voteCounts, voteSims) = tallyVotes(nnIds, emb)

        if (voteCounts.isEmpty()) return null

        val votedCid = selectTopCluster(
            voteCounts,
            voteSims,
            temporalScores
        )

        val votedCluster = clusters[votedCid] ?: return null
        val nVotes = voteCounts[votedCid] ?: 0
        val requiredVotes = topK / 2

        if (nVotes < requiredVotes) return null

        val simToVoted = emb.vector dot votedCluster.embedding.toF32()
        val votedThreshold = getThreshold(
            votedCluster,
            avgCohesion,
            minClusterSize
        )

        return if (simToVoted >= votedThreshold) votedCid else null
    }

    private fun tallyVotes(
        neighbourIds: List<ItemId>,
        embedding: Embedding.F32
    ): Pair<MutableMap<ClusterId, Int>, MutableMap<ClusterId, MutableList<Float>>> {
        val voteCounts: MutableMap<ClusterId, Int> = linkedMapOf()
        val voteSims: MutableMap<ClusterId, MutableList<Float>> = linkedMapOf()

        for (nid in neighbourIds) {
            val cid = assignments[nid] ?: continue
            val cluster = clusters[cid] ?: continue

            voteCounts[cid] = (voteCounts[cid] ?: 0) + 1

            voteSims
                .getOrPut(cid) { mutableListOf() }
                .add(embedding.vector dot cluster.embedding.toF32())
        }

        return voteCounts to voteSims
    }

    private fun selectTopCluster(
        voteCounts: Map<ClusterId, Int>,
        voteSims: Map<ClusterId, List<Float>>,
        temporalScores: Map<ClusterId, Float>
    ): ClusterId {
        val topValue = voteCounts.values.maxOrNull() ?: 0
        val topCids = voteCounts.filterValues { it == topValue }.keys

        return topCids.maxBy { cid ->
            val visual = voteSims[cid]?.average()?.toFloat() ?: 0f
            val temporal = temporalScores[cid] ?: 0f

            visual + temporalWeight * temporal
        }
    }

    private fun generateId(): Long = System.currentTimeMillis() + nextIntId.toLong()

    private fun computeMinClusterSize(totalItems: Int): Int {
        if (totalItems <= 0) return maxOf(2, minClusterSize)

        val adaptive = maxOf(2, sqrt(totalItems.toFloat()).toInt())

        return maxOf(adaptive, minClusterSize)
    }

    private fun computeAverageClusterStats(): Triple<Float, Float, Float> {
        val cohesions = mutableListOf<Float>()
        val clusterSizes = mutableListOf<Int>()
        val stds = mutableListOf<Float>()

        for (cluster in clusters.values) {
            val size = cluster.metadata.prototypeSize
            clusterSizes.add(size)

            if (size > 1) {
                cohesions.add(cluster.metadata.meanSimilarity)
                stds.add(cluster.metadata.stdSimilarity)
            }
        }

        val avgCohesion = if (cohesions.isNotEmpty()) {
            cohesions.average().toFloat()
        } else {
            0f
        }

        val avgClusterSize = if (clusterSizes.isNotEmpty()) {
            clusterSizes.average().toFloat()
        } else {
            0f
        }

        val avgStd = if (stds.isNotEmpty()) {
            stds.average().toFloat()
        } else {
            0f
        }

        return Triple(avgCohesion, avgClusterSize, avgStd)
    }

    private fun computeTemporalSimilarity(
        itemId: ItemId,
        neighbourIds: List<ItemId>
    ): Map<ClusterId, Float> {
        val timestamp = itemTimestamps[itemId] ?: return emptyMap()
        val scores = mutableMapOf<ClusterId, MutableList<Double>>()

        for (neighbourId in neighbourIds) {
            val neighbourTimestamp = itemTimestamps[neighbourId] ?: continue
            val clusterId = assignments[neighbourId] ?: continue

            val delta = abs(
                timestamp.toDouble() - neighbourTimestamp.toDouble()
            )

            val weight = 2.0.pow(-delta / HALF_LIFE_MILLIS)

            scores.getOrPut(clusterId) { mutableListOf() }.add(weight)
        }

        return scores.mapValues { (_, weights) ->
            weights.average().toFloat()
        }
    }
}