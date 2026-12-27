package com.fpf.smartscansdk.core.cluster

import com.fpf.smartscansdk.core.embeddings.Embedding
import com.fpf.smartscansdk.core.embeddings.dot
import com.fpf.smartscansdk.core.embeddings.generatePrototypeEmbedding
import kotlin.math.sqrt
import kotlin.random.Random

fun <ItemId> adaptiveClusterValidation(
    roleModelEmbeddings: List<Embedding>,
    candidateEmbeddings: Map<ItemId, Embedding>,
    negativeEmbeddings: Map<ItemId, Embedding>,
    candidateSplit: Float = 0.5f,
    k: Float = 2f,
    seed: Int = 72
): AdaptiveClusterValidationResult<ItemId> {

    fun distribution(scores: List<Float>): Pair<Float, Float> {
        require(scores.isNotEmpty()) {
            "Cannot calculate distribution of empty scores"
        }

        require(scores.all { it.isFinite() }) {
            "Embedding scores must be finite"
        }

        val mean = scores.average().toFloat()

        val std = sqrt(
            scores.sumOf {
                val d = (it - mean).toDouble()
                d * d
            } / scores.size
        ).toFloat()

        return mean to std
    }

    fun leaveOneOutScores(embeddings: List<Embedding>): List<Float> {
        require(embeddings.size >= 2) {
            "Leave-one-out calibration requires at least two embeddings"
        }

        return embeddings.mapIndexed { index, embedding ->
            val trainingEmbeddings = embeddings.filterIndexed { otherIndex, _ ->
                otherIndex != index
            }
            val prototype = generatePrototypeEmbedding(trainingEmbeddings)
            embedding dot prototype
        }
    }

    fun threshold(positiveScores: List<Float>, negativeScores: List<Float>): Float {
        val (positiveMean, positiveStd) = distribution(positiveScores)
        val (negativeMean, negativeStd) = distribution(negativeScores)
        val positiveBoundary = positiveMean.toDouble() - k.toDouble() * positiveStd
        val negativeBoundary = negativeMean.toDouble() + k.toDouble() * negativeStd

        val threshold = if (negativeBoundary < positiveBoundary) {
            (positiveBoundary + negativeBoundary) / 2.0
        } else {
            (positiveMean.toDouble() + negativeMean.toDouble()) / 2.0
        }

        require(threshold.isFinite()) { "Calculated threshold is outside the finite Float range" }

        return threshold.toFloat()
    }

    require(roleModelEmbeddings.size >= 2) {
        "Role model requires at least two embeddings"
    }

    require(candidateEmbeddings.size >= 4) {
        "At least four candidate samples are required"
    }

    require(negativeEmbeddings.isNotEmpty()) {
        "Negative set has no embeddings"
    }

    require(candidateEmbeddings.keys.intersect(negativeEmbeddings.keys).isEmpty()) {
        "Candidate and negative sets must contain different item IDs"
    }

    require(candidateSplit > 0f && candidateSplit < 1f) {
        "Candidate split must be between 0 and 1"
    }

    require(k >= 0f && k.isFinite()) {
        "k must be finite and non-negative"
    }

    val shuffledCandidates =
        candidateEmbeddings.entries.shuffled(Random(seed))

    val splitIndex =
        (shuffledCandidates.size * candidateSplit).toInt()

    require(
        splitIndex >= 2 &&
                shuffledCandidates.size - splitIndex >= 2
    ) {
        "Both candidate splits must contain at least two samples"
    }

    val firstSplit = shuffledCandidates.take(splitIndex)
    val secondSplit = shuffledCandidates.drop(splitIndex)

    val roleModelScores = leaveOneOutScores(roleModelEmbeddings)
    val (roleModelMean, roleModelStd) = distribution(roleModelScores)
    val splitAEmbeddings = firstSplit.map { it.value }
    val splitBEmbeddings = secondSplit.map { it.value }

    val splitAPrototypeEmbedding = generatePrototypeEmbedding(splitAEmbeddings)
    val splitBPrototypeEmbedding = generatePrototypeEmbedding(splitBEmbeddings)
    val negativeScoresA = negativeEmbeddings.values.map { embedding ->
        embedding dot splitAPrototypeEmbedding
    }

    val negativeScoresB = negativeEmbeddings.values.map { embedding ->
        embedding dot splitBPrototypeEmbedding
    }

    require(
        negativeScoresA.all { it.isFinite() } && negativeScoresB.all { it.isFinite() }
    ) { "Negative scores must be finite" }

    val splitAThreshold = threshold(positiveScores = roleModelScores, negativeScores = negativeScoresA)
    val splitBThreshold = threshold(positiveScores = roleModelScores, negativeScores = negativeScoresB)

    val validationResults = secondSplit.map { (item, embedding) ->
        item to (embedding dot splitAPrototypeEmbedding)
    }

    val trainingResults = firstSplit.map { (item, embedding) ->
        item to (embedding dot splitBPrototypeEmbedding)
    }

    val results = validationResults.map {
        it to splitAThreshold
    } + trainingResults.map {
        it to splitBThreshold
    }

    require(results.all { (result, _) -> result.second.isFinite() }) {
        "Candidate scores must be finite"
    }

    val (candidateMean, candidateStd) = distribution(
        results.map { (result, _) -> result.second }
    )

    val accepted = results
        .filter { (result, limit) ->
            result.second >= limit
        }
        .associate { it.first }

    val rejected = results
        .filter { (result, limit) ->
            result.second < limit
        }
        .associate { it.first }

    val negativeResults = negativeEmbeddings.map { (item, embedding) ->
        val scoreA = embedding dot splitAPrototypeEmbedding
        val scoreB = embedding dot splitBPrototypeEmbedding
        Triple(item, scoreA, scoreB)
    }

    require(
        negativeResults.all { (_, scoreA, scoreB) ->
            scoreA.isFinite() && scoreB.isFinite()
        }
    ) { "Negative scores must be finite" }

    val negativeAccepted = negativeResults
        .filter { (_, scoreA, scoreB) ->
            scoreA >= splitAThreshold ||
                    scoreB >= splitBThreshold
        }
        .associate { (item, scoreA, scoreB) ->
            item to maxOf(scoreA, scoreB)
        }

    val negativeRejected = negativeResults
        .filter { (_, scoreA, scoreB) ->
            scoreA < splitAThreshold &&
                    scoreB < splitBThreshold
        }
        .associate { (item, scoreA, scoreB) ->
            item to maxOf(scoreA, scoreB)
        }

    return AdaptiveClusterValidationResult(
        threshold = (splitAThreshold + splitBThreshold) / 2f,
        candidateMean = candidateMean,
        candidateStd = candidateStd,
        roleModelMean = roleModelMean,
        roleModelStd = roleModelStd,
        accepted = accepted,
        rejected = rejected,
        negativeAccepted = negativeAccepted,
        negativeRejected = negativeRejected
    )
}