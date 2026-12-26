package com.fpf.smartscansdk.core.cluster

import android.util.Log


data class AdaptiveClusterValidationResult<ItemId>(
    val threshold: Float,
    val candidateMean: Float,
    val candidateStd: Float,
    val roleModelMean: Float,
    val roleModelStd: Float,
    val accepted: Map<ItemId, Float>,
    val rejected: Map<ItemId, Float>,
    val negativeAccepted: Map<ItemId, Float>,
    val negativeRejected: Map<ItemId, Float>,
) {
    companion object {
        const val TAG = "AdaptiveClusterValidationResult"
    }
    val validationSize get() = accepted.size + rejected.size
    val negativeSize get() = negativeAccepted.size + negativeRejected.size

    val acceptedRate get() = accepted.size.toFloat() / validationSize
    val falseAcceptanceRate get() = negativeAccepted.size.toFloat() / negativeSize
    val negativeRejectionRate get() = negativeRejected.size.toFloat() / negativeSize
}

fun <ItemId> AdaptiveClusterValidationResult<ItemId>.log() {
    Log.d(AdaptiveClusterValidationResult.TAG, "ROLE MODEL")
    Log.d(AdaptiveClusterValidationResult.TAG, "Mean: ${this.roleModelMean}")
    Log.d(AdaptiveClusterValidationResult.TAG, "Std: ${this.roleModelStd}")

    Log.d(AdaptiveClusterValidationResult.TAG, "SPLIT A")
    Log.d(AdaptiveClusterValidationResult.TAG, "Mean: ${this.candidateMean}")
    Log.d(AdaptiveClusterValidationResult.TAG, "Std: ${this.candidateStd}")

    Log.d(AdaptiveClusterValidationResult.TAG, "SPLIT B")
    Log.d(AdaptiveClusterValidationResult.TAG, "Accepted: ${this.accepted.size}/${this.validationSize}")
    Log.d(AdaptiveClusterValidationResult.TAG, "Acceptance rate: ${this.acceptedRate}")
    Log.d(AdaptiveClusterValidationResult.TAG, "Rejected IDs: ${this.rejected.map { it.key }}")

    Log.d(AdaptiveClusterValidationResult.TAG, "THRESHOLD")
    Log.d(AdaptiveClusterValidationResult.TAG, "Value: ${this.threshold}")

    Log.d(AdaptiveClusterValidationResult.TAG, "NEGATIVE")
    Log.d(AdaptiveClusterValidationResult.TAG, "Items: ${this.negativeSize}")
    Log.d(AdaptiveClusterValidationResult.TAG, "False acceptances: ${this.negativeAccepted.size}")
    Log.d(AdaptiveClusterValidationResult.TAG, "False acceptance rate: ${this.falseAcceptanceRate}")
    Log.d(AdaptiveClusterValidationResult.TAG, "Negative rejection rate: ${this.negativeRejectionRate}")
    Log.d(AdaptiveClusterValidationResult.TAG, "False accepted IDs: ${this.negativeAccepted.map { it.key }}")
}