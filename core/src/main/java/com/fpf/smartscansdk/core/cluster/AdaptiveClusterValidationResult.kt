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
    Log.d(AdaptiveClusterValidationResult.TAG, "ROLE MODEL CALIBRATION")
    Log.d(AdaptiveClusterValidationResult.TAG, "Leave-one-out mean: $roleModelMean")
    Log.d(AdaptiveClusterValidationResult.TAG, "Leave-one-out std: $roleModelStd")

    Log.d(AdaptiveClusterValidationResult.TAG, "CANDIDATE VALIDATION")
    Log.d(AdaptiveClusterValidationResult.TAG, "Accepted: ${accepted.size}/$validationSize")
    Log.d(AdaptiveClusterValidationResult.TAG, "Rejected: ${rejected.size}")
    Log.d(AdaptiveClusterValidationResult.TAG, "Acceptance rate: $acceptedRate")
    Log.d(AdaptiveClusterValidationResult.TAG, "Rejected IDs: ${rejected.keys}")

    Log.d(AdaptiveClusterValidationResult.TAG, "THRESHOLD")
    Log.d(AdaptiveClusterValidationResult.TAG, "Threshold: $threshold")

    Log.d(AdaptiveClusterValidationResult.TAG, "NEGATIVE VALIDATION")
    Log.d(AdaptiveClusterValidationResult.TAG, "Evaluated: $negativeSize")
    Log.d(AdaptiveClusterValidationResult.TAG, "False acceptances: ${negativeAccepted.size}")
    Log.d(AdaptiveClusterValidationResult.TAG, "False acceptance rate: $falseAcceptanceRate")
    Log.d(AdaptiveClusterValidationResult.TAG, "Correct rejections: ${negativeRejected.size}")
    Log.d(AdaptiveClusterValidationResult.TAG, "Negative rejection rate: $negativeRejectionRate")
    Log.d(AdaptiveClusterValidationResult.TAG, "False accepted IDs: ${negativeAccepted.keys}")
}