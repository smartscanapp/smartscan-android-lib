package com.fpf.smartscansdk.core.media.videos

import android.graphics.Bitmap

internal data class SelectedFrameCandidate(
    val timestampUs: Long,
    val bitmap: Bitmap,
    val hash: Long,
    val sharpness: Double,
)