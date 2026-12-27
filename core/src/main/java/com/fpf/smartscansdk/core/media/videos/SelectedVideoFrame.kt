package com.fpf.smartscansdk.core.media.videos

import android.graphics.Bitmap

data class SelectedVideoFrame(
    val timestampUs: Long,
    val bitmap: Bitmap,
)