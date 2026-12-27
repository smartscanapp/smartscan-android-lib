package com.fpf.smartscansdk.core.media.videos

import android.content.Context
import android.net.Uri


interface VideoFrameSelector {
    suspend fun selectFrames(
        context: Context,
        uri: Uri,
        frameCount: Int,
        outputWidth: Int,
        outputHeight: Int,
    ): List<SelectedVideoFrame>
}