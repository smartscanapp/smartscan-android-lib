package com.fpf.smartscansdk.core.embeddings

import kotlin.math.roundToInt

internal const val QUANT_SCALE: Int = 127

fun FloatArray.toQInt8(): ByteArray {
    val q = ByteArray(size)
    for (i in indices) {
        q[i] = (this[i] * QUANT_SCALE.toFloat()).roundToInt().toByte()
    }
    return q
}

fun ByteArray.toF32(): FloatArray {
    val x = FloatArray(size)
    for (i in indices) {
        x[i] = this[i].toFloat() / QUANT_SCALE.toFloat()
    }
    return x
}
