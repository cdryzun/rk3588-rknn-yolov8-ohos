package com.opi5p.rknnyolo.model

import com.opi5p.rknnyolo.nativebridge.Detection

data class RectFData(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
) {
    val width: Float get() = (right - left).coerceAtLeast(0f)
    val height: Float get() = (bottom - top).coerceAtLeast(0f)
    val isEmpty: Boolean get() = width <= 0f || height <= 0f

    companion object {
        val EMPTY = RectFData(0f, 0f, 0f, 0f)
    }
}

data class MappedBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val score: Float,
    val classId: Int,
)

fun surfaceRotationToDegrees(surfaceRotation: Int): Int {
    return when (surfaceRotation) {
        1 -> 90
        2 -> 180
        3 -> 270
        else -> 0
    }
}

fun normalizeRightAngle(degrees: Int): Int {
    val wrapped = ((degrees % 360) + 360) % 360
    return (((wrapped + 45) / 90) * 90) % 360
}

fun computeDefaultCameraRotation(
    sensorOrientation: Int,
    displayRotationDeg: Int,
    isFrontFacing: Boolean,
): Int {
    val sensor = normalizeRightAngle(sensorOrientation)
    val display = normalizeRightAngle(displayRotationDeg)
    val raw = if (isFrontFacing) {
        (sensor + display) % 360
    } else {
        (sensor - display + 360) % 360
    }
    return normalizeRightAngle(raw)
}

fun effectiveContentSize(srcW: Int, srcH: Int, rotationDeg: Int): Pair<Int, Int> {
    if (srcW <= 0 || srcH <= 0) return 0 to 0
    val normalized = normalizeRightAngle(rotationDeg)
    return if (normalized == 90 || normalized == 270) {
        srcH to srcW
    } else {
        srcW to srcH
    }
}

fun computeViewportRect(
    viewW: Int,
    viewH: Int,
    contentW: Int,
    contentH: Int,
): RectFData {
    if (viewW <= 0 || viewH <= 0 || contentW <= 0 || contentH <= 0) {
        return RectFData.EMPTY
    }
    val vw = viewW.toFloat()
    val vh = viewH.toFloat()
    val cw = contentW.toFloat()
    val ch = contentH.toFloat()

    val scale = minOf(vw / cw, vh / ch)
    val scaledW = cw * scale
    val scaledH = ch * scale
    val left = (vw - scaledW) * 0.5f
    val top = (vh - scaledH) * 0.5f
    return RectFData(
        left = left,
        top = top,
        right = left + scaledW,
        bottom = top + scaledH,
    )
}

fun mapNormalizedBoxToView(det: Detection, viewport: RectFData): MappedBox {
    if (viewport.isEmpty) {
        return MappedBox(
            left = 0f,
            top = 0f,
            right = 0f,
            bottom = 0f,
            score = det.score.coerceIn(0f, 1f),
            classId = det.classId,
        )
    }

    val nLeft = det.left.coerceIn(0f, 1f)
    val nTop = det.top.coerceIn(0f, 1f)
    val nRight = det.right.coerceIn(0f, 1f)
    val nBottom = det.bottom.coerceIn(0f, 1f)

    val minX = minOf(nLeft, nRight)
    val maxX = maxOf(nLeft, nRight)
    val minY = minOf(nTop, nBottom)
    val maxY = maxOf(nTop, nBottom)

    val left = (viewport.left + minX * viewport.width).coerceIn(viewport.left, viewport.right)
    val top = (viewport.top + minY * viewport.height).coerceIn(viewport.top, viewport.bottom)
    val right = (viewport.left + maxX * viewport.width).coerceIn(viewport.left, viewport.right)
    val bottom = (viewport.top + maxY * viewport.height).coerceIn(viewport.top, viewport.bottom)

    return MappedBox(
        left = left,
        top = top,
        right = right,
        bottom = bottom,
        score = det.score.coerceIn(0f, 1f),
        classId = det.classId,
    )
}
