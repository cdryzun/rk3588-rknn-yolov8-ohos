package com.opi5p.rknnyolo.nativebridge

enum class NpuCoreMode(val code: Int, val label: String, val cliName: String) {
    AUTO(0, "AUTO", "AUTO"),
    CORE_0(1, "CORE 0", "CORE_0"),
    CORE_0_1(2, "CORE 0+1", "CORE_0_1"),
    CORE_0_1_2(3, "3-CORE", "CORE_0_1_2"),
    POOL_3_CORES(4, "3-POOL", "POOL_3_CORES");

    companion object {
        fun fromCode(code: Int): NpuCoreMode = entries.firstOrNull { it.code == code } ?: AUTO
        fun fromCliName(name: String?): NpuCoreMode =
            entries.firstOrNull { it.cliName.equals(name?.trim(), ignoreCase = true) } ?: CORE_0_1_2
    }
}

enum class PreprocessBackend(val code: Int, val label: String) {
    UNKNOWN(0, "UNKNOWN"),
    RGA(1, "RGA HW"),
    CPU_FALLBACK(2, "CPU SW");

    companion object {
        fun fromCode(code: Int): PreprocessBackend = entries.firstOrNull { it.code == code } ?: UNKNOWN
        fun fromName(name: String?): PreprocessBackend =
            entries.firstOrNull { it.name.equals(name?.trim(), ignoreCase = true) } ?: UNKNOWN
    }
}

data class Detection(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val score: Float,
    val classId: Int,
)

data class InferenceFrameResult(
    val ok: Boolean,
    val preprocessMs: Float,
    val inferMs: Float,
    val postprocessMs: Float,
    val backend: PreprocessBackend,
    val detections: List<Detection>,
) {
    val totalMs: Float get() = preprocessMs + inferMs + postprocessMs

    companion object {
        const val HEADER_FLOATS = 6
        const val BOX_FLOATS = 6

        fun decode(raw: FloatArray?): InferenceFrameResult {
            if (raw == null || raw.size < HEADER_FLOATS) {
                return InferenceFrameResult(
                    ok = false,
                    preprocessMs = 0f,
                    inferMs = 0f,
                    postprocessMs = 0f,
                    backend = PreprocessBackend.UNKNOWN,
                    detections = emptyList(),
                )
            }
            val ok = raw[0] >= 0f
            val preprocessMs = raw[1]
            val inferMs = raw[2]
            val postprocessMs = raw[3]
            val backend = PreprocessBackend.fromCode(raw[4].toInt())
            val count = raw[5].toInt().coerceAtLeast(0)
            val maxPossible = (raw.size - HEADER_FLOATS) / BOX_FLOATS
            val actualCount = count.coerceAtMost(maxPossible)
            val boxes = ArrayList<Detection>(actualCount)
            var offset = HEADER_FLOATS
            for (i in 0 until actualCount) {
                boxes.add(
                    Detection(
                        left = raw[offset],
                        top = raw[offset + 1],
                        right = raw[offset + 2],
                        bottom = raw[offset + 3],
                        score = raw[offset + 4],
                        classId = raw[offset + 5].toInt(),
                    )
                )
                offset += BOX_FLOATS
            }
            return InferenceFrameResult(
                ok = ok,
                preprocessMs = preprocessMs,
                inferMs = inferMs,
                postprocessMs = postprocessMs,
                backend = backend,
                detections = boxes,
            )
        }
    }
}

object RknnNativeBridge {
    @Volatile
    private var libraryLoaded: Boolean = false

    fun ensureLoaded() {
        if (!libraryLoaded) {
            synchronized(this) {
                if (!libraryLoaded) {
                    System.loadLibrary("rknn_yolo_jni")
                    libraryLoaded = true
                }
            }
        }
    }

    external fun nativeInit(modelPath: String, coreMode: Int): Long
    external fun nativeRelease(handle: Long)
    external fun nativeSetCoreMode(handle: Long, coreMode: Int): Boolean
    external fun nativeGetLastError(handle: Long): String
    external fun nativeGetModelInfo(handle: Long): String

    external fun nativeDetectNv21(
        handle: Long,
        nv21: ByteArray,
        width: Int,
        height: Int,
        rotationDegrees: Int,
        mirrorHorizontal: Boolean,
        confThreshold: Float,
        nmsThreshold: Float,
    ): FloatArray

    external fun nativeDetectRgba(
        handle: Long,
        rgba: ByteArray,
        width: Int,
        height: Int,
        confThreshold: Float,
        nmsThreshold: Float,
    ): FloatArray

    external fun nativeRunBenchmarkRgba(
        handle: Long,
        rgba: ByteArray,
        width: Int,
        height: Int,
        warmupRuns: Int,
        timedRuns: Int,
        confThreshold: Float,
        nmsThreshold: Float,
    ): String
}
