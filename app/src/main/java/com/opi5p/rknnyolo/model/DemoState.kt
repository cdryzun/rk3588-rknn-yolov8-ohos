package com.opi5p.rknnyolo.model

import com.opi5p.rknnyolo.nativebridge.Detection
import com.opi5p.rknnyolo.nativebridge.InferenceFrameResult
import com.opi5p.rknnyolo.nativebridge.NpuCoreMode
import com.opi5p.rknnyolo.nativebridge.PreprocessBackend
import java.util.Locale

enum class LaunchMode(val cliName: String) {
    CAMERA("camera"),
    BENCHMARK("benchmark");

    companion object {
        fun fromExtra(value: String?): LaunchMode {
            return if (value?.trim().equals(BENCHMARK.cliName, ignoreCase = true)) {
                BENCHMARK
            } else {
                CAMERA
            }
        }
    }
}

data class LaunchOptions(
    val mode: LaunchMode = LaunchMode.CAMERA,
    val coreMode: NpuCoreMode = NpuCoreMode.CORE_0_1_2,
    val warmupRuns: Int = DEFAULT_WARMUP_RUNS,
    val timedRuns: Int = DEFAULT_TIMED_RUNS,
    val confThreshold: Float = DEFAULT_CONF_THRESHOLD,
    val autoExit: Boolean = false,
) {
    companion object {
        const val DEFAULT_WARMUP_RUNS = 5
        const val DEFAULT_TIMED_RUNS = 30
        const val DEFAULT_CONF_THRESHOLD = 0.25f
        const val DEFAULT_NMS_THRESHOLD = 0.45f
    }
}

data class ModelSummary(
    val inputWidth: Int = 640,
    val inputHeight: Int = 640,
    val quant: String = "INT8",
    val sdkVersion: String = "",
    val driverVersion: String = "",
) {
    fun toHudLine(): String {
        val parts = mutableListOf("${inputWidth}x${inputHeight} $quant")
        if (sdkVersion.isNotBlank()) {
            parts += "SDK $sdkVersion"
        }
        if (driverVersion.isNotBlank()) {
            parts += "DRV $driverVersion"
        }
        return parts.joinToString(" | ")
    }
}

data class BenchmarkSummary(
    val ok: Boolean = true,
    val coreMode: String = "",
    val backend: PreprocessBackend = PreprocessBackend.UNKNOWN,
    val timedRuns: Int = 0,
    val avgPreprocessMs: Float = 0f,
    val avgInferMs: Float = 0f,
    val avgPostprocessMs: Float = 0f,
    val throughputFps: Float = 0f,
    val detectionsCount: Int = 0,
    val topDetections: List<Detection> = emptyList(),
    val error: String = "",
) {
    fun toBannerText(): String {
        val parts = mutableListOf<String>()
        if (timedRuns > 0) parts += "${timedRuns}x"
        if (throughputFps > 0f) parts += "${formatOneDecimal(throughputFps.toDouble())} FPS"
        if (avgInferMs > 0f) parts += "avg ${formatOneDecimal(avgInferMs.toDouble())}ms"
        return if (parts.isNotEmpty()) {
            "BENCH " + parts.joinToString(" | ")
        } else {
            "BENCH DONE"
        }
    }
}

sealed interface DemoPhase {
    data object Initializing : DemoPhase
    data object CameraLive : DemoPhase
    data class BenchmarkRunning(val runId: Long) : DemoPhase
    data class BenchmarkDone(
        val runId: Long,
        val summary: BenchmarkSummary,
        val bannerText: String,
        val bitmapDetections: List<Detection>,
    ) : DemoPhase

    data class Error(val message: String) : DemoPhase
}

data class DemoConfig(
    val coreMode: NpuCoreMode = NpuCoreMode.CORE_0_1_2,
    val confThreshold: Float = LaunchOptions.DEFAULT_CONF_THRESHOLD,
    val nmsThreshold: Float = LaunchOptions.DEFAULT_NMS_THRESHOLD,
    val rotationOverrideDeg: Int? = null,
    val mirrorHorizontal: Boolean = false,
)

data class HudMetrics(
    val fps: Float = 0f,
    val preprocessMs: Float = 0f,
    val inferMs: Float = 0f,
    val postprocessMs: Float = 0f,
    val backend: PreprocessBackend = PreprocessBackend.UNKNOWN,
    val detectionCount: Int = 0,
    val modelSummary: ModelSummary = ModelSummary(),
    val modelSummaryText: String = "",
)

data class DemoState(
    val phase: DemoPhase = DemoPhase.Initializing,
    val config: DemoConfig = DemoConfig(),
    val metrics: HudMetrics = HudMetrics(),
    val liveDetections: List<Detection> = emptyList(),
    val effectiveRotationDeg: Int = 0,
    val nextBenchmarkRunId: Long = 1L,
)

sealed interface DemoAction {
    data class EngineReady(val modelSummary: ModelSummary, val initialMode: LaunchMode) : DemoAction
    data class EngineFailed(val message: String) : DemoAction
    data object ToggleMode : DemoAction
    data object CycleCoreMode : DemoAction
    data class CoreModeApplyFailed(val revertedMode: NpuCoreMode) : DemoAction
    data object CycleConfThreshold : DemoAction
    data object CycleRotationOverride : DemoAction
    data object ToggleMirror : DemoAction
    data class LiveFrameUpdated(
        val result: InferenceFrameResult,
        val fps: Float,
        val effectiveRotationDeg: Int,
    ) : DemoAction

    data object StartBenchmark : DemoAction
    data class BenchmarkCompleted(
        val runId: Long,
        val summary: BenchmarkSummary,
    ) : DemoAction

    data class BenchmarkDetectionsRefreshed(
        val runId: Long,
        val detections: List<Detection>,
    ) : DemoAction

    data class BenchmarkFailed(
        val runId: Long,
        val message: String,
    ) : DemoAction

    data class CameraError(val message: String) : DemoAction
}

val CORE_MODE_CYCLE: List<NpuCoreMode> = listOf(
    NpuCoreMode.CORE_0_1_2,
    NpuCoreMode.POOL_3_CORES,
    NpuCoreMode.CORE_0_1,
    NpuCoreMode.CORE_0,
    NpuCoreMode.AUTO,
)

val CONF_THRESHOLD_CYCLE: List<Float> = listOf(0.25f, 0.40f, 0.55f, 0.15f)

val ROTATION_OVERRIDE_CYCLE: List<Int?> = listOf(null, 0, 90, 180, 270)

fun <T> nextInCycle(items: List<T>, current: T): T {
    val index = items.indexOf(current)
    return if (index < 0) items.first() else items[(index + 1) % items.size]
}

fun nextConfThreshold(current: Float): Float {
    val index = CONF_THRESHOLD_CYCLE.indexOfFirst { kotlin.math.abs(it - current) < 0.001f }
    return if (index < 0) CONF_THRESHOLD_CYCLE.first() else CONF_THRESHOLD_CYCLE[(index + 1) % CONF_THRESHOLD_CYCLE.size]
}

fun reduceDemoState(state: DemoState, action: DemoAction): DemoState {
    return when (action) {
        is DemoAction.EngineReady -> {
            val summaryText = action.modelSummary.toHudLine()
            val updatedMetrics = state.metrics.copy(
                modelSummary = action.modelSummary,
                modelSummaryText = summaryText,
            )
            when (action.initialMode) {
                LaunchMode.CAMERA -> state.copy(
                    phase = DemoPhase.CameraLive,
                    metrics = updatedMetrics,
                )

                LaunchMode.BENCHMARK -> {
                    val runId = state.nextBenchmarkRunId
                    state.copy(
                        phase = DemoPhase.BenchmarkRunning(runId),
                        metrics = updatedMetrics,
                        nextBenchmarkRunId = runId + 1L,
                    )
                }
            }
        }

        is DemoAction.EngineFailed -> state.copy(
            phase = DemoPhase.Error(action.message),
            liveDetections = emptyList(),
        )

        DemoAction.ToggleMode -> when (state.phase) {
            is DemoPhase.Initializing -> state
            is DemoPhase.CameraLive,
            is DemoPhase.Error -> {
                val runId = state.nextBenchmarkRunId
                state.copy(
                    phase = DemoPhase.BenchmarkRunning(runId),
                    liveDetections = emptyList(),
                    nextBenchmarkRunId = runId + 1L,
                )
            }

            is DemoPhase.BenchmarkRunning,
            is DemoPhase.BenchmarkDone -> state.copy(
                phase = DemoPhase.CameraLive,
                liveDetections = emptyList(),
            )
        }

        DemoAction.CycleCoreMode -> state.copy(
            config = state.config.copy(
                coreMode = nextInCycle(CORE_MODE_CYCLE, state.config.coreMode),
            ),
        )

        is DemoAction.CoreModeApplyFailed -> state.copy(
            config = state.config.copy(coreMode = action.revertedMode),
        )

        DemoAction.CycleConfThreshold -> state.copy(
            config = state.config.copy(
                confThreshold = nextConfThreshold(state.config.confThreshold),
            ),
        )

        DemoAction.CycleRotationOverride -> state.copy(
            config = state.config.copy(
                rotationOverrideDeg = nextInCycle(
                    ROTATION_OVERRIDE_CYCLE,
                    state.config.rotationOverrideDeg,
                ),
            ),
        )

        DemoAction.ToggleMirror -> state.copy(
            config = state.config.copy(
                mirrorHorizontal = !state.config.mirrorHorizontal,
            ),
        )

        is DemoAction.LiveFrameUpdated -> {
            if (state.phase !is DemoPhase.CameraLive || !action.result.ok) {
                state
            } else {
                state.copy(
                    metrics = state.metrics.copy(
                        fps = action.fps,
                        preprocessMs = action.result.preprocessMs,
                        inferMs = action.result.inferMs,
                        postprocessMs = action.result.postprocessMs,
                        backend = action.result.backend,
                        detectionCount = action.result.detections.size,
                    ),
                    liveDetections = action.result.detections,
                    effectiveRotationDeg = action.effectiveRotationDeg,
                )
            }
        }

        DemoAction.StartBenchmark -> {
            if (state.phase is DemoPhase.Initializing || state.phase is DemoPhase.BenchmarkRunning) {
                state
            } else {
                val runId = state.nextBenchmarkRunId
                state.copy(
                    phase = DemoPhase.BenchmarkRunning(runId),
                    liveDetections = emptyList(),
                    nextBenchmarkRunId = runId + 1L,
                )
            }
        }

        is DemoAction.BenchmarkCompleted -> {
            val running = state.phase as? DemoPhase.BenchmarkRunning
            if (running == null || running.runId != action.runId) {
                state
            } else {
                val summary = action.summary
                state.copy(
                    phase = DemoPhase.BenchmarkDone(
                        runId = action.runId,
                        summary = summary,
                        bannerText = summary.toBannerText(),
                        bitmapDetections = summary.topDetections,
                    ),
                    metrics = state.metrics.copy(
                        fps = summary.throughputFps,
                        preprocessMs = summary.avgPreprocessMs,
                        inferMs = summary.avgInferMs,
                        postprocessMs = summary.avgPostprocessMs,
                        backend = summary.backend,
                        detectionCount = summary.detectionsCount,
                    ),
                    liveDetections = emptyList(),
                )
            }
        }

        is DemoAction.BenchmarkDetectionsRefreshed -> {
            val done = state.phase as? DemoPhase.BenchmarkDone
            if (done == null || done.runId != action.runId) {
                state
            } else {
                state.copy(
                    phase = done.copy(bitmapDetections = action.detections),
                    metrics = state.metrics.copy(detectionCount = action.detections.size),
                )
            }
        }

        is DemoAction.BenchmarkFailed -> {
            val running = state.phase as? DemoPhase.BenchmarkRunning
            if (running == null || running.runId != action.runId) {
                state
            } else {
                state.copy(
                    phase = DemoPhase.Error(action.message),
                    liveDetections = emptyList(),
                )
            }
        }

        is DemoAction.CameraError -> {
            if (state.phase !is DemoPhase.CameraLive) {
                state
            } else {
                state.copy(
                    phase = DemoPhase.Error(action.message),
                    liveDetections = emptyList(),
                )
            }
        }
    }
}

fun parseModelSummary(modelInfoJson: String): ModelSummary {
    val obj = parseJsonObject(modelInfoJson) ?: return ModelSummary()
    val width = obj.int("inputW", "inputWidth", "input_width") ?: 640
    val height = obj.int("inputH", "inputHeight", "input_height") ?: 640
    val quant = obj.string("quant")?.takeIf { it.isNotBlank() } ?: "INT8"
    val sdk = obj.string("sdkVersion", "sdk_version") ?: ""
    val driver = obj.string("driverVersion", "driver_version") ?: ""
    return ModelSummary(
        inputWidth = width,
        inputHeight = height,
        quant = quant,
        sdkVersion = sdk,
        driverVersion = driver,
    )
}

fun parseBenchmarkSummary(summaryJson: String): BenchmarkSummary {
    val obj = parseJsonObject(summaryJson)
        ?: return BenchmarkSummary(ok = false, error = "Invalid benchmark JSON payload")

    val ok = obj.bool("ok") ?: true
    val error = obj.string("error") ?: ""
    val coreMode = obj.string("coreMode", "core_mode") ?: ""
    val backend = PreprocessBackend.fromName(obj.string("backend"))
    val timedRuns = obj.int("timedRuns", "timed_runs", "runs") ?: 0
    val avgPre = obj.double("avgPreprocessMs", "avg_preprocess_ms")?.toFloat() ?: 0f
    val avgInfer = obj.double("avgInferMs", "avg_infer_ms", "inferAvgMs")?.toFloat() ?: 0f
    val avgPost = obj.double("avgPostprocessMs", "avg_postprocess_ms")?.toFloat() ?: 0f
    val fps = obj.double("throughputFps", "fps", "inferFps", "infer_fps")?.toFloat()
        ?: if (avgInfer > 0f) 1000f / avgInfer else 0f

    val topDetections = obj.objectArray("topDetections").mapNotNull { detObj ->
        val classId = detObj.int("classId", "class_id") ?: return@mapNotNull null
        val score = detObj.double("score")?.toFloat() ?: return@mapNotNull null
        val left = detObj.double("left")?.toFloat() ?: return@mapNotNull null
        val top = detObj.double("top")?.toFloat() ?: return@mapNotNull null
        val right = detObj.double("right")?.toFloat() ?: return@mapNotNull null
        val bottom = detObj.double("bottom")?.toFloat() ?: return@mapNotNull null
        Detection(
            left = left,
            top = top,
            right = right,
            bottom = bottom,
            score = score,
            classId = classId,
        )
    }

    val detectionsCount = obj.int("detectionsCount", "detections_count") ?: topDetections.size

    return BenchmarkSummary(
        ok = ok,
        coreMode = coreMode,
        backend = backend,
        timedRuns = timedRuns,
        avgPreprocessMs = avgPre,
        avgInferMs = avgInfer,
        avgPostprocessMs = avgPost,
        throughputFps = fps,
        detectionsCount = detectionsCount,
        topDetections = topDetections,
        error = error,
    )
}

fun parseBooleanString(raw: String, fallback: Boolean): Boolean {
    val trimmed = raw.trim()
    return when {
        trimmed.equals("true", ignoreCase = true) || trimmed == "1" -> true
        trimmed.equals("false", ignoreCase = true) || trimmed == "0" -> false
        else -> fallback
    }
}

fun escapeJsonString(input: String): String {
    val sb = StringBuilder(input.length + 8)
    for (ch in input) {
        when (ch) {
            '\"' -> sb.append("\\\"")
            '\\' -> sb.append("\\\\")
            '\b' -> sb.append("\\b")
            '\u000C' -> sb.append("\\f")
            '\n' -> sb.append("\\n")
            '\r' -> sb.append("\\r")
            '\t' -> sb.append("\\t")
            else -> if (ch.code < 0x20) {
                sb.append(String.format(Locale.US, "\\u%04x", ch.code))
            } else {
                sb.append(ch)
            }
        }
    }
    return sb.toString()
}

private fun formatOneDecimal(value: Double): String = String.format(Locale.US, "%.1f", value)

private sealed interface JsonVal {
    data class Obj(val fields: Map<String, JsonVal>) : JsonVal
    data class Arr(val items: List<JsonVal>) : JsonVal
    data class Str(val value: String) : JsonVal
    data class Num(val value: Double) : JsonVal
    data class Bool(val value: Boolean) : JsonVal
    data object Null : JsonVal
}

private fun JsonVal.Obj.string(vararg keys: String): String? {
    for (key in keys) {
        val v = fields[key]
        if (v is JsonVal.Str) return v.value
    }
    return null
}

private fun JsonVal.Obj.int(vararg keys: String): Int? {
    for (key in keys) {
        val v = fields[key]
        if (v is JsonVal.Num && v.value.isFinite()) return v.value.toInt()
    }
    return null
}

private fun JsonVal.Obj.double(vararg keys: String): Double? {
    for (key in keys) {
        val v = fields[key]
        if (v is JsonVal.Num && v.value.isFinite()) return v.value
    }
    return null
}

private fun JsonVal.Obj.bool(vararg keys: String): Boolean? {
    for (key in keys) {
        val v = fields[key]
        if (v is JsonVal.Bool) return v.value
    }
    return null
}

private fun JsonVal.Obj.objectArray(key: String): List<JsonVal.Obj> {
    val arr = fields[key] as? JsonVal.Arr ?: return emptyList()
    return arr.items.mapNotNull { it as? JsonVal.Obj }
}

private fun parseJsonObject(raw: String): JsonVal.Obj? {
    if (raw.isBlank()) return null
    return runCatching {
        val parser = SimpleJsonParser(raw)
        val root = parser.parseRoot()
        root as? JsonVal.Obj
    }.getOrNull()
}

private class SimpleJsonParser(private val text: String) {
    private var pos: Int = 0

    fun parseRoot(): JsonVal {
        skipWhitespace()
        val value = parseValue()
        skipWhitespace()
        if (pos != text.length) {
            throw IllegalArgumentException("Trailing characters at $pos")
        }
        return value
    }

    private fun parseValue(): JsonVal {
        skipWhitespace()
        if (pos >= text.length) throw IllegalArgumentException("Unexpected end of JSON")
        return when (text[pos]) {
            '{' -> parseObject()
            '[' -> parseArray()
            '\"' -> JsonVal.Str(parseString())
            't' -> {
                expectLiteral("true")
                JsonVal.Bool(true)
            }
            'f' -> {
                expectLiteral("false")
                JsonVal.Bool(false)
            }
            'n' -> {
                expectLiteral("null")
                JsonVal.Null
            }
            '-', in '0'..'9' -> JsonVal.Num(parseNumber())
            else -> throw IllegalArgumentException("Unexpected char '${text[pos]}' at $pos")
        }
    }

    private fun parseObject(): JsonVal.Obj {
        pos++ // '{'
        val map = LinkedHashMap<String, JsonVal>()
        skipWhitespace()
        if (pos < text.length && text[pos] == '}') {
            pos++
            return JsonVal.Obj(map)
        }
        while (true) {
            skipWhitespace()
            if (pos >= text.length || text[pos] != '\"') {
                throw IllegalArgumentException("Expected object key at $pos")
            }
            val key = parseString()
            skipWhitespace()
            if (pos >= text.length || text[pos] != ':') {
                throw IllegalArgumentException("Expected ':' at $pos")
            }
            pos++
            map[key] = parseValue()
            skipWhitespace()
            if (pos >= text.length) throw IllegalArgumentException("Unterminated object")
            when (text[pos]) {
                ',' -> pos++
                '}' -> {
                    pos++
                    return JsonVal.Obj(map)
                }
                else -> throw IllegalArgumentException("Expected ',' or '}' at $pos")
            }
        }
    }

    private fun parseArray(): JsonVal.Arr {
        pos++ // '['
        val list = ArrayList<JsonVal>()
        skipWhitespace()
        if (pos < text.length && text[pos] == ']') {
            pos++
            return JsonVal.Arr(list)
        }
        while (true) {
            list.add(parseValue())
            skipWhitespace()
            if (pos >= text.length) throw IllegalArgumentException("Unterminated array")
            when (text[pos]) {
                ',' -> pos++
                ']' -> {
                    pos++
                    return JsonVal.Arr(list)
                }
                else -> throw IllegalArgumentException("Expected ',' or ']' at $pos")
            }
        }
    }

    private fun parseString(): String {
        pos++ // opening '"'
        val sb = StringBuilder()
        while (pos < text.length) {
            val ch = text[pos++]
            when (ch) {
                '\"' -> return sb.toString()
                '\\' -> {
                    if (pos >= text.length) throw IllegalArgumentException("Unterminated escape")
                    when (val esc = text[pos++]) {
                        '\"' -> sb.append('\"')
                        '\\' -> sb.append('\\')
                        '/' -> sb.append('/')
                        'b' -> sb.append('\b')
                        'f' -> sb.append('\u000C')
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'u' -> {
                            if (pos + 4 > text.length) throw IllegalArgumentException("Invalid unicode escape")
                            val code = text.substring(pos, pos + 4).toInt(16)
                            sb.append(code.toChar())
                            pos += 4
                        }
                        else -> throw IllegalArgumentException("Invalid escape '\\$esc'")
                    }
                }
                else -> sb.append(ch)
            }
        }
        throw IllegalArgumentException("Unterminated string")
    }

    private fun parseNumber(): Double {
        val start = pos
        if (pos < text.length && text[pos] == '-') pos++
        while (pos < text.length && text[pos] in '0'..'9') pos++
        if (pos < text.length && text[pos] == '.') {
            pos++
            while (pos < text.length && text[pos] in '0'..'9') pos++
        }
        if (pos < text.length && (text[pos] == 'e' || text[pos] == 'E')) {
            pos++
            if (pos < text.length && (text[pos] == '+' || text[pos] == '-')) pos++
            while (pos < text.length && text[pos] in '0'..'9') pos++
        }
        return text.substring(start, pos).toDouble()
    }

    private fun expectLiteral(literal: String) {
        if (!text.startsWith(literal, pos)) {
            throw IllegalArgumentException("Expected '$literal' at $pos")
        }
        pos += literal.length
    }

    private fun skipWhitespace() {
        while (pos < text.length && text[pos] in charArrayOf(' ', '\t', '\r', '\n')) {
            pos++
        }
    }
}
