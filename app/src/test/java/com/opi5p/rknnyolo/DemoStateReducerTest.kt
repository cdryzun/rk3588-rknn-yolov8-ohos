package com.opi5p.rknnyolo

import com.opi5p.rknnyolo.camera.YuvConverter
import com.opi5p.rknnyolo.model.BenchmarkSummary
import com.opi5p.rknnyolo.model.DemoAction
import com.opi5p.rknnyolo.model.DemoPhase
import com.opi5p.rknnyolo.model.DemoState
import com.opi5p.rknnyolo.model.LaunchMode
import com.opi5p.rknnyolo.model.ModelSummary
import com.opi5p.rknnyolo.model.escapeJsonString
import com.opi5p.rknnyolo.model.parseBenchmarkSummary
import com.opi5p.rknnyolo.model.parseBooleanString
import com.opi5p.rknnyolo.model.parseModelSummary
import com.opi5p.rknnyolo.model.reduceDemoState
import com.opi5p.rknnyolo.nativebridge.Detection
import com.opi5p.rknnyolo.nativebridge.InferenceFrameResult
import com.opi5p.rknnyolo.nativebridge.NpuCoreMode
import com.opi5p.rknnyolo.nativebridge.PreprocessBackend
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer

class DemoStateReducerTest {

    @Test
    fun engineReady_transitionsToRequestedLaunchMode() {
        val initial = DemoState()
        val summary = ModelSummary(
            inputWidth = 640,
            inputHeight = 640,
            quant = "INT8",
            sdkVersion = "2.3.2",
            driverVersion = "0.9.8",
        )
        val cameraState = reduceDemoState(
            initial,
            DemoAction.EngineReady(modelSummary = summary, initialMode = LaunchMode.CAMERA),
        )
        assertEquals(DemoPhase.CameraLive, cameraState.phase)
        assertEquals(summary, cameraState.metrics.modelSummary)
        assertEquals("640x640 INT8 | SDK 2.3.2 | DRV 0.9.8", cameraState.metrics.modelSummaryText)

        val benchState = reduceDemoState(
            initial,
            DemoAction.EngineReady(modelSummary = summary, initialMode = LaunchMode.BENCHMARK),
        )
        assertEquals(DemoPhase.BenchmarkRunning(1L), benchState.phase)
        assertEquals(2L, benchState.nextBenchmarkRunId)
    }

    @Test
    fun liveFrameUpdated_updatesMetricsAndDetectionsOnlyInCameraLive() {
        val frame = InferenceFrameResult(
            ok = true,
            preprocessMs = 1.4f,
            inferMs = 17.5f,
            postprocessMs = 0.8f,
            backend = PreprocessBackend.RGA,
            detections = listOf(Detection(0.1f, 0.2f, 0.4f, 0.8f, 0.91f, 0)),
        )

        val live = reduceDemoState(
            DemoState(phase = DemoPhase.CameraLive),
            DemoAction.LiveFrameUpdated(result = frame, fps = 48.2f, effectiveRotationDeg = 0),
        )
        assertEquals(48.2f, live.metrics.fps, 0.01f)
        assertEquals(17.5f, live.metrics.inferMs, 0.01f)
        assertEquals(PreprocessBackend.RGA, live.metrics.backend)
        assertEquals(1, live.metrics.detectionCount)
        assertEquals(1, live.liveDetections.size)

        val ignoredWhileBench = reduceDemoState(
            DemoState(phase = DemoPhase.BenchmarkRunning(1L)),
            DemoAction.LiveFrameUpdated(result = frame, fps = 48.2f, effectiveRotationDeg = 0),
        )
        assertEquals(0, ignoredWhileBench.liveDetections.size)
        assertEquals(0f, ignoredWhileBench.metrics.fps, 0.001f)
    }

    @Test
    fun benchmarkLifecycle_transitionsAndToggleBackToCamera() {
        val ready = DemoState(phase = DemoPhase.CameraLive)
        val running = reduceDemoState(ready, DemoAction.StartBenchmark)
        assertEquals(DemoPhase.BenchmarkRunning(1L), running.phase)

        val summary = parseBenchmarkSummary(
            """{"ok":true,"coreMode":"POOL_3_CORES","backend":"RGA","timedRuns":60,"avgPreprocessMs":1.2,"avgInferMs":25.2,"avgPostprocessMs":0.6,"throughputFps":95.48,"detectionsCount":5,"topDetections":[{"classId":5,"score":0.8649,"left":0.1549,"top":0.2414,"right":0.875,"bottom":0.7241}]}""",
        )
        val done = reduceDemoState(running, DemoAction.BenchmarkCompleted(runId = 1L, summary = summary))

        assertTrue(done.phase is DemoPhase.BenchmarkDone)
        val donePhase = done.phase as DemoPhase.BenchmarkDone
        assertEquals(1L, donePhase.runId)
        assertEquals("BENCH 60x | 95.5 FPS | avg 25.2ms", donePhase.bannerText)
        assertEquals(1, donePhase.bitmapDetections.size)
        assertEquals(5, donePhase.bitmapDetections[0].classId)
        assertEquals(95.48f, done.metrics.fps, 0.01f)
        assertEquals(25.2f, done.metrics.inferMs, 0.01f)
        assertEquals(1.2f, done.metrics.preprocessMs, 0.01f)
        assertEquals(0.6f, done.metrics.postprocessMs, 0.01f)
        assertEquals(PreprocessBackend.RGA, done.metrics.backend)
        assertEquals(5, done.metrics.detectionCount)

        val backToCamera = reduceDemoState(done, DemoAction.ToggleMode)
        assertEquals(DemoPhase.CameraLive, backToCamera.phase)
    }

    @Test
    fun staleBenchmarkCompletedAndFailed_areIgnoredOnMismatchedRunIdOrCameraLive() {
        val running2 = DemoState(phase = DemoPhase.BenchmarkRunning(2L), nextBenchmarkRunId = 3L)
        val staleSummary = BenchmarkSummary(
            ok = true,
            timedRuns = 30,
            avgInferMs = 15.0f,
            throughputFps = 66.7f,
            backend = PreprocessBackend.RGA,
            detectionsCount = 4,
        )

        val afterWrongRunCompleted = reduceDemoState(
            running2,
            DemoAction.BenchmarkCompleted(runId = 1L, summary = staleSummary),
        )
        assertEquals(running2, afterWrongRunCompleted)

        val afterWrongRunFailed = reduceDemoState(
            running2,
            DemoAction.BenchmarkFailed(runId = 1L, message = "stale error"),
        )
        assertEquals(running2, afterWrongRunFailed)

        val cameraLive = DemoState(phase = DemoPhase.CameraLive, nextBenchmarkRunId = 3L)
        val afterCameraCompleted = reduceDemoState(
            cameraLive,
            DemoAction.BenchmarkCompleted(runId = 2L, summary = staleSummary),
        )
        assertEquals(cameraLive, afterCameraCompleted)

        val afterCameraFailed = reduceDemoState(
            cameraLive,
            DemoAction.BenchmarkFailed(runId = 2L, message = "stale error"),
        )
        assertEquals(cameraLive, afterCameraFailed)

        val matchedFailed = reduceDemoState(
            running2,
            DemoAction.BenchmarkFailed(runId = 2L, message = "real failure"),
        )
        assertEquals(DemoPhase.Error("real failure"), matchedFailed.phase)
    }

    @Test
    fun benchmarkDetectionsRefreshed_updatesBoxesOnlyForMatchingRunId() {
        val summary = BenchmarkSummary(
            ok = true,
            timedRuns = 60,
            avgInferMs = 25.2f,
            throughputFps = 95.48f,
            backend = PreprocessBackend.RGA,
            detectionsCount = 5,
        )
        val doneState = DemoState(
            phase = DemoPhase.BenchmarkDone(
                runId = 3L,
                summary = summary,
                bannerText = summary.toBannerText(),
                bitmapDetections = emptyList(),
            ),
            metrics = DemoState().metrics.copy(fps = 95.48f, inferMs = 25.2f, detectionCount = 5),
        )
        val newBoxes = listOf(Detection(0.1f, 0.2f, 0.5f, 0.8f, 0.91f, 5))

        val ignored = reduceDemoState(doneState, DemoAction.BenchmarkDetectionsRefreshed(2L, newBoxes))
        assertEquals(doneState, ignored)

        val updated = reduceDemoState(doneState, DemoAction.BenchmarkDetectionsRefreshed(3L, newBoxes))
        val phase = updated.phase as DemoPhase.BenchmarkDone
        assertEquals(1, phase.bitmapDetections.size)
        assertEquals(1, updated.metrics.detectionCount)
        assertEquals(95.48f, updated.metrics.fps, 0.01f)
        assertEquals("BENCH 60x | 95.5 FPS | avg 25.2ms", phase.bannerText)
    }

    @Test
    fun cameraError_ignoredOutsideCameraLive() {
        val benchRunning = DemoState(phase = DemoPhase.BenchmarkRunning(1L))
        assertEquals(benchRunning, reduceDemoState(benchRunning, DemoAction.CameraError("late disconnect")))

        val benchDone = DemoState(
            phase = DemoPhase.BenchmarkDone(
                runId = 1L,
                summary = BenchmarkSummary(),
                bannerText = "BENCH DONE",
                bitmapDetections = emptyList(),
            ),
        )
        assertEquals(benchDone, reduceDemoState(benchDone, DemoAction.CameraError("late disconnect")))

        val cameraLive = DemoState(
            phase = DemoPhase.CameraLive,
            liveDetections = listOf(Detection(0.1f, 0.1f, 0.2f, 0.2f, 0.9f, 0)),
        )
        val err = reduceDemoState(cameraLive, DemoAction.CameraError("Camera 0 disconnected"))
        assertEquals(DemoPhase.Error("Camera 0 disconnected"), err.phase)
        assertTrue(err.liveDetections.isEmpty())

        val recoveredToBench = reduceDemoState(err, DemoAction.ToggleMode)
        assertEquals(DemoPhase.BenchmarkRunning(1L), recoveredToBench.phase)
    }

    @Test
    fun coreModeApplyFailed_revertsCoreMode() {
        val initial = DemoState()
        val cycled = reduceDemoState(initial, DemoAction.CycleCoreMode)
        assertEquals(NpuCoreMode.POOL_3_CORES, cycled.config.coreMode)

        val reverted = reduceDemoState(cycled, DemoAction.CoreModeApplyFailed(NpuCoreMode.CORE_0_1_2))
        assertEquals(NpuCoreMode.CORE_0_1_2, reverted.config.coreMode)
    }

    @Test
    fun configCycling_followsContractOrder() {
        var state = DemoState()
        assertEquals(NpuCoreMode.CORE_0_1_2, state.config.coreMode)

        val expectedCoreOrder = listOf(
            NpuCoreMode.POOL_3_CORES,
            NpuCoreMode.CORE_0_1,
            NpuCoreMode.CORE_0,
            NpuCoreMode.AUTO,
            NpuCoreMode.CORE_0_1_2,
        )
        for (expected in expectedCoreOrder) {
            state = reduceDemoState(state, DemoAction.CycleCoreMode)
            assertEquals(expected, state.config.coreMode)
        }

        val expectedConfOrder = listOf(0.40f, 0.55f, 0.15f, 0.25f)
        for (expected in expectedConfOrder) {
            state = reduceDemoState(state, DemoAction.CycleConfThreshold)
            assertEquals(expected, state.config.confThreshold, 0.001f)
        }

        assertNull(state.config.rotationOverrideDeg)
        val expectedRotOrder = listOf<Int?>(0, 90, 180, 270, null)
        for (expected in expectedRotOrder) {
            state = reduceDemoState(state, DemoAction.CycleRotationOverride)
            assertEquals(expected, state.config.rotationOverrideDeg)
        }

        assertFalse(state.config.mirrorHorizontal)
        state = reduceDemoState(state, DemoAction.ToggleMirror)
        assertTrue(state.config.mirrorHorizontal)
        state = reduceDemoState(state, DemoAction.ToggleMirror)
        assertFalse(state.config.mirrorHorizontal)
    }

    @Test
    fun yuvConverter_handlesPaddedSemiPlanarRowsAndAlternatesDoubleBuffers() {
        val converter = YuvConverter()
        val width = 4
        val height = 4
        val yBytes1 = byteArrayOf(
            1, 2, 3, 4, 99, 99,
            5, 6, 7, 8, 99, 99,
            9, 10, 11, 12, 99, 99,
            13, 14, 15, 16, 99, 99,
        )
        val uBytes1 = byteArrayOf(
            20, 0, 21, 0, 0, 0,
            22, 0, 23,
        )
        val vBytes1 = byteArrayOf(
            30, 0, 31, 0, 0, 0,
            32, 0, 33,
        )

        val frame1 = converter.convertPlanesToNv21(
            width = width,
            height = height,
            yBuffer = ByteBuffer.wrap(yBytes1),
            yRowStride = 6,
            yPixelStride = 1,
            uBuffer = ByteBuffer.wrap(uBytes1),
            uRowStride = 6,
            uPixelStride = 2,
            vBuffer = ByteBuffer.wrap(vBytes1),
            vRowStride = 6,
            vPixelStride = 2,
        )

        val expected1 = byteArrayOf(
            1, 2, 3, 4,
            5, 6, 7, 8,
            9, 10, 11, 12,
            13, 14, 15, 16,
            30, 20, 31, 21,
            32, 22, 33, 23,
        )
        assertEquals(expected1.toList(), frame1.toList())

        val yBytes2 = ByteArray(24) { 42 }
        val uBytes2 = ByteArray(9) { 50 }
        val vBytes2 = ByteArray(9) { 60 }
        val frame2 = converter.convertPlanesToNv21(
            width = width,
            height = height,
            yBuffer = ByteBuffer.wrap(yBytes2),
            yRowStride = 6,
            yPixelStride = 1,
            uBuffer = ByteBuffer.wrap(uBytes2),
            uRowStride = 6,
            uPixelStride = 2,
            vBuffer = ByteBuffer.wrap(vBytes2),
            vRowStride = 6,
            vPixelStride = 2,
        )

        assertNotSame(frame1, frame2)
        assertEquals(expected1.toList(), frame1.toList())
        assertEquals(42.toByte(), frame2[0])
        assertEquals(60.toByte(), frame2[16])
        assertEquals(50.toByte(), frame2[17])
    }

    @Test
    fun parseRealNativeJsonPayloads_extractsModelAndBenchmarkSummaries() {
        val modelJson =
            """{"inputW":640,"inputH":640,"inputChannels":3,"nOutputs":9,"outputLayout":"DFL_9_TENSOR","sdkVersion":"2.3.2","driverVersion":"0.9.8","coreMode":"CORE_0_1_2","outputShapes":[[1,64,80,80]]}"""
        val model = parseModelSummary(modelJson)
        assertEquals(640, model.inputWidth)
        assertEquals(640, model.inputHeight)
        assertEquals("2.3.2", model.sdkVersion)
        assertEquals("0.9.8", model.driverVersion)
        assertEquals("640x640 INT8 | SDK 2.3.2 | DRV 0.9.8", model.toHudLine())

        val benchJson =
            """{"ok":true,"coreMode":"POOL_3_CORES","backend":"RGA","timedRuns":60,"avgPreprocessMs":1.2,"avgInferMs":25.2,"avgPostprocessMs":0.6,"throughputFps":95.48,"detectionsCount":5,"topDetections":[{"classId":5,"score":0.8649,"left":0.1549,"top":0.2414,"right":0.875,"bottom":0.7241}]}"""
        val bench = parseBenchmarkSummary(benchJson)
        assertTrue(bench.ok)
        assertEquals("POOL_3_CORES", bench.coreMode)
        assertEquals(PreprocessBackend.RGA, bench.backend)
        assertEquals(60, bench.timedRuns)
        assertEquals(1.2f, bench.avgPreprocessMs, 0.001f)
        assertEquals(25.2f, bench.avgInferMs, 0.001f)
        assertEquals(0.6f, bench.avgPostprocessMs, 0.001f)
        assertEquals(95.48f, bench.throughputFps, 0.001f)
        assertEquals(5, bench.detectionsCount)
        assertEquals("BENCH 60x | 95.5 FPS | avg 25.2ms", bench.toBannerText())
        assertEquals(1, bench.topDetections.size)
        val det = bench.topDetections[0]
        assertEquals(5, det.classId)
        assertEquals(0.8649f, det.score, 0.0001f)
        assertEquals(0.1549f, det.left, 0.0001f)
        assertEquals(0.2414f, det.top, 0.0001f)
        assertEquals(0.875f, det.right, 0.0001f)
        assertEquals(0.7241f, det.bottom, 0.0001f)

        val failedBench = parseBenchmarkSummary("""{"ok":false,"error":"rknn_run failed"}""")
        assertFalse(failedBench.ok)
        assertEquals("rknn_run failed", failedBench.error)
    }

    @Test
    fun parseBooleanString_returnsFallbackForInvalidInputs() {
        assertTrue(parseBooleanString("true", false))
        assertTrue(parseBooleanString(" TRUE ", false))
        assertTrue(parseBooleanString("1", false))
        assertFalse(parseBooleanString("false", true))
        assertFalse(parseBooleanString("0", true))
        assertTrue(parseBooleanString("invalid", true))
        assertFalse(parseBooleanString("invalid", false))
        assertTrue(parseBooleanString("", true))
    }

    @Test
    fun escapeJsonString_escapesQuotesBackslashesAndNewlines() {
        assertEquals("a\\\"b\\\\c\\nd", escapeJsonString("a\"b\\c\nd"))
    }

    @Test
    fun inferenceFrameResultDecode_validPayloadWithTwoBoxes() {
        val raw = floatArrayOf(
            0f, 1.5f, 14.2f, 0.9f, 1f, 2f,
            0.10f, 0.20f, 0.50f, 0.80f, 0.93f, 5f,
            0.60f, 0.25f, 0.85f, 0.90f, 0.81f, 0f,
        )
        val decoded = InferenceFrameResult.decode(raw)
        assertTrue(decoded.ok)
        assertEquals(1.5f, decoded.preprocessMs, 0.001f)
        assertEquals(14.2f, decoded.inferMs, 0.001f)
        assertEquals(0.9f, decoded.postprocessMs, 0.001f)
        assertEquals(PreprocessBackend.RGA, decoded.backend)
        assertEquals(2, decoded.detections.size)

        assertEquals(5, decoded.detections[0].classId)
        assertEquals(0.93f, decoded.detections[0].score, 0.001f)
        assertEquals(0, decoded.detections[1].classId)
        assertEquals(0.60f, decoded.detections[1].left, 0.001f)
    }

    @Test
    fun inferenceFrameResultDecode_emptyZeroDetections() {
        val raw = floatArrayOf(0f, 2.0f, 18.0f, 0.5f, 2f, 0f)
        val decoded = InferenceFrameResult.decode(raw)
        assertTrue(decoded.ok)
        assertEquals(PreprocessBackend.CPU_FALLBACK, decoded.backend)
        assertTrue(decoded.detections.isEmpty())
    }

    @Test
    fun inferenceFrameResultDecode_nullAndTruncatedHeaderReturnNotOk() {
        assertFalse(InferenceFrameResult.decode(null).ok)
        assertFalse(InferenceFrameResult.decode(floatArrayOf(0f, 1f, 2f)).ok)
    }

    @Test
    fun inferenceFrameResultDecode_truncatedBoxTailDecodesOnlyCompleteBoxes() {
        val raw = floatArrayOf(
            0f, 1.0f, 12.0f, 0.6f, 1f, 3f,
            0.1f, 0.2f, 0.3f, 0.4f, 0.75f, 2f,
            0.5f, 0.6f,
        )
        val decoded = InferenceFrameResult.decode(raw)
        assertTrue(decoded.ok)
        assertEquals(1, decoded.detections.size)
        assertEquals(2, decoded.detections[0].classId)
    }

    @Test
    fun inferenceFrameResultDecode_negativeStatusIndicatesError() {
        val raw = floatArrayOf(-1f, 0.5f, 0f, 0f, 0f, 0f)
        val decoded = InferenceFrameResult.decode(raw)
        assertFalse(decoded.ok)
        assertEquals(PreprocessBackend.UNKNOWN, decoded.backend)
        assertTrue(decoded.detections.isEmpty())
    }
}
