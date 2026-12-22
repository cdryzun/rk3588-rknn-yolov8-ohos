package com.opi5p.rknnyolo

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.Gravity
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.opi5p.rknnyolo.camera.Camera2Controller
import com.opi5p.rknnyolo.camera.CameraFrameListener
import com.opi5p.rknnyolo.camera.CameraStreamInfo
import com.opi5p.rknnyolo.model.AssetExtractor
import com.opi5p.rknnyolo.model.BenchmarkImage
import com.opi5p.rknnyolo.model.CocoLabels
import com.opi5p.rknnyolo.model.DemoAction
import com.opi5p.rknnyolo.model.DemoConfig
import com.opi5p.rknnyolo.model.DemoPhase
import com.opi5p.rknnyolo.model.DemoState
import com.opi5p.rknnyolo.model.LaunchMode
import com.opi5p.rknnyolo.model.LaunchOptions
import com.opi5p.rknnyolo.model.computeDefaultCameraRotation
import com.opi5p.rknnyolo.model.computeViewportRect
import com.opi5p.rknnyolo.model.effectiveContentSize
import com.opi5p.rknnyolo.model.escapeJsonString
import com.opi5p.rknnyolo.model.parseBenchmarkSummary
import com.opi5p.rknnyolo.model.parseBooleanString
import com.opi5p.rknnyolo.model.parseModelSummary
import com.opi5p.rknnyolo.model.reduceDemoState
import com.opi5p.rknnyolo.model.surfaceRotationToDegrees
import com.opi5p.rknnyolo.nativebridge.InferenceFrameResult
import com.opi5p.rknnyolo.nativebridge.NpuCoreMode
import com.opi5p.rknnyolo.nativebridge.RknnNativeBridge
import com.opi5p.rknnyolo.ui.OverlayFrame
import com.opi5p.rknnyolo.ui.OverlayView
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : AppCompatActivity(), SurfaceHolder.Callback, CameraFrameListener {

    private lateinit var rootContainer: FrameLayout
    private lateinit var cameraSurfaceView: SurfaceView
    private lateinit var benchmarkImageView: ImageView
    private lateinit var overlayView: OverlayView

    private lateinit var btnMode: Button
    private lateinit var btnCoreMode: Button
    private lateinit var btnRunBench: Button
    private lateinit var btnConf: Button
    private lateinit var btnRot: Button
    private lateinit var btnMirror: Button

    private lateinit var cameraController: Camera2Controller
    private lateinit var launchOptions: LaunchOptions

    private val inferenceExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "RknnInferenceWorker").apply { isDaemon = true }
    }
    private val isDestroyedFlag = AtomicBoolean(false)

    private var nativeHandle: Long = 0L
    private var lastAppliedCoreMode: NpuCoreMode = NpuCoreMode.CORE_0_1_2
    private var cachedBenchmarkImage: BenchmarkImage? = null
    private var fpsWindowStartMs: Long = 0L
    private var fpsWindowFrames: Int = 0
    private var lastLiveLogMs: Long = 0L
    private var rollingFps: Float = 0f

    @Volatile
    private var liveConfigSnapshot: DemoConfig = DemoConfig()

    @Volatile
    private var currentPhaseSnapshot: DemoPhase = DemoPhase.Initializing

    @Volatile
    private var activeCameraInfo: CameraStreamInfo? = null

    @Volatile
    private var cachedDisplayRotationDeg: Int = 90

    @Volatile
    private var defaultCameraRotationDeg: Int = 0

    private var state: DemoState = DemoState()
    private var surfaceReady: Boolean = false
    private var benchmarkContentWidth: Int = 0
    private var benchmarkContentHeight: Int = 0
    private var coreModeApplySeq: Long = 0L

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) {
            if (state.phase is DemoPhase.CameraLive) {
                maybeStartCamera()
            }
        } else {
            dispatch(DemoAction.CameraError("CAMERA permission denied. Tap Mode to run Bus Bench."))
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)
        enableImmersiveFullscreen()

        cachedDisplayRotationDeg = currentDisplayRotationDeg()
        launchOptions = parseLaunchOptions(intent)
        state = DemoState(
            phase = DemoPhase.Initializing,
            config = DemoConfig(
                coreMode = launchOptions.coreMode,
                confThreshold = launchOptions.confThreshold,
                nmsThreshold = LaunchOptions.DEFAULT_NMS_THRESHOLD,
            ),
        )
        liveConfigSnapshot = state.config
        currentPhaseSnapshot = state.phase

        bindViews()
        overlayView.setLabels(CocoLabels.fromAsset(applicationContext))
        cameraController = Camera2Controller(applicationContext, this)
        cameraSurfaceView.holder.addCallback(this)

        renderUi()
        initializeNativeEngine()
    }

    override fun onResume() {
        super.onResume()
        enableImmersiveFullscreen()
        cachedDisplayRotationDeg = currentDisplayRotationDeg()
        if (state.phase is DemoPhase.CameraLive) {
            maybeStartCamera()
        }
    }

    override fun onPause() {
        cameraController.close()
        super.onPause()
    }

    override fun onDestroy() {
        isDestroyedFlag.set(true)
        if (::benchmarkImageView.isInitialized) {
            benchmarkImageView.setImageDrawable(null)
        }
        if (::cameraController.isInitialized) {
            cameraController.close()
        }
        inferenceExecutor.execute {
            val handle = nativeHandle
            nativeHandle = 0L
            if (handle != 0L) {
                runCatching { RknnNativeBridge.nativeRelease(handle) }
            }
            cachedBenchmarkImage = null
        }
        inferenceExecutor.shutdown()
        runCatching { inferenceExecutor.awaitTermination(1500, TimeUnit.MILLISECONDS) }
        super.onDestroy()
    }

    private fun bindViews() {
        rootContainer = findViewById(R.id.rootContainer)
        cameraSurfaceView = findViewById(R.id.cameraSurfaceView)
        benchmarkImageView = findViewById(R.id.benchmarkImageView)
        overlayView = findViewById(R.id.overlayView)

        btnMode = findViewById(R.id.btnMode)
        btnCoreMode = findViewById(R.id.btnCoreMode)
        btnRunBench = findViewById(R.id.btnRunBench)
        btnConf = findViewById(R.id.btnConf)
        btnRot = findViewById(R.id.btnRot)
        btnMirror = findViewById(R.id.btnMirror)

        rootContainer.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            updateCameraSurfaceLayout()
        }

        btnMode.setOnClickListener {
            if (state.phase is DemoPhase.Initializing || state.phase is DemoPhase.BenchmarkRunning) {
                return@setOnClickListener
            }
            dispatch(DemoAction.ToggleMode)
            when (val phase = state.phase) {
                is DemoPhase.BenchmarkRunning -> {
                    cameraController.close()
                    runBenchmarkAsync(runId = phase.runId, autoExitAfter = false)
                }

                is DemoPhase.CameraLive -> ensureCameraPermissionAndStart()
                else -> Unit
            }
        }

        btnCoreMode.setOnClickListener {
            if (state.phase is DemoPhase.Initializing || state.phase is DemoPhase.BenchmarkRunning) {
                return@setOnClickListener
            }
            val fallbackMode = state.config.coreMode
            dispatch(DemoAction.CycleCoreMode)
            val newMode = state.config.coreMode
            val reqSeq = ++coreModeApplySeq
            inferenceExecutor.execute {
                if (isDestroyedFlag.get()) return@execute
                val handle = nativeHandle
                if (handle == 0L) {
                    postOnMain {
                        if (coreModeApplySeq == reqSeq) {
                            dispatch(DemoAction.CoreModeApplyFailed(fallbackMode))
                        }
                    }
                    return@execute
                }
                val ok = runCatching {
                    RknnNativeBridge.nativeSetCoreMode(handle, newMode.code)
                }.getOrElse { err ->
                    Log.w(TAG, "nativeSetCoreMode(${newMode.cliName}) threw: ${err.message}")
                    false
                }
                if (ok) {
                    lastAppliedCoreMode = newMode
                } else {
                    val err = runCatching { RknnNativeBridge.nativeGetLastError(handle) }.getOrDefault("unknown")
                    Log.w(TAG, "nativeSetCoreMode(${newMode.cliName}) failed: $err")
                    val reverted = lastAppliedCoreMode
                    postOnMain {
                        if (coreModeApplySeq == reqSeq) {
                            dispatch(DemoAction.CoreModeApplyFailed(reverted))
                        }
                    }
                }
            }
        }

        btnRunBench.setOnClickListener {
            if (state.phase is DemoPhase.Initializing || state.phase is DemoPhase.BenchmarkRunning) {
                return@setOnClickListener
            }
            cameraController.close()
            dispatch(DemoAction.StartBenchmark)
            val running = state.phase as? DemoPhase.BenchmarkRunning ?: return@setOnClickListener
            runBenchmarkAsync(runId = running.runId, autoExitAfter = false)
        }

        btnConf.setOnClickListener {
            dispatch(DemoAction.CycleConfThreshold)
            val done = state.phase as? DemoPhase.BenchmarkDone
            if (done != null) {
                refreshBenchmarkDetectionsAsync(done.runId)
            }
        }

        btnRot.setOnClickListener {
            dispatch(DemoAction.CycleRotationOverride)
            updateCameraSurfaceLayout()
        }

        btnMirror.setOnClickListener {
            dispatch(DemoAction.ToggleMirror)
        }
    }

    private fun initializeNativeEngine() {
        val initCoreMode = launchOptions.coreMode
        inferenceExecutor.execute {
            if (isDestroyedFlag.get()) return@execute
            try {
                RknnNativeBridge.ensureLoaded()
                val modelPath = AssetExtractor.resolveModelPath(applicationContext)
                val handle = RknnNativeBridge.nativeInit(modelPath, initCoreMode.code)
                if (handle == 0L) {
                    val err = runCatching { RknnNativeBridge.nativeGetLastError(0L) }
                        .getOrDefault("nativeInit returned 0")
                    val message = "RKNN init failed: $err"
                    if (launchOptions.mode == LaunchMode.BENCHMARK) {
                        emitBenchmarkFailureLog(initCoreMode, message)
                    }
                    postOnMain {
                        dispatch(DemoAction.EngineFailed(message))
                    }
                    return@execute
                }
                nativeHandle = handle
                lastAppliedCoreMode = initCoreMode
                val modelInfoJson = runCatching { RknnNativeBridge.nativeGetModelInfo(handle) }
                    .getOrDefault("{}")
                Log.i(TAG, "RKNN_ENGINE_READY $modelInfoJson")
                val summary = parseModelSummary(modelInfoJson)

                postOnMain {
                    dispatch(DemoAction.EngineReady(summary, launchOptions.mode))
                    when (val phase = state.phase) {
                        is DemoPhase.BenchmarkRunning -> runBenchmarkAsync(
                            runId = phase.runId,
                            autoExitAfter = launchOptions.autoExit,
                        )

                        is DemoPhase.CameraLive -> ensureCameraPermissionAndStart()
                        else -> Unit
                    }
                }
            } catch (t: Throwable) {
                Log.e(TAG, "Engine initialization exception", t)
                val message = "Init error: ${t.message ?: t.javaClass.simpleName}"
                if (launchOptions.mode == LaunchMode.BENCHMARK) {
                    emitBenchmarkFailureLog(initCoreMode, message)
                }
                postOnMain {
                    dispatch(DemoAction.EngineFailed(message))
                }
            }
        }
    }

    private fun runBenchmarkAsync(runId: Long, autoExitAfter: Boolean) {
        val config = liveConfigSnapshot
        val warmup = launchOptions.warmupRuns
        val runs = launchOptions.timedRuns
        inferenceExecutor.execute {
            if (isDestroyedFlag.get()) return@execute
            val handle = nativeHandle
            if (handle == 0L) {
                val message = "RKNN engine is not initialized"
                emitBenchmarkFailureLog(config.coreMode, message)
                postOnMain {
                    dispatch(DemoAction.BenchmarkFailed(runId, message))
                }
                return@execute
            }
            try {
                val img = cachedBenchmarkImage ?: AssetExtractor.loadBenchmarkImage(applicationContext).also {
                    cachedBenchmarkImage = it
                }
                val benchJson = RknnNativeBridge.nativeRunBenchmarkRgba(
                    handle,
                    img.rgba,
                    img.width,
                    img.height,
                    warmup,
                    runs,
                    config.confThreshold,
                    config.nmsThreshold,
                )
                val summary = parseBenchmarkSummary(benchJson)
                if (!summary.ok) {
                    val errMsg = summary.error.ifBlank { "Native benchmark failed" }
                    emitBenchmarkFailureLog(config.coreMode, errMsg)
                    postOnMain {
                        dispatch(DemoAction.BenchmarkFailed(runId, errMsg))
                    }
                    return@execute
                }
                Log.i(TAG, "RKNN_BENCHMARK_RESULT $benchJson")

                postOnMain {
                    val active = state.phase as? DemoPhase.BenchmarkRunning
                    if (active == null || active.runId != runId) {
                        return@postOnMain
                    }
                    benchmarkContentWidth = img.width
                    benchmarkContentHeight = img.height
                    benchmarkImageView.setImageBitmap(img.bitmap)
                    dispatch(DemoAction.BenchmarkCompleted(runId, summary))
                    if (autoExitAfter) {
                        finish()
                    }
                }
            } catch (t: Throwable) {
                Log.e(TAG, "Benchmark failed", t)
                val message = "Benchmark error: ${t.message ?: t.javaClass.simpleName}"
                emitBenchmarkFailureLog(config.coreMode, message)
                postOnMain {
                    dispatch(DemoAction.BenchmarkFailed(runId, message))
                }
            }
        }
    }

    private fun refreshBenchmarkDetectionsAsync(runId: Long) {
        val config = liveConfigSnapshot
        inferenceExecutor.execute {
            if (isDestroyedFlag.get()) return@execute
            val handle = nativeHandle
            val img = cachedBenchmarkImage ?: return@execute
            if (handle == 0L) return@execute
            val rawDetect = runCatching {
                RknnNativeBridge.nativeDetectRgba(
                    handle,
                    img.rgba,
                    img.width,
                    img.height,
                    config.confThreshold,
                    config.nmsThreshold,
                )
            }.getOrNull() ?: return@execute
            val frameResult = InferenceFrameResult.decode(rawDetect)
            if (!frameResult.ok) return@execute
            postOnMain {
                dispatch(DemoAction.BenchmarkDetectionsRefreshed(runId, frameResult.detections))
            }
        }
    }

    private fun emitBenchmarkFailureLog(coreMode: NpuCoreMode, error: String) {
        val escapedError = escapeJsonString(error)
        Log.i(
            TAG,
            "RKNN_BENCHMARK_RESULT {\"ok\":false,\"coreMode\":\"${coreMode.cliName}\",\"error\":\"$escapedError\"}",
        )
    }

    private fun ensureCameraPermissionAndStart() {
        val granted = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        if (granted) {
            maybeStartCamera()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun maybeStartCamera() {
        if (state.phase !is DemoPhase.CameraLive) return
        if (!surfaceReady) return
        val granted = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        if (!granted) return
        val surface = cameraSurfaceView.holder.surface
        if (surface != null && surface.isValid) {
            cameraController.open(surface)
        }
    }

    override fun surfaceCreated(holder: SurfaceHolder) {
        surfaceReady = true
        if (state.phase is DemoPhase.CameraLive) {
            maybeStartCamera()
        }
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        surfaceReady = true
        if (state.phase is DemoPhase.CameraLive) {
            maybeStartCamera()
        }
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        surfaceReady = false
        cameraController.close()
    }

    override fun onCameraOpened(info: CameraStreamInfo) {
        activeCameraInfo = info
        defaultCameraRotationDeg = computeDefaultCameraRotation(
            sensorOrientation = info.sensorOrientation,
            displayRotationDeg = cachedDisplayRotationDeg,
            isFrontFacing = info.isFrontFacing,
        )
        postOnMain {
            val actualDisplayRotDeg = currentDisplayRotationDeg()
            cachedDisplayRotationDeg = actualDisplayRotDeg
            defaultCameraRotationDeg = computeDefaultCameraRotation(
                sensorOrientation = info.sensorOrientation,
                displayRotationDeg = actualDisplayRotDeg,
                isFrontFacing = info.isFrontFacing,
            )
            cameraSurfaceView.holder.setFixedSize(info.width, info.height)
            updateCameraSurfaceLayout()
            renderOverlay()
        }
    }

    override fun onFrameAvailable(
        nv21: ByteArray,
        width: Int,
        height: Int,
        onFrameDone: () -> Unit,
    ) {
        if (isDestroyedFlag.get() || currentPhaseSnapshot !is DemoPhase.CameraLive) {
            onFrameDone()
            return
        }
        try {
            inferenceExecutor.execute {
                try {
                    val handle = nativeHandle
                    if (isDestroyedFlag.get() || handle == 0L || currentPhaseSnapshot !is DemoPhase.CameraLive) {
                        return@execute
                    }
                    val config = liveConfigSnapshot
                    val rotation = config.rotationOverrideDeg ?: defaultCameraRotationDeg
                    val raw = RknnNativeBridge.nativeDetectNv21(
                        handle,
                        nv21,
                        width,
                        height,
                        rotation,
                        config.mirrorHorizontal,
                        config.confThreshold,
                        config.nmsThreshold,
                    )
                    val decoded = InferenceFrameResult.decode(raw)
                    val now = SystemClock.elapsedRealtime()
                    if (fpsWindowStartMs == 0L) {
                        fpsWindowStartMs = now
                    }
                    fpsWindowFrames += 1
                    val elapsedMs = now - fpsWindowStartMs
                    if (elapsedMs >= 500L) {
                        rollingFps = fpsWindowFrames * 1000f / elapsedMs.toFloat()
                        fpsWindowStartMs = now
                        fpsWindowFrames = 0
                    }

                    if (decoded.ok && (lastLiveLogMs == 0L || now - lastLiveLogMs >= 1000L)) {
                        lastLiveLogMs = now
                        val detCount = decoded.detections.size
                        val statsJson = String.format(
                            Locale.US,
                            "{\"fps\":%.2f,\"inferMs\":%.2f,\"preprocessMs\":%.2f,\"postprocessMs\":%.2f,\"totalMs\":%.2f,\"backend\":\"%s\",\"coreMode\":\"%s\",\"detectionsCount\":%d,\"detections\":%d,\"rotation\":%d}",
                            rollingFps,
                            decoded.inferMs,
                            decoded.preprocessMs,
                            decoded.postprocessMs,
                            decoded.totalMs,
                            decoded.backend.name,
                            config.coreMode.cliName,
                            detCount,
                            detCount,
                            rotation,
                        )
                        Log.i(TAG, "RKNN_LIVE_STATS $statsJson")
                    }

                    val fpsToPublish = rollingFps
                    postOnMain {
                        dispatch(DemoAction.LiveFrameUpdated(decoded, fpsToPublish, rotation))
                    }
                } catch (t: Throwable) {
                    Log.w(TAG, "Live inference error: ${t.message}")
                } finally {
                    onFrameDone()
                }
            }
        } catch (_: Throwable) {
            onFrameDone()
        }
    }

    override fun onCameraError(message: String) {
        Log.e(TAG, "Camera2 error: $message")
        postOnMain {
            dispatch(DemoAction.CameraError(message))
        }
    }

    private fun dispatch(action: DemoAction) {
        state = reduceDemoState(state, action)
        liveConfigSnapshot = state.config
        currentPhaseSnapshot = state.phase
        renderUi()
    }

    private fun renderUi() {
        val isBenchVisible = state.phase is DemoPhase.BenchmarkRunning || state.phase is DemoPhase.BenchmarkDone
        cameraSurfaceView.visibility = if (isBenchVisible) View.INVISIBLE else View.VISIBLE
        benchmarkImageView.visibility = if (isBenchVisible) View.VISIBLE else View.GONE

        btnMode.text = if (isBenchVisible) {
            getString(R.string.btn_mode_bench)
        } else {
            getString(R.string.btn_mode_camera)
        }
        btnCoreMode.text = getString(R.string.btn_npu_format, state.config.coreMode.label)
        btnRunBench.text = getString(R.string.btn_run_bench_format, launchOptions.timedRuns)
        btnConf.text = String.format(Locale.US, "Conf %.2f", state.config.confThreshold)
        btnRot.text = state.config.rotationOverrideDeg?.let { "Rot ${it}°" } ?: getString(R.string.btn_rot_auto)
        btnMirror.text = if (state.config.mirrorHorizontal) {
            getString(R.string.btn_mirror_on)
        } else {
            getString(R.string.btn_mirror_off)
        }

        val ready = state.phase !is DemoPhase.Initializing
        val notRunningBench = state.phase !is DemoPhase.BenchmarkRunning
        btnMode.isEnabled = ready && notRunningBench
        btnCoreMode.isEnabled = ready && notRunningBench
        btnRunBench.isEnabled = ready && notRunningBench

        renderOverlay()
    }

    private fun renderOverlay() {
        val (contentW, contentH, detections) = when (val phase = state.phase) {
            is DemoPhase.BenchmarkDone -> Triple(
                benchmarkContentWidth,
                benchmarkContentHeight,
                phase.bitmapDetections,
            )

            is DemoPhase.CameraLive -> {
                val info = activeCameraInfo
                val rot = state.config.rotationOverrideDeg ?: defaultCameraRotationDeg
                val (ew, eh) = if (info != null) {
                    effectiveContentSize(info.width, info.height, rot)
                } else {
                    0 to 0
                }
                Triple(ew, eh, state.liveDetections)
            }

            else -> Triple(0, 0, emptyList())
        }

        val cameraLabel = activeCameraInfo?.let { "Cam ${it.cameraId} (${it.width}x${it.height})" } ?: "Camera"
        overlayView.updateFrame(
            OverlayFrame(
                phase = state.phase,
                config = state.config,
                metrics = state.metrics,
                detections = detections,
                contentWidth = contentW,
                contentHeight = contentH,
                effectiveRotationDeg = state.effectiveRotationDeg,
                cameraLabel = cameraLabel,
            ),
        )
    }

    private fun updateCameraSurfaceLayout() {
        val info = activeCameraInfo ?: return
        val containerW = rootContainer.width
        val containerH = rootContainer.height
        if (containerW <= 0 || containerH <= 0) return

        val rot = state.config.rotationOverrideDeg ?: defaultCameraRotationDeg
        val (effW, effH) = effectiveContentSize(info.width, info.height, rot)
        val viewport = computeViewportRect(containerW, containerH, effW, effH)
        if (viewport.isEmpty) return

        val targetW = viewport.width.toInt().coerceAtLeast(1)
        val targetH = viewport.height.toInt().coerceAtLeast(1)
        val params = cameraSurfaceView.layoutParams as? FrameLayout.LayoutParams ?: return
        if (params.width != targetW || params.height != targetH) {
            params.width = targetW
            params.height = targetH
            params.gravity = Gravity.CENTER
            cameraSurfaceView.layoutParams = params
        }
    }

    private fun currentDisplayRotationDeg(): Int {
        val surfaceRotation = display?.rotation ?: Surface.ROTATION_90
        return surfaceRotationToDegrees(surfaceRotation)
    }

    private fun enableImmersiveFullscreen() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val controller = WindowInsetsControllerCompat(window, window.decorView)
        controller.systemBarsBehavior =
            WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        controller.hide(WindowInsetsCompat.Type.systemBars())
    }

    private fun postOnMain(block: () -> Unit) {
        if (!isDestroyedFlag.get()) {
            runOnUiThread {
                if (!isDestroyedFlag.get()) {
                    block()
                }
            }
        }
    }

    companion object {
        private const val TAG = "RknnYoloDemo"

        fun parseLaunchOptions(intent: Intent?): LaunchOptions {
            if (intent == null) return LaunchOptions()
            val extras = intent.extras ?: return LaunchOptions()

            val mode = LaunchMode.fromExtra(extras.getString("mode"))
            val coreMode = NpuCoreMode.fromCliName(extras.getString("core_mode"))
            val warmup = readIntExtra(extras, "warmup", LaunchOptions.DEFAULT_WARMUP_RUNS).coerceIn(0, 200)
            val runs = readIntExtra(extras, "runs", LaunchOptions.DEFAULT_TIMED_RUNS).coerceIn(1, 500)
            val conf = readFloatExtra(extras, "conf", LaunchOptions.DEFAULT_CONF_THRESHOLD).coerceIn(0.05f, 0.95f)
            val autoExit = readBooleanExtra(extras, "auto_exit", false)

            return LaunchOptions(
                mode = mode,
                coreMode = coreMode,
                warmupRuns = warmup,
                timedRuns = runs,
                confThreshold = conf,
                autoExit = autoExit,
            )
        }

        private fun readIntExtra(bundle: Bundle, key: String, fallback: Int): Int {
            if (!bundle.containsKey(key)) return fallback
            val i0 = bundle.getInt(key, 0)
            val i1 = bundle.getInt(key, 1)
            if (i0 == i1) return i0
            val l0 = bundle.getLong(key, 0L)
            val l1 = bundle.getLong(key, 1L)
            if (l0 == l1) return l0.toInt()
            return bundle.getString(key)?.trim()?.toIntOrNull() ?: fallback
        }

        private fun readFloatExtra(bundle: Bundle, key: String, fallback: Float): Float {
            if (!bundle.containsKey(key)) return fallback
            val f0 = bundle.getFloat(key, 0f)
            val f1 = bundle.getFloat(key, 1f)
            if (f0 == f1) return f0
            val d0 = bundle.getDouble(key, 0.0)
            val d1 = bundle.getDouble(key, 1.0)
            if (d0 == d1) return d0.toFloat()
            val i0 = bundle.getInt(key, 0)
            val i1 = bundle.getInt(key, 1)
            if (i0 == i1) return i0.toFloat()
            return bundle.getString(key)?.trim()?.toFloatOrNull() ?: fallback
        }

        private fun readBooleanExtra(bundle: Bundle, key: String, fallback: Boolean): Boolean {
            if (!bundle.containsKey(key)) return fallback
            val b0 = bundle.getBoolean(key, false)
            val b1 = bundle.getBoolean(key, true)
            if (b0 == b1) return b0
            val str = bundle.getString(key)
            if (str != null) {
                return parseBooleanString(str, fallback)
            }
            val i0 = bundle.getInt(key, 0)
            val i1 = bundle.getInt(key, 1)
            if (i0 == i1) return i0 != 0
            return fallback
        }
    }
}
