package com.opi5p.rknnyolo.camera

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.ImageFormat
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Size
import android.view.Surface
import android.view.SurfaceHolder
import androidx.core.content.ContextCompat
import java.util.concurrent.Executor
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs

data class CameraStreamInfo(
    val cameraId: String,
    val width: Int,
    val height: Int,
    val sensorOrientation: Int,
    val isFrontFacing: Boolean,
    val supportsContinuousAf: Boolean = false,
)

interface CameraFrameListener {
    fun onCameraOpened(info: CameraStreamInfo)
    fun onFrameAvailable(nv21: ByteArray, width: Int, height: Int, onFrameDone: () -> Unit)
    fun onCameraError(message: String)
}

class Camera2Controller(
    context: Context,
    private val listener: CameraFrameListener,
) {
    private val appContext = context.applicationContext ?: context
    private val cameraManager = appContext.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val yuvConverter = YuvConverter()

    private val stateLock = Any()
    private val sessionGeneration = AtomicInteger(0)
    private val activeFrameToken = AtomicLong(0L)
    private val nextFrameToken = AtomicLong(1L)

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var imageReader: ImageReader? = null
    private var imageReaderGen: Int = 0
    private var previewSurface: Surface? = null
    private var activeInfo: CameraStreamInfo? = null

    @Volatile
    private var isOpenRequested: Boolean = false

    fun open(surface: Surface) {
        if (ContextCompat.checkSelfPermission(appContext, Manifest.permission.CAMERA) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            listener.onCameraError("CAMERA permission not granted")
            return
        }

        val alreadyOpenSameSurface = synchronized(stateLock) {
            isOpenRequested && previewSurface === surface
        }
        if (alreadyOpenSameSurface) {
            return
        }

        close()

        val gen: Int
        val handler: Handler
        synchronized(stateLock) {
            isOpenRequested = true
            previewSurface = surface
            gen = sessionGeneration.incrementAndGet()
            val thread = HandlerThread("RknnCamera2Thread").apply { start() }
            cameraThread = thread
            handler = Handler(thread.looper)
            cameraHandler = handler
        }

        handler.post {
            openCameraOnWorker(gen, surface, handler)
        }
    }

    fun close() {
        val closeGen: Int
        val session: CameraCaptureSession?
        val device: CameraDevice?
        val thread: HandlerThread?
        synchronized(stateLock) {
            isOpenRequested = false
            closeGen = sessionGeneration.incrementAndGet()
            session = captureSession
            captureSession = null
            device = cameraDevice
            cameraDevice = null
            previewSurface = null
            activeInfo = null
            thread = cameraThread
            cameraThread = null
            cameraHandler = null
        }

        runCatching { session?.stopRepeating() }
        runCatching { session?.close() }
        runCatching { device?.close() }

        // Stop and join cameraThread before closing ImageReader so no callback can UAF an Image.
        thread?.quitSafely()
        if (thread != null && Thread.currentThread() !== thread) {
            try {
                thread.join(1000)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }

        val readerToClose = synchronized(stateLock) {
            val current = imageReader
            if (current != null && imageReaderGen < closeGen) {
                imageReader = null
                current
            } else {
                null
            }
        }
        runCatching { readerToClose?.close() }
    }

    private fun openCameraOnWorker(gen: Int, surface: Surface, handler: Handler) {
        if (!isSessionActive(gen)) return

        if (ContextCompat.checkSelfPermission(appContext, Manifest.permission.CAMERA) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            reportErrorIfActive(gen, "CAMERA permission not granted")
            return
        }

        try {
            val info = selectCameraAndSize()
            val reader = ImageReader.newInstance(
                info.width,
                info.height,
                ImageFormat.YUV_420_888,
                MAX_READER_IMAGES,
            )
            reader.setOnImageAvailableListener({ r -> handleImageAvailable(gen, r) }, handler)

            val attached = synchronized(stateLock) {
                if (!isOpenRequested || sessionGeneration.get() != gen) {
                    false
                } else {
                    activeInfo = info
                    imageReader = reader
                    imageReaderGen = gen
                    true
                }
            }
            if (!attached) {
                runCatching { reader.close() }
                return
            }

            cameraManager.openCamera(
                info.cameraId,
                object : CameraDevice.StateCallback() {
                    override fun onOpened(camera: CameraDevice) {
                        val accepted = synchronized(stateLock) {
                            if (!isOpenRequested || sessionGeneration.get() != gen) {
                                false
                            } else {
                                cameraDevice = camera
                                true
                            }
                        }
                        if (!accepted) {
                            runCatching { camera.close() }
                            return
                        }
                        listener.onCameraOpened(info)
                        createDualTargetSession(gen, camera, surface, reader.surface, info.supportsContinuousAf)
                    }

                    override fun onDisconnected(camera: CameraDevice) {
                        runCatching { camera.close() }
                        synchronized(stateLock) {
                            if (cameraDevice === camera) {
                                cameraDevice = null
                            }
                            if (sessionGeneration.get() == gen) {
                                captureSession = null
                            }
                        }
                        reportErrorIfActive(gen, "Camera ${info.cameraId} disconnected")
                    }

                    override fun onError(camera: CameraDevice, error: Int) {
                        runCatching { camera.close() }
                        synchronized(stateLock) {
                            if (cameraDevice === camera) {
                                cameraDevice = null
                            }
                            if (sessionGeneration.get() == gen) {
                                captureSession = null
                            }
                        }
                        reportErrorIfActive(gen, "Camera ${info.cameraId} error code=$error")
                    }
                },
                handler,
            )
        } catch (sec: SecurityException) {
            reportErrorIfActive(gen, "CAMERA permission denied: ${sec.message}")
        } catch (e: CameraAccessException) {
            reportErrorIfActive(gen, "Camera access failed: ${e.message}")
        } catch (e: Throwable) {
            reportErrorIfActive(gen, "Camera init failed: ${e.message}")
        }
    }

    private fun handleImageAvailable(gen: Int, reader: ImageReader) {
        val image = try {
            reader.acquireLatestImage()
        } catch (_: IllegalStateException) {
            null
        } ?: return

        if (!isSessionActive(gen)) {
            image.close()
            return
        }

        val token = nextFrameToken.getAndIncrement()
        if (!activeFrameToken.compareAndSet(0L, token)) {
            image.close()
            return
        }

        val width = image.width
        val height = image.height
        val nv21 = try {
            yuvConverter.toNv21(image)
        } catch (e: Throwable) {
            Log.w(TAG, "YUV conversion failed: ${e.message}")
            activeFrameToken.compareAndSet(token, 0L)
            null
        } finally {
            image.close()
        }

        if (nv21 != null) {
            try {
                listener.onFrameAvailable(nv21, width, height) {
                    activeFrameToken.compareAndSet(token, 0L)
                }
            } catch (e: Throwable) {
                activeFrameToken.compareAndSet(token, 0L)
                Log.w(TAG, "Frame dispatch failed: ${e.message}")
            }
        }
    }

    private fun createDualTargetSession(
        gen: Int,
        camera: CameraDevice,
        displaySurface: Surface,
        readerSurface: Surface,
        supportsContinuousAf: Boolean,
    ) {
        val handler = synchronized(stateLock) {
            if (!isOpenRequested || sessionGeneration.get() != gen) null else cameraHandler
        } ?: return

        if (!displaySurface.isValid) {
            reportErrorIfActive(gen, "Preview surface is no longer valid")
            return
        }

        val outputs = listOf(
            OutputConfiguration(displaySurface),
            OutputConfiguration(readerSurface),
        )
        val executor = Executor { command -> handler.post(command) }
        val config = SessionConfiguration(
            SessionConfiguration.SESSION_REGULAR,
            outputs,
            executor,
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(session: CameraCaptureSession) {
                    val accepted = synchronized(stateLock) {
                        if (!isOpenRequested || sessionGeneration.get() != gen || cameraDevice !== camera) {
                            false
                        } else {
                            captureSession = session
                            true
                        }
                    }
                    if (!accepted) {
                        runCatching { session.close() }
                        return
                    }
                    try {
                        val request = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                            addTarget(displaySurface)
                            addTarget(readerSurface)
                            if (supportsContinuousAf) {
                                set(
                                    CaptureRequest.CONTROL_AF_MODE,
                                    CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE,
                                )
                            }
                            set(
                                CaptureRequest.CONTROL_AE_MODE,
                                CaptureRequest.CONTROL_AE_MODE_ON,
                            )
                        }.build()
                        session.setRepeatingRequest(request, null, handler)
                    } catch (e: Throwable) {
                        reportErrorIfActive(gen, "Failed to start camera preview: ${e.message}")
                    }
                }

                override fun onConfigureFailed(session: CameraCaptureSession) {
                    reportErrorIfActive(gen, "Camera2 capture session configuration failed")
                }
            },
        )
        try {
            camera.createCaptureSession(config)
        } catch (e: Throwable) {
            reportErrorIfActive(gen, "createCaptureSession failed: ${e.message}")
        }
    }

    private fun isSessionActive(gen: Int): Boolean = synchronized(stateLock) {
        isOpenRequested && sessionGeneration.get() == gen
    }

    private fun reportErrorIfActive(gen: Int, message: String) {
        var sessionToClose: CameraCaptureSession? = null
        var deviceToClose: CameraDevice? = null
        var readerToClose: ImageReader? = null
        val shouldNotify = synchronized(stateLock) {
            val active = isOpenRequested && sessionGeneration.get() == gen
            if (active) {
                isOpenRequested = false
                previewSurface = null
                activeInfo = null
                sessionToClose = captureSession
                deviceToClose = cameraDevice
                readerToClose = imageReader
                captureSession = null
                cameraDevice = null
                imageReader = null
            }
            active
        }
        if (shouldNotify) {
            runCatching { sessionToClose?.close() }
            runCatching { deviceToClose?.close() }
            runCatching { readerToClose?.close() }
            listener.onCameraError(message)
        }
    }

    private fun selectCameraAndSize(): CameraStreamInfo {
        val ids = cameraManager.cameraIdList
        if (ids.isEmpty()) {
            throw IllegalStateException("No camera devices available")
        }
        val cameraId = if (ids.contains(PREFERRED_CAMERA_ID)) PREFERRED_CAMERA_ID else ids.first()
        val chars = cameraManager.getCameraCharacteristics(cameraId)
        val sensorOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        val facing = chars.get(CameraCharacteristics.LENS_FACING) ?: CameraCharacteristics.LENS_FACING_BACK
        val isFrontFacing = facing == CameraCharacteristics.LENS_FACING_FRONT

        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        val yuvSizes = map?.getOutputSizes(ImageFormat.YUV_420_888)?.toList().orEmpty()
        val previewSizes = map?.getOutputSizes(SurfaceHolder::class.java)?.toSet().orEmpty()
        val candidates = if (previewSizes.isNotEmpty()) {
            val shared = yuvSizes.filter { it in previewSizes }
            shared.ifEmpty { yuvSizes }
        } else {
            yuvSizes
        }

        val chosen = pickOptimalSize(candidates)
        val afModes = chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: IntArray(0)
        val supportsContinuousAf = afModes.contains(CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        return CameraStreamInfo(
            cameraId = cameraId,
            width = chosen.width,
            height = chosen.height,
            sensorOrientation = sensorOrientation,
            isFrontFacing = isFrontFacing,
            supportsContinuousAf = supportsContinuousAf,
        )
    }

    private fun pickOptimalSize(sizes: List<Size>): Size {
        if (sizes.isEmpty()) return Size(1280, 720)
        sizes.firstOrNull { it.width == 1280 && it.height == 720 }?.let { return it }
        sizes.firstOrNull { it.width == 640 && it.height == 480 }?.let { return it }

        val targetAspect = 16f / 9f
        val reasonable = sizes.filter { it.width in 640..1920 && it.height in 360..1080 }
        val pool = reasonable.ifEmpty { sizes }
        return pool.minBy { size ->
            val aspectDiff = abs((size.width.toFloat() / size.height.toFloat()) - targetAspect)
            val areaPenalty = abs(size.width * size.height - 1280 * 720) / 1_000_000f
            aspectDiff * 10f + areaPenalty
        }
    }

    companion object {
        private const val TAG = "RknnYoloDemo"
        private const val PREFERRED_CAMERA_ID = "0"
        private const val MAX_READER_IMAGES = 2
    }
}
