package com.opi5p.rknnyolo.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.util.TypedValue
import android.view.View
import com.opi5p.rknnyolo.model.CocoLabels
import com.opi5p.rknnyolo.model.DemoConfig
import com.opi5p.rknnyolo.model.DemoPhase
import com.opi5p.rknnyolo.model.HudMetrics
import com.opi5p.rknnyolo.model.computeViewportRect
import com.opi5p.rknnyolo.model.mapNormalizedBoxToView
import com.opi5p.rknnyolo.nativebridge.Detection
import java.util.Locale

data class OverlayFrame(
    val phase: DemoPhase = DemoPhase.Initializing,
    val config: DemoConfig = DemoConfig(),
    val metrics: HudMetrics = HudMetrics(),
    val detections: List<Detection> = emptyList(),
    val contentWidth: Int = 0,
    val contentHeight: Int = 0,
    val effectiveRotationDeg: Int = 0,
    val cameraLabel: String = "Camera",
)

class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : View(context, attrs, defStyleAttr) {

    @Volatile
    private var labels: CocoLabels = CocoLabels.default()

    @Volatile
    private var frame: OverlayFrame = OverlayFrame()

    private val density = resources.displayMetrics.density

    private fun spToPx(sp: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, sp, resources.displayMetrics)

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f * density
    }

    private val pillBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val pillTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = spToPx(13f)
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    private val hudBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = 0xCC0F172A.toInt()
    }

    private val hudBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.2f * density
        color = 0x6638BDF8.toInt()
    }

    private val hudTitlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF38BDF8.toInt()
        textSize = spToPx(15f)
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }

    private val hudLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFF1F5F9.toInt()
        textSize = spToPx(13f)
        typeface = Typeface.MONOSPACE
    }

    private val bannerBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = 0xD9064E3B.toInt()
    }

    private val bannerBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
        color = 0xFF10B981.toInt()
    }

    private val bannerTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFECFDF5.toInt()
        textSize = spToPx(14f)
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }

    private val statusBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = 0xDD111827.toInt()
    }

    private val statusBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
        color = 0xFFF59E0B.toInt()
    }

    private val statusTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = spToPx(16f)
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    private val workRect = RectF()
    private val pillRect = RectF()
    private val hudRect = RectF()

    fun setLabels(cocoLabels: CocoLabels) {
        labels = cocoLabels
        postInvalidate()
    }

    fun updateFrame(newFrame: OverlayFrame) {
        frame = newFrame
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val snap = frame
        drawDetections(canvas, snap)
        drawHudCard(canvas, snap)
        drawPhaseBanners(canvas, snap)
    }

    private fun drawDetections(canvas: Canvas, snap: OverlayFrame) {
        if (snap.detections.isEmpty() || snap.contentWidth <= 0 || snap.contentHeight <= 0) {
            return
        }
        val viewport = computeViewportRect(width, height, snap.contentWidth, snap.contentHeight)
        if (viewport.isEmpty) return

        val cornerRadius = 6f * density
        val pillPadH = 6f * density
        val pillPadV = 3f * density
        val fontMetrics = pillTextPaint.fontMetrics
        val textHeight = fontMetrics.descent - fontMetrics.ascent
        val pillHeight = textHeight + pillPadV * 2f

        for (det in snap.detections) {
            val box = mapNormalizedBoxToView(det, viewport)
            if (box.right - box.left < 2f || box.bottom - box.top < 2f) continue

            val color = labels.colorFor(det.classId)
            boxPaint.color = color
            workRect.set(box.left, box.top, box.right, box.bottom)
            canvas.drawRoundRect(workRect, cornerRadius, cornerRadius, boxPaint)

            val caption = "${labels.labelFor(det.classId)} ${String.format(Locale.US, "%.2f", box.score)}"
            val textWidth = pillTextPaint.measureText(caption)
            val pillWidth = textWidth + pillPadH * 2f

            val pillLeft = box.left.coerceIn(0f, (width - pillWidth).coerceAtLeast(0f))
            val pillTop = if (box.top - pillHeight >= 0f) {
                box.top - pillHeight
            } else {
                box.top.coerceAtMost((height - pillHeight).coerceAtLeast(0f))
            }
            pillRect.set(pillLeft, pillTop, pillLeft + pillWidth, pillTop + pillHeight)

            pillBgPaint.color = color
            canvas.drawRoundRect(pillRect, 4f * density, 4f * density, pillBgPaint)

            pillTextPaint.color = contrastingTextColor(color)
            val textX = pillRect.left + pillPadH
            val textY = pillRect.top + pillPadV - fontMetrics.ascent
            canvas.drawText(caption, textX, textY, pillTextPaint)
        }
    }

    private fun drawHudCard(canvas: Canvas, snap: OverlayFrame) {
        val modeTitle = when (snap.phase) {
            is DemoPhase.Initializing -> "INITIALIZING RKNN..."
            is DemoPhase.CameraLive -> "LIVE ${snap.cameraLabel}"
            is DemoPhase.BenchmarkRunning -> "BENCHMARK bus.jpg (RUNNING)"
            is DemoPhase.BenchmarkDone -> "BENCHMARK bus.jpg"
            is DemoPhase.Error -> "ERROR"
        }

        val lines = mutableListOf(
            "NPU: ${snap.config.coreMode.label}  |  Backend: ${snap.metrics.backend.label}",
            String.format(
                Locale.US,
                "FPS: %.1f  |  Objects: %d  |  Conf: %.2f",
                snap.metrics.fps,
                snap.metrics.detectionCount,
                snap.config.confThreshold,
            ),
            String.format(
                Locale.US,
                "Infer: %.1fms  |  Pre: %.1fms  |  Post: %.1fms",
                snap.metrics.inferMs,
                snap.metrics.preprocessMs,
                snap.metrics.postprocessMs,
            ),
            "Model: ${snap.metrics.modelSummaryText.ifEmpty { "640x640 INT8" }}",
        )

        if (snap.phase is DemoPhase.CameraLive) {
            val rotText = snap.config.rotationOverrideDeg?.let { "${it}°" }
                ?: "Auto(${snap.effectiveRotationDeg}°)"
            val mirrorText = if (snap.config.mirrorHorizontal) "ON" else "OFF"
            lines += "Rot: $rotText  |  Mirror: $mirrorText"
        }

        val padH = 14f * density
        val padV = 12f * density
        val lineGap = 6f * density
        val titleFm = hudTitlePaint.fontMetrics
        val lineFm = hudLinePaint.fontMetrics
        val titleHeight = titleFm.descent - titleFm.ascent
        val lineHeight = lineFm.descent - lineFm.ascent

        var maxTextWidth = hudTitlePaint.measureText(modeTitle)
        for (line in lines) {
            maxTextWidth = maxOf(maxTextWidth, hudLinePaint.measureText(line))
        }

        val cardWidth = (maxTextWidth + padH * 2f).coerceAtMost(width - 32f * density)
        val cardHeight = padV * 2f + titleHeight + lines.size * (lineHeight + lineGap)
        val margin = 16f * density
        hudRect.set(margin, margin, margin + cardWidth, margin + cardHeight)

        val radius = 12f * density
        canvas.drawRoundRect(hudRect, radius, radius, hudBgPaint)
        canvas.drawRoundRect(hudRect, radius, radius, hudBorderPaint)

        hudTitlePaint.color = when (snap.phase) {
            is DemoPhase.Error -> 0xFFF87171.toInt()
            is DemoPhase.BenchmarkDone -> 0xFF34D399.toInt()
            else -> 0xFF38BDF8.toInt()
        }

        var cursorY = hudRect.top + padV - titleFm.ascent
        canvas.drawText(modeTitle, hudRect.left + padH, cursorY, hudTitlePaint)
        cursorY += titleFm.descent + lineGap - lineFm.ascent

        for (line in lines) {
            canvas.drawText(line, hudRect.left + padH, cursorY, hudLinePaint)
            cursorY += lineHeight + lineGap
        }
    }

    private fun drawPhaseBanners(canvas: Canvas, snap: OverlayFrame) {
        when (val phase = snap.phase) {
            is DemoPhase.BenchmarkDone -> {
                val text = phase.bannerText
                if (text.isNotEmpty()) {
                    val padH = 14f * density
                    val padV = 10f * density
                    val fm = bannerTextPaint.fontMetrics
                    val textW = bannerTextPaint.measureText(text)
                    val textH = fm.descent - fm.ascent
                    val boxW = textW + padH * 2f
                    val boxH = textH + padV * 2f
                    val margin = 16f * density
                    val left = (width - margin - boxW).coerceAtLeast(margin)
                    workRect.set(left, margin, left + boxW, margin + boxH)
                    canvas.drawRoundRect(workRect, 10f * density, 10f * density, bannerBgPaint)
                    canvas.drawRoundRect(workRect, 10f * density, 10f * density, bannerBorderPaint)
                    canvas.drawText(text, workRect.left + padH, workRect.top + padV - fm.ascent, bannerTextPaint)
                }
            }

            is DemoPhase.Initializing -> drawCenterStatus(canvas, "Loading RKNN YOLOv8n model...", 0xFF38BDF8.toInt())
            is DemoPhase.BenchmarkRunning -> drawCenterStatus(canvas, "Running RKNN bus.jpg benchmark...", 0xFFF59E0B.toInt())
            is DemoPhase.Error -> drawCenterStatus(canvas, phase.message, 0xFFEF4444.toInt())
            is DemoPhase.CameraLive -> Unit
        }
    }

    private fun drawCenterStatus(canvas: Canvas, message: String, borderColor: Int) {
        if (width <= 0 || height <= 0) return
        val maxChars = 72
        val display = if (message.length > maxChars) message.take(maxChars - 3) + "..." else message
        val padH = 20f * density
        val padV = 14f * density
        val fm = statusTextPaint.fontMetrics
        val textW = statusTextPaint.measureText(display)
        val textH = fm.descent - fm.ascent
        val boxW = (textW + padH * 2f).coerceAtMost(width - 48f * density)
        val boxH = textH + padV * 2f
        val left = (width - boxW) * 0.5f
        val top = (height - boxH) * 0.5f
        workRect.set(left, top, left + boxW, top + boxH)

        statusBorderPaint.color = borderColor
        canvas.drawRoundRect(workRect, 12f * density, 12f * density, statusBgPaint)
        canvas.drawRoundRect(workRect, 12f * density, 12f * density, statusBorderPaint)
        canvas.drawText(display, workRect.left + padH, workRect.top + padV - fm.ascent, statusTextPaint)
    }

    private fun contrastingTextColor(argb: Int): Int {
        val r = Color.red(argb)
        val g = Color.green(argb)
        val b = Color.blue(argb)
        val luminance = 0.299f * r + 0.587f * g + 0.114f * b
        return if (luminance > 155f) 0xFF0B0E14.toInt() else Color.WHITE
    }
}
