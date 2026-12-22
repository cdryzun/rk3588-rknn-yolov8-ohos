package com.opi5p.rknnyolo.camera

import android.graphics.ImageFormat
import android.media.Image
import java.nio.ByteBuffer

class YuvConverter {
    private val nv21Buffers: Array<ByteArray> = Array(2) { ByteArray(0) }
    private var nextBufferIndex: Int = 0
    private var yRowScratch: ByteArray = ByteArray(0)
    private var uRowScratch: ByteArray = ByteArray(0)
    private var vRowScratch: ByteArray = ByteArray(0)

    fun toNv21(image: Image): ByteArray {
        require(image.format == ImageFormat.YUV_420_888) {
            "Expected YUV_420_888 image, got format=${image.format}"
        }
        val planes = image.planes
        return convertPlanesToNv21(
            width = image.width,
            height = image.height,
            yBuffer = planes[0].buffer,
            yRowStride = planes[0].rowStride,
            yPixelStride = planes[0].pixelStride,
            uBuffer = planes[1].buffer,
            uRowStride = planes[1].rowStride,
            uPixelStride = planes[1].pixelStride,
            vBuffer = planes[2].buffer,
            vRowStride = planes[2].rowStride,
            vPixelStride = planes[2].pixelStride,
        )
    }

    fun convertPlanesToNv21(
        width: Int,
        height: Int,
        yBuffer: ByteBuffer,
        yRowStride: Int,
        yPixelStride: Int,
        uBuffer: ByteBuffer,
        uRowStride: Int,
        uPixelStride: Int,
        vBuffer: ByteBuffer,
        vRowStride: Int,
        vPixelStride: Int,
    ): ByteArray {
        require(width > 0 && height > 0 && width % 2 == 0 && height % 2 == 0) {
            "YUV420 dimensions must be positive even integers, got ${width}x${height}"
        }
        val ySize = width * height
        val expectedSize = ySize + (ySize / 2)
        val slot = nextBufferIndex
        nextBufferIndex = (nextBufferIndex + 1) and 1
        if (nv21Buffers[slot].size != expectedSize) {
            nv21Buffers[slot] = ByteArray(expectedSize)
        }
        val out = nv21Buffers[slot]

        copyYPlane(
            buffer = yBuffer,
            rowStride = yRowStride,
            pixelStride = yPixelStride,
            width = width,
            height = height,
            out = out,
        )
        copyChromaToNv21(
            uBuffer = uBuffer,
            uRowStride = uRowStride,
            uPixelStride = uPixelStride,
            vBuffer = vBuffer,
            vRowStride = vRowStride,
            vPixelStride = vPixelStride,
            width = width,
            height = height,
            out = out,
            outOffset = ySize,
        )
        return out
    }

    private fun copyYPlane(
        buffer: ByteBuffer,
        rowStride: Int,
        pixelStride: Int,
        width: Int,
        height: Int,
        out: ByteArray,
    ) {
        val dup = buffer.duplicate()
        dup.clear()

        if (pixelStride == 1 && rowStride == width) {
            dup.get(out, 0, width * height)
            return
        }

        if (pixelStride == 1) {
            var dstOffset = 0
            for (row in 0 until height) {
                dup.position(row * rowStride)
                dup.get(out, dstOffset, width)
                dstOffset += width
            }
            return
        }

        val neededRowBytes = (width - 1) * pixelStride + 1
        if (yRowScratch.size < neededRowBytes) {
            yRowScratch = ByteArray(neededRowBytes)
        }
        var dstOffset = 0
        for (row in 0 until height) {
            dup.position(row * rowStride)
            val available = minOf(neededRowBytes, dup.remaining())
            dup.get(yRowScratch, 0, available)
            for (col in 0 until width) {
                out[dstOffset++] = yRowScratch[col * pixelStride]
            }
        }
    }

    private fun copyChromaToNv21(
        uBuffer: ByteBuffer,
        uRowStride: Int,
        uPixelStride: Int,
        vBuffer: ByteBuffer,
        vRowStride: Int,
        vPixelStride: Int,
        width: Int,
        height: Int,
        out: ByteArray,
        outOffset: Int,
    ) {
        val chromaWidth = width / 2
        val chromaHeight = height / 2
        val uDup = uBuffer.duplicate().apply { clear() }
        val vDup = vBuffer.duplicate().apply { clear() }

        val uNeeded = (chromaWidth - 1) * uPixelStride + 1
        val vNeeded = (chromaWidth - 1) * vPixelStride + 1
        if (uRowScratch.size < uNeeded) {
            uRowScratch = ByteArray(uNeeded)
        }
        if (vRowScratch.size < vNeeded) {
            vRowScratch = ByteArray(vNeeded)
        }

        var dst = outOffset
        for (row in 0 until chromaHeight) {
            uDup.position(row * uRowStride)
            val uAvail = minOf(uNeeded, uDup.remaining())
            uDup.get(uRowScratch, 0, uAvail)

            vDup.position(row * vRowStride)
            val vAvail = minOf(vNeeded, vDup.remaining())
            vDup.get(vRowScratch, 0, vAvail)

            var uIdx = 0
            var vIdx = 0
            for (col in 0 until chromaWidth) {
                out[dst++] = if (vIdx < vAvail) vRowScratch[vIdx] else 0x80.toByte()
                out[dst++] = if (uIdx < uAvail) uRowScratch[uIdx] else 0x80.toByte()
                vIdx += vPixelStride
                uIdx += uPixelStride
            }
        }
    }
}
