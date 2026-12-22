package com.opi5p.rknnyolo.model

import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Build
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.nio.ByteBuffer

data class BenchmarkImage(
    val bitmap: Bitmap,
    val rgba: ByteArray,
    val width: Int,
    val height: Int,
)

object AssetExtractor {
    const val MODEL_ASSET_PATH = "models/yolov8n_rk3588_i8.rknn"
    const val BENCHMARK_IMAGE_ASSET_PATH = "test_images/bus.jpg"
    const val CUSTOM_MODEL_OVERRIDE_PATH = "/data/local/tmp/custom_yolov8.rknn"

    fun resolveModelPath(context: Context): String {
        val overrideFile = File(CUSTOM_MODEL_OVERRIDE_PATH)
        if (overrideFile.exists() && overrideFile.isFile && overrideFile.canRead() && overrideFile.length() > 0L) {
            return overrideFile.absolutePath
        }
        return extractAssetFile(context, MODEL_ASSET_PATH).absolutePath
    }

    fun extractAssetFile(context: Context, assetPath: String): File {
        val destination = File(context.filesDir, assetPath)
        val parent = destination.parentFile
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            throw IOException("Failed to create directory: ${parent.absolutePath}")
        }

        val expectedAssetSize = runCatching {
            context.assets.openFd(assetPath).use { it.length }
        }.getOrNull()
        val expectedStamp = buildAssetStamp(context, expectedAssetSize)
        val stampFile = File(destination.parentFile, "${destination.name}.stamp")

        val stampMatches = expectedStamp != null &&
            stampFile.exists() &&
            stampFile.isFile &&
            runCatching { stampFile.readText().trim() == expectedStamp }.getOrDefault(false)
        val sizeMatches = expectedAssetSize == null || destination.length() == expectedAssetSize

        if (destination.exists() && destination.isFile && destination.length() > 0L && stampMatches && sizeMatches) {
            return destination
        }

        if (stampFile.exists()) {
            stampFile.delete()
        }

        val tempFile = File(destination.parentFile, "${destination.name}.tmp")
        var copiedBytes = 0L
        context.assets.open(assetPath).use { input ->
            FileOutputStream(tempFile).use { output ->
                val buffer = ByteArray(64 * 1024)
                while (true) {
                    val read = input.read(buffer)
                    if (read <= 0) break
                    output.write(buffer, 0, read)
                    copiedBytes += read
                }
                output.fd.sync()
            }
        }

        if (copiedBytes <= 0L || tempFile.length() <= 0L) {
            tempFile.delete()
            throw IOException("Extracted asset is empty: $assetPath")
        }

        if (!tempFile.renameTo(destination)) {
            if (!destination.delete() || !tempFile.renameTo(destination)) {
                tempFile.delete()
                throw IOException("Failed to move temp file to ${destination.absolutePath}")
            }
        }

        if (expectedStamp != null) {
            val tempStamp = File(destination.parentFile, "${destination.name}.stamp.tmp")
            runCatching {
                tempStamp.writeText(expectedStamp)
                if (!tempStamp.renameTo(stampFile)) {
                    if (!stampFile.delete() || !tempStamp.renameTo(stampFile)) {
                        tempStamp.delete()
                    }
                }
            }.onFailure {
                tempStamp.delete()
            }
        }
        return destination
    }

    private fun buildAssetStamp(context: Context, expectedAssetSize: Long?): String? {
        val packageInfo = runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                context.packageManager.getPackageInfo(
                    context.packageName,
                    PackageManager.PackageInfoFlags.of(PackageManager.GET_META_DATA.toLong()),
                )
            } else {
                @Suppress("DEPRECATION")
                context.packageManager.getPackageInfo(
                    context.packageName,
                    PackageManager.GET_META_DATA,
                )
            }
        }.getOrNull() ?: return null
        return "${packageInfo.longVersionCode}:${packageInfo.lastUpdateTime}:${expectedAssetSize ?: -1L}"
    }

    fun loadBenchmarkImage(
        context: Context,
        assetPath: String = BENCHMARK_IMAGE_ASSET_PATH,
    ): BenchmarkImage {
        val options = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inScaled = false
        }
        val decoded = context.assets.open(assetPath).use { input ->
            BitmapFactory.decodeStream(input, null, options)
        } ?: throw IOException("Failed to decode benchmark image: $assetPath")

        val argbBitmap = if (decoded.config == Bitmap.Config.ARGB_8888) {
            decoded
        } else {
            val converted = decoded.copy(Bitmap.Config.ARGB_8888, false)
            decoded.recycle()
            converted
        }

        val width = argbBitmap.width
        val height = argbBitmap.height
        val rgba = ByteArray(width * height * 4)
        argbBitmap.copyPixelsToBuffer(ByteBuffer.wrap(rgba))
        return BenchmarkImage(
            bitmap = argbBitmap,
            rgba = rgba,
            width = width,
            height = height,
        )
    }
}
