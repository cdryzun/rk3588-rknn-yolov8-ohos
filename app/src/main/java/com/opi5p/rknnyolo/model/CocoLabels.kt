package com.opi5p.rknnyolo.model

import android.content.Context
import java.io.BufferedReader
import java.io.InputStreamReader

class CocoLabels(private val labels: List<String>) {
    val size: Int get() = labels.size

    fun labelFor(classId: Int): String {
        return labels.getOrNull(classId) ?: "cls_$classId"
    }

    fun colorFor(classId: Int): Int {
        val index = Math.floorMod(classId, PALETTE.size)
        return PALETTE[index]
    }

    companion object {
        const val DEFAULT_ASSET_PATH = "labels/coco_80_labels_list.txt"

        private val PALETTE: IntArray = intArrayOf(
            0xFF22C55E.toInt(),
            0xFF38BDF8.toInt(),
            0xFFF97316.toInt(),
            0xFFEAB308.toInt(),
            0xFFEC4899.toInt(),
            0xFFA855F7.toInt(),
            0xFF14B8A6.toInt(),
            0xFFEF4444.toInt(),
            0xFF84CC16.toInt(),
            0xFF06B6D4.toInt(),
            0xFFF59E0B.toInt(),
            0xFF6366F1.toInt(),
            0xFF10B981.toInt(),
            0xFFF43F5E.toInt(),
            0xFF8B5CF6.toInt(),
            0xFF0EA5E9.toInt(),
            0xFFFB7185.toInt(),
            0xFF34D399.toInt(),
            0xFFFBBF24.toInt(),
            0xFF60A5FA.toInt(),
        )

        private val FALLBACK_COCO_80: List<String> = listOf(
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
            "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
            "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
            "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
            "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
            "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
            "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
            "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
            "hair drier", "toothbrush",
        )

        fun default(): CocoLabels = CocoLabels(FALLBACK_COCO_80)

        fun fromAsset(
            context: Context,
            assetPath: String = DEFAULT_ASSET_PATH,
        ): CocoLabels {
            val loaded = runCatching {
                context.assets.open(assetPath).use { input ->
                    BufferedReader(InputStreamReader(input, Charsets.UTF_8)).useLines { lines ->
                        lines.map { it.trim() }.filter { it.isNotEmpty() }.toList()
                    }
                }
            }.getOrNull()
            return if (loaded.isNullOrEmpty()) default() else CocoLabels(loaded)
        }
    }
}
