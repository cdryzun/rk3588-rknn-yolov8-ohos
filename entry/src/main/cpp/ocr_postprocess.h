#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rknn_yolo {

struct OcrDetBox {
    float left = 0.0f;    // Normalized [0, 1]
    float top = 0.0f;
    float right = 0.0f;
    float bottom = 0.0f;
    float score = 0.0f;
};

struct OcrTextResult {
    float left = 0.0f;    // Normalized [0, 1]
    float top = 0.0f;
    float right = 0.0f;
    float bottom = 0.0f;
    float det_score = 0.0f;
    float rec_score = 0.0f;
    std::string text;
};

// Loads PP-OCR character dictionary (one token per line; index 0 is CTC blank).
bool LoadOcrDictionary(const std::string& dict_path, std::vector<std::string>& out_dict);

// Extracts normalized [0, 1] unclipped text boxes from a DBNet probability map (w x h).
std::vector<OcrDetBox> ExtractDbTextBoxes(
    const float* prob_map,
    int map_w,
    int map_h,
    float bin_thresh = 0.30f,
    float box_thresh = 0.50f,
    float unclip_ratio = 1.65f,
    int max_boxes = 8);

// Crops a normalized region from upright RGB888 and aspect-ratio-fits it into dst_w x dst_h
// (height=dst_h, right-padded with 0 to dst_w), matching PaddleOCR resize_norm_img.
void CropAndResizeForOcrRec(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    const OcrDetBox& box,
    uint8_t* dst_rgb,
    int dst_w,
    int dst_h);

// CTC greedy decoder for [seq_len, num_classes] probabilities or logits.
std::string DecodeCtcGreedy(
    const float* probs,
    int seq_len,
    int num_classes,
    const std::vector<std::string>& dict,
    float& out_avg_score,
    bool apply_softmax = false);

// Groups vertically adjacent, horizontally overlapping OCR lines into unified multi-line text blocks.
std::vector<OcrTextResult> MergeAdjacentTextLines(const std::vector<OcrTextResult>& lines);

// Converts YUV420SP (NV21/NV12) to upright RGB888 (width/height swap when rot is 90/270).
void ConvertYuv420SpToUprightRgb(
    const uint8_t* yuv_data,
    int src_w,
    int src_h,
    int row_stride,
    bool is_nv12,
    int rotation_deg,
    bool mirror_horizontal,
    std::vector<uint8_t>& out_rgb,
    int& out_w,
    int& out_h);

// Bilinear resize for RGB888 images (used for 480x480 DBNet input).
void ResizeRgbBilinear(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    uint8_t* dst_rgb,
    int dst_w,
    int dst_h);

}  // namespace rknn_yolo
