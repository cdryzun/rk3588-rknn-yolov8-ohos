#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

#include "../yolo_postprocess.h"

namespace {

using rknnyolo::DetectionBox;
using rknnyolo::DetectOutputLayout;
using rknnyolo::LetterboxMeta;
using rknnyolo::OutputLayout;
using rknnyolo::OutputTensorView;
using rknnyolo::PostprocessYolov8;

bool Near(float a, float b, float eps = 1e-2f) {
    return std::fabs(a - b) <= eps;
}

int8_t QuantizeI8(float value, int32_t zp, float scale) {
    const float q = std::round(value / scale) + static_cast<float>(zp);
    if (q < -128.0f) return -128;
    if (q > 127.0f) return 127;
    return static_cast<int8_t>(q);
}

void SetDflPeakInt8(std::vector<int8_t>& box,
                    int grid_h,
                    int grid_w,
                    int gy,
                    int gx,
                    const int bins[4],
                    int32_t zp,
                    float scale) {
    const size_t grid_len = static_cast<size_t>(grid_h) * grid_w;
    const size_t offset = static_cast<size_t>(gy) * grid_w + gx;
    for (int side = 0; side < 4; ++side) {
        for (int b = 0; b < 16; ++b) {
            const float logit = (b == bins[side]) ? 8.0f : -8.0f;
            box[static_cast<size_t>(side * 16 + b) * grid_len + offset] = QuantizeI8(logit, zp, scale);
        }
    }
}

void SetDflPeakFp32(std::vector<float>& box,
                    int grid_h,
                    int grid_w,
                    int gy,
                    int gx,
                    const int bins[4]) {
    const size_t grid_len = static_cast<size_t>(grid_h) * grid_w;
    const size_t offset = static_cast<size_t>(gy) * grid_w + gx;
    for (int side = 0; side < 4; ++side) {
        for (int b = 0; b < 16; ++b) {
            box[static_cast<size_t>(side * 16 + b) * grid_len + offset] = (b == bins[side]) ? 12.0f : -12.0f;
        }
    }
}

OutputTensorView Make4DView(const void* data,
                            bool is_int8,
                            int32_t zp,
                            float scale,
                            int c,
                            int h,
                            int w) {
    OutputTensorView v{};
    v.data = data;
    v.is_int8 = is_int8;
    v.zp = zp;
    v.scale = scale;
    v.n_dims = 4;
    v.dims[0] = 1;
    v.dims[1] = c;
    v.dims[2] = h;
    v.dims[3] = w;
    return v;
}

void TestLayoutA_NineTensorInt8() {
    // 1280x720 -> 640x640 letterbox (scale=0.5, pad_x=0, pad_y=140)
    LetterboxMeta meta{};
    meta.src_w = 1280;
    meta.src_h = 720;
    meta.dst_w = 640;
    meta.dst_h = 640;
    meta.scale = 0.5f;
    meta.pad_x = 0;
    meta.pad_y = 140;

    constexpr int kGrids[3] = {80, 40, 20};
    constexpr int32_t kBoxZp = 0;
    constexpr float kBoxScale = 0.1f;
    constexpr int32_t kProbZp = -128;
    constexpr float kProbScale = 1.0f / 255.0f;

    std::vector<std::vector<int8_t>> boxes(3);
    std::vector<std::vector<int8_t>> clss(3);
    std::vector<std::vector<int8_t>> sums(3);

    for (int b = 0; b < 3; ++b) {
        const size_t gl = static_cast<size_t>(kGrids[b]) * kGrids[b];
        boxes[b].assign(64 * gl, QuantizeI8(0.0f, kBoxZp, kBoxScale));
        clss[b].assign(80 * gl, QuantizeI8(0.0f, kProbZp, kProbScale));
        sums[b].assign(gl, QuantizeI8(0.0f, kProbZp, kProbScale));
    }

    // Branch 1 (stride 16, 40x40 grid):
    // Primary detection at (gx=20, gy=20), class 0, score 0.90, DFL bins [4, 2, 4, 2]
    // 640px box: x1=(20.5-4)*16=264, y1=(20.5-2)*16=296, x2=(20.5+4)*16=392, y2=(20.5+2)*16=360
    // Upright 1280x720 normalized:
    // left = 264 / 0.5 / 1280 = 0.4125, right = 392 / 0.5 / 1280 = 0.6125
    // top = (296-140) / 0.5 / 720 = 0.4333, bottom = (360-140) / 0.5 / 720 = 0.6111
    {
        const int g = 40;
        const size_t gl = static_cast<size_t>(g) * g;
        const int bins[4] = {4, 2, 4, 2};
        SetDflPeakInt8(boxes[1], g, g, 20, 20, bins, kBoxZp, kBoxScale);
        clss[1][0 * gl + 20 * g + 20] = QuantizeI8(0.90f, kProbZp, kProbScale);
        sums[1][20 * g + 20] = QuantizeI8(0.95f, kProbZp, kProbScale);

        // Overlapping lower-score SAME class at (gx=21, gy=20) -> must be suppressed by NMS.
        SetDflPeakInt8(boxes[1], g, g, 20, 21, bins, kBoxZp, kBoxScale);
        clss[1][0 * gl + 20 * g + 21] = QuantizeI8(0.65f, kProbZp, kProbScale);
        sums[1][20 * g + 21] = QuantizeI8(0.70f, kProbZp, kProbScale);

        // Overlapping DIFFERENT class (class 2) at (gx=20, gy=21) -> must survive per-class NMS.
        SetDflPeakInt8(boxes[1], g, g, 21, 20, bins, kBoxZp, kBoxScale);
        clss[1][2 * gl + 21 * g + 20] = QuantizeI8(0.80f, kProbZp, kProbScale);
        sums[1][21 * g + 20] = QuantizeI8(0.85f, kProbZp, kProbScale);

        // Cell where cls has high score but score_sum < threshold -> early-skip check.
        SetDflPeakInt8(boxes[1], g, g, 5, 5, bins, kBoxZp, kBoxScale);
        clss[1][1 * gl + 5 * g + 5] = QuantizeI8(0.88f, kProbZp, kProbScale);
        sums[1][5 * g + 5] = QuantizeI8(0.05f, kProbZp, kProbScale);
    }

    std::vector<OutputTensorView> views;
    for (int b = 0; b < 3; ++b) {
        const int g = kGrids[b];
        views.push_back(Make4DView(boxes[b].data(), true, kBoxZp, kBoxScale, 64, g, g));
        views.push_back(Make4DView(clss[b].data(), true, kProbZp, kProbScale, 80, g, g));
        views.push_back(Make4DView(sums[b].data(), true, kProbZp, kProbScale, 1, g, g));
    }

    assert(DetectOutputLayout(views) == OutputLayout::RKNN_ZOO_9_TENSOR);

    const auto dets = PostprocessYolov8(views, meta, 0.25f, 0.45f);
    assert(dets.size() == 2);

    assert(dets[0].class_id == 0);
    assert(Near(dets[0].score, 0.90f, 0.02f));
    assert(Near(dets[0].left, 0.4125f, 0.01f));
    assert(Near(dets[0].top, 0.4333f, 0.01f));
    assert(Near(dets[0].right, 0.6125f, 0.01f));
    assert(Near(dets[0].bottom, 0.6111f, 0.01f));

    assert(dets[1].class_id == 2);
    assert(Near(dets[1].score, 0.80f, 0.02f));
    std::cout << "[PASS] TestLayoutA_NineTensorInt8\n";
}

void TestLayoutB_SixTensorFp32AndLogits() {
    LetterboxMeta meta{};
    meta.src_w = 640;
    meta.src_h = 640;
    meta.dst_w = 640;
    meta.dst_h = 640;
    meta.scale = 1.0f;
    meta.pad_x = 0;
    meta.pad_y = 0;

    constexpr int kGrids[3] = {80, 40, 20};
    std::vector<std::vector<float>> boxes(3);
    std::vector<std::vector<float>> clss(3);

    for (int b = 0; b < 3; ++b) {
        const size_t gl = static_cast<size_t>(kGrids[b]) * kGrids[b];
        boxes[b].assign(64 * gl, 0.0f);
        // Negative background logits trigger defensive sigmoid detection.
        clss[b].assign(80 * gl, -6.0f);
    }

    // Branch 2 (stride 32, 20x20 grid): cell (10, 10), class 5, logit = +3.0 (~0.9526)
    // DFL bins [2, 2, 2, 2] -> box: x1=(10.5-2)*32=272, x2=(10.5+2)*32=400
    {
        const int g = 20;
        const size_t gl = static_cast<size_t>(g) * g;
        const int bins[4] = {2, 2, 2, 2};
        SetDflPeakFp32(boxes[2], g, g, 10, 10, bins);
        clss[2][5 * gl + 10 * g + 10] = 3.0f;
    }

    std::vector<OutputTensorView> views;
    for (int b = 0; b < 3; ++b) {
        const int g = kGrids[b];
        views.push_back(Make4DView(boxes[b].data(), false, 0, 1.0f, 64, g, g));
        views.push_back(Make4DView(clss[b].data(), false, 0, 1.0f, 80, g, g));
    }

    assert(DetectOutputLayout(views) == OutputLayout::DFL_6_TENSOR);

    const auto dets = PostprocessYolov8(views, meta, 0.50f, 0.45f);
    assert(dets.size() == 1);
    assert(dets[0].class_id == 5);
    assert(Near(dets[0].score, 0.9526f, 0.01f));
    assert(Near(dets[0].left, 272.0f / 640.0f, 0.01f));
    assert(Near(dets[0].top, 272.0f / 640.0f, 0.01f));
    assert(Near(dets[0].right, 400.0f / 640.0f, 0.01f));
    assert(Near(dets[0].bottom, 400.0f / 640.0f, 0.01f));
    std::cout << "[PASS] TestLayoutB_SixTensorFp32AndLogits\n";
}

void TestLayoutC_SingleTensorRaw() {
    // Portrait upright 720x1280 -> 640x640 letterbox (scale=0.5, pad_x=140, pad_y=0)
    LetterboxMeta meta{};
    meta.src_w = 720;
    meta.src_h = 1280;
    meta.dst_w = 640;
    meta.dst_h = 640;
    meta.scale = 0.5f;
    meta.pad_x = 140;
    meta.pad_y = 0;

    constexpr int kAnchors = 8400;
    std::vector<float> tensor(84 * kAnchors, 0.0f);

    auto set_anchor = [&](int idx, float cx, float cy, float w, float h, int cls, float score) {
        tensor[0 * kAnchors + idx] = cx;
        tensor[1 * kAnchors + idx] = cy;
        tensor[2 * kAnchors + idx] = w;
        tensor[3 * kAnchors + idx] = h;
        tensor[(4 + cls) * kAnchors + idx] = score;
    };

    // Anchor 100: overhanging left padding -> must clamp left to 0.0
    // cx=160, w=80 -> x1=120 (< pad_x=140 -> clamps to 0.0), x2=200 -> (200-140)/0.5/720 = 0.1667
    // cy=320, h=320 -> y1=160 (0.25), y2=480 (0.75)
    set_anchor(100, 160.0f, 320.0f, 80.0f, 320.0f, 15, 0.82f);

    // Anchor 101: near-duplicate of anchor 100 with higher score -> replaces 100 via NMS
    set_anchor(101, 162.0f, 320.0f, 80.0f, 320.0f, 15, 0.91f);

    // Anchor 200: distinct box in center
    // cx=320, w=180 -> x1=230, x2=410 -> src x=[180, 540] -> norm [0.25, 0.75]
    // cy=320, h=320 -> y1=160, y2=480 -> src y=[320, 960] -> norm [0.25, 0.75]
    set_anchor(200, 320.0f, 320.0f, 180.0f, 320.0f, 3, 0.77f);

    OutputTensorView view{};
    view.data = tensor.data();
    view.is_int8 = false;
    view.n_dims = 3;
    view.dims[0] = 1;
    view.dims[1] = 84;
    view.dims[2] = kAnchors;

    std::vector<OutputTensorView> views = {view};
    assert(DetectOutputLayout(views) == OutputLayout::RAW_1_TENSOR);

    const auto dets = PostprocessYolov8(views, meta, 0.25f, 0.45f);
    assert(dets.size() == 2);

    assert(dets[0].class_id == 15);
    assert(Near(dets[0].score, 0.91f, 1e-4f));
    assert(Near(dets[0].left, 0.0f, 1e-4f));
    assert(dets[0].top >= 0.0f && dets[0].bottom <= 1.0f);

    assert(dets[1].class_id == 3);
    assert(Near(dets[1].score, 0.77f, 1e-4f));
    assert(Near(dets[1].left, 0.25f, 1e-3f));
    assert(Near(dets[1].top, 0.25f, 1e-3f));
    assert(Near(dets[1].right, 0.75f, 1e-3f));
    assert(Near(dets[1].bottom, 0.75f, 1e-3f));

    // Also verify top-64 cap with channels-last [1, 100, 84] layout.
    std::vector<float> ch_last(100 * 84, 0.0f);
    for (int a = 0; a < 80; ++a) {
        const float cx = 145.0f + static_cast<float>(a % 10) * 35.0f;
        const float cy = 20.0f + static_cast<float>(a / 10) * 75.0f;
        ch_last[a * 84 + 0] = cx;
        ch_last[a * 84 + 1] = cy;
        ch_last[a * 84 + 2] = 10.0f;
        ch_last[a * 84 + 3] = 10.0f;
        ch_last[a * 84 + 4 + (a % 80)] = 0.50f + 0.005f * static_cast<float>(a);
    }
    OutputTensorView view_last{};
    view_last.data = ch_last.data();
    view_last.is_int8 = false;
    view_last.n_dims = 3;
    view_last.dims[0] = 1;
    view_last.dims[1] = 100;
    view_last.dims[2] = 84;
    const auto capped = PostprocessYolov8({view_last}, meta, 0.25f, 0.45f);
    assert(capped.size() == 64);
    for (size_t i = 1; i < capped.size(); ++i) {
        assert(capped[i - 1].score >= capped[i].score);
    }

    std::cout << "[PASS] TestLayoutC_SingleTensorRaw\n";
}

void TestLayoutC_NormalizedUltralyticsInt8() {
    // Mirrors real Ultralytics RKNN export: [1, 84, 8400] INT8 with [0, 1] normalized cx/cy/w/h.
    LetterboxMeta meta_square{};
    meta_square.src_w = 640;
    meta_square.src_h = 640;
    meta_square.dst_w = 640;
    meta_square.dst_h = 640;
    meta_square.scale = 1.0f;
    meta_square.pad_x = 0;
    meta_square.pad_y = 0;

    constexpr int kAnchors = 8400;
    constexpr int32_t kZp = -128;
    constexpr float kScale = 1.0f / 255.0f;
    std::vector<int8_t> tensor(84 * kAnchors, QuantizeI8(0.0f, kZp, kScale));

    auto set_norm = [&](int idx, float cx, float cy, float w, float h, int cls, float score) {
        tensor[0 * kAnchors + idx] = QuantizeI8(cx, kZp, kScale);
        tensor[1 * kAnchors + idx] = QuantizeI8(cy, kZp, kScale);
        tensor[2 * kAnchors + idx] = QuantizeI8(w, kZp, kScale);
        tensor[3 * kAnchors + idx] = QuantizeI8(h, kZp, kScale);
        tensor[(4 + cls) * kAnchors + idx] = QuantizeI8(score, kZp, kScale);
    };

    // Bus-like box in [0, 1] space: cx=0.51, cy=0.48, w=0.76, h=0.44 -> [0.13, 0.26, 0.89, 0.70]
    set_norm(500, 0.51f, 0.48f, 0.76f, 0.44f, 5, 0.86f);
    // Person box: cx=0.38, cy=0.58, w=0.14, h=0.38 -> [0.31, 0.39, 0.45, 0.77]
    set_norm(1200, 0.38f, 0.58f, 0.14f, 0.38f, 0, 0.89f);

    OutputTensorView view{};
    view.data = tensor.data();
    view.is_int8 = true;
    view.zp = kZp;
    view.scale = kScale;
    view.n_dims = 3;
    view.dims[0] = 1;
    view.dims[1] = 84;
    view.dims[2] = kAnchors;

    const auto dets = PostprocessYolov8({view}, meta_square, 0.25f, 0.45f);
    assert(dets.size() == 2);
    assert(dets[0].class_id == 0);
    assert(Near(dets[0].left, 0.31f, 0.02f));
    assert(Near(dets[0].right, 0.45f, 0.02f));
    assert(dets[1].class_id == 5);
    assert(Near(dets[1].left, 0.13f, 0.02f));
    assert(Near(dets[1].top, 0.26f, 0.02f));
    assert(Near(dets[1].right, 0.89f, 0.02f));
    assert(Near(dets[1].bottom, 0.70f, 0.02f));

    // Also verify 1280x720 letterboxed frame (scale=0.5, pad_x=0, pad_y=140):
    // Center [0.5, 0.5] with w=0.5, h=0.28125 (180px of 640px -> 360px of 720px = 0.5 normalized height)
    std::vector<int8_t> hd_tensor(84 * kAnchors, QuantizeI8(0.0f, kZp, kScale));
    hd_tensor[0 * kAnchors + 10] = QuantizeI8(0.50f, kZp, kScale);
    hd_tensor[1 * kAnchors + 10] = QuantizeI8(0.50f, kZp, kScale);
    hd_tensor[2 * kAnchors + 10] = QuantizeI8(0.50f, kZp, kScale);
    hd_tensor[3 * kAnchors + 10] = QuantizeI8(0.28125f, kZp, kScale);
    hd_tensor[(4 + 2) * kAnchors + 10] = QuantizeI8(0.90f, kZp, kScale);
    OutputTensorView hd_view = view;
    hd_view.data = hd_tensor.data();

    LetterboxMeta meta_hd{};
    meta_hd.src_w = 1280;
    meta_hd.src_h = 720;
    meta_hd.dst_w = 640;
    meta_hd.dst_h = 640;
    meta_hd.scale = 0.5f;
    meta_hd.pad_x = 0;
    meta_hd.pad_y = 140;

    const auto hd_dets = PostprocessYolov8({hd_view}, meta_hd, 0.25f, 0.45f);
    assert(hd_dets.size() == 1);
    assert(Near(hd_dets[0].left, 0.25f, 0.02f));
    assert(Near(hd_dets[0].right, 0.75f, 0.02f));
    assert(Near(hd_dets[0].top, 0.25f, 0.02f));
    assert(Near(hd_dets[0].bottom, 0.75f, 0.02f));
    std::cout << "[PASS] TestLayoutC_NormalizedUltralyticsInt8\n";
}

void TestRejectDflLenOneAndNonFiniteSafety() {
    LetterboxMeta meta{};
    meta.src_w = 640;
    meta.src_h = 640;
    meta.dst_w = 640;
    meta.dst_h = 640;
    meta.scale = 1.0f;
    meta.pad_x = 0;
    meta.pad_y = 0;

    // 1. DFL branch with box_t.dims[1] == 4 (dfl_len == 1) must be rejected.
    constexpr int kGrids[3] = {80, 40, 20};
    std::vector<std::vector<float>> bad_boxes(3);
    std::vector<std::vector<float>> bad_clss(3);
    std::vector<std::vector<float>> bad_sums(3);
    std::vector<OutputTensorView> views_6;
    std::vector<OutputTensorView> views_9;
    for (int b = 0; b < 3; ++b) {
        const int g = kGrids[b];
        const size_t gl = static_cast<size_t>(g) * g;
        bad_boxes[b].assign(4 * gl, 1.0f);
        bad_clss[b].assign(80 * gl, 0.9f);
        bad_sums[b].assign(gl, 0.9f);
        views_6.push_back(Make4DView(bad_boxes[b].data(), false, 0, 1.0f, 4, g, g));
        views_6.push_back(Make4DView(bad_clss[b].data(), false, 0, 1.0f, 80, g, g));
        views_9.push_back(Make4DView(bad_boxes[b].data(), false, 0, 1.0f, 4, g, g));
        views_9.push_back(Make4DView(bad_clss[b].data(), false, 0, 1.0f, 80, g, g));
        views_9.push_back(Make4DView(bad_sums[b].data(), false, 0, 1.0f, 1, g, g));
    }
    assert(DetectOutputLayout(views_6) == OutputLayout::UNKNOWN);
    assert(DetectOutputLayout(views_9) == OutputLayout::UNKNOWN);
    assert(PostprocessYolov8(views_6, meta, 0.25f, 0.45f).empty());
    assert(PostprocessYolov8(views_9, meta, 0.25f, 0.45f).empty());

    // 2. NaN / Inf outputs in RAW_1_TENSOR must never enter std::sort or poison valid boxes.
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    constexpr int kAnchors = 100;
    std::vector<float> raw(84 * kAnchors, 0.0f);
    auto set_raw = [&](int a, float cx, float cy, float w, float h, int cls, float score) {
        raw[0 * kAnchors + a] = cx;
        raw[1 * kAnchors + a] = cy;
        raw[2 * kAnchors + a] = w;
        raw[3 * kAnchors + a] = h;
        raw[(4 + cls) * kAnchors + a] = score;
    };
    set_raw(0, 0.5f, 0.5f, 0.2f, 0.2f, 0, kNan);
    set_raw(1, 0.5f, 0.5f, 0.2f, 0.2f, 1, kInf);
    set_raw(2, kNan, 0.5f, 0.2f, 0.2f, 2, 0.95f);
    set_raw(3, kInf, 0.5f, 0.2f, 0.2f, 3, 0.94f);
    set_raw(4, 0.3f, 0.3f, 0.2f, 0.2f, 4, 0.70f);
    set_raw(5, 0.7f, 0.7f, 0.2f, 0.2f, 5, 0.85f);

    OutputTensorView raw_view{};
    raw_view.data = raw.data();
    raw_view.is_int8 = false;
    raw_view.n_dims = 3;
    raw_view.dims[0] = 1;
    raw_view.dims[1] = 84;
    raw_view.dims[2] = kAnchors;

    const auto raw_dets = PostprocessYolov8({raw_view}, meta, 0.25f, 0.45f);
    assert(raw_dets.size() == 2);
    assert(raw_dets[0].class_id == 5 && Near(raw_dets[0].score, 0.85f, 1e-4f));
    assert(raw_dets[1].class_id == 4 && Near(raw_dets[1].score, 0.70f, 1e-4f));
    assert(Near(raw_dets[0].left, 0.6f, 1e-3f) && Near(raw_dets[0].right, 0.8f, 1e-3f));

    // 3. NaN / Inf in DFL_6_TENSOR scores and box logits must be skipped safely.
    std::vector<std::vector<float>> dfl_boxes(3);
    std::vector<std::vector<float>> dfl_clss(3);
    std::vector<OutputTensorView> dfl_views;
    for (int b = 0; b < 3; ++b) {
        const int g = kGrids[b];
        const size_t gl = static_cast<size_t>(g) * g;
        dfl_boxes[b].assign(64 * gl, 0.0f);
        dfl_clss[b].assign(80 * gl, 0.0f);
        dfl_views.push_back(Make4DView(dfl_boxes[b].data(), false, 0, 1.0f, 64, g, g));
        dfl_views.push_back(Make4DView(dfl_clss[b].data(), false, 0, 1.0f, 80, g, g));
    }
    {
        const int g = 20;
        const size_t gl = static_cast<size_t>(g) * g;
        const int bins[4] = {2, 2, 2, 2};
        SetDflPeakFp32(dfl_boxes[2], g, g, 5, 5, bins);
        dfl_clss[2][1 * gl + 5 * g + 5] = kInf;
        dfl_clss[2][2 * gl + 5 * g + 5] = kNan;
        dfl_clss[2][3 * gl + 5 * g + 5] = 0.80f;

        SetDflPeakFp32(dfl_boxes[2], g, g, 12, 12, bins);
        dfl_boxes[2][0 * gl + 12 * g + 12] = kNan;
        dfl_clss[2][4 * gl + 12 * g + 12] = 0.90f;
    }
    const auto dfl_dets = PostprocessYolov8(dfl_views, meta, 0.25f, 0.45f);
    assert(dfl_dets.size() == 1);
    assert(dfl_dets[0].class_id == 3 && Near(dfl_dets[0].score, 0.80f, 1e-4f));

    // 4. Non-finite thresholds or meta.scale must return empty.
    assert(PostprocessYolov8({raw_view}, meta, kNan, 0.45f).empty());
    LetterboxMeta bad_meta = meta;
    bad_meta.scale = kNan;
    assert(PostprocessYolov8({raw_view}, bad_meta, 0.25f, 0.45f).empty());

    std::cout << "[PASS] TestRejectDflLenOneAndNonFiniteSafety\n";
}

}  // namespace

int main() {
    TestLayoutA_NineTensorInt8();
    TestLayoutB_SixTensorFp32AndLogits();
    TestLayoutC_SingleTensorRaw();
    TestLayoutC_NormalizedUltralyticsInt8();
    TestRejectDflLenOneAndNonFiniteSafety();
    std::cout << "All yolo_postprocess host unit tests passed.\n";
    return 0;
}
