#include "yolo_postprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace rknnyolo {
namespace {

constexpr int kMaxDflBins = 32;

inline float Sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float ReadTensorVal(const OutputTensorView& view, size_t index) {
    if (view.is_int8) {
        const auto* ptr = static_cast<const int8_t*>(view.data);
        return (static_cast<float>(ptr[index]) - static_cast<float>(view.zp)) * view.scale;
    }
    const auto* ptr = static_cast<const float*>(view.data);
    return ptr[index];
}

inline int8_t QuantizeFloorInt8(float value, int32_t zp, float scale) {
    if (scale <= 0.0f) return -128;
    const float q = value / scale + static_cast<float>(zp);
    if (q <= -128.0f) return -128;
    if (q >= 127.0f) return 127;
    return static_cast<int8_t>(std::floor(q));
}

float ComputeRawConfThreshold(float conf_threshold, bool needs_sigmoid) {
    if (!needs_sigmoid) return conf_threshold;
    const float clamped = std::clamp(conf_threshold, 1e-6f, 1.0f - 1e-6f);
    return std::log(clamped / (1.0f - clamped));
}

bool SampleNeedsSigmoid(const OutputTensorView& view,
                        int num_classes,
                        size_t num_positions,
                        bool channels_first,
                        int channel_offset) {
    if (view.data == nullptr || num_classes <= 0 || num_positions == 0) return false;
    if (view.is_int8) {
        const float min_rep = (-128.0f - static_cast<float>(view.zp)) * view.scale;
        const float max_rep = (127.0f - static_cast<float>(view.zp)) * view.scale;
        if (min_rep >= -0.1f && max_rep <= 1.1f) {
            return false;
        }
    }

    const size_t pos_step = std::max<size_t>(1, num_positions / 64);
    const size_t row_stride = static_cast<size_t>(channel_offset + num_classes);
    for (int c = 0; c < num_classes; ++c) {
        const size_t ch = static_cast<size_t>(channel_offset + c);
        for (size_t p = 0; p < num_positions; p += pos_step) {
            const size_t idx = channels_first ? (ch * num_positions + p) : (p * row_stride + ch);
            const float v = ReadTensorVal(view, idx);
            if (std::isfinite(v) && (v < -0.1f || v > 1.1f)) {
                return true;
            }
        }
    }
    return false;
}

bool IsValidDflBranch(const OutputTensorView& box_t, const OutputTensorView& cls_t) {
    if (box_t.n_dims != 4 || cls_t.n_dims != 4) return false;
    if (box_t.dims[0] != 1 || cls_t.dims[0] != 1) return false;
    if (box_t.dims[1] < 8 || (box_t.dims[1] % 4) != 0) return false;
    if ((box_t.dims[1] / 4) > kMaxDflBins) return false;
    if (cls_t.dims[1] <= 0) return false;
    if (box_t.dims[2] <= 0 || box_t.dims[3] <= 0) return false;
    if (box_t.dims[2] != cls_t.dims[2] || box_t.dims[3] != cls_t.dims[3]) return false;
    return true;
}

bool ParseRawLayout(const OutputTensorView& t,
                    int* num_classes,
                    int* num_anchors,
                    bool* channels_first) {
    int d0 = 0;
    int d1 = 0;
    if (t.n_dims == 3 && t.dims[0] == 1) {
        d0 = t.dims[1];
        d1 = t.dims[2];
    } else if (t.n_dims == 2) {
        d0 = t.dims[0];
        d1 = t.dims[1];
    } else if (t.n_dims == 4 && t.dims[0] == 1 && t.dims[3] == 1) {
        d0 = t.dims[1];
        d1 = t.dims[2];
    } else {
        return false;
    }

    if (d0 <= 4 || d1 <= 4) return false;
    if (d0 < d1) {
        *num_classes = d0 - 4;
        *num_anchors = d1;
        *channels_first = true;
    } else {
        *num_classes = d1 - 4;
        *num_anchors = d0;
        *channels_first = false;
    }
    return true;
}

bool MapLetterboxBoxToNormalized(float x1,
                                 float y1,
                                 float x2,
                                 float y2,
                                 const LetterboxMeta& meta,
                                 DetectionBox* out) {
    if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) || !std::isfinite(y2) ||
        !std::isfinite(meta.scale) || meta.scale <= 0.0f || meta.src_w <= 0 || meta.src_h <= 0) {
        return false;
    }

    const float src_x1 = (x1 - static_cast<float>(meta.pad_x)) / meta.scale;
    const float src_y1 = (y1 - static_cast<float>(meta.pad_y)) / meta.scale;
    const float src_x2 = (x2 - static_cast<float>(meta.pad_x)) / meta.scale;
    const float src_y2 = (y2 - static_cast<float>(meta.pad_y)) / meta.scale;

    if (!std::isfinite(src_x1) || !std::isfinite(src_y1) ||
        !std::isfinite(src_x2) || !std::isfinite(src_y2)) {
        return false;
    }

    const float left = std::clamp(src_x1 / static_cast<float>(meta.src_w), 0.0f, 1.0f);
    const float top = std::clamp(src_y1 / static_cast<float>(meta.src_h), 0.0f, 1.0f);
    const float right = std::clamp(src_x2 / static_cast<float>(meta.src_w), 0.0f, 1.0f);
    const float bottom = std::clamp(src_y2 / static_cast<float>(meta.src_h), 0.0f, 1.0f);

    if (right <= left || bottom <= top) {
        return false;
    }

    out->left = left;
    out->top = top;
    out->right = right;
    out->bottom = bottom;
    return true;
}

bool DecodeDflDistances(const OutputTensorView& box_t,
                        int dfl_len,
                        size_t grid_len,
                        size_t offset,
                        std::array<float, 4>* dist_out) {
    float exp_vals[kMaxDflBins];
    for (int side = 0; side < 4; ++side) {
        const size_t base = static_cast<size_t>(side * dfl_len) * grid_len + offset;
        float max_v = -std::numeric_limits<float>::infinity();
        for (int b = 0; b < dfl_len; ++b) {
            const float v = ReadTensorVal(box_t, base + static_cast<size_t>(b) * grid_len);
            if (!std::isfinite(v)) return false;
            if (v > max_v) max_v = v;
        }
        float exp_sum = 0.0f;
        for (int b = 0; b < dfl_len; ++b) {
            const float v = ReadTensorVal(box_t, base + static_cast<size_t>(b) * grid_len);
            const float e = std::exp(v - max_v);
            exp_vals[b] = e;
            exp_sum += e;
        }
        if (!(exp_sum > 0.0f) || !std::isfinite(exp_sum)) {
            return false;
        }
        float expected = 0.0f;
        for (int b = 0; b < dfl_len; ++b) {
            expected += static_cast<float>(b) * exp_vals[b];
        }
        expected /= exp_sum;
        if (!std::isfinite(expected)) {
            return false;
        }
        (*dist_out)[side] = expected;
    }
    return true;
}

void DecodeDflBranch(const OutputTensorView& box_t,
                     const OutputTensorView& cls_t,
                     const OutputTensorView* sum_t,
                     const LetterboxMeta& meta,
                     float conf_threshold,
                     std::vector<DetectionBox>* candidates) {
    if (box_t.data == nullptr || cls_t.data == nullptr) return;

    const int dfl_len = box_t.dims[1] / 4;
    const int num_classes = cls_t.dims[1];
    const int grid_h = cls_t.dims[2];
    const int grid_w = cls_t.dims[3];
    const size_t grid_len = static_cast<size_t>(grid_h) * grid_w;

    const bool needs_sigmoid = SampleNeedsSigmoid(cls_t, num_classes, grid_len, true, 0);
    const float stride_x = static_cast<float>(meta.dst_w) / static_cast<float>(grid_w);
    const float stride_y = static_cast<float>(meta.dst_h) / static_cast<float>(grid_h);

    const bool use_sum_skip =
        (sum_t != nullptr && sum_t->data != nullptr && !needs_sigmoid);
    const int8_t sum_q_thresh =
        (use_sum_skip && sum_t->is_int8)
            ? QuantizeFloorInt8(conf_threshold, sum_t->zp, sum_t->scale)
            : -128;

    const float raw_conf_thresh = ComputeRawConfThreshold(conf_threshold, needs_sigmoid);
    const bool cls_fast_i8 = cls_t.is_int8;
    const int8_t cls_q_thresh =
        cls_fast_i8 ? QuantizeFloorInt8(raw_conf_thresh, cls_t.zp, cls_t.scale) : -128;
    const auto* cls_i8 = cls_fast_i8 ? static_cast<const int8_t*>(cls_t.data) : nullptr;
    const auto* cls_f32 = cls_fast_i8 ? nullptr : static_cast<const float*>(cls_t.data);

    for (int gy = 0; gy < grid_h; ++gy) {
        for (int gx = 0; gx < grid_w; ++gx) {
            const size_t offset = static_cast<size_t>(gy) * grid_w + gx;

            if (use_sum_skip) {
                if (sum_t->is_int8) {
                    const auto* sum_i8 = static_cast<const int8_t*>(sum_t->data);
                    if (sum_i8[offset] < sum_q_thresh) {
                        continue;
                    }
                } else {
                    const auto* sum_f32 = static_cast<const float*>(sum_t->data);
                    const float sum_v = sum_f32[offset];
                    if (!std::isfinite(sum_v) || sum_v < conf_threshold) {
                        continue;
                    }
                }
            }

            int best_cls = -1;
            float best_raw = -std::numeric_limits<float>::infinity();

            if (cls_fast_i8) {
                int8_t best_q = cls_q_thresh;
                for (int c = 0; c < num_classes; ++c) {
                    const int8_t q = cls_i8[static_cast<size_t>(c) * grid_len + offset];
                    if (q >= best_q && (best_cls < 0 || q > best_q)) {
                        best_q = q;
                        best_cls = c;
                    }
                }
                if (best_cls < 0) continue;
                best_raw = (static_cast<float>(best_q) - static_cast<float>(cls_t.zp)) * cls_t.scale;
            } else {
                for (int c = 0; c < num_classes; ++c) {
                    const float v = cls_f32[static_cast<size_t>(c) * grid_len + offset];
                    if (std::isfinite(v) && v >= raw_conf_thresh && v > best_raw) {
                        best_raw = v;
                        best_cls = c;
                    }
                }
                if (best_cls < 0) continue;
            }

            const float score = needs_sigmoid ? Sigmoid(best_raw) : best_raw;
            if (!std::isfinite(score) || score < conf_threshold) continue;

            std::array<float, 4> dist{};
            if (!DecodeDflDistances(box_t, dfl_len, grid_len, offset, &dist)) {
                continue;
            }

            const float x1 = (static_cast<float>(gx) + 0.5f - dist[0]) * stride_x;
            const float y1 = (static_cast<float>(gy) + 0.5f - dist[1]) * stride_y;
            const float x2 = (static_cast<float>(gx) + 0.5f + dist[2]) * stride_x;
            const float y2 = (static_cast<float>(gy) + 0.5f + dist[3]) * stride_y;

            DetectionBox box{};
            if (MapLetterboxBoxToNormalized(x1, y1, x2, y2, meta, &box)) {
                box.score = score;
                box.class_id = best_cls;
                candidates->push_back(box);
            }
        }
    }
}

template <typename T, typename EmitFn>
void ScanPlanarArgmax(const T* base,
                      int num_classes,
                      int num_anchors,
                      T thresh,
                      EmitFn&& emit) {
    std::vector<int> best_cls(static_cast<size_t>(num_anchors), -1);
    std::vector<T> best_val(static_cast<size_t>(num_anchors), thresh);
    std::vector<int> active_anchors;
    active_anchors.reserve(128);

    for (int c = 0; c < num_classes; ++c) {
        const T* row = base + static_cast<size_t>(4 + c) * num_anchors;
        for (int a = 0; a < num_anchors; ++a) {
            const T v = row[a];
            if constexpr (std::is_floating_point_v<T>) {
                if (!std::isfinite(v)) continue;
            }
            if (v >= thresh) {
                if (best_cls[a] < 0) {
                    best_cls[a] = c;
                    best_val[a] = v;
                    active_anchors.push_back(a);
                } else if (v > best_val[a]) {
                    best_cls[a] = c;
                    best_val[a] = v;
                }
            }
        }
    }
    for (int a : active_anchors) {
        emit(a, best_cls[a], best_val[a]);
    }
}

template <typename T, typename EmitFn>
void ScanRowArgmax(const T* base,
                   int num_classes,
                   int num_anchors,
                   T thresh,
                   EmitFn&& emit) {
    const int stride = 4 + num_classes;
    for (int a = 0; a < num_anchors; ++a) {
        const T* row = base + static_cast<size_t>(a) * stride + 4;
        int best_c = -1;
        T best_val = thresh;
        for (int c = 0; c < num_classes; ++c) {
            const T v = row[c];
            if constexpr (std::is_floating_point_v<T>) {
                if (!std::isfinite(v)) continue;
            }
            if (v >= thresh && (best_c < 0 || v > best_val)) {
                best_val = v;
                best_c = c;
            }
        }
        if (best_c >= 0) {
            emit(a, best_c, best_val);
        }
    }
}

void DecodeRawSingleTensor(const OutputTensorView& t,
                           const LetterboxMeta& meta,
                           float conf_threshold,
                           std::vector<DetectionBox>* candidates) {
    if (t.data == nullptr) return;

    int num_classes = 0;
    int num_anchors = 0;
    bool channels_first = true;
    if (!ParseRawLayout(t, &num_classes, &num_anchors, &channels_first)) {
        return;
    }

    const bool needs_sigmoid =
        SampleNeedsSigmoid(t, num_classes, static_cast<size_t>(num_anchors), channels_first, 4);
    const float raw_conf_thresh = ComputeRawConfThreshold(conf_threshold, needs_sigmoid);

    struct RawHit {
        int anchor;
        int class_id;
        float score;
        float cx;
        float cy;
        float w;
        float h;
    };

    std::vector<RawHit> hits;
    hits.reserve(64);

    auto append_hit = [&](int anchor, int class_id, float raw_val) {
        if (!std::isfinite(raw_val)) return;
        const float score = needs_sigmoid ? Sigmoid(raw_val) : raw_val;
        if (!std::isfinite(score) || score < conf_threshold) return;
        const int stride = 4 + num_classes;
        auto read_box_field = [&](int ch) -> float {
            const size_t idx = channels_first
                                   ? (static_cast<size_t>(ch) * num_anchors + anchor)
                                   : (static_cast<size_t>(anchor) * stride + ch);
            return ReadTensorVal(t, idx);
        };
        const float cx = read_box_field(0);
        const float cy = read_box_field(1);
        const float bw = read_box_field(2);
        const float bh = read_box_field(3);
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(bw) || !std::isfinite(bh)) {
            return;
        }
        hits.push_back(RawHit{anchor, class_id, score, cx, cy, bw, bh});
    };

    auto emit_i8 = [&](int anchor, int cls_id, int8_t q) {
        const float raw_v = (static_cast<float>(q) - static_cast<float>(t.zp)) * t.scale;
        append_hit(anchor, cls_id, raw_v);
    };

    if (t.is_int8) {
        const int8_t q_thresh = QuantizeFloorInt8(raw_conf_thresh, t.zp, t.scale);
        const auto* base = static_cast<const int8_t*>(t.data);
        if (channels_first) {
            ScanPlanarArgmax(base, num_classes, num_anchors, q_thresh, emit_i8);
        } else {
            ScanRowArgmax(base, num_classes, num_anchors, q_thresh, emit_i8);
        }
    } else {
        const auto* base = static_cast<const float*>(t.data);
        if (channels_first) {
            ScanPlanarArgmax(base, num_classes, num_anchors, raw_conf_thresh, append_hit);
        } else {
            ScanRowArgmax(base, num_classes, num_anchors, raw_conf_thresh, append_hit);
        }
    }

    if (hits.empty()) return;

    // Ultralytics RKNN single-tensor exports emit normalized [0, 1] cx/cy/w/h,
    // whereas ONNX pixel-space exports emit [0, dst_w] coordinates.
    float max_coord = 0.0f;
    for (const auto& h : hits) {
        max_coord = std::max(max_coord, std::max(std::max(h.cx, h.cy), std::max(h.w, h.h)));
    }
    const bool normalized_boxes = (max_coord <= 2.0f);
    const float sx = normalized_boxes ? static_cast<float>(meta.dst_w) : 1.0f;
    const float sy = normalized_boxes ? static_cast<float>(meta.dst_h) : 1.0f;

    for (const auto& h : hits) {
        const float cx = h.cx * sx;
        const float cy = h.cy * sy;
        const float w = h.w * sx;
        const float ht = h.h * sy;
        DetectionBox box{};
        if (MapLetterboxBoxToNormalized(cx - 0.5f * w,
                                        cy - 0.5f * ht,
                                        cx + 0.5f * w,
                                        cy + 0.5f * ht,
                                        meta,
                                        &box)) {
            box.score = h.score;
            box.class_id = h.class_id;
            candidates->push_back(box);
        }
    }
}

float ComputeIoU(const DetectionBox& a, const DetectionBox& b) {
    const float ix1 = std::max(a.left, b.left);
    const float iy1 = std::max(a.top, b.top);
    const float ix2 = std::min(a.right, b.right);
    const float iy2 = std::min(a.bottom, b.bottom);

    const float iw = std::max(0.0f, ix2 - ix1);
    const float ih = std::max(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    if (inter <= 0.0f) return 0.0f;

    const float area_a = std::max(0.0f, a.right - a.left) * std::max(0.0f, a.bottom - a.top);
    const float area_b = std::max(0.0f, b.right - b.left) * std::max(0.0f, b.bottom - b.top);
    const float denom = area_a + area_b - inter;
    return denom > 0.0f ? (inter / denom) : 0.0f;
}

}  // namespace

OutputLayout DetectOutputLayout(const std::vector<OutputTensorView>& outputs) {
    if (outputs.size() == 9) {
        bool valid = true;
        for (int b = 0; b < 3; ++b) {
            const auto& box_t = outputs[b * 3 + 0];
            const auto& cls_t = outputs[b * 3 + 1];
            const auto& sum_t = outputs[b * 3 + 2];
            if (!IsValidDflBranch(box_t, cls_t) || sum_t.n_dims != 4 ||
                sum_t.dims[0] != 1 || sum_t.dims[1] != 1 ||
                sum_t.dims[2] != cls_t.dims[2] || sum_t.dims[3] != cls_t.dims[3]) {
                valid = false;
                break;
            }
        }
        if (valid) return OutputLayout::RKNN_ZOO_9_TENSOR;
    }

    if (outputs.size() == 6) {
        bool valid = true;
        for (int b = 0; b < 3; ++b) {
            if (!IsValidDflBranch(outputs[b * 2 + 0], outputs[b * 2 + 1])) {
                valid = false;
                break;
            }
        }
        if (valid) return OutputLayout::DFL_6_TENSOR;
    }

    if (outputs.size() == 1) {
        int num_classes = 0;
        int num_anchors = 0;
        bool channels_first = true;
        if (ParseRawLayout(outputs[0], &num_classes, &num_anchors, &channels_first)) {
            return OutputLayout::RAW_1_TENSOR;
        }
    }

    return OutputLayout::UNKNOWN;
}

std::vector<DetectionBox> PostprocessYolov8(const std::vector<OutputTensorView>& outputs,
                                            const LetterboxMeta& meta,
                                            float conf_threshold,
                                            float nms_threshold,
                                            int max_detections) {
    std::vector<DetectionBox> results;
    if (outputs.empty() || max_detections <= 0 || meta.src_w <= 0 || meta.src_h <= 0 ||
        meta.dst_w <= 0 || meta.dst_h <= 0 || !std::isfinite(meta.scale) || meta.scale <= 0.0f ||
        !std::isfinite(conf_threshold) || !std::isfinite(nms_threshold)) {
        return results;
    }

    const float clamped_conf = std::clamp(conf_threshold, 0.0f, 1.0f);
    const float clamped_nms = std::clamp(nms_threshold, 0.0f, 1.0f);
    const OutputLayout layout = DetectOutputLayout(outputs);

    std::vector<DetectionBox> candidates;
    candidates.reserve(128);

    if (layout == OutputLayout::RKNN_ZOO_9_TENSOR) {
        for (int b = 0; b < 3; ++b) {
            DecodeDflBranch(
                outputs[b * 3 + 0], outputs[b * 3 + 1], &outputs[b * 3 + 2], meta, clamped_conf, &candidates);
        }
    } else if (layout == OutputLayout::DFL_6_TENSOR) {
        for (int b = 0; b < 3; ++b) {
            DecodeDflBranch(
                outputs[b * 2 + 0], outputs[b * 2 + 1], nullptr, meta, clamped_conf, &candidates);
        }
    } else if (layout == OutputLayout::RAW_1_TENSOR) {
        DecodeRawSingleTensor(outputs[0], meta, clamped_conf, &candidates);
    } else {
        return results;
    }

    std::sort(candidates.begin(),
              candidates.end(),
              [](const DetectionBox& a, const DetectionBox& b) { return a.score > b.score; });

    std::vector<uint8_t> suppressed(candidates.size(), 0);
    results.reserve(std::min<size_t>(candidates.size(), static_cast<size_t>(max_detections)));

    for (size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) continue;
        results.push_back(candidates[i]);
        if (static_cast<int>(results.size()) >= max_detections) break;

        for (size_t j = i + 1; j < candidates.size(); ++j) {
            if (suppressed[j]) continue;
            if (candidates[j].class_id != candidates[i].class_id) continue;
            if (ComputeIoU(candidates[i], candidates[j]) > clamped_nms) {
                suppressed[j] = 1;
            }
        }
    }

    return results;
}

}  // namespace rknnyolo
