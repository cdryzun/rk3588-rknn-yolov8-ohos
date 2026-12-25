#include "ocr_postprocess.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <queue>

namespace rknn_yolo {

namespace {

inline float Clamp01(float v) {
    return std::max(0.0f, std::min(1.0f, v));
}

inline uint8_t ClampByte(int v) {
    return static_cast<uint8_t>(std::max(0, std::min(255, v)));
}

float ComputeBoxIoU(const OcrDetBox& a, const OcrDetBox& b) {
    const float il = std::max(a.left, b.left);
    const float it = std::max(a.top, b.top);
    const float ir = std::min(a.right, b.right);
    const float ib = std::min(a.bottom, b.bottom);
    const float iw = std::max(0.0f, ir - il);
    const float ih = std::max(0.0f, ib - it);
    const float inter = iw * ih;
    if (inter <= 0.0f) {
        return 0.0f;
    }
    const float area_a = std::max(0.0f, a.right - a.left) * std::max(0.0f, a.bottom - a.top);
    const float area_b = std::max(0.0f, b.right - b.left) * std::max(0.0f, b.bottom - b.top);
    const float denom = area_a + area_b - inter;
    return denom > 0.0f ? (inter / denom) : 0.0f;
}

std::string TrimAsciiSpaces(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n')) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n')) {
        --end;
    }
    return s.substr(start, end - start);
}

}  // namespace

bool LoadOcrDictionary(const std::string& dict_path, std::vector<std::string>& out_dict) {
    std::ifstream ifs(dict_path, std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }
    out_dict.clear();
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        out_dict.push_back(line);
    }
    return !out_dict.empty();
}

std::vector<OcrDetBox> ExtractDbTextBoxes(
    const float* prob_map,
    int map_w,
    int map_h,
    float bin_thresh,
    float box_thresh,
    float unclip_ratio,
    int max_boxes) {
    std::vector<OcrDetBox> results;
    if (!prob_map || map_w <= 0 || map_h <= 0 || max_boxes <= 0) {
        return results;
    }

    const int total = map_w * map_h;
    std::vector<uint8_t> visited(static_cast<size_t>(total), 0);
    std::queue<int> bfs;
    std::vector<OcrDetBox> candidates;

    const int dx[4] = {1, -1, 0, 0};
    const int dy[4] = {0, 0, 1, -1};

    for (int y = 0; y < map_h; ++y) {
        const int row_off = y * map_w;
        for (int x = 0; x < map_w; ++x) {
            const int idx = row_off + x;
            if (visited[idx] || prob_map[idx] < bin_thresh) {
                continue;
            }
            visited[idx] = 1;
            bfs.push(idx);

            int min_x = x;
            int max_x = x;
            int min_y = y;
            int max_y = y;
            int count = 0;
            double prob_sum = 0.0;

            while (!bfs.empty()) {
                const int cur = bfs.front();
                bfs.pop();
                const int cx = cur % map_w;
                const int cy = cur / map_w;
                ++count;
                prob_sum += static_cast<double>(prob_map[cur]);
                if (cx < min_x) min_x = cx;
                if (cx > max_x) max_x = cx;
                if (cy < min_y) min_y = cy;
                if (cy > max_y) max_y = cy;

                for (int d = 0; d < 4; ++d) {
                    const int nx = cx + dx[d];
                    const int ny = cy + dy[d];
                    if (nx < 0 || nx >= map_w || ny < 0 || ny >= map_h) {
                        continue;
                    }
                    const int nidx = ny * map_w + nx;
                    if (!visited[nidx] && prob_map[nidx] >= bin_thresh) {
                        visited[nidx] = 1;
                        bfs.push(nidx);
                    }
                }
            }

            const float bw = static_cast<float>(max_x - min_x + 1);
            const float bh = static_cast<float>(max_y - min_y + 1);
            if (bw < 6.0f || bh < 4.0f || count < 14) {
                continue;
            }
            const float mean_score = static_cast<float>(prob_sum / static_cast<double>(count));
            if (mean_score < box_thresh) {
                continue;
            }

            // DBNet Vatti-equivalent unclip distance: d = area * unclip_ratio / perimeter
            const float area = bw * bh;
            const float perimeter = 2.0f * (bw + bh);
            const float pad = perimeter > 0.0f ? (area * unclip_ratio / perimeter) : 0.0f;
            const float pad_x = std::min(std::max(pad * 1.15f, bh * 0.70f), bw * 0.75f);
            const float pad_y = std::min(pad * 0.90f, bh * 0.65f);

            OcrDetBox box;
            box.left = Clamp01((static_cast<float>(min_x) - pad_x) / static_cast<float>(map_w));
            box.top = Clamp01((static_cast<float>(min_y) - pad_y) / static_cast<float>(map_h));
            box.right = Clamp01((static_cast<float>(max_x + 1) + pad_x) / static_cast<float>(map_w));
            box.bottom = Clamp01((static_cast<float>(max_y + 1) + pad_y) / static_cast<float>(map_h));
            box.score = mean_score;
            if ((box.right - box.left) > 0.01f && (box.bottom - box.top) > 0.008f) {
                candidates.push_back(box);
            }
        }
    }

    // Sort by confidence descending and deduplicate overlapping boxes
    std::sort(candidates.begin(), candidates.end(), [](const OcrDetBox& a, const OcrDetBox& b) {
        return a.score > b.score;
    });

    for (const auto& cand : candidates) {
        bool suppressed = false;
        for (const auto& kept : results) {
            if (ComputeBoxIoU(cand, kept) > 0.65f) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            results.push_back(cand);
            if (static_cast<int>(results.size()) >= max_boxes) {
                break;
            }
        }
    }

    // Reading order (top-to-bottom, left-to-right) for clean UI presentation
    std::sort(results.begin(), results.end(), [](const OcrDetBox& a, const OcrDetBox& b) {
        if (std::fabs(a.top - b.top) > 0.04f) {
            return a.top < b.top;
        }
        return a.left < b.left;
    });
    return results;
}

void ResizeRgbBilinear(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    uint8_t* dst_rgb,
    int dst_w,
    int dst_h) {
    if (!src_rgb || !dst_rgb || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return;
    }
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);

    for (int y = 0; y < dst_h; ++y) {
        float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        sy = std::max(0.0f, std::min(static_cast<float>(src_h - 1), sy));
        const int y0 = static_cast<int>(sy);
        const int y1 = std::min(src_h - 1, y0 + 1);
        const float fy = sy - static_cast<float>(y0);
        const float iy = 1.0f - fy;

        const uint8_t* row0 = src_rgb + static_cast<size_t>(y0) * static_cast<size_t>(src_w) * 3;
        const uint8_t* row1 = src_rgb + static_cast<size_t>(y1) * static_cast<size_t>(src_w) * 3;
        uint8_t* dst_row = dst_rgb + static_cast<size_t>(y) * static_cast<size_t>(dst_w) * 3;

        for (int x = 0; x < dst_w; ++x) {
            float sx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            sx = std::max(0.0f, std::min(static_cast<float>(src_w - 1), sx));
            const int x0 = static_cast<int>(sx);
            const int x1 = std::min(src_w - 1, x0 + 1);
            const float fx = sx - static_cast<float>(x0);
            const float ix = 1.0f - fx;

            const float w00 = ix * iy;
            const float w01 = fx * iy;
            const float w10 = ix * fy;
            const float w11 = fx * fy;

            const uint8_t* p00 = row0 + x0 * 3;
            const uint8_t* p01 = row0 + x1 * 3;
            const uint8_t* p10 = row1 + x0 * 3;
            const uint8_t* p11 = row1 + x1 * 3;

            dst_row[x * 3 + 0] = static_cast<uint8_t>(
                std::lround(p00[0] * w00 + p01[0] * w01 + p10[0] * w10 + p11[0] * w11));
            dst_row[x * 3 + 1] = static_cast<uint8_t>(
                std::lround(p00[1] * w00 + p01[1] * w01 + p10[1] * w10 + p11[1] * w11));
            dst_row[x * 3 + 2] = static_cast<uint8_t>(
                std::lround(p00[2] * w00 + p01[2] * w01 + p10[2] * w10 + p11[2] * w11));
        }
    }
}

void CropAndResizeForOcrRec(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    const OcrDetBox& box,
    uint8_t* dst_rgb,
    int dst_w,
    int dst_h) {
    if (!src_rgb || !dst_rgb || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return;
    }
    std::memset(dst_rgb, 0, static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3);

    const int x0 = std::max(0, std::min(src_w - 1, static_cast<int>(std::floor(box.left * src_w))));
    const int y0 = std::max(0, std::min(src_h - 1, static_cast<int>(std::floor(box.top * src_h))));
    const int x1 = std::max(x0 + 1, std::min(src_w, static_cast<int>(std::ceil(box.right * src_w))));
    const int y1 = std::max(y0 + 1, std::min(src_h, static_cast<int>(std::ceil(box.bottom * src_h))));
    const int crop_w = x1 - x0;
    const int crop_h = y1 - y0;
    if (crop_w <= 0 || crop_h <= 0) {
        return;
    }

    const float aspect = static_cast<float>(crop_w) / static_cast<float>(crop_h);
    const int resized_w = std::max(1, std::min(dst_w, static_cast<int>(std::ceil(aspect * static_cast<float>(dst_h)))));

    const float scale_x = static_cast<float>(crop_w) / static_cast<float>(resized_w);
    const float scale_y = static_cast<float>(crop_h) / static_cast<float>(dst_h);

    for (int y = 0; y < dst_h; ++y) {
        float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        sy = std::max(0.0f, std::min(static_cast<float>(crop_h - 1), sy));
        const int sy0 = y0 + static_cast<int>(sy);
        const int sy1 = std::min(y1 - 1, sy0 + 1);
        const float fy = sy - std::floor(sy);
        const float iy = 1.0f - fy;

        const uint8_t* row0 = src_rgb + static_cast<size_t>(sy0) * static_cast<size_t>(src_w) * 3;
        const uint8_t* row1 = src_rgb + static_cast<size_t>(sy1) * static_cast<size_t>(src_w) * 3;
        uint8_t* dst_row = dst_rgb + static_cast<size_t>(y) * static_cast<size_t>(dst_w) * 3;

        for (int x = 0; x < resized_w; ++x) {
            float sx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            sx = std::max(0.0f, std::min(static_cast<float>(crop_w - 1), sx));
            const int sx0 = x0 + static_cast<int>(sx);
            const int sx1 = std::min(x1 - 1, sx0 + 1);
            const float fx = sx - std::floor(sx);
            const float ix = 1.0f - fx;

            const float w00 = ix * iy;
            const float w01 = fx * iy;
            const float w10 = ix * fy;
            const float w11 = fx * fy;

            const uint8_t* p00 = row0 + sx0 * 3;
            const uint8_t* p01 = row0 + sx1 * 3;
            const uint8_t* p10 = row1 + sx0 * 3;
            const uint8_t* p11 = row1 + sx1 * 3;

            dst_row[x * 3 + 0] = static_cast<uint8_t>(
                std::lround(p00[0] * w00 + p01[0] * w01 + p10[0] * w10 + p11[0] * w11));
            dst_row[x * 3 + 1] = static_cast<uint8_t>(
                std::lround(p00[1] * w00 + p01[1] * w01 + p10[1] * w10 + p11[1] * w11));
            dst_row[x * 3 + 2] = static_cast<uint8_t>(
                std::lround(p00[2] * w00 + p01[2] * w01 + p10[2] * w10 + p11[2] * w11));
        }
    }
}

std::string DecodeCtcGreedy(
    const float* probs,
    int seq_len,
    int num_classes,
    const std::vector<std::string>& dict,
    float& out_avg_score,
    bool apply_softmax) {
    out_avg_score = 0.0f;
    if (!probs || seq_len <= 0 || num_classes <= 1 || dict.empty()) {
        return "";
    }

    std::string text;
    double score_sum = 0.0;
    int char_count = 0;
    int prev_idx = 0;

    for (int t = 0; t < seq_len; ++t) {
        const float* row = probs + static_cast<size_t>(t) * static_cast<size_t>(num_classes);
        int best_idx = 0;
        float best_val = row[0];
        for (int c = 1; c < num_classes; ++c) {
            if (row[c] > best_val) {
                best_val = row[c];
                best_idx = c;
            }
        }
        if (best_idx > 0 && best_idx != prev_idx && best_idx < static_cast<int>(dict.size())) {
            text += dict[static_cast<size_t>(best_idx)];
            float conf = Clamp01(best_val);
            if (apply_softmax) {
                double exp_sum = 0.0;
                for (int c = 0; c < num_classes; ++c) {
                    exp_sum += std::exp(static_cast<double>(row[c]) - static_cast<double>(best_val));
                }
                conf = exp_sum > 0.0 ? Clamp01(static_cast<float>(1.0 / exp_sum)) : 0.0f;
            }
            score_sum += static_cast<double>(conf);
            ++char_count;
        }
        prev_idx = best_idx;
    }

    if (char_count > 0) {
        out_avg_score = static_cast<float>(score_sum / static_cast<double>(char_count));
    }
    return TrimAsciiSpaces(text);
}

std::vector<OcrTextResult> MergeAdjacentTextLines(const std::vector<OcrTextResult>& lines) {
    if (lines.size() <= 1) {
        return lines;
    }
    std::vector<OcrTextResult> sorted = lines;
    std::sort(sorted.begin(), sorted.end(), [](const OcrTextResult& a, const OcrTextResult& b) {
        const float cy_a = 0.5f * (a.top + a.bottom);
        const float cy_b = 0.5f * (b.top + b.bottom);
        if (std::fabs(cy_a - cy_b) > 0.015f) {
            return cy_a < cy_b;
        }
        return a.left < b.left;
    });

    std::vector<OcrTextResult> merged;
    std::vector<int> group_counts;
    for (const auto& cur : sorted) {
        const float cur_w = std::max(1e-4f, cur.right - cur.left);
        const float cur_h = std::max(1e-4f, cur.bottom - cur.top);
        int target_idx = -1;

        for (size_t i = 0; i < merged.size(); ++i) {
            const auto& grp = merged[i];
            const float grp_w = std::max(1e-4f, grp.right - grp.left);
            const float grp_h = std::max(1e-4f, grp.bottom - grp.top);
            const float line_h = grp_h / static_cast<float>(group_counts[i]);
            const float ref_h = std::max(cur_h, line_h);

            // Check horizontal overlap and vertical proximity (stacked lines of same block)
            const float x_overlap = std::min(grp.right, cur.right) - std::max(grp.left, cur.left);
            const float min_w = std::min(grp_w, cur_w);
            const float y_gap = cur.top - grp.bottom;
            const float height_ratio = std::max(cur_h, line_h) / std::max(1e-4f, std::min(cur_h, line_h));

            if (x_overlap >= 0.25f * min_w &&
                y_gap >= -0.60f * ref_h &&
                y_gap <= 0.85f * ref_h &&
                height_ratio <= 2.3f) {
                target_idx = static_cast<int>(i);
                break;
            }
        }

        if (target_idx >= 0) {
            auto& grp = merged[static_cast<size_t>(target_idx)];
            const int cnt = group_counts[static_cast<size_t>(target_idx)];
            grp.left = std::min(grp.left, cur.left);
            grp.top = std::min(grp.top, cur.top);
            grp.right = std::max(grp.right, cur.right);
            grp.bottom = std::max(grp.bottom, cur.bottom);
            grp.det_score = (grp.det_score * cnt + cur.det_score) / static_cast<float>(cnt + 1);
            grp.rec_score = (grp.rec_score * cnt + cur.rec_score) / static_cast<float>(cnt + 1);
            grp.text = grp.text + " " + cur.text;
            group_counts[static_cast<size_t>(target_idx)] = cnt + 1;
        } else {
            merged.push_back(cur);
            group_counts.push_back(1);
        }
    }
    return merged;
}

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
    int& out_h) {
    const int rot = ((rotation_deg % 360) + 360) % 360;
    const int stride = (row_stride >= src_w) ? row_stride : src_w;
    const uint8_t* y_plane = yuv_data;
    const uint8_t* uv_plane = yuv_data + static_cast<size_t>(stride) * static_cast<size_t>(src_h);

    out_w = (rot == 90 || rot == 270) ? src_h : src_w;
    out_h = (rot == 90 || rot == 270) ? src_w : src_h;
    out_rgb.resize(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 3);

    for (int sy = 0; sy < src_h; ++sy) {
        const uint8_t* y_row = y_plane + static_cast<size_t>(sy) * static_cast<size_t>(stride);
        const uint8_t* uv_row = uv_plane + static_cast<size_t>(sy / 2) * static_cast<size_t>(stride);
        for (int sx = 0; sx < src_w; ++sx) {
            const int y_val = static_cast<int>(y_row[sx]);
            const int uv_idx = (sx & ~1);
            const int u_raw = static_cast<int>(is_nv12 ? uv_row[uv_idx] : uv_row[uv_idx + 1]);
            const int v_raw = static_cast<int>(is_nv12 ? uv_row[uv_idx + 1] : uv_row[uv_idx]);

            const int c = y_val - 16;
            const int d = u_raw - 128;
            const int e = v_raw - 128;
            const uint8_t r = ClampByte((298 * c + 409 * e + 128) >> 8);
            const uint8_t g = ClampByte((298 * c - 100 * d - 208 * e + 128) >> 8);
            const uint8_t b = ClampByte((298 * c + 516 * d + 128) >> 8);

            int dx = sx;
            int dy = sy;
            if (rot == 90) {
                dx = src_h - 1 - sy;
                dy = sx;
            } else if (rot == 180) {
                dx = src_w - 1 - sx;
                dy = src_h - 1 - sy;
            } else if (rot == 270) {
                dx = sy;
                dy = src_w - 1 - sx;
            }
            if (mirror_horizontal) {
                dx = out_w - 1 - dx;
            }

            uint8_t* dst = out_rgb.data() + (static_cast<size_t>(dy) * static_cast<size_t>(out_w) + static_cast<size_t>(dx)) * 3;
            dst[0] = r;
            dst[1] = g;
            dst[2] = b;
        }
    }
}

}  // namespace rknn_yolo
