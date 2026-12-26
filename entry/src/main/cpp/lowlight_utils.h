#ifndef OPI5P_LOWLIGHT_UTILS_H_
#define OPI5P_LOWLIGHT_UTILS_H_

#include <algorithm>
#include <cstdint>
#include "rknn_contract.h"

namespace rknnyolo {

constexpr float kLowLightAutoOnThreshold = 45.0f;
constexpr float kLowLightAutoOffThreshold = 55.0f;

inline bool DecideLowLightActive(LowLightMode mode, float mean_luma, bool prev_active) {
    switch (mode) {
        case LowLightMode::OFF:
            return false;
        case LowLightMode::ON:
            return true;
        case LowLightMode::AUTO:
            return prev_active ? (mean_luma <= kLowLightAutoOffThreshold)
                               : (mean_luma < kLowLightAutoOnThreshold);
    }
    return false;
}

inline float ComputeActiveMeanLumaRgb(const uint8_t* rgb,
                                      int width,
                                      int height,
                                      const LetterboxMeta& meta) {
    if (rgb == nullptr || width <= 0 || height <= 0) {
        return 0.0f;
    }
    const int x0 = std::clamp(meta.pad_x, 0, width - 1);
    const int y0 = std::clamp(meta.pad_y, 0, height - 1);
    const int x1 = std::clamp(width - meta.pad_x, x0 + 1, width);
    const int y1 = std::clamp(height - meta.pad_y, y0 + 1, height);

    constexpr int kStep = 4;
    uint64_t luma_sum = 0;
    uint64_t count = 0;
    for (int y = y0; y < y1; y += kStep) {
        const uint8_t* row = rgb + static_cast<size_t>(y) * static_cast<size_t>(width) * 3U;
        for (int x = x0; x < x1; x += kStep) {
            const uint8_t* px = row + static_cast<size_t>(x) * 3U;
            // BT.601 integer approximation: (77*R + 150*G + 29*B) >> 8
            const uint32_t y_val = (77U * px[0] + 150U * px[1] + 29U * px[2]) >> 8;
            luma_sum += y_val;
            ++count;
        }
    }
    return count > 0 ? static_cast<float>(static_cast<double>(luma_sum) / static_cast<double>(count)) : 0.0f;
}

// Fast 2x2 box downsample for 640x640 -> 320x320 RGB NHWC illumination estimation.
inline void Downsample2xRgb(const uint8_t* src,
                            int src_w,
                            int src_h,
                            uint8_t* dst) {
    const int dst_w = src_w / 2;
    const int dst_h = src_h / 2;
    const size_t src_stride = static_cast<size_t>(src_w) * 3U;
    for (int dy = 0; dy < dst_h; ++dy) {
        const uint8_t* r0 = src + static_cast<size_t>(dy * 2) * src_stride;
        const uint8_t* r1 = r0 + src_stride;
        uint8_t* out = dst + static_cast<size_t>(dy) * static_cast<size_t>(dst_w) * 3U;
        for (int dx = 0; dx < dst_w; ++dx) {
            const size_t sx = static_cast<size_t>(dx * 2) * 3U;
            const size_t ox = static_cast<size_t>(dx) * 3U;
            out[ox + 0] = static_cast<uint8_t>((static_cast<uint32_t>(r0[sx + 0]) + r0[sx + 3] + r1[sx + 0] + r1[sx + 3] + 2U) >> 2);
            out[ox + 1] = static_cast<uint8_t>((static_cast<uint32_t>(r0[sx + 1]) + r0[sx + 4] + r1[sx + 1] + r1[sx + 4] + 2U) >> 2);
            out[ox + 2] = static_cast<uint8_t>((static_cast<uint32_t>(r0[sx + 2]) + r0[sx + 5] + r1[sx + 2] + r1[sx + 5] + 2U) >> 2);
        }
    }
}

// Apply 320x320 planar reciprocal-illumination gain (1 / illu) onto full-resolution 640x640 RGB ROI.
// Preserves full 640x640 high-frequency edges and leaves 114-gray letterbox borders untouched.
inline void ApplyHalfResInvIllumGainRoi(const float* inv_illu_nchw,
                                        int map_w,
                                        int map_h,
                                        int full_w,
                                        int full_h,
                                        const LetterboxMeta& meta,
                                        uint8_t* rgb_in_place) {
    if (inv_illu_nchw == nullptr || rgb_in_place == nullptr || map_w <= 0 || map_h <= 0 || full_w <= 0 || full_h <= 0) {
        return;
    }
    const int x0 = std::clamp(meta.pad_x, 0, full_w - 1);
    const int y0 = std::clamp(meta.pad_y, 0, full_h - 1);
    const int x1 = std::clamp(full_w - meta.pad_x, x0 + 1, full_w);
    const int y1 = std::clamp(full_h - meta.pad_y, y0 + 1, full_h);

    const size_t plane = static_cast<size_t>(map_w) * static_cast<size_t>(map_h);
    const float* gr = inv_illu_nchw;
    const float* gg = inv_illu_nchw + plane;
    const float* gb = inv_illu_nchw + plane * 2U;

    auto div_clamp_u8 = [](uint8_t px, float illu) -> uint8_t {
        const float safe_i = illu < 0.06f ? 0.06f : (illu > 1.0f ? 1.0f : illu);
        const float v = static_cast<float>(px) / safe_i;
        if (v <= 0.0f) return 0;
        if (v >= 255.0f) return 255;
        return static_cast<uint8_t>(v + 0.5f);
    };

    for (int y = y0; y < y1; ++y) {
        const int my = std::min(y >> 1, map_h - 1);
        const size_t map_row = static_cast<size_t>(my) * static_cast<size_t>(map_w);
        uint8_t* dst_row = rgb_in_place + static_cast<size_t>(y) * static_cast<size_t>(full_w) * 3U;
        for (int x = x0; x < x1; ++x) {
            const int mx = std::min(x >> 1, map_w - 1);
            const size_t midx = map_row + static_cast<size_t>(mx);
            uint8_t* px = dst_row + static_cast<size_t>(x) * 3U;
            px[0] = div_clamp_u8(px[0], gr[midx]);
            px[1] = div_clamp_u8(px[1], gg[midx]);
            px[2] = div_clamp_u8(px[2], gb[midx]);
        }
    }
}

}  // namespace rknnyolo

#endif  // OPI5P_LOWLIGHT_UTILS_H_
