#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include "lowlight_utils.h"

using namespace rknnyolo;

int main() {
    assert(!DecideLowLightActive(LowLightMode::OFF, 10.0f, false));
    assert(!DecideLowLightActive(LowLightMode::OFF, 10.0f, true));
    assert(DecideLowLightActive(LowLightMode::ON, 200.0f, false));
    assert(DecideLowLightActive(LowLightMode::AUTO, 44.9f, false));
    assert(!DecideLowLightActive(LowLightMode::AUTO, 45.0f, false));
    assert(DecideLowLightActive(LowLightMode::AUTO, 55.0f, true));
    assert(!DecideLowLightActive(LowLightMode::AUTO, 55.1f, true));

    const int W = 32, H = 32;
    std::vector<uint8_t> rgb(W * H * 3, 114);
    LetterboxMeta meta{};
    meta.dst_w = W;
    meta.dst_h = H;
    meta.pad_x = 0;
    meta.pad_y = 8;
    for (int y = 8; y < 24; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t idx = (static_cast<size_t>(y) * W + x) * 3U;
            rgb[idx + 0] = 30;
            rgb[idx + 1] = 40;
            rgb[idx + 2] = 50;
        }
    }
    const float luma = ComputeActiveMeanLumaRgb(rgb.data(), W, H, meta);
    assert(std::fabs(luma - 38.0f) < 2.0f);

    std::vector<uint8_t> half((W / 2) * (H / 2) * 3, 0);
    Downsample2xRgb(rgb.data(), W, H, half.data());
    // Row 4 of half corresponds to rows 8..9 of full (active ROI: 30, 40, 50)
    const size_t hidx = (4 * (W / 2) + 0) * 3U;
    assert(half[hidx + 0] == 30 && half[hidx + 1] == 40 && half[hidx + 2] == 50);

    // Apply reciprocal illumination gain = 4.0x on active ROI
    const int MW = W / 2, MH = H / 2;
    std::vector<float> inv_illu(3 * MW * MH, 0.25f);
    // Test saturation clamp on blue channel at (0, 4) -> 50 * 8.0 = 400 -> 255
    inv_illu[2 * MW * MH + 4 * MW + 0] = 0.125f;
    ApplyHalfResInvIllumGainRoi(inv_illu.data(), MW, MH, W, H, meta, rgb.data());
    // Border row 0 stays 114
    assert(rgb[0] == 114 && rgb[1] == 114 && rgb[2] == 114);
    // Active pixel (0, 8): (30*4=120, 40*4=160, 50*8=255)
    const size_t p0 = (8 * W + 0) * 3U;
    assert(rgb[p0 + 0] == 120 && rgb[p0 + 1] == 160 && rgb[p0 + 2] == 255);

    std::printf("test_lowlight_utils: ALL PASSED\n");
    return 0;
}
