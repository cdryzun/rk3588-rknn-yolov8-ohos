#include "rga_preprocessor.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "ohos_log.h"
#include "rga_loader.h"

namespace rknnyolo {
namespace {

constexpr const char* kLogTag = "RknnYoloNative";
constexpr uint8_t kPadValue = 114;

inline bool IsRgaOk(IM_STATUS st) {
    return st == IM_STATUS_SUCCESS || st == IM_STATUS_NOERROR;
}

inline uint8_t ClampByte(int v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return static_cast<uint8_t>(v);
}

bool NormalizeRotation(int deg, int* out) {
    int norm = ((deg % 360) + 360) % 360;
    if (norm != 0 && norm != 90 && norm != 180 && norm != 270) {
        return false;
    }
    *out = norm;
    return true;
}

void ComputeLetterbox(int upright_w,
                      int upright_h,
                      int dst_w,
                      int dst_h,
                      LetterboxMeta* meta,
                      int* resized_w,
                      int* resized_h) {
    const float scale = std::min(static_cast<float>(dst_w) / static_cast<float>(upright_w),
                                 static_cast<float>(dst_h) / static_cast<float>(upright_h));
    const int rw = std::clamp(static_cast<int>(std::lround(upright_w * scale)), 1, dst_w);
    const int rh = std::clamp(static_cast<int>(std::lround(upright_h * scale)), 1, dst_h);

    meta->src_w = upright_w;
    meta->src_h = upright_h;
    meta->dst_w = dst_w;
    meta->dst_h = dst_h;
    meta->scale = scale;
    meta->pad_x = (dst_w - rw) / 2;
    meta->pad_y = (dst_h - rh) / 2;

    *resized_w = rw;
    *resized_h = rh;
}

template <int kSrcChannels>
void CpuBilinearLetterbox(const uint8_t* src,
                          int src_w,
                          int src_h,
                          int dst_w,
                          int dst_h,
                          int resized_w,
                          int resized_h,
                          int pad_x,
                          int pad_y,
                          uint8_t* dst_rgb) {
    static_assert(kSrcChannels == 3 || kSrcChannels == 4, "Expected RGB or RGBA input");
    std::memset(dst_rgb, kPadValue, static_cast<size_t>(dst_w) * dst_h * 3);

    const float scale_x = static_cast<float>(src_w) / static_cast<float>(resized_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(resized_h);

    for (int dy = 0; dy < resized_h; ++dy) {
        const float fy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
        const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, src_h - 1);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const float wy1 = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
        const float wy0 = 1.0f - wy1;

        const uint8_t* row0 = src + static_cast<size_t>(y0) * src_w * kSrcChannels;
        const uint8_t* row1 = src + static_cast<size_t>(y1) * src_w * kSrcChannels;
        uint8_t* dst_row =
            dst_rgb + (static_cast<size_t>(dy + pad_y) * dst_w + static_cast<size_t>(pad_x)) * 3;

        for (int dx = 0; dx < resized_w; ++dx) {
            const float fx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
            const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, src_w - 1);
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float wx1 = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
            const float wx0 = 1.0f - wx1;

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;

            const uint8_t* p00 = row0 + x0 * kSrcChannels;
            const uint8_t* p01 = row0 + x1 * kSrcChannels;
            const uint8_t* p10 = row1 + x0 * kSrcChannels;
            const uint8_t* p11 = row1 + x1 * kSrcChannels;

            uint8_t* out = dst_row + dx * 3;
            for (int c = 0; c < 3; ++c) {
                const float val =
                    w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                out[c] = ClampByte(static_cast<int>(std::lround(val)));
            }
        }
    }
}

void CpuYuv420SpToUprightRgb(const uint8_t* yuv,
                             int src_w,
                             int src_h,
                             int row_stride,
                             bool is_nv12,
                             int norm_rot,
                             bool mirror_h,
                             int upright_w,
                             int upright_h,
                             uint8_t* upright_rgb) {
    const int stride = (row_stride >= src_w) ? row_stride : src_w;
    const uint8_t* y_plane = yuv;
    const uint8_t* uv_plane = yuv + static_cast<size_t>(stride) * src_h;

    for (int sy = 0; sy < src_h; ++sy) {
        const uint8_t* y_row = y_plane + static_cast<size_t>(sy) * stride;
        const uint8_t* uv_row = uv_plane + static_cast<size_t>(sy / 2) * stride;
        for (int sx = 0; sx < src_w; ++sx) {
            const int y_val = static_cast<int>(y_row[sx]);
            const int uv_idx = (sx & ~1);
            const int c0 = static_cast<int>(uv_row[uv_idx]) - 128;
            const int c1 = static_cast<int>(uv_row[uv_idx + 1]) - 128;
            const int u_val = is_nv12 ? c0 : c1;
            const int v_val = is_nv12 ? c1 : c0;

            const int r = y_val + ((1436 * v_val) >> 10);
            const int g = y_val - ((352 * u_val + 731 * v_val) >> 10);
            const int b = y_val + ((1815 * u_val) >> 10);

            int dx = sx;
            int dy = sy;
            if (norm_rot == 90) {
                dx = src_h - 1 - sy;
                dy = sx;
            } else if (norm_rot == 180) {
                dx = src_w - 1 - sx;
                dy = src_h - 1 - sy;
            } else if (norm_rot == 270) {
                dx = sy;
                dy = src_w - 1 - sx;
            }
            if (mirror_h) {
                dx = upright_w - 1 - dx;
            }

            if (dx >= 0 && dx < upright_w && dy >= 0 && dy < upright_h) {
                uint8_t* dst = upright_rgb + (static_cast<size_t>(dy) * upright_w + dx) * 3;
                dst[0] = ClampByte(r);
                dst[1] = ClampByte(g);
                dst[2] = ClampByte(b);
            }
        }
    }
}

void FillLetterboxBordersRgb(uint8_t* dst_rgb,
                             int dst_w,
                             int dst_h,
                             int resized_w,
                             int resized_h,
                             int pad_x,
                             int pad_y) {
    const size_t row_bytes = static_cast<size_t>(dst_w) * 3;
    if (pad_y > 0) {
        std::memset(dst_rgb, kPadValue, static_cast<size_t>(pad_y) * row_bytes);
    }
    const int bottom_y = pad_y + resized_h;
    if (bottom_y < dst_h) {
        std::memset(dst_rgb + static_cast<size_t>(bottom_y) * row_bytes,
                    kPadValue,
                    static_cast<size_t>(dst_h - bottom_y) * row_bytes);
    }
    const int pad_right = dst_w - resized_w - pad_x;
    if (pad_x > 0 || pad_right > 0) {
        const size_t left_bytes = static_cast<size_t>(pad_x) * 3;
        const size_t right_bytes = static_cast<size_t>(pad_right) * 3;
        const size_t right_off = static_cast<size_t>(pad_x + resized_w) * 3;
        for (int y = pad_y; y < bottom_y; ++y) {
            uint8_t* row = dst_rgb + static_cast<size_t>(y) * row_bytes;
            if (left_bytes > 0) std::memset(row, kPadValue, left_bytes);
            if (right_bytes > 0) std::memset(row + right_off, kPadValue, right_bytes);
        }
    }
}

void CopyRgbIntoLetterbox(const uint8_t* src_rgb,
                          int resized_w,
                          int resized_h,
                          int dst_w,
                          int dst_h,
                          int pad_x,
                          int pad_y,
                          uint8_t* dst_rgb) {
    FillLetterboxBordersRgb(dst_rgb, dst_w, dst_h, resized_w, resized_h, pad_x, pad_y);
    const size_t copy_bytes = static_cast<size_t>(resized_w) * 3;
    for (int y = 0; y < resized_h; ++y) {
        const uint8_t* src_row = src_rgb + static_cast<size_t>(y) * copy_bytes;
        uint8_t* dst_row =
            dst_rgb + (static_cast<size_t>(y + pad_y) * dst_w + static_cast<size_t>(pad_x)) * 3;
        std::memcpy(dst_row, src_row, copy_bytes);
    }
}

}  // namespace

void RgaPreprocessor::LogRgaFallbackOnce(const char* stage, int status) {
    bool expected = false;
    if (logged_rga_fallback_.compare_exchange_strong(expected, true)) {
        const auto& rga = RgaRuntimeLoader::Instance();
        const char* err_str = (rga.Api().fn_str_error != nullptr)
                                  ? rga.Api().fn_str_error(static_cast<IM_STATUS>(status))
                                  : "unknown";
        RKNN_LOGW(kLogTag,
                  "RGA %{public}s failed (status=%{public}d: %{public}s); falling back to CPU preprocess",
                  stage,
                  status,
                  err_str);
    }
}

bool RgaPreprocessor::TryRgaResizeAndLetterbox(const uint8_t* upright_rgb,
                                               int upright_w,
                                               int upright_h,
                                               int dst_w,
                                               int dst_h,
                                               int resized_w,
                                               int resized_h,
                                               const LetterboxMeta& meta,
                                               uint8_t* dst_rgb) {
    const auto& api = RgaRuntimeLoader::Instance().Api();
    const bool needs_border =
        (meta.pad_x > 0 || meta.pad_y > 0 || resized_w != dst_w || resized_h != dst_h);
    const bool needs_resize = (upright_w != resized_w || upright_h != resized_h);

    rga_buffer_t empty_pat{};
    im_rect empty_rect{};

    rga_buffer_t cur_buf = api.fn_wrap_vaddr(
        const_cast<uint8_t*>(upright_rgb), upright_w, upright_h, upright_w, upright_h, RK_FORMAT_RGB_888);

    if (!needs_border) {
        if (!needs_resize) {
            std::memcpy(dst_rgb, upright_rgb, static_cast<size_t>(dst_w) * dst_h * 3);
            return true;
        }
        rga_buffer_t dst_buf =
            api.fn_wrap_vaddr(dst_rgb, dst_w, dst_h, dst_w, dst_h, RK_FORMAT_RGB_888);
        IM_STATUS chk = api.fn_check(cur_buf, dst_buf, empty_pat, empty_rect, empty_rect, empty_rect, 0);
        if (!IsRgaOk(chk)) {
            LogRgaFallbackOnce("imcheck(resize)", chk);
            return false;
        }
        IM_STATUS st = api.fn_resize(cur_buf, dst_buf, 0.0, 0.0, INTER_LINEAR, 1);
        if (!IsRgaOk(st)) {
            LogRgaFallbackOnce("imresize", st);
            return false;
        }
        return true;
    }

    if (!needs_resize) {
        CopyRgbIntoLetterbox(upright_rgb, resized_w, resized_h, dst_w, dst_h, meta.pad_x, meta.pad_y, dst_rgb);
        return true;
    }

    resized_scratch_.resize(static_cast<size_t>(resized_w) * resized_h * 3);
    rga_buffer_t resized_buf = api.fn_wrap_vaddr(
        resized_scratch_.data(), resized_w, resized_h, resized_w, resized_h, RK_FORMAT_RGB_888);
    IM_STATUS chk = api.fn_check(cur_buf, resized_buf, empty_pat, empty_rect, empty_rect, empty_rect, 0);
    if (!IsRgaOk(chk)) {
        LogRgaFallbackOnce("imcheck(resize_for_border)", chk);
        return false;
    }
    IM_STATUS st = api.fn_resize(cur_buf, resized_buf, 0.0, 0.0, INTER_LINEAR, 1);
    if (!IsRgaOk(st)) {
        LogRgaFallbackOnce("imresize(for_border)", st);
        return false;
    }
    CopyRgbIntoLetterbox(
        resized_scratch_.data(), resized_w, resized_h, dst_w, dst_h, meta.pad_x, meta.pad_y, dst_rgb);
    return true;
}

bool RgaPreprocessor::TryRgaYuv420Sp(const uint8_t* yuv,
                                     int src_w,
                                     int src_h,
                                     int row_stride,
                                     bool is_nv12,
                                     int norm_rot,
                                     bool mirror_h,
                                     int dst_w,
                                     int dst_h,
                                     int resized_w,
                                     int resized_h,
                                     const LetterboxMeta& meta,
                                     uint8_t* dst_rgb) {
    if (!RgaRuntimeLoader::Instance().EnsureLoaded()) {
        return false;
    }
    const auto& api = RgaRuntimeLoader::Instance().Api();
    std::lock_guard<std::mutex> lock(rga_mutex_);

    const int wstride = (row_stride >= src_w) ? row_stride : src_w;
    const int rga_fmt = is_nv12 ? RK_FORMAT_YCbCr_420_SP : RK_FORMAT_YCrCb_420_SP;
    rga_buffer_t src_yuv = api.fn_wrap_vaddr(
        const_cast<uint8_t*>(yuv), src_w, src_h, wstride, src_h, rga_fmt);
    src_yuv.color_space_mode = IM_YUV_TO_RGB_BT601_FULL;

    rga_buffer_t empty_pat{};
    im_rect empty_rect{};

    if (!(norm_rot != 0 && mirror_h)) {
        int usage = IM_SYNC;
        if (norm_rot == 90) usage |= IM_HAL_TRANSFORM_ROT_90;
        else if (norm_rot == 180) usage |= IM_HAL_TRANSFORM_ROT_180;
        else if (norm_rot == 270) usage |= IM_HAL_TRANSFORM_ROT_270;
        if (mirror_h) usage |= IM_HAL_TRANSFORM_FLIP_H;

        rga_buffer_t dst_buf =
            api.fn_wrap_vaddr(dst_rgb, dst_w, dst_h, dst_w, dst_h, RK_FORMAT_RGB_888);
        im_rect src_rect{0, 0, src_w, src_h};
        im_rect dst_rect{meta.pad_x, meta.pad_y, resized_w, resized_h};
        IM_STATUS chk = api.fn_check(src_yuv, dst_buf, empty_pat, src_rect, dst_rect, empty_rect, usage);
        if (IsRgaOk(chk)) {
            FillLetterboxBordersRgb(dst_rgb, dst_w, dst_h, resized_w, resized_h, meta.pad_x, meta.pad_y);
            IM_STATUS st = api.fn_process(src_yuv, dst_buf, empty_pat, src_rect, dst_rect, empty_rect, usage);
            if (IsRgaOk(st)) {
                return true;
            }
            LogRgaFallbackOnce("improcess(yuv)", st);
        }
    }

    rgb_scratch_.resize(static_cast<size_t>(src_w) * src_h * 3);
    rga_buffer_t rgb_buf = api.fn_wrap_vaddr(
        rgb_scratch_.data(), src_w, src_h, src_w, src_h, RK_FORMAT_RGB_888);

    IM_STATUS chk = api.fn_check(src_yuv, rgb_buf, empty_pat, empty_rect, empty_rect, empty_rect, 0);
    if (!IsRgaOk(chk)) {
        LogRgaFallbackOnce("imcheck(yuv_cvt)", chk);
        return false;
    }

    IM_STATUS st = api.fn_cvtcolor(src_yuv, rgb_buf, rga_fmt, RK_FORMAT_RGB_888, IM_YUV_TO_RGB_BT601_FULL, 1);
    if (!IsRgaOk(st)) {
        LogRgaFallbackOnce("imcvtcolor(yuv)", st);
        return false;
    }

    const uint8_t* cur_ptr = rgb_scratch_.data();
    int cur_w = src_w;
    int cur_h = src_h;

    if (norm_rot != 0) {
        int rot_flag = 0;
        int next_w = cur_w;
        int next_h = cur_h;
        if (norm_rot == 90) {
            rot_flag = IM_HAL_TRANSFORM_ROT_90;
            next_w = cur_h;
            next_h = cur_w;
        } else if (norm_rot == 180) {
            rot_flag = IM_HAL_TRANSFORM_ROT_180;
        } else if (norm_rot == 270) {
            rot_flag = IM_HAL_TRANSFORM_ROT_270;
            next_w = cur_h;
            next_h = cur_w;
        }

        rot_scratch_.resize(static_cast<size_t>(next_w) * next_h * 3);
        rga_buffer_t rot_src = api.fn_wrap_vaddr(
            const_cast<uint8_t*>(cur_ptr), cur_w, cur_h, cur_w, cur_h, RK_FORMAT_RGB_888);
        rga_buffer_t rot_dst = api.fn_wrap_vaddr(
            rot_scratch_.data(), next_w, next_h, next_w, next_h, RK_FORMAT_RGB_888);
        chk = api.fn_check(rot_src, rot_dst, empty_pat, empty_rect, empty_rect, empty_rect, rot_flag);
        if (!IsRgaOk(chk)) {
            LogRgaFallbackOnce("imcheck(rotate)", chk);
            return false;
        }
        st = api.fn_rotate(rot_src, rot_dst, rot_flag, 1);
        if (!IsRgaOk(st)) {
            LogRgaFallbackOnce("imrotate", st);
            return false;
        }
        cur_ptr = rot_scratch_.data();
        cur_w = next_w;
        cur_h = next_h;
    }

    if (mirror_h) {
        flip_scratch_.resize(static_cast<size_t>(cur_w) * cur_h * 3);
        rga_buffer_t flip_src = api.fn_wrap_vaddr(
            const_cast<uint8_t*>(cur_ptr), cur_w, cur_h, cur_w, cur_h, RK_FORMAT_RGB_888);
        rga_buffer_t flip_dst = api.fn_wrap_vaddr(
            flip_scratch_.data(), cur_w, cur_h, cur_w, cur_h, RK_FORMAT_RGB_888);
        chk = api.fn_check(
            flip_src, flip_dst, empty_pat, empty_rect, empty_rect, empty_rect, IM_HAL_TRANSFORM_FLIP_H);
        if (!IsRgaOk(chk)) {
            LogRgaFallbackOnce("imcheck(flip)", chk);
            return false;
        }
        st = api.fn_flip(flip_src, flip_dst, IM_HAL_TRANSFORM_FLIP_H, 1);
        if (!IsRgaOk(st)) {
            LogRgaFallbackOnce("imflip", st);
            return false;
        }
        cur_ptr = flip_scratch_.data();
    }

    return TryRgaResizeAndLetterbox(
        cur_ptr, cur_w, cur_h, dst_w, dst_h, resized_w, resized_h, meta, dst_rgb);
}

bool RgaPreprocessor::TryRgaRgba(const uint8_t* rgba,
                                 int src_w,
                                 int src_h,
                                 int dst_w,
                                 int dst_h,
                                 int resized_w,
                                 int resized_h,
                                 const LetterboxMeta& meta,
                                 uint8_t* dst_rgb) {
    if (!RgaRuntimeLoader::Instance().EnsureLoaded()) {
        return false;
    }
    const auto& api = RgaRuntimeLoader::Instance().Api();
    std::lock_guard<std::mutex> lock(rga_mutex_);

    rga_buffer_t src_rgba = api.fn_wrap_vaddr(
        const_cast<uint8_t*>(rgba), src_w, src_h, src_w, src_h, RK_FORMAT_RGBA_8888);
    rga_buffer_t empty_pat{};
    im_rect empty_rect{};

    {
        rga_buffer_t dst_buf =
            api.fn_wrap_vaddr(dst_rgb, dst_w, dst_h, dst_w, dst_h, RK_FORMAT_RGB_888);
        im_rect src_rect{0, 0, src_w, src_h};
        im_rect dst_rect{meta.pad_x, meta.pad_y, resized_w, resized_h};
        IM_STATUS chk = api.fn_check(src_rgba, dst_buf, empty_pat, src_rect, dst_rect, empty_rect, IM_SYNC);
        if (IsRgaOk(chk)) {
            FillLetterboxBordersRgb(dst_rgb, dst_w, dst_h, resized_w, resized_h, meta.pad_x, meta.pad_y);
            IM_STATUS st = api.fn_process(src_rgba, dst_buf, empty_pat, src_rect, dst_rect, empty_rect, IM_SYNC);
            if (IsRgaOk(st)) {
                return true;
            }
            LogRgaFallbackOnce("improcess(rgba)", st);
        }
    }

    rgb_scratch_.resize(static_cast<size_t>(src_w) * src_h * 3);
    rga_buffer_t rgb_buf = api.fn_wrap_vaddr(
        rgb_scratch_.data(), src_w, src_h, src_w, src_h, RK_FORMAT_RGB_888);

    IM_STATUS chk = api.fn_check(src_rgba, rgb_buf, empty_pat, empty_rect, empty_rect, empty_rect, 0);
    if (!IsRgaOk(chk)) {
        LogRgaFallbackOnce("imcheck(rgba_cvt)", chk);
        return false;
    }

    IM_STATUS st = api.fn_cvtcolor(
        src_rgba, rgb_buf, RK_FORMAT_RGBA_8888, RK_FORMAT_RGB_888, IM_COLOR_SPACE_DEFAULT, 1);
    if (!IsRgaOk(st)) {
        LogRgaFallbackOnce("imcvtcolor(rgba)", st);
        return false;
    }

    return TryRgaResizeAndLetterbox(
        rgb_scratch_.data(), src_w, src_h, dst_w, dst_h, resized_w, resized_h, meta, dst_rgb);
}

bool RgaPreprocessor::PreprocessYuv420Sp(const uint8_t* yuv,
                                         int src_w,
                                         int src_h,
                                         int row_stride,
                                         bool is_nv12,
                                         int rotation_deg,
                                         bool mirror_h,
                                         int dst_w,
                                         int dst_h,
                                         uint8_t* dst_rgb,
                                         LetterboxMeta* meta,
                                         PreprocessBackend* backend_out) {
    if (yuv == nullptr || dst_rgb == nullptr || meta == nullptr ||
        src_w <= 0 || src_h <= 0 || (src_w % 2) != 0 || (src_h % 2) != 0 ||
        dst_w <= 0 || dst_h <= 0) {
        if (backend_out != nullptr) *backend_out = PreprocessBackend::UNKNOWN;
        return false;
    }

    int norm_rot = 0;
    if (!NormalizeRotation(rotation_deg, &norm_rot)) {
        if (backend_out != nullptr) *backend_out = PreprocessBackend::UNKNOWN;
        return false;
    }

    const int upright_w = (norm_rot == 90 || norm_rot == 270) ? src_h : src_w;
    const int upright_h = (norm_rot == 90 || norm_rot == 270) ? src_w : src_h;

    int resized_w = 0;
    int resized_h = 0;
    ComputeLetterbox(upright_w, upright_h, dst_w, dst_h, meta, &resized_w, &resized_h);

    if (TryRgaYuv420Sp(yuv, src_w, src_h, row_stride, is_nv12, norm_rot, mirror_h,
                       dst_w, dst_h, resized_w, resized_h, *meta, dst_rgb)) {
        if (backend_out != nullptr) *backend_out = PreprocessBackend::RGA;
        return true;
    }

    std::vector<uint8_t> upright_rgb(static_cast<size_t>(upright_w) * upright_h * 3);
    CpuYuv420SpToUprightRgb(
        yuv, src_w, src_h, row_stride, is_nv12, norm_rot, mirror_h, upright_w, upright_h, upright_rgb.data());
    CpuBilinearLetterbox<3>(
        upright_rgb.data(), upright_w, upright_h, dst_w, dst_h, resized_w, resized_h, meta->pad_x, meta->pad_y, dst_rgb);

    if (backend_out != nullptr) *backend_out = PreprocessBackend::CPU_FALLBACK;
    return true;
}

bool RgaPreprocessor::PreprocessRgba(const uint8_t* rgba,
                                     int src_w,
                                     int src_h,
                                     int dst_w,
                                     int dst_h,
                                     uint8_t* dst_rgb,
                                     LetterboxMeta* meta,
                                     PreprocessBackend* backend_out) {
    if (rgba == nullptr || dst_rgb == nullptr || meta == nullptr ||
        src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        if (backend_out != nullptr) *backend_out = PreprocessBackend::UNKNOWN;
        return false;
    }

    int resized_w = 0;
    int resized_h = 0;
    ComputeLetterbox(src_w, src_h, dst_w, dst_h, meta, &resized_w, &resized_h);

    if (TryRgaRgba(rgba, src_w, src_h, dst_w, dst_h, resized_w, resized_h, *meta, dst_rgb)) {
        if (backend_out != nullptr) *backend_out = PreprocessBackend::RGA;
        return true;
    }

    CpuBilinearLetterbox<4>(
        rgba, src_w, src_h, dst_w, dst_h, resized_w, resized_h, meta->pad_x, meta->pad_y, dst_rgb);

    if (backend_out != nullptr) *backend_out = PreprocessBackend::CPU_FALLBACK;
    return true;
}

}  // namespace rknnyolo
