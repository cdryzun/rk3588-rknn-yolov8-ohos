#ifndef OPI5P_RGA_PREPROCESSOR_H_
#define OPI5P_RGA_PREPROCESSOR_H_

#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

#include "rknn_contract.h"

namespace rknnyolo {

class RgaPreprocessor {
public:
    RgaPreprocessor() = default;
    ~RgaPreprocessor() = default;

    RgaPreprocessor(const RgaPreprocessor&) = delete;
    RgaPreprocessor& operator=(const RgaPreprocessor&) = delete;

    bool PreprocessNv21(const uint8_t* nv21,
                        int src_w,
                        int src_h,
                        int rotation_deg,
                        bool mirror_h,
                        int dst_w,
                        int dst_h,
                        uint8_t* dst_rgb,
                        LetterboxMeta* meta,
                        PreprocessBackend* backend_out);

    bool PreprocessRgba(const uint8_t* rgba,
                        int src_w,
                        int src_h,
                        int dst_w,
                        int dst_h,
                        uint8_t* dst_rgb,
                        LetterboxMeta* meta,
                        PreprocessBackend* backend_out);

private:
    bool TryRgaNv21(const uint8_t* nv21,
                    int src_w,
                    int src_h,
                    int norm_rot,
                    bool mirror_h,
                    int dst_w,
                    int dst_h,
                    int resized_w,
                    int resized_h,
                    const LetterboxMeta& meta,
                    uint8_t* dst_rgb);

    bool TryRgaRgba(const uint8_t* rgba,
                    int src_w,
                    int src_h,
                    int dst_w,
                    int dst_h,
                    int resized_w,
                    int resized_h,
                    const LetterboxMeta& meta,
                    uint8_t* dst_rgb);

    bool TryRgaResizeAndLetterbox(const uint8_t* upright_rgb,
                                  int upright_w,
                                  int upright_h,
                                  int dst_w,
                                  int dst_h,
                                  int resized_w,
                                  int resized_h,
                                  const LetterboxMeta& meta,
                                  uint8_t* dst_rgb);

    void LogRgaFallbackOnce(const char* stage, int status);

    // Guards RK3588 librga virtual-address calls and reusable scratch buffers.
    std::mutex rga_mutex_;
    std::vector<uint8_t> rgb_scratch_;
    std::vector<uint8_t> rot_scratch_;
    std::vector<uint8_t> flip_scratch_;
    std::vector<uint8_t> resized_scratch_;
    std::atomic<bool> logged_rga_fallback_{false};
};

}  // namespace rknnyolo

#endif  // OPI5P_RGA_PREPROCESSOR_H_
