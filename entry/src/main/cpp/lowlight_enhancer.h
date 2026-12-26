#ifndef OPI5P_LOWLIGHT_ENHANCER_H_
#define OPI5P_LOWLIGHT_ENHANCER_H_

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include "rknn_api.h"
#include "rknn_contract.h"

namespace rknnyolo {

class LowLightEnhancer {
public:
    LowLightEnhancer() = default;
    ~LowLightEnhancer();

    LowLightEnhancer(const LowLightEnhancer&) = delete;
    LowLightEnhancer& operator=(const LowLightEnhancer&) = delete;

    bool Init(const std::string& model_path);
    void Release();
    bool IsInitialized() const { return initialized_.load(std::memory_order_acquire); }

    void SetMode(LowLightMode mode);
    LowLightMode GetMode() const;

    bool ProcessIfNeeded(uint8_t* rgb_in_place,
                         int width,
                         int height,
                         const LetterboxMeta& meta,
                         float* out_mean_luma,
                         float* out_enhance_ms,
                         bool* out_applied);

private:
    mutable std::mutex mtx_;
    rknn_context ctx_ = 0;
    int input_w_ = 0;
    int input_h_ = 0;
    int input_c_ = 0;
    std::atomic<bool> initialized_{false};
    std::atomic<int32_t> mode_{static_cast<int32_t>(LowLightMode::AUTO)};
    bool auto_active_ = false;
};

}  // namespace rknnyolo

#endif  // OPI5P_LOWLIGHT_ENHANCER_H_
