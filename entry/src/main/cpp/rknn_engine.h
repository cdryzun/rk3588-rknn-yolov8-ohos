#ifndef OPI5P_RKNN_ENGINE_H_
#define OPI5P_RKNN_ENGINE_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "lowlight_enhancer.h"
#include "rga_preprocessor.h"
#include "rknn_api.h"
#include "rknn_contract.h"
#include "rknn_loader.h"
#include "yolo_postprocess.h"

namespace rknnyolo {

class ScopedRknnContext {
public:
    ScopedRknnContext() = default;
    ~ScopedRknnContext() { Reset(); }

    ScopedRknnContext(const ScopedRknnContext&) = delete;
    ScopedRknnContext& operator=(const ScopedRknnContext&) = delete;

    ScopedRknnContext(ScopedRknnContext&& other) noexcept : ctx_(other.ctx_) {
        other.ctx_ = 0;
    }

    ScopedRknnContext& operator=(ScopedRknnContext&& other) noexcept {
        if (this != &other) {
            Reset();
            ctx_ = other.ctx_;
            other.ctx_ = 0;
        }
        return *this;
    }

    void Reset() {
        if (ctx_ != 0) {
            const auto& api = RknnRuntimeLoader::Instance().Api();
            if (api.destroy != nullptr) {
                api.destroy(ctx_);
            }
            ctx_ = 0;
        }
    }

    rknn_context* Ptr() { return &ctx_; }
    rknn_context Get() const { return ctx_; }
    bool Valid() const { return ctx_ != 0; }

private:
    rknn_context ctx_ = 0;
};

class RknnEngine {
public:
    RknnEngine() = default;
    ~RknnEngine() = default;

    RknnEngine(const RknnEngine&) = delete;
    RknnEngine& operator=(const RknnEngine&) = delete;

    bool Init(const std::string& model_path, CoreMode core_mode);
    bool SetCoreMode(CoreMode core_mode);
    bool InitLowLight(const std::string& model_path);
    void SetLowLightMode(LowLightMode mode);

    std::string GetLastError() const;
    std::string GetModelInfoJson() const;

    InferenceResult DetectYuv420Sp(const uint8_t* yuv,
                                   int width,
                                   int height,
                                   int row_stride,
                                   bool is_nv12,
                                   int rotation_deg,
                                   bool mirror_h,
                                   float conf_threshold,
                                   float nms_threshold);

    InferenceResult DetectRgba(const uint8_t* rgba,
                               int width,
                               int height,
                               float conf_threshold,
                               float nms_threshold);

    std::string RunBenchmarkRgba(const uint8_t* rgba,
                                 int width,
                                 int height,
                                 int warmup_runs,
                                 int timed_runs,
                                 float conf_threshold,
                                 float nms_threshold);

private:
    struct WorkerSlot {
        ScopedRknnContext ctx;
        std::mutex mtx;
        rknn_core_mask mask = RKNN_NPU_CORE_AUTO;
    };

    bool CreatePoolWorkers(ScopedRknnContext& primary_ctx,
                           std::vector<std::unique_ptr<WorkerSlot>>* out_workers);
    bool ApplyCoreModeLocked(CoreMode core_mode);
    bool EnsurePoolWorkersLocked();
    std::string BuildModelInfoJsonLocked() const;

    bool InferOnContext(rknn_context ctx,
                        const uint8_t* rgb_input,
                        const LetterboxMeta& meta,
                        float conf_threshold,
                        float nms_threshold,
                        InferenceResult* result) const;

    InferenceResult RunSinglePreprocessed(const std::vector<uint8_t>& rgb_input,
                                          const LetterboxMeta& meta,
                                          PreprocessBackend backend,
                                          float preprocess_ms,
                                          float conf_threshold,
                                          float nms_threshold);

    void SetLastError(const std::string& message);

    mutable std::shared_mutex state_mutex_;
    mutable std::mutex error_mutex_;

    ScopedRknnContext primary_ctx_;
    mutable std::mutex primary_mtx_;
    std::vector<std::unique_ptr<WorkerSlot>> pool_workers_;
    std::atomic<uint32_t> rr_counter_{0};

    RgaPreprocessor preprocessor_;
    LowLightEnhancer lowlight_;

    int input_w_ = 0;
    int input_h_ = 0;
    int input_c_ = 0;
    std::vector<rknn_tensor_attr> output_attrs_;
    OutputLayout output_layout_ = OutputLayout::UNKNOWN;

    std::string sdk_version_;
    std::string driver_version_;
    std::string runtime_path_;
    CoreMode core_mode_ = CoreMode::AUTO;
    std::string last_error_;
    bool initialized_ = false;
};

}  // namespace rknnyolo

#endif  // OPI5P_RKNN_ENGINE_H_
