#include "lowlight_enhancer.h"

#include <chrono>
#include <cstring>
#include <fstream>
#include <vector>

#include "lowlight_utils.h"
#include "ohos_log.h"
#include "rknn_loader.h"

namespace rknnyolo {

namespace {
constexpr const char* kLogTag = "RknnLowLight";
using Clock = std::chrono::steady_clock;

float ElapsedMs(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<float, std::milli>(end - start).count();
}
}  // namespace

LowLightEnhancer::~LowLightEnhancer() {
    Release();
}

void LowLightEnhancer::Release() {
    std::lock_guard<std::mutex> lock(mtx_);
    initialized_.store(false, std::memory_order_release);
    if (ctx_ != 0) {
        const auto& api = RknnRuntimeLoader::Instance().Api();
        if (api.destroy != nullptr) {
            api.destroy(ctx_);
        }
        ctx_ = 0;
    }
    input_w_ = 0;
    input_h_ = 0;
    input_c_ = 0;
    auto_active_ = false;
}

bool LowLightEnhancer::Init(const std::string& model_path) {
    Release();
    if (!RknnRuntimeLoader::Instance().EnsureLoaded()) {
        RKNN_LOGE(kLogTag, "librknnrt not loaded for low-light enhancer");
        return false;
    }
    const auto& api = RknnRuntimeLoader::Instance().Api();

    std::ifstream ifs(model_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        RKNN_LOGE(kLogTag, "Failed to open low-light model: %{public}s", model_path.c_str());
        return false;
    }
    const std::streamsize size = ifs.tellg();
    if (size <= 0) {
        RKNN_LOGE(kLogTag, "Empty low-light model: %{public}s", model_path.c_str());
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> model_bytes(static_cast<size_t>(size));
    if (!ifs.read(reinterpret_cast<char*>(model_bytes.data()), size)) {
        RKNN_LOGE(kLogTag, "Failed to read low-light model: %{public}s", model_path.c_str());
        return false;
    }

    std::lock_guard<std::mutex> lock(mtx_);
    rknn_context ctx = 0;
    int ret = api.init(&ctx, model_bytes.data(), static_cast<uint32_t>(model_bytes.size()), 0, nullptr);
    if (ret != RKNN_SUCC || ctx == 0) {
        RKNN_LOGE(kLogTag, "rknn_init failed for low-light model: %{public}d", ret);
        return false;
    }

    if (api.set_core_mask != nullptr) {
        ret = api.set_core_mask(ctx, RKNN_NPU_CORE_1);
        if (ret != RKNN_SUCC) {
            RKNN_LOGW(kLogTag, "rknn_set_core_mask(CORE_1) returned %{public}d, continuing on default core", ret);
        }
    }

    rknn_input_output_num io_num{};
    ret = api.query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC || io_num.n_input < 1 || io_num.n_output < 1) {
        RKNN_LOGE(kLogTag, "rknn_query IN_OUT_NUM failed: %{public}d", ret);
        api.destroy(ctx);
        return false;
    }

    rknn_tensor_attr in_attr{};
    in_attr.index = 0;
    ret = api.query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));
    if (ret != RKNN_SUCC) {
        RKNN_LOGE(kLogTag, "rknn_query INPUT_ATTR failed: %{public}d", ret);
        api.destroy(ctx);
        return false;
    }

    int w = 0, h = 0, c = 0;
    if (in_attr.fmt == RKNN_TENSOR_NHWC) {
        h = static_cast<int>(in_attr.dims[1]);
        w = static_cast<int>(in_attr.dims[2]);
        c = static_cast<int>(in_attr.dims[3]);
    } else {
        c = static_cast<int>(in_attr.dims[1]);
        h = static_cast<int>(in_attr.dims[2]);
        w = static_cast<int>(in_attr.dims[3]);
    }
    if (w <= 0 || h <= 0 || c != 3) {
        RKNN_LOGE(kLogTag, "Unexpected low-light model dims: %{public}dx%{public}dx%{public}d", w, h, c);
        api.destroy(ctx);
        return false;
    }

    ctx_ = ctx;
    input_w_ = w;
    input_h_ = h;
    input_c_ = c;
    auto_active_ = false;
    initialized_.store(true, std::memory_order_release);
    RKNN_LOGI(kLogTag, "SCI FP16 illum-map enhancer ready on NPU Core1 (%{public}dx%{public}dx%{public}d)", w, h, c);
    return true;
}

void LowLightEnhancer::SetMode(LowLightMode mode) {
    mode_.store(static_cast<int32_t>(mode), std::memory_order_release);
}

LowLightMode LowLightEnhancer::GetMode() const {
    return static_cast<LowLightMode>(mode_.load(std::memory_order_acquire));
}

bool LowLightEnhancer::ProcessIfNeeded(uint8_t* rgb_in_place,
                                       int width,
                                       int height,
                                       const LetterboxMeta& meta,
                                       float* out_mean_luma,
                                       float* out_enhance_ms,
                                       bool* out_applied) {
    if (out_enhance_ms != nullptr) *out_enhance_ms = 0.0f;
    if (out_applied != nullptr) *out_applied = false;

    const float mean_luma = ComputeActiveMeanLumaRgb(rgb_in_place, width, height, meta);
    if (out_mean_luma != nullptr) *out_mean_luma = mean_luma;

    const LowLightMode mode = GetMode();
    if (!initialized_.load(std::memory_order_acquire) || rgb_in_place == nullptr) {
        return false;
    }

    std::lock_guard<std::mutex> lock(mtx_);
    if (ctx_ == 0 || width != input_w_ * 2 || height != input_h_ * 2) {
        return false;
    }

    const bool should_apply = DecideLowLightActive(mode, mean_luma, auto_active_);
    if (mode == LowLightMode::AUTO) {
        auto_active_ = should_apply;
    } else {
        auto_active_ = (mode == LowLightMode::ON);
    }

    if (!should_apply) {
        return false;
    }

    const auto& api = RknnRuntimeLoader::Instance().Api();
    const auto t_start = Clock::now();

    std::vector<uint8_t> half_rgb(static_cast<size_t>(input_w_) * input_h_ * 3U);
    Downsample2xRgb(rgb_in_place, width, height, half_rgb.data());

    rknn_input input{};
    input.index = 0;
    input.type = RKNN_TENSOR_UINT8;
    input.fmt = RKNN_TENSOR_NHWC;
    input.size = static_cast<uint32_t>(half_rgb.size());
    input.buf = half_rgb.data();
    input.pass_through = 0;

    int ret = api.inputs_set(ctx_, 1, &input);
    if (ret != RKNN_SUCC) {
        RKNN_LOGW(kLogTag, "lowlight inputs_set failed: %{public}d", ret);
        return false;
    }

    ret = api.run(ctx_, nullptr);
    if (ret != RKNN_SUCC) {
        RKNN_LOGW(kLogTag, "lowlight rknn_run failed: %{public}d", ret);
        return false;
    }

    rknn_output output{};
    output.index = 0;
    output.is_prealloc = 0;
    output.want_float = 1;
    ret = api.outputs_get(ctx_, 1, &output, nullptr);
    if (ret != RKNN_SUCC || output.buf == nullptr) {
        RKNN_LOGW(kLogTag, "lowlight outputs_get failed: %{public}d", ret);
        return false;
    }

    const size_t expected_bytes = static_cast<size_t>(input_w_) * input_h_ * 3U * sizeof(float);
    if (output.size >= expected_bytes) {
        ApplyHalfResInvIllumGainRoi(
            static_cast<const float*>(output.buf), input_w_, input_h_, width, height, meta, rgb_in_place);
    }

    if (api.outputs_release != nullptr) {
        api.outputs_release(ctx_, 1, &output);
    }

    const auto t_end = Clock::now();
    if (out_enhance_ms != nullptr) *out_enhance_ms = ElapsedMs(t_start, t_end);
    if (out_applied != nullptr) *out_applied = true;
    return true;
}

}  // namespace rknnyolo
