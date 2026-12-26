#include "rknn_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <thread>

#include "ohos_log.h"

namespace rknnyolo {
namespace {

constexpr const char* kLogTag = "RknnYoloNative";
constexpr int kPoolWorkerCount = 3;
constexpr int kPoolPreprocessSampleRuns = 5;
constexpr size_t kMaxBenchmarkTopDetections = 10;

using Clock = std::chrono::steady_clock;

float ElapsedMs(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<float, std::milli>(end - start).count();
}

double SafeFinite(double v) {
    return std::isfinite(v) ? v : 0.0;
}

bool IsInt8AffineQuantized(const rknn_tensor_attr& attr) {
    return attr.type == RKNN_TENSOR_INT8 &&
           attr.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC;
}

std::string EscapeJson(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (unsigned char ch : input) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", ch);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

rknn_core_mask ToSingleCoreMask(CoreMode mode) {
    switch (mode) {
        case CoreMode::AUTO: return RKNN_NPU_CORE_AUTO;
        case CoreMode::CORE_0: return RKNN_NPU_CORE_0;
        case CoreMode::CORE_0_1: return RKNN_NPU_CORE_0_1;
        case CoreMode::CORE_0_1_2: return RKNN_NPU_CORE_0_1_2;
        case CoreMode::POOL_3_CORES: return RKNN_NPU_CORE_AUTO;
    }
    return RKNN_NPU_CORE_AUTO;
}

struct ScopedRknnOutputs {
    rknn_context ctx = 0;
    std::vector<rknn_output>* outputs = nullptr;
    bool acquired = false;

    ~ScopedRknnOutputs() {
        if (acquired && outputs != nullptr && !outputs->empty()) {
            const auto& api = RknnRuntimeLoader::Instance().Api();
            if (api.outputs_release != nullptr) {
                api.outputs_release(ctx, static_cast<uint32_t>(outputs->size()), outputs->data());
            }
        }
    }
};

struct ScopedThreadJoiner {
    std::vector<std::thread>& threads;
    std::atomic<int>& next_job;
    int stop_value;
    bool completed = false;

    ~ScopedThreadJoiner() {
        if (!completed) {
            next_job.store(stop_value, std::memory_order_relaxed);
        }
        for (auto& th : threads) {
            if (th.joinable()) {
                th.join();
            }
        }
    }
};

std::vector<OutputTensorView> BuildTensorViewsFromAttrs(
    const std::vector<rknn_tensor_attr>& attrs,
    const std::vector<rknn_output>* outputs) {
    std::vector<OutputTensorView> views;
    views.reserve(attrs.size());
    for (size_t i = 0; i < attrs.size(); ++i) {
        const auto& attr = attrs[i];
        OutputTensorView v{};
        v.data = (outputs != nullptr && i < outputs->size()) ? (*outputs)[i].buf : nullptr;
        const bool is_int8_qnt = IsInt8AffineQuantized(attr);
        v.is_int8 = is_int8_qnt;
        v.zp = is_int8_qnt ? attr.zp : 0;
        v.scale = is_int8_qnt ? attr.scale : 1.0f;
        v.n_dims = static_cast<int>(std::min<uint32_t>(attr.n_dims, 4));
        for (int d = 0; d < v.n_dims; ++d) {
            v.dims[d] = static_cast<int>(attr.dims[d]);
        }
        views.push_back(v);
    }
    return views;
}

}  // namespace

void RknnEngine::SetLastError(const std::string& message) {
    std::lock_guard<std::mutex> lock(error_mutex_);
    last_error_ = message;
}

std::string RknnEngine::GetLastError() const {
    std::lock_guard<std::mutex> lock(error_mutex_);
    return last_error_;
}

bool RknnEngine::CreatePoolWorkers(ScopedRknnContext& primary_ctx,
                                   std::vector<std::unique_ptr<WorkerSlot>>* out_workers) {
    static constexpr rknn_core_mask kWorkerMasks[kPoolWorkerCount] = {
        RKNN_NPU_CORE_0,
        RKNN_NPU_CORE_1,
        RKNN_NPU_CORE_2,
    };

    const auto& api = RknnRuntimeLoader::Instance().Api();
    std::vector<std::unique_ptr<WorkerSlot>> created;
    created.reserve(kPoolWorkerCount);

    for (int i = 0; i < kPoolWorkerCount; ++i) {
        auto slot = std::make_unique<WorkerSlot>();
        slot->mask = kWorkerMasks[i];

        int ret = api.dup_context(primary_ctx.Ptr(), slot->ctx.Ptr());
        if (ret != RKNN_SUCC) {
            SetLastError("rknn_dup_context failed for pool worker " + std::to_string(i) +
                         " with code " + std::to_string(ret));
            return false;
        }

        ret = api.set_core_mask(slot->ctx.Get(), slot->mask);
        if (ret != RKNN_SUCC) {
            SetLastError("rknn_set_core_mask failed for pool worker " + std::to_string(i) +
                         " with code " + std::to_string(ret));
            return false;
        }

        created.push_back(std::move(slot));
    }

    *out_workers = std::move(created);
    return true;
}

bool RknnEngine::Init(const std::string& model_path, CoreMode core_mode) {
    std::unique_lock<std::shared_mutex> lock(state_mutex_);

    initialized_ = false;
    pool_workers_.clear();
    primary_ctx_.Reset();
    output_attrs_.clear();
    output_layout_ = OutputLayout::UNKNOWN;

    std::string load_err;
    auto& loader = RknnRuntimeLoader::Instance();
    if (!loader.EnsureLoaded(&load_err)) {
        SetLastError(load_err);
        return false;
    }
    const auto& api = loader.Api();

    if (model_path.empty()) {
        SetLastError("model_path is empty");
        return false;
    }

    std::ifstream ifs(model_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        SetLastError("Failed to open RKNN model file: " + model_path);
        return false;
    }

    const std::streamsize file_size = ifs.tellg();
    if (file_size <= 0) {
        SetLastError("RKNN model file is empty: " + model_path);
        return false;
    }

    std::vector<uint8_t> model_bytes(static_cast<size_t>(file_size));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(model_bytes.data()), file_size)) {
        SetLastError("Failed to read RKNN model bytes: " + model_path);
        return false;
    }

    ScopedRknnContext new_ctx;
    int ret = api.init(new_ctx.Ptr(),
                       model_bytes.data(),
                       static_cast<uint32_t>(model_bytes.size()),
                       0,
                       nullptr);
    if (ret != RKNN_SUCC) {
        SetLastError("rknn_init failed with code " + std::to_string(ret));
        return false;
    }

    std::string new_sdk_ver = "unknown";
    std::string new_drv_ver = "unknown";
    rknn_sdk_version sdk_ver{};
    if (api.query(new_ctx.Get(), RKNN_QUERY_SDK_VERSION, &sdk_ver, sizeof(sdk_ver)) == RKNN_SUCC) {
        sdk_ver.api_version[sizeof(sdk_ver.api_version) - 1] = 0;
        sdk_ver.drv_version[sizeof(sdk_ver.drv_version) - 1] = 0;
        new_sdk_ver = sdk_ver.api_version;
        new_drv_ver = sdk_ver.drv_version;
    }

    rknn_input_output_num io_num{};
    ret = api.query(new_ctx.Get(), RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC || io_num.n_input < 1 || io_num.n_output < 1) {
        SetLastError("rknn_query(RKNN_QUERY_IN_OUT_NUM) failed with code " + std::to_string(ret));
        return false;
    }

    rknn_tensor_attr in_attr{};
    in_attr.index = 0;
    ret = api.query(new_ctx.Get(), RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));
    if (ret != RKNN_SUCC || in_attr.n_dims < 4) {
        SetLastError("rknn_query(RKNN_QUERY_INPUT_ATTR) failed with code " + std::to_string(ret));
        return false;
    }

    int new_in_w = 0;
    int new_in_h = 0;
    int new_in_c = 0;
    if (in_attr.fmt == RKNN_TENSOR_NCHW) {
        new_in_c = static_cast<int>(in_attr.dims[1]);
        new_in_h = static_cast<int>(in_attr.dims[2]);
        new_in_w = static_cast<int>(in_attr.dims[3]);
    } else {
        new_in_h = static_cast<int>(in_attr.dims[1]);
        new_in_w = static_cast<int>(in_attr.dims[2]);
        new_in_c = static_cast<int>(in_attr.dims[3]);
    }

    if (new_in_w <= 0 || new_in_h <= 0 || new_in_c != 3) {
        SetLastError("Unsupported RKNN input shape: " + std::to_string(new_in_w) + "x" +
                     std::to_string(new_in_h) + "x" + std::to_string(new_in_c));
        return false;
    }

    std::vector<rknn_tensor_attr> new_output_attrs(io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        std::memset(&new_output_attrs[i], 0, sizeof(rknn_tensor_attr));
        new_output_attrs[i].index = i;
        ret = api.query(
            new_ctx.Get(), RKNN_QUERY_OUTPUT_ATTR, &new_output_attrs[i], sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            SetLastError("rknn_query(RKNN_QUERY_OUTPUT_ATTR[" + std::to_string(i) +
                         "]) failed with code " + std::to_string(ret));
            return false;
        }
    }

    const auto meta_views = BuildTensorViewsFromAttrs(new_output_attrs, nullptr);
    const OutputLayout new_layout = DetectOutputLayout(meta_views);
    if (new_layout == OutputLayout::UNKNOWN) {
        RKNN_LOGW(kLogTag, "Model output count=%{public}u did not match known YOLOv8 layouts", io_num.n_output);
    }

    std::vector<std::unique_ptr<WorkerSlot>> new_pool_workers;
    if (core_mode == CoreMode::POOL_3_CORES) {
        if (!CreatePoolWorkers(new_ctx, &new_pool_workers)) {
            return false;
        }
    } else {
        ret = api.set_core_mask(new_ctx.Get(), ToSingleCoreMask(core_mode));
        if (ret != RKNN_SUCC) {
            SetLastError("rknn_set_core_mask(" + std::string(CoreModeName(core_mode)) +
                         ") failed with code " + std::to_string(ret));
            return false;
        }
    }

    primary_ctx_ = std::move(new_ctx);
    pool_workers_ = std::move(new_pool_workers);
    input_w_ = new_in_w;
    input_h_ = new_in_h;
    input_c_ = new_in_c;
    output_attrs_ = std::move(new_output_attrs);
    output_layout_ = new_layout;
    sdk_version_ = std::move(new_sdk_ver);
    driver_version_ = std::move(new_drv_ver);
    runtime_path_ = loader.LoadedPath();
    core_mode_ = core_mode;
    initialized_ = true;
    SetLastError("");

    RKNN_LOGI(kLogTag,
              "RKNN initialized: input=%{public}dx%{public}dx%{public}d outputs=%{public}u layout=%{public}s core=%{public}s api=%{public}s drv=%{public}s lib=%{public}s",
              input_w_,
              input_h_,
              input_c_,
              io_num.n_output,
              OutputLayoutName(output_layout_),
              CoreModeName(core_mode_),
              sdk_version_.c_str(),
              driver_version_.c_str(),
              runtime_path_.c_str());
    return true;
}

bool RknnEngine::EnsurePoolWorkersLocked() {
    if (static_cast<int>(pool_workers_.size()) == kPoolWorkerCount) {
        return true;
    }
    return CreatePoolWorkers(primary_ctx_, &pool_workers_);
}

bool RknnEngine::ApplyCoreModeLocked(CoreMode core_mode) {
    if (!primary_ctx_.Valid()) {
        SetLastError("RKNN context not initialized");
        return false;
    }

    if (core_mode == CoreMode::POOL_3_CORES) {
        if (!EnsurePoolWorkersLocked()) {
            return false;
        }
        core_mode_ = core_mode;
        return true;
    }

    const auto& api = RknnRuntimeLoader::Instance().Api();
    const rknn_core_mask mask = ToSingleCoreMask(core_mode);
    const int ret = api.set_core_mask(primary_ctx_.Get(), mask);
    if (ret != RKNN_SUCC) {
        SetLastError("rknn_set_core_mask(" + std::string(CoreModeName(core_mode)) +
                     ") failed with code " + std::to_string(ret));
        return false;
    }

    core_mode_ = core_mode;
    return true;
}

bool RknnEngine::SetCoreMode(CoreMode core_mode) {
    std::unique_lock<std::shared_mutex> lock(state_mutex_);
    if (!initialized_) {
        SetLastError("Engine not initialized");
        return false;
    }
    const bool ok = ApplyCoreModeLocked(core_mode);
    if (ok) {
        RKNN_LOGI(kLogTag, "Switched NPU core mode to %{public}s", CoreModeName(core_mode_));
    }
    return ok;
}

std::string RknnEngine::BuildModelInfoJsonLocked() const {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "{"
        << "\"inputW\":" << input_w_ << ","
        << "\"inputH\":" << input_h_ << ","
        << "\"inputChannels\":" << input_c_ << ","
        << "\"nOutputs\":" << output_attrs_.size() << ","
        << "\"outputLayout\":\"" << OutputLayoutName(output_layout_) << "\","
        << "\"sdkVersion\":\"" << EscapeJson(sdk_version_) << "\","
        << "\"driverVersion\":\"" << EscapeJson(driver_version_) << "\","
        << "\"runtimePath\":\"" << EscapeJson(runtime_path_) << "\","
        << "\"coreMode\":\"" << CoreModeName(core_mode_) << "\","
        << "\"outputShapes\":[";
    for (size_t i = 0; i < output_attrs_.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "[";
        const uint32_t nd = std::min<uint32_t>(output_attrs_[i].n_dims, RKNN_MAX_DIMS);
        for (uint32_t d = 0; d < nd; ++d) {
            if (d > 0) oss << ",";
            oss << output_attrs_[i].dims[d];
        }
        oss << "]";
    }
    oss << "]}";
    return oss.str();
}

std::string RknnEngine::GetModelInfoJson() const {
    std::shared_lock<std::shared_mutex> lock(state_mutex_);
    if (!initialized_) {
        return "{}";
    }
    return BuildModelInfoJsonLocked();
}

bool RknnEngine::InferOnContext(rknn_context ctx,
                                const uint8_t* rgb_input,
                                const LetterboxMeta& meta,
                                float conf_threshold,
                                float nms_threshold,
                                InferenceResult* result) const {
    const auto& api = RknnRuntimeLoader::Instance().Api();
    const auto t_inf_start = Clock::now();

    rknn_input input{};
    input.index = 0;
    input.type = RKNN_TENSOR_UINT8;
    input.fmt = RKNN_TENSOR_NHWC;
    input.size = static_cast<uint32_t>(input_w_ * input_h_ * input_c_);
    input.buf = const_cast<uint8_t*>(rgb_input);
    input.pass_through = 0;

    int ret = api.inputs_set(ctx, 1, &input);
    if (ret != RKNN_SUCC) {
        result->error = "rknn_inputs_set failed with code " + std::to_string(ret);
        return false;
    }

    ret = api.run(ctx, nullptr);
    if (ret != RKNN_SUCC) {
        result->error = "rknn_run failed with code " + std::to_string(ret);
        return false;
    }

    std::vector<rknn_output> outputs(output_attrs_.size());
    for (size_t i = 0; i < output_attrs_.size(); ++i) {
        std::memset(&outputs[i], 0, sizeof(rknn_output));
        outputs[i].index = static_cast<uint32_t>(i);
        outputs[i].is_prealloc = 0;
        outputs[i].want_float = IsInt8AffineQuantized(output_attrs_[i]) ? 0 : 1;
    }

    ScopedRknnOutputs scoped_outputs{ctx, &outputs, false};
    ret = api.outputs_get(ctx, static_cast<uint32_t>(outputs.size()), outputs.data(), nullptr);
    if (ret != RKNN_SUCC) {
        result->error = "rknn_outputs_get failed with code " + std::to_string(ret);
        return false;
    }
    scoped_outputs.acquired = true;

    const auto t_inf_end = Clock::now();
    result->infer_ms = ElapsedMs(t_inf_start, t_inf_end);

    const auto t_post_start = Clock::now();
    const auto views = BuildTensorViewsFromAttrs(output_attrs_, &outputs);
    result->detections = PostprocessYolov8(views, meta, conf_threshold, nms_threshold);
    const auto t_post_end = Clock::now();
    result->postprocess_ms = ElapsedMs(t_post_start, t_post_end);

    result->ok = true;
    return true;
}

InferenceResult RknnEngine::RunSinglePreprocessed(const std::vector<uint8_t>& rgb_input,
                                                  const LetterboxMeta& meta,
                                                  PreprocessBackend backend,
                                                  float preprocess_ms,
                                                  float conf_threshold,
                                                  float nms_threshold) {
    InferenceResult res{};
    res.preprocess_ms = preprocess_ms;
    res.backend = backend;

    bool ok = false;
    if (core_mode_ == CoreMode::POOL_3_CORES && !pool_workers_.empty()) {
        const size_t idx = rr_counter_.fetch_add(1, std::memory_order_relaxed) % pool_workers_.size();
        auto& worker = *pool_workers_[idx];
        std::lock_guard<std::mutex> worker_lock(worker.mtx);
        ok = InferOnContext(
            worker.ctx.Get(), rgb_input.data(), meta, conf_threshold, nms_threshold, &res);
    } else {
        std::lock_guard<std::mutex> ctx_lock(primary_mtx_);
        ok = InferOnContext(
            primary_ctx_.Get(), rgb_input.data(), meta, conf_threshold, nms_threshold, &res);
    }

    if (!ok) {
        SetLastError(res.error);
    }
    return res;
}

InferenceResult RknnEngine::DetectYuv420Sp(const uint8_t* yuv,
                                           int width,
                                           int height,
                                           int row_stride,
                                           bool is_nv12,
                                           int rotation_deg,
                                           bool mirror_h,
                                           float conf_threshold,
                                           float nms_threshold) {
    std::shared_lock<std::shared_mutex> lock(state_mutex_);
    InferenceResult res{};
    if (!initialized_) {
        res.error = "Engine not initialized";
        SetLastError(res.error);
        return res;
    }

    std::vector<uint8_t> rgb_input(static_cast<size_t>(input_w_) * input_h_ * input_c_);
    LetterboxMeta meta{};
    PreprocessBackend backend = PreprocessBackend::UNKNOWN;

    const auto t_pre_start = Clock::now();
    const bool pre_ok = preprocessor_.PreprocessYuv420Sp(
        yuv, width, height, row_stride, is_nv12, rotation_deg, mirror_h,
        input_w_, input_h_, rgb_input.data(), &meta, &backend);
    const auto t_pre_end = Clock::now();

    if (!pre_ok) {
        res.error = "YUV420SP preprocessing failed";
        SetLastError(res.error);
        return res;
    }

    float mean_luma = 0.0f;
    float enhance_ms = 0.0f;
    bool lowlight_applied = false;
    lowlight_.ProcessIfNeeded(
        rgb_input.data(), input_w_, input_h_, meta, &mean_luma, &enhance_ms, &lowlight_applied);

    InferenceResult out = RunSinglePreprocessed(rgb_input,
                                                meta,
                                                backend,
                                                ElapsedMs(t_pre_start, t_pre_end),
                                                conf_threshold,
                                                nms_threshold);
    out.mean_luma = mean_luma;
    out.enhance_ms = enhance_ms;
    out.lowlight_applied = lowlight_applied;
    return out;
}

bool RknnEngine::InitLowLight(const std::string& model_path) {
    return lowlight_.Init(model_path);
}

void RknnEngine::SetLowLightMode(LowLightMode mode) {
    lowlight_.SetMode(mode);
}

InferenceResult RknnEngine::DetectRgba(const uint8_t* rgba,
                                       int width,
                                       int height,
                                       float conf_threshold,
                                       float nms_threshold) {
    std::shared_lock<std::shared_mutex> lock(state_mutex_);
    InferenceResult res{};
    if (!initialized_) {
        res.error = "Engine not initialized";
        SetLastError(res.error);
        return res;
    }

    std::vector<uint8_t> rgb_input(static_cast<size_t>(input_w_) * input_h_ * input_c_);
    LetterboxMeta meta{};
    PreprocessBackend backend = PreprocessBackend::UNKNOWN;

    const auto t_pre_start = Clock::now();
    const bool pre_ok = preprocessor_.PreprocessRgba(
        rgba, width, height, input_w_, input_h_, rgb_input.data(), &meta, &backend);
    const auto t_pre_end = Clock::now();

    if (!pre_ok) {
        res.error = "RGBA preprocessing failed";
        SetLastError(res.error);
        return res;
    }

    return RunSinglePreprocessed(rgb_input,
                                 meta,
                                 backend,
                                 ElapsedMs(t_pre_start, t_pre_end),
                                 conf_threshold,
                                 nms_threshold);
}

std::string RknnEngine::RunBenchmarkRgba(const uint8_t* rgba,
                                         int width,
                                         int height,
                                         int warmup_runs,
                                         int timed_runs,
                                         float conf_threshold,
                                         float nms_threshold) {
    std::shared_lock<std::shared_mutex> lock(state_mutex_);

    auto make_error_json = [&](const std::string& msg) {
        SetLastError(msg);
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        oss << "{\"ok\":false,\"error\":\"" << EscapeJson(msg) << "\"}";
        return oss.str();
    };

    if (!initialized_) {
        return make_error_json("Engine not initialized");
    }
    if (rgba == nullptr || width <= 0 || height <= 0 || warmup_runs < 0 || timed_runs <= 0) {
        return make_error_json("Invalid benchmark arguments");
    }

    const size_t rgb_bytes = static_cast<size_t>(input_w_) * input_h_ * input_c_;
    const bool use_pool = (core_mode_ == CoreMode::POOL_3_CORES && !pool_workers_.empty());

    std::vector<uint8_t> shared_rgb;
    LetterboxMeta shared_meta{};
    PreprocessBackend shared_backend = PreprocessBackend::UNKNOWN;
    float measured_pool_pre_ms = 0.0f;

    if (use_pool) {
        shared_rgb.resize(rgb_bytes);
        double pre_sum_ms = 0.0;
        for (int i = 0; i < kPoolPreprocessSampleRuns; ++i) {
            const auto t_pre_start = Clock::now();
            const bool pre_ok = preprocessor_.PreprocessRgba(
                rgba, width, height, input_w_, input_h_, shared_rgb.data(), &shared_meta, &shared_backend);
            const auto t_pre_end = Clock::now();
            if (!pre_ok) {
                return make_error_json("RGBA preprocessing failed");
            }
            pre_sum_ms += ElapsedMs(t_pre_start, t_pre_end);
        }
        measured_pool_pre_ms =
            static_cast<float>(pre_sum_ms / static_cast<double>(kPoolPreprocessSampleRuns));
    }

    auto run_single_end_to_end = [&](std::vector<uint8_t>& rgb_buf) -> InferenceResult {
        InferenceResult res{};
        LetterboxMeta meta{};
        PreprocessBackend backend = PreprocessBackend::UNKNOWN;

        const auto t_pre_start = Clock::now();
        const bool pre_ok = preprocessor_.PreprocessRgba(
            rgba, width, height, input_w_, input_h_, rgb_buf.data(), &meta, &backend);
        const auto t_pre_end = Clock::now();
        res.preprocess_ms = ElapsedMs(t_pre_start, t_pre_end);
        res.backend = backend;

        if (!pre_ok) {
            res.error = "RGBA preprocessing failed";
            return res;
        }

        std::lock_guard<std::mutex> ctx_lock(primary_mtx_);
        InferOnContext(primary_ctx_.Get(), rgb_buf.data(), meta, conf_threshold, nms_threshold, &res);
        return res;
    };

    {
        std::vector<uint8_t> warmup_buf;
        if (!use_pool) {
            warmup_buf.resize(rgb_bytes);
        }
        for (int i = 0; i < warmup_runs; ++i) {
            InferenceResult warm_res{};
            if (use_pool) {
                auto& worker = *pool_workers_[static_cast<size_t>(i) % pool_workers_.size()];
                warm_res.preprocess_ms = measured_pool_pre_ms;
                warm_res.backend = shared_backend;
                std::lock_guard<std::mutex> worker_lock(worker.mtx);
                InferOnContext(worker.ctx.Get(),
                               shared_rgb.data(),
                               shared_meta,
                               conf_threshold,
                               nms_threshold,
                               &warm_res);
            } else {
                warm_res = run_single_end_to_end(warmup_buf);
            }
            if (!warm_res.ok) {
                return make_error_json("Benchmark warmup failed: " + warm_res.error);
            }
        }
    }

    std::vector<InferenceResult> results(static_cast<size_t>(timed_runs));
    const auto t_wall_start = Clock::now();

    if (use_pool) {
        const int num_threads =
            std::min<int>(static_cast<int>(pool_workers_.size()), timed_runs);
        std::atomic<int> next_job{0};
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(num_threads));

        try {
            ScopedThreadJoiner joiner{threads, next_job, timed_runs};
            for (int t = 0; t < num_threads; ++t) {
                threads.emplace_back([&, t]() {
                    auto& worker = *pool_workers_[static_cast<size_t>(t)];
                    while (true) {
                        const int job = next_job.fetch_add(1, std::memory_order_relaxed);
                        if (job >= timed_runs) break;
                        InferenceResult res{};
                        res.preprocess_ms = measured_pool_pre_ms;
                        res.backend = shared_backend;
                        try {
                            std::lock_guard<std::mutex> worker_lock(worker.mtx);
                            InferOnContext(worker.ctx.Get(),
                                           shared_rgb.data(),
                                           shared_meta,
                                           conf_threshold,
                                           nms_threshold,
                                           &res);
                        } catch (const std::exception& e) {
                            res.ok = false;
                            res.error = std::string("Worker exception: ") + e.what();
                        } catch (...) {
                            res.ok = false;
                            res.error = "Unknown worker exception";
                        }
                        results[static_cast<size_t>(job)] = std::move(res);
                    }
                });
            }
            joiner.completed = true;
        } catch (const std::exception& e) {
            return make_error_json(std::string("Benchmark thread creation failed: ") + e.what());
        } catch (...) {
            return make_error_json("Benchmark thread creation failed with unknown exception");
        }
    } else {
        std::vector<uint8_t> rgb_buf(rgb_bytes);
        for (int i = 0; i < timed_runs; ++i) {
            results[static_cast<size_t>(i)] = run_single_end_to_end(rgb_buf);
        }
    }

    const auto t_wall_end = Clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(t_wall_end - t_wall_start).count();

    double sum_pre = 0.0;
    double sum_inf = 0.0;
    double sum_post = 0.0;
    PreprocessBackend reported_backend = PreprocessBackend::UNKNOWN;
    const InferenceResult* sample_ok = nullptr;

    for (const auto& r : results) {
        if (!r.ok) {
            return make_error_json("Benchmark run failed: " + r.error);
        }
        sum_pre += r.preprocess_ms;
        sum_inf += r.infer_ms;
        sum_post += r.postprocess_ms;
        reported_backend = r.backend;
        sample_ok = &r;
    }

    const double inv_n = 1.0 / static_cast<double>(timed_runs);
    const double avg_pre = sum_pre * inv_n;
    const double avg_inf = sum_inf * inv_n;
    const double avg_post = sum_post * inv_n;
    const double avg_total = avg_pre + avg_inf + avg_post;
    const double throughput_fps = wall_ms > 0.0 ? (1000.0 * static_cast<double>(timed_runs) / wall_ms) : 0.0;

    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::fixed << std::setprecision(3);
    oss << "{"
        << "\"ok\":true,"
        << "\"coreMode\":\"" << CoreModeName(core_mode_) << "\","
        << "\"backend\":\"" << BackendName(reported_backend) << "\","
        << "\"warmupRuns\":" << warmup_runs << ","
        << "\"timedRuns\":" << timed_runs << ","
        << "\"avgPreprocessMs\":" << SafeFinite(avg_pre) << ","
        << "\"avgInferMs\":" << SafeFinite(avg_inf) << ","
        << "\"avgPostprocessMs\":" << SafeFinite(avg_post) << ","
        << "\"avgTotalMs\":" << SafeFinite(avg_total) << ","
        << "\"wallMs\":" << SafeFinite(wall_ms) << ","
        << "\"throughputFps\":" << SafeFinite(throughput_fps) << ","
        << "\"detectionsCount\":" << (sample_ok != nullptr ? sample_ok->detections.size() : 0) << ","
        << "\"topDetections\":[";

    if (sample_ok != nullptr) {
        const size_t limit = std::min(sample_ok->detections.size(), kMaxBenchmarkTopDetections);
        oss << std::setprecision(4);
        for (size_t i = 0; i < limit; ++i) {
            const auto& d = sample_ok->detections[i];
            if (i > 0) oss << ",";
            oss << "{"
                << "\"classId\":" << d.class_id << ","
                << "\"score\":" << SafeFinite(d.score) << ","
                << "\"left\":" << SafeFinite(d.left) << ","
                << "\"top\":" << SafeFinite(d.top) << ","
                << "\"right\":" << SafeFinite(d.right) << ","
                << "\"bottom\":" << SafeFinite(d.bottom)
                << "}";
        }
    }

    oss << "],"
        << "\"modelInfo\":" << BuildModelInfoJsonLocked()
        << "}";

    return oss.str();
}

}  // namespace rknnyolo
