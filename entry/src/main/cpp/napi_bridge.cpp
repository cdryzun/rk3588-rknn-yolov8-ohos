#include <napi/native_api.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "ohos_log.h"
#include "rknn_contract.h"
#include "rknn_engine.h"
#include "rknn_ocr_engine.h"

namespace {

using rknnyolo::CoreMode;
using rknnyolo::LowLightMode;
using rknnyolo::InferenceResult;
using rknnyolo::PreprocessBackend;
using rknnyolo::RknnEngine;
using rknnyolo::kWireBoxFloats;
using rknnyolo::kWireHeaderFloats;

constexpr const char* kLogTag = "RknnYoloNapi";

std::mutex g_table_mutex;
std::unordered_map<int32_t, std::shared_ptr<RknnEngine>> g_engines;
std::unordered_map<int32_t, std::shared_ptr<rknn_yolo::RknnOcrEngine>> g_ocr_engines;
int32_t g_next_handle = 1;

std::mutex g_init_error_mutex;
std::string g_last_init_error;

void SetInitError(const std::string& msg) {
    std::lock_guard<std::mutex> lock(g_init_error_mutex);
    g_last_init_error = msg;
}

std::string GetInitError() {
    std::lock_guard<std::mutex> lock(g_init_error_mutex);
    return g_last_init_error;
}

int32_t RegisterEngine(std::shared_ptr<RknnEngine> engine) {
    std::lock_guard<std::mutex> lock(g_table_mutex);
    int32_t h = g_next_handle++;
    if (h <= 0) {
        g_next_handle = 1;
        h = g_next_handle++;
    }
    g_engines[h] = std::move(engine);
    return h;
}

std::shared_ptr<RknnEngine> LookupEngine(int32_t handle) {
    if (handle <= 0) return nullptr;
    std::lock_guard<std::mutex> lock(g_table_mutex);
    auto it = g_engines.find(handle);
    return (it != g_engines.end()) ? it->second : nullptr;
}

void RemoveEngine(int32_t handle) {
    std::shared_ptr<RknnEngine> removed;
    {
        std::lock_guard<std::mutex> lock(g_table_mutex);
        auto it = g_engines.find(handle);
        if (it != g_engines.end()) {
            removed = std::move(it->second);
            g_engines.erase(it);
        }
    }
}

bool ParseCoreMode(int32_t code, CoreMode* out) {
    if (code < static_cast<int32_t>(CoreMode::AUTO) ||
        code > static_cast<int32_t>(CoreMode::POOL_3_CORES)) {
        return false;
    }
    *out = static_cast<CoreMode>(code);
    return true;
}

bool ReadStringArg(napi_env env, napi_value val, std::string* out) {
    size_t len = 0;
    if (napi_get_value_string_utf8(env, val, nullptr, 0, &len) != napi_ok) {
        return false;
    }
    std::string buf(len, '\0');
    size_t copied = 0;
    if (napi_get_value_string_utf8(env, val, buf.data(), len + 1, &copied) != napi_ok) {
        return false;
    }
    buf.resize(copied);
    *out = std::move(buf);
    return true;
}

bool ReadBufferBytes(napi_env env, napi_value val, std::vector<uint8_t>* out) {
    bool is_ab = false;
    bool is_ta = false;
    if (napi_is_arraybuffer(env, val, &is_ab) == napi_ok && is_ab) {
        void* data = nullptr;
        size_t len = 0;
        if (napi_get_arraybuffer_info(env, val, &data, &len) != napi_ok || data == nullptr) {
            return false;
        }
        out->assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + len);
        return true;
    }
    if (napi_is_typedarray(env, val, &is_ta) == napi_ok && is_ta) {
        napi_typedarray_type type;
        size_t length = 0;
        void* data = nullptr;
        napi_value ab = nullptr;
        size_t byte_offset = 0;
        if (napi_get_typedarray_info(env, val, &type, &length, &data, &ab, &byte_offset) != napi_ok ||
            data == nullptr) {
            return false;
        }
        size_t elem_size = 1;
        if (type == napi_int16_array || type == napi_uint16_array) elem_size = 2;
        else if (type == napi_int32_array || type == napi_uint32_array || type == napi_float32_array) elem_size = 4;
        else if (type == napi_float64_array || type == napi_bigint64_array || type == napi_biguint64_array) elem_size = 8;
        const size_t byte_len = length * elem_size;
        out->assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + byte_len);
        return true;
    }
    return false;
}

napi_value PackInferenceResultToFloat32Array(napi_env env, const InferenceResult& result) {
    const size_t count = result.ok ? result.detections.size() : 0;
    const size_t total_floats =
        static_cast<size_t>(kWireHeaderFloats) + count * static_cast<size_t>(kWireBoxFloats);
    const size_t byte_len = total_floats * sizeof(float);

    void* raw_buf = nullptr;
    napi_value ab = nullptr;
    if (napi_create_arraybuffer(env, byte_len, &raw_buf, &ab) != napi_ok || raw_buf == nullptr) {
        napi_value undef = nullptr;
        napi_get_undefined(env, &undef);
        return undef;
    }

    float* wire = static_cast<float*>(raw_buf);
    wire[0] = result.ok ? 1.0f : -1.0f;
    wire[1] = result.preprocess_ms;
    wire[2] = result.infer_ms;
    wire[3] = result.postprocess_ms;
    wire[4] = static_cast<float>(static_cast<int32_t>(result.backend));
    wire[5] = static_cast<float>(count);
    wire[6] = result.enhance_ms;
    wire[7] = result.mean_luma;
    wire[8] = result.lowlight_applied ? 1.0f : 0.0f;

    size_t offset = static_cast<size_t>(kWireHeaderFloats);
    for (size_t i = 0; i < count; ++i) {
        const auto& box = result.detections[i];
        wire[offset + 0] = box.left;
        wire[offset + 1] = box.top;
        wire[offset + 2] = box.right;
        wire[offset + 3] = box.bottom;
        wire[offset + 4] = box.score;
        wire[offset + 5] = static_cast<float>(box.class_id);
        offset += static_cast<size_t>(kWireBoxFloats);
    }

    napi_value ta = nullptr;
    if (napi_create_typedarray(env, napi_float32_array, total_floats, ab, 0, &ta) != napi_ok) {
        napi_value undef = nullptr;
        napi_get_undefined(env, &undef);
        return undef;
    }
    return ta;
}

napi_value MakeNapiString(napi_env env, const std::string& str) {
    napi_value out = nullptr;
    napi_create_string_utf8(env, str.c_str(), str.size(), &out);
    return out;
}

// --- Async Init ---
struct InitWorkData {
    napi_async_work work = nullptr;
    napi_deferred deferred = nullptr;
    std::string model_path;
    CoreMode core_mode = CoreMode::AUTO;
    int32_t handle = 0;
};

void ExecuteInit(napi_env, void* raw) {
    auto* data = static_cast<InitWorkData*>(raw);
    try {
        auto engine = std::make_shared<RknnEngine>();
        if (!engine->Init(data->model_path, data->core_mode)) {
            SetInitError(engine->GetLastError());
            data->handle = 0;
            return;
        }
        SetInitError("");
        data->handle = RegisterEngine(std::move(engine));
    } catch (const std::exception& e) {
        SetInitError(std::string("Native exception: ") + e.what());
        data->handle = 0;
    } catch (...) {
        SetInitError("Unknown native exception during init");
        data->handle = 0;
    }
}

void CompleteInit(napi_env env, napi_status, void* raw) {
    auto* data = static_cast<InitWorkData*>(raw);
    napi_value res = nullptr;
    napi_create_int32(env, data->handle, &res);
    napi_resolve_deferred(env, data->deferred, res);
    napi_delete_async_work(env, data->work);
    delete data;
}

napi_value NapiInitEngine(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2] = {nullptr, nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

    napi_deferred deferred = nullptr;
    napi_value promise = nullptr;
    napi_create_promise(env, &deferred, &promise);

    std::string model_path;
    int32_t core_code = static_cast<int32_t>(CoreMode::AUTO);
    CoreMode mode = CoreMode::AUTO;

    if (argc < 2 || !ReadStringArg(env, args[0], &model_path) ||
        napi_get_value_int32(env, args[1], &core_code) != napi_ok ||
        !ParseCoreMode(core_code, &mode)) {
        SetInitError("Invalid arguments for initEngine(modelPath, coreMode)");
        napi_value zero = nullptr;
        napi_create_int32(env, 0, &zero);
        napi_resolve_deferred(env, deferred, zero);
        return promise;
    }

    auto* data = new InitWorkData();
    data->deferred = deferred;
    data->model_path = std::move(model_path);
    data->core_mode = mode;

    napi_value work_name = MakeNapiString(env, "RknnInitEngine");
    napi_create_async_work(env, nullptr, work_name, ExecuteInit, CompleteInit, data, &data->work);
    napi_queue_async_work(env, data->work);
    return promise;
}

napi_value NapiReleaseEngine(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    int32_t handle = 0;
    if (argc >= 1 && napi_get_value_int32(env, args[0], &handle) == napi_ok && handle > 0) {
        RemoveEngine(handle);
        RKNN_LOGI(kLogTag, "Released RKNN engine handle=%{public}d", handle);
    }
    napi_value undef = nullptr;
    napi_get_undefined(env, &undef);
    return undef;
}

napi_value NapiSetCoreMode(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2] = {nullptr, nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    int32_t handle = 0;
    int32_t code = 0;
    CoreMode mode = CoreMode::AUTO;
    bool ok = false;
    if (argc >= 2 &&
        napi_get_value_int32(env, args[0], &handle) == napi_ok &&
        napi_get_value_int32(env, args[1], &code) == napi_ok &&
        ParseCoreMode(code, &mode)) {
        auto engine = LookupEngine(handle);
        if (engine != nullptr) {
            ok = engine->SetCoreMode(mode);
        }
    }
    napi_value res = nullptr;
    napi_get_boolean(env, ok, &res);
    return res;
}

napi_value NapiGetLastError(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    int32_t handle = 0;
    std::string err;
    if (argc >= 1 && napi_get_value_int32(env, args[0], &handle) == napi_ok && handle > 0) {
        auto engine = LookupEngine(handle);
        err = (engine != nullptr) ? engine->GetLastError() : GetInitError();
    } else {
        err = GetInitError();
    }
    return MakeNapiString(env, err);
}

napi_value NapiGetModelInfo(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    int32_t handle = 0;
    std::string json = "{}";
    if (argc >= 1 && napi_get_value_int32(env, args[0], &handle) == napi_ok && handle > 0) {
        auto engine = LookupEngine(handle);
        if (engine != nullptr) {
            json = engine->GetModelInfoJson();
        }
    }
    return MakeNapiString(env, json);
}

// --- Async Detect YUV420SP ---
struct DetectYuvWorkData {
    napi_async_work work = nullptr;
    napi_deferred deferred = nullptr;
    std::shared_ptr<RknnEngine> engine;
    std::vector<uint8_t> yuv;
    int32_t width = 0;
    int32_t height = 0;
    int32_t row_stride = 0;
    bool is_nv12 = false;
    int32_t rotation_deg = 0;
    bool mirror_h = false;
    float conf_threshold = 0.25f;
    float nms_threshold = 0.45f;
    InferenceResult result;
};

void ExecuteDetectYuv(napi_env, void* raw) {
    auto* data = static_cast<DetectYuvWorkData*>(raw);
    try {
        if (data->engine == nullptr) {
            data->result.ok = false;
            data->result.error = "Invalid engine handle";
            return;
        }
        const int32_t stride = (data->row_stride >= data->width) ? data->row_stride : data->width;
        const uint64_t required = static_cast<uint64_t>(stride) * static_cast<uint64_t>(data->height) * 3ULL / 2ULL;
        if (data->width <= 0 || data->height <= 0 || data->yuv.size() < required) {
            data->result.ok = false;
            data->result.error = "Invalid YUV buffer size";
            return;
        }
        data->result = data->engine->DetectYuv420Sp(
            data->yuv.data(),
            data->width,
            data->height,
            stride,
            data->is_nv12,
            data->rotation_deg,
            data->mirror_h,
            data->conf_threshold,
            data->nms_threshold);
    } catch (const std::exception& e) {
        data->result.ok = false;
        data->result.error = e.what();
    } catch (...) {
        data->result.ok = false;
        data->result.error = "Unknown exception";
    }
}

void CompleteDetectYuv(napi_env env, napi_status, void* raw) {
    auto* data = static_cast<DetectYuvWorkData*>(raw);
    napi_value out = PackInferenceResultToFloat32Array(env, data->result);
    napi_resolve_deferred(env, data->deferred, out);
    napi_delete_async_work(env, data->work);
    delete data;
}

napi_value NapiDetectYuv420Sp(napi_env env, napi_callback_info info) {
    size_t argc = 10;
    napi_value args[10] = {};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

    napi_deferred deferred = nullptr;
    napi_value promise = nullptr;
    napi_create_promise(env, &deferred, &promise);

    int32_t handle = 0;
    int32_t width = 0;
    int32_t height = 0;
    int32_t rotation_deg = 0;
    bool mirror_h = false;
    double conf = 0.25;
    double nms = 0.45;
    int32_t row_stride = 0;
    bool is_nv12 = false;
    std::vector<uint8_t> yuv;

    if (argc < 8 ||
        napi_get_value_int32(env, args[0], &handle) != napi_ok ||
        !ReadBufferBytes(env, args[1], &yuv) ||
        napi_get_value_int32(env, args[2], &width) != napi_ok ||
        napi_get_value_int32(env, args[3], &height) != napi_ok ||
        napi_get_value_int32(env, args[4], &rotation_deg) != napi_ok ||
        napi_get_value_bool(env, args[5], &mirror_h) != napi_ok ||
        napi_get_value_double(env, args[6], &conf) != napi_ok ||
        napi_get_value_double(env, args[7], &nms) != napi_ok) {
        InferenceResult err{};
        napi_resolve_deferred(env, deferred, PackInferenceResultToFloat32Array(env, err));
        return promise;
    }

    if (argc >= 9) {
        napi_get_value_int32(env, args[8], &row_stride);
    }
    if (argc >= 10) {
        napi_get_value_bool(env, args[9], &is_nv12);
    }

    auto* data = new DetectYuvWorkData();
    data->deferred = deferred;
    data->engine = LookupEngine(handle);
    data->yuv = std::move(yuv);
    data->width = width;
    data->height = height;
    data->row_stride = row_stride;
    data->is_nv12 = is_nv12;
    data->rotation_deg = rotation_deg;
    data->mirror_h = mirror_h;
    data->conf_threshold = static_cast<float>(conf);
    data->nms_threshold = static_cast<float>(nms);

    napi_value work_name = MakeNapiString(env, "RknnDetectYuv");
    napi_create_async_work(env, nullptr, work_name, ExecuteDetectYuv, CompleteDetectYuv, data, &data->work);
    napi_queue_async_work(env, data->work);
    return promise;
}

// --- Async Detect RGBA ---
struct DetectRgbaWorkData {
    napi_async_work work = nullptr;
    napi_deferred deferred = nullptr;
    std::shared_ptr<RknnEngine> engine;
    std::vector<uint8_t> rgba;
    int32_t width = 0;
    int32_t height = 0;
    float conf_threshold = 0.25f;
    float nms_threshold = 0.45f;
    InferenceResult result;
};

void ExecuteDetectRgba(napi_env, void* raw) {
    auto* data = static_cast<DetectRgbaWorkData*>(raw);
    try {
        if (data->engine == nullptr) {
            data->result.ok = false;
            return;
        }
        const uint64_t required = static_cast<uint64_t>(data->width) * static_cast<uint64_t>(data->height) * 4ULL;
        if (data->width <= 0 || data->height <= 0 || data->rgba.size() < required) {
            data->result.ok = false;
            return;
        }
        data->result = data->engine->DetectRgba(
            data->rgba.data(), data->width, data->height, data->conf_threshold, data->nms_threshold);
    } catch (...) {
        data->result.ok = false;
    }
}

void CompleteDetectRgba(napi_env env, napi_status, void* raw) {
    auto* data = static_cast<DetectRgbaWorkData*>(raw);
    napi_value out = PackInferenceResultToFloat32Array(env, data->result);
    napi_resolve_deferred(env, data->deferred, out);
    napi_delete_async_work(env, data->work);
    delete data;
}

napi_value NapiDetectRgba(napi_env env, napi_callback_info info) {
    size_t argc = 6;
    napi_value args[6] = {};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

    napi_deferred deferred = nullptr;
    napi_value promise = nullptr;
    napi_create_promise(env, &deferred, &promise);

    int32_t handle = 0;
    int32_t width = 0;
    int32_t height = 0;
    double conf = 0.25;
    double nms = 0.45;
    std::vector<uint8_t> rgba;

    if (argc < 6 ||
        napi_get_value_int32(env, args[0], &handle) != napi_ok ||
        !ReadBufferBytes(env, args[1], &rgba) ||
        napi_get_value_int32(env, args[2], &width) != napi_ok ||
        napi_get_value_int32(env, args[3], &height) != napi_ok ||
        napi_get_value_double(env, args[4], &conf) != napi_ok ||
        napi_get_value_double(env, args[5], &nms) != napi_ok) {
        InferenceResult err{};
        napi_resolve_deferred(env, deferred, PackInferenceResultToFloat32Array(env, err));
        return promise;
    }

    auto* data = new DetectRgbaWorkData();
    data->deferred = deferred;
    data->engine = LookupEngine(handle);
    data->rgba = std::move(rgba);
    data->width = width;
    data->height = height;
    data->conf_threshold = static_cast<float>(conf);
    data->nms_threshold = static_cast<float>(nms);

    napi_value work_name = MakeNapiString(env, "RknnDetectRgba");
    napi_create_async_work(env, nullptr, work_name, ExecuteDetectRgba, CompleteDetectRgba, data, &data->work);
    napi_queue_async_work(env, data->work);
    return promise;
}

// --- Async Benchmark RGBA ---
struct BenchmarkWorkData {
    napi_async_work work = nullptr;
    napi_deferred deferred = nullptr;
    std::shared_ptr<RknnEngine> engine;
    std::vector<uint8_t> rgba;
    int32_t width = 0;
    int32_t height = 0;
    int32_t warmup_runs = 5;
    int32_t timed_runs = 30;
    float conf_threshold = 0.25f;
    float nms_threshold = 0.45f;
    std::string json_result;
};

void ExecuteBenchmark(napi_env, void* raw) {
    auto* data = static_cast<BenchmarkWorkData*>(raw);
    try {
        if (data->engine == nullptr) {
            data->json_result = "{\"ok\":false,\"error\":\"Invalid engine handle\"}";
            return;
        }
        const uint64_t required = static_cast<uint64_t>(data->width) * static_cast<uint64_t>(data->height) * 4ULL;
        if (data->width <= 0 || data->height <= 0 || data->rgba.size() < required) {
            data->json_result = "{\"ok\":false,\"error\":\"Invalid RGBA buffer size\"}";
            return;
        }
        data->json_result = data->engine->RunBenchmarkRgba(
            data->rgba.data(),
            data->width,
            data->height,
            data->warmup_runs,
            data->timed_runs,
            data->conf_threshold,
            data->nms_threshold);
    } catch (const std::exception& e) {
        data->json_result = std::string("{\"ok\":false,\"error\":\"") + e.what() + "\"}";
    } catch (...) {
        data->json_result = "{\"ok\":false,\"error\":\"Unknown native exception\"}";
    }
}

void CompleteBenchmark(napi_env env, napi_status, void* raw) {
    auto* data = static_cast<BenchmarkWorkData*>(raw);
    napi_value out = MakeNapiString(env, data->json_result);
    napi_resolve_deferred(env, data->deferred, out);
    napi_delete_async_work(env, data->work);
    delete data;
}

napi_value NapiRunBenchmarkRgba(napi_env env, napi_callback_info info) {
    size_t argc = 8;
    napi_value args[8] = {};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

    napi_deferred deferred = nullptr;
    napi_value promise = nullptr;
    napi_create_promise(env, &deferred, &promise);

    int32_t handle = 0;
    int32_t width = 0;
    int32_t height = 0;
    int32_t warmup_runs = 5;
    int32_t timed_runs = 30;
    double conf = 0.25;
    double nms = 0.45;
    std::vector<uint8_t> rgba;

    if (argc < 8 ||
        napi_get_value_int32(env, args[0], &handle) != napi_ok ||
        !ReadBufferBytes(env, args[1], &rgba) ||
        napi_get_value_int32(env, args[2], &width) != napi_ok ||
        napi_get_value_int32(env, args[3], &height) != napi_ok ||
        napi_get_value_int32(env, args[4], &warmup_runs) != napi_ok ||
        napi_get_value_int32(env, args[5], &timed_runs) != napi_ok ||
        napi_get_value_double(env, args[6], &conf) != napi_ok ||
        napi_get_value_double(env, args[7], &nms) != napi_ok) {
        napi_resolve_deferred(env, deferred, MakeNapiString(env, "{\"ok\":false,\"error\":\"Invalid benchmark args\"}"));
        return promise;
    }

    auto* data = new BenchmarkWorkData();
    data->deferred = deferred;
    data->engine = LookupEngine(handle);
    data->rgba = std::move(rgba);
    data->width = width;
    data->height = height;
    data->warmup_runs = warmup_runs;
    data->timed_runs = timed_runs;
    data->conf_threshold = static_cast<float>(conf);
    data->nms_threshold = static_cast<float>(nms);

    napi_value work_name = MakeNapiString(env, "RknnRunBenchmark");
    napi_create_async_work(env, nullptr, work_name, ExecuteBenchmark, CompleteBenchmark, data, &data->work);
    napi_queue_async_work(env, data->work);
    return promise;
}


// ---- PP-OCRv4 RKNN NAPI bindings ----
int32_t RegisterOcrEngine(std::shared_ptr<rknn_yolo::RknnOcrEngine> engine) {
    std::lock_guard<std::mutex> lock(g_table_mutex);
    int32_t h = g_next_handle++;
    if (h <= 0) {
        g_next_handle = 1;
        h = g_next_handle++;
    }
    g_ocr_engines[h] = std::move(engine);
    return h;
}

std::shared_ptr<rknn_yolo::RknnOcrEngine> LookupOcrEngine(int32_t handle) {
    if (handle <= 0) return nullptr;
    std::lock_guard<std::mutex> lock(g_table_mutex);
    auto it = g_ocr_engines.find(handle);
    return (it != g_ocr_engines.end()) ? it->second : nullptr;
}

void RemoveOcrEngine(int32_t handle) {
    std::shared_ptr<rknn_yolo::RknnOcrEngine> removed;
    {
        std::lock_guard<std::mutex> lock(g_table_mutex);
        auto it = g_ocr_engines.find(handle);
        if (it != g_ocr_engines.end()) {
            removed = std::move(it->second);
            g_ocr_engines.erase(it);
        }
    }
}

std::string EscapeJsonString(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) out += ' ';
        else out += static_cast<char>(c);
    }
    return out;
}

struct InitOcrWorkData {
    napi_async_work work = nullptr;
    napi_deferred deferred = nullptr;
    std::string det_path;
    std::string rec_path;
    std::string dict_path;
    int32_t handle = 0;
};

void ExecuteInitOcr(napi_env /*env*/, void* raw) {
    auto* data = static_cast<InitOcrWorkData*>(raw);
    auto engine = std::make_shared<rknn_yolo::RknnOcrEngine>();
    std::string err;
    if (engine->Init(data->det_path, data->rec_path, data->dict_path, err)) {
        data->handle = RegisterOcrEngine(std::move(engine));
    } else {
        SetInitError(err);
        RKNN_LOGE(kLogTag, "initOcrEngine failed: %s", err.c_str());
    }
}

void CompleteInitOcr(napi_env env, napi_status /*status*/, void* raw) {
    auto* data = static_cast<InitOcrWorkData*>(raw);
    napi_value val = nullptr;
    napi_create_int32(env, data->handle, &val);
    napi_resolve_deferred(env, data->deferred, val);
    napi_delete_async_work(env, data->work);
    delete data;
}

napi_value NapiInitOcrEngine(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

    napi_deferred deferred = nullptr;
    napi_value promise = nullptr;
    napi_create_promise(env, &deferred, &promise);

    std::string det_path, rec_path, dict_path;
    if (argc < 3 ||
        !ReadStringArg(env, args[0], &det_path) ||
        !ReadStringArg(env, args[1], &rec_path) ||
        !ReadStringArg(env, args[2], &dict_path)) {
        napi_value zero = nullptr;
        napi_create_int32(env, 0, &zero);
        napi_resolve_deferred(env, deferred, zero);
        return promise;
    }

    auto* data = new InitOcrWorkData();
    data->deferred = deferred;
    data->det_path = std::move(det_path);
    data->rec_path = std::move(rec_path);
    data->dict_path = std::move(dict_path);

    napi_value work_name = MakeNapiString(env, "RknnInitOcrEngine");
    napi_create_async_work(env, nullptr, work_name, ExecuteInitOcr, CompleteInitOcr, data, &data->work);
    napi_queue_async_work(env, data->work);
    return promise;
}

napi_value NapiReleaseOcrEngine(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    int32_t handle = 0;
    if (argc >= 1 && napi_get_value_int32(env, args[0], &handle) == napi_ok) {
        RemoveOcrEngine(handle);
    }
    napi_value undef = nullptr;
    napi_get_undefined(env, &undef);
    return undef;
}

struct OcrDetectWorkData {
    napi_async_work work = nullptr;
    napi_deferred deferred = nullptr;
    std::shared_ptr<rknn_yolo::RknnOcrEngine> engine;
    std::vector<uint8_t> yuv;
    int32_t width = 0;
    int32_t height = 0;
    int32_t rotation_deg = 0;
    bool mirror_h = false;
    int32_t row_stride = 0;
    bool is_nv12 = false;
    float min_rec_score = 0.50f;
    std::string json_out;
};

void ExecuteOcrDetect(napi_env /*env*/, void* raw) {
    auto* data = static_cast<OcrDetectWorkData*>(raw);
    if (!data->engine) {
        data->json_out = "{\"ok\":false,\"error\":\"Invalid OCR handle\",\"items\":[]}";
        return;
    }
    auto res = data->engine->DetectYuv420Sp(
        data->yuv.data(), data->yuv.size(),
        data->width, data->height, data->row_stride, data->is_nv12,
        data->rotation_deg, data->mirror_h, data->min_rec_score, 8);
    char hdr[192];
    std::snprintf(hdr, sizeof(hdr),
                  "{\"ok\":%s,\"detMs\":%.2f,\"recMs\":%.2f,\"totalMs\":%.2f,\"items\":[",
                  res.ok ? "true" : "false", res.det_ms, res.rec_ms, res.total_ms);
    std::string out(hdr);
    for (size_t i = 0; i < res.items.size(); ++i) {
        const auto& it = res.items[i];
        if (i > 0) out += ",";
        char box_buf[192];
        std::snprintf(box_buf, sizeof(box_buf),
                      "{\"left\":%.4f,\"top\":%.4f,\"right\":%.4f,\"bottom\":%.4f,\"detScore\":%.3f,\"score\":%.3f,\"text\":\"",
                      it.left, it.top, it.right, it.bottom, it.det_score, it.rec_score);
        out += box_buf;
        out += EscapeJsonString(it.text);
        out += "\"}";
    }
    out += "]}";
    data->json_out = std::move(out);
}

void CompleteOcrDetect(napi_env env, napi_status /*status*/, void* raw) {
    auto* data = static_cast<OcrDetectWorkData*>(raw);
    napi_resolve_deferred(env, data->deferred, MakeNapiString(env, data->json_out));
    napi_delete_async_work(env, data->work);
    delete data;
}

napi_value NapiDetectOcrYuv420Sp(napi_env env, napi_callback_info info) {
    size_t argc = 9;
    napi_value args[9] = {nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

    napi_deferred deferred = nullptr;
    napi_value promise = nullptr;
    napi_create_promise(env, &deferred, &promise);

    int32_t handle = 0, width = 0, height = 0, rot = 0, row_stride = 0;
    bool mirror_h = false, is_nv12 = false;
    double min_score = 0.50;
    std::vector<uint8_t> yuv;

    if (argc < 9 ||
        napi_get_value_int32(env, args[0], &handle) != napi_ok ||
        !ReadBufferBytes(env, args[1], &yuv) ||
        napi_get_value_int32(env, args[2], &width) != napi_ok ||
        napi_get_value_int32(env, args[3], &height) != napi_ok ||
        napi_get_value_int32(env, args[4], &rot) != napi_ok ||
        napi_get_value_bool(env, args[5], &mirror_h) != napi_ok ||
        napi_get_value_int32(env, args[6], &row_stride) != napi_ok ||
        napi_get_value_bool(env, args[7], &is_nv12) != napi_ok ||
        napi_get_value_double(env, args[8], &min_score) != napi_ok) {
        napi_resolve_deferred(env, deferred, MakeNapiString(env, "{\"ok\":false,\"error\":\"Invalid OCR args\",\"items\":[]}"));
        return promise;
    }

    auto* data = new OcrDetectWorkData();
    data->deferred = deferred;
    data->engine = LookupOcrEngine(handle);
    data->yuv = std::move(yuv);
    data->width = width;
    data->height = height;
    data->rotation_deg = rot;
    data->mirror_h = mirror_h;
    data->row_stride = row_stride;
    data->is_nv12 = is_nv12;
    data->min_rec_score = static_cast<float>(min_score);

    napi_value work_name = MakeNapiString(env, "RknnDetectOcrYuv420Sp");
    napi_create_async_work(env, nullptr, work_name, ExecuteOcrDetect, CompleteOcrDetect, data, &data->work);
    napi_queue_async_work(env, data->work);
    return promise;
}

struct InitLowLightWorkData {
    napi_async_work work = nullptr;
    napi_deferred deferred = nullptr;
    std::shared_ptr<RknnEngine> engine;
    std::string model_path;
    bool ok = false;
};

void ExecuteInitLowLight(napi_env, void* raw) {
    auto* data = static_cast<InitLowLightWorkData*>(raw);
    if (data->engine) {
        data->ok = data->engine->InitLowLight(data->model_path);
    }
}

void CompleteInitLowLight(napi_env env, napi_status, void* raw) {
    auto* data = static_cast<InitLowLightWorkData*>(raw);
    napi_value res = nullptr;
    napi_get_boolean(env, data->ok, &res);
    napi_resolve_deferred(env, data->deferred, res);
    napi_delete_async_work(env, data->work);
    delete data;
}

napi_value NapiInitLowLight(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2] = {nullptr, nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    napi_deferred deferred = nullptr;
    napi_value promise = nullptr;
    napi_create_promise(env, &deferred, &promise);
    int32_t handle = 0;
    std::string model_path;
    if (argc < 2 ||
        napi_get_value_int32(env, args[0], &handle) != napi_ok ||
        !ReadStringArg(env, args[1], &model_path)) {
        napi_value f = nullptr;
        napi_get_boolean(env, false, &f);
        napi_resolve_deferred(env, deferred, f);
        return promise;
    }
    auto* data = new InitLowLightWorkData();
    data->deferred = deferred;
    data->engine = LookupEngine(handle);
    data->model_path = std::move(model_path);
    napi_value work_name = MakeNapiString(env, "RknnInitLowLight");
    napi_create_async_work(env, nullptr, work_name, ExecuteInitLowLight, CompleteInitLowLight, data, &data->work);
    napi_queue_async_work(env, data->work);
    return promise;
}

napi_value NapiSetLowLightMode(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2] = {nullptr, nullptr};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    int32_t handle = 0;
    int32_t mode_code = 0;
    bool ok = false;
    if (argc >= 2 &&
        napi_get_value_int32(env, args[0], &handle) == napi_ok &&
        napi_get_value_int32(env, args[1], &mode_code) == napi_ok &&
        mode_code >= static_cast<int32_t>(LowLightMode::OFF) &&
        mode_code <= static_cast<int32_t>(LowLightMode::ON)) {
        auto engine = LookupEngine(handle);
        if (engine) {
            engine->SetLowLightMode(static_cast<LowLightMode>(mode_code));
            ok = true;
        }
    }
    napi_value out = nullptr;
    napi_get_boolean(env, ok, &out);
    return out;
}

EXTERN_C_START
static napi_value InitModule(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        {"initEngine", nullptr, NapiInitEngine, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"releaseEngine", nullptr, NapiReleaseEngine, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"setCoreMode", nullptr, NapiSetCoreMode, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"initLowLight", nullptr, NapiInitLowLight, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"setLowLightMode", nullptr, NapiSetLowLightMode, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"getLastError", nullptr, NapiGetLastError, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"getModelInfo", nullptr, NapiGetModelInfo, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"detectYuv420Sp", nullptr, NapiDetectYuv420Sp, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"detectRgba", nullptr, NapiDetectRgba, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"runBenchmarkRgba", nullptr, NapiRunBenchmarkRgba, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"initOcrEngine", nullptr, NapiInitOcrEngine, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"releaseOcrEngine", nullptr, NapiReleaseOcrEngine, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"detectOcrYuv420Sp", nullptr, NapiDetectOcrYuv420Sp, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
    return exports;
}
EXTERN_C_END

static napi_module g_rknnYoloModule = {
    .nm_version = 1,
    .nm_flags = 0,
    .nm_filename = nullptr,
    .nm_register_func = InitModule,
    .nm_modname = "rknn_yolo_napi",
    .nm_priv = nullptr,
    .reserved = {0},
};

}  // namespace

extern "C" __attribute__((constructor)) void RegisterRknnYoloNapiModule(void) {
    napi_module_register(&g_rknnYoloModule);
}
