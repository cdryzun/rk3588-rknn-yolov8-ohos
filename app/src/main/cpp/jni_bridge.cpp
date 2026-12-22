#include <android/log.h>
#include <jni.h>

#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "rknn_contract.h"
#include "rknn_engine.h"

namespace {

using rknnyolo::CoreMode;
using rknnyolo::InferenceResult;
using rknnyolo::PreprocessBackend;
using rknnyolo::RknnEngine;
using rknnyolo::kWireBoxFloats;
using rknnyolo::kWireHeaderFloats;

constexpr const char* kLogTag = "RknnYoloNative";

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

class ScopedUtfString {
public:
    ScopedUtfString(JNIEnv* env, jstring jstr) : env_(env), jstr_(jstr) {
        if (env_ != nullptr && jstr_ != nullptr) {
            chars_ = env_->GetStringUTFChars(jstr_, nullptr);
        }
    }

    ~ScopedUtfString() {
        if (env_ != nullptr && jstr_ != nullptr && chars_ != nullptr) {
            env_->ReleaseStringUTFChars(jstr_, chars_);
        }
    }

    ScopedUtfString(const ScopedUtfString&) = delete;
    ScopedUtfString& operator=(const ScopedUtfString&) = delete;

    const char* Get() const { return chars_; }

private:
    JNIEnv* env_ = nullptr;
    jstring jstr_ = nullptr;
    const char* chars_ = nullptr;
};

class ScopedByteArrayReadOnly {
public:
    ScopedByteArrayReadOnly(JNIEnv* env, jbyteArray array) : env_(env), array_(array) {
        if (env_ != nullptr && array_ != nullptr) {
            length_ = env_->GetArrayLength(array_);
            bytes_ = env_->GetByteArrayElements(array_, nullptr);
        }
    }

    ~ScopedByteArrayReadOnly() {
        if (env_ != nullptr && array_ != nullptr && bytes_ != nullptr) {
            env_->ReleaseByteArrayElements(array_, bytes_, JNI_ABORT);
        }
    }

    ScopedByteArrayReadOnly(const ScopedByteArrayReadOnly&) = delete;
    ScopedByteArrayReadOnly& operator=(const ScopedByteArrayReadOnly&) = delete;

    const uint8_t* Data() const { return reinterpret_cast<const uint8_t*>(bytes_); }
    jsize Length() const { return length_; }

private:
    JNIEnv* env_ = nullptr;
    jbyteArray array_ = nullptr;
    jbyte* bytes_ = nullptr;
    jsize length_ = 0;
};

bool ParseCoreMode(jint code, CoreMode* out) {
    if (code < static_cast<jint>(CoreMode::AUTO) ||
        code > static_cast<jint>(CoreMode::POOL_3_CORES)) {
        return false;
    }
    *out = static_cast<CoreMode>(code);
    return true;
}

RknnEngine* EngineFromHandle(jlong handle) {
    if (handle == 0) return nullptr;
    return reinterpret_cast<RknnEngine*>(static_cast<uintptr_t>(handle));
}

jfloatArray PackInferenceResult(JNIEnv* env, const InferenceResult& result) {
    if (env == nullptr) return nullptr;
    const size_t count = result.ok ? result.detections.size() : 0;
    const size_t total_floats =
        static_cast<size_t>(kWireHeaderFloats) + count * static_cast<size_t>(kWireBoxFloats);

    std::vector<jfloat> wire(total_floats, 0.0f);
    wire[0] = result.ok ? 1.0f : -1.0f;
    wire[1] = result.preprocess_ms;
    wire[2] = result.infer_ms;
    wire[3] = result.postprocess_ms;
    wire[4] = static_cast<jfloat>(static_cast<int32_t>(result.backend));
    wire[5] = static_cast<jfloat>(count);

    size_t offset = static_cast<size_t>(kWireHeaderFloats);
    for (size_t i = 0; i < count; ++i) {
        const auto& box = result.detections[i];
        wire[offset + 0] = box.left;
        wire[offset + 1] = box.top;
        wire[offset + 2] = box.right;
        wire[offset + 3] = box.bottom;
        wire[offset + 4] = box.score;
        wire[offset + 5] = static_cast<jfloat>(box.class_id);
        offset += static_cast<size_t>(kWireBoxFloats);
    }

    jfloatArray out = env->NewFloatArray(static_cast<jsize>(wire.size()));
    if (out == nullptr) {
        return nullptr;
    }
    env->SetFloatArrayRegion(out, 0, static_cast<jsize>(wire.size()), wire.data());
    return out;
}

jfloatArray MakeErrorWire(JNIEnv* env) {
    if (env == nullptr) return nullptr;
    jfloat wire[kWireHeaderFloats] = {
        -1.0f,
        0.0f,
        0.0f,
        0.0f,
        static_cast<jfloat>(static_cast<int32_t>(PreprocessBackend::UNKNOWN)),
        0.0f,
    };
    jfloatArray out = env->NewFloatArray(kWireHeaderFloats);
    if (out == nullptr) {
        return nullptr;
    }
    env->SetFloatArrayRegion(out, 0, kWireHeaderFloats, wire);
    return out;
}

bool ValidBufferSize(jsize actual_len, uint64_t required_bytes) {
    return actual_len >= 0 && static_cast<uint64_t>(actual_len) >= required_bytes;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_opi5p_rknnyolo_nativebridge_RknnNativeBridge_nativeInit(JNIEnv* env,
                                                                 jobject,
                                                                 jstring model_path,
                                                                 jint core_mode) {
    try {
        if (model_path == nullptr) {
            SetInitError("modelPath is null");
            __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeInit: modelPath is null");
            return 0;
        }

        CoreMode mode = CoreMode::AUTO;
        if (!ParseCoreMode(core_mode, &mode)) {
            SetInitError("Invalid coreMode: " + std::to_string(core_mode));
            __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeInit: invalid coreMode %d", core_mode);
            return 0;
        }

        ScopedUtfString path_utf(env, model_path);
        if (path_utf.Get() == nullptr) {
            SetInitError("Failed to read modelPath UTF chars");
            return 0;
        }

        auto engine = std::make_unique<RknnEngine>();
        if (!engine->Init(path_utf.Get(), mode)) {
            const std::string err = engine->GetLastError();
            SetInitError(err);
            __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeInit failed: %s", err.c_str());
            return 0;
        }

        SetInitError("");
        return static_cast<jlong>(reinterpret_cast<uintptr_t>(engine.release()));
    } catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeInit exception: %s", e.what());
        try {
            SetInitError(std::string("Native exception: ") + e.what());
        } catch (...) {
        }
        return 0;
    } catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeInit unknown exception");
        return 0;
    }
}

JNIEXPORT void JNICALL
Java_com_opi5p_rknnyolo_nativebridge_RknnNativeBridge_nativeRelease(JNIEnv*,
                                                                    jobject,
                                                                    jlong handle) {
    try {
        RknnEngine* engine = EngineFromHandle(handle);
        if (engine == nullptr) return;
        delete engine;
        __android_log_print(ANDROID_LOG_INFO, kLogTag, "RKNN engine released");
    } catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeRelease exception: %s", e.what());
    } catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeRelease unknown exception");
    }
}

JNIEXPORT jboolean JNICALL
Java_com_opi5p_rknnyolo_nativebridge_RknnNativeBridge_nativeSetCoreMode(JNIEnv*,
                                                                        jobject,
                                                                        jlong handle,
                                                                        jint core_mode) {
    try {
        RknnEngine* engine = EngineFromHandle(handle);
        CoreMode mode = CoreMode::AUTO;
        if (engine == nullptr || !ParseCoreMode(core_mode, &mode)) {
            return JNI_FALSE;
        }
        return engine->SetCoreMode(mode) ? JNI_TRUE : JNI_FALSE;
    } catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeSetCoreMode exception: %s", e.what());
        return JNI_FALSE;
    } catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeSetCoreMode unknown exception");
        return JNI_FALSE;
    }
}

JNIEXPORT jstring JNICALL
Java_com_opi5p_rknnyolo_nativebridge_RknnNativeBridge_nativeGetLastError(JNIEnv* env,
                                                                         jobject,
                                                                         jlong handle) {
    try {
        if (env == nullptr) return nullptr;
        RknnEngine* engine = EngineFromHandle(handle);
        const std::string err = (engine != nullptr) ? engine->GetLastError() : GetInitError();
        return env->NewStringUTF(err.c_str());
    } catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeGetLastError exception: %s", e.what());
        return env != nullptr ? env->NewStringUTF("Native exception") : nullptr;
    } catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeGetLastError unknown exception");
        return env != nullptr ? env->NewStringUTF("Unknown native exception") : nullptr;
    }
}

JNIEXPORT jstring JNICALL
Java_com_opi5p_rknnyolo_nativebridge_RknnNativeBridge_nativeGetModelInfo(JNIEnv* env,
                                                                         jobject,
                                                                         jlong handle) {
    try {
        if (env == nullptr) return nullptr;
        RknnEngine* engine = EngineFromHandle(handle);
        if (engine == nullptr) {
            return env->NewStringUTF("{}");
        }
        const std::string info = engine->GetModelInfoJson();
        return env->NewStringUTF(info.c_str());
    } catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeGetModelInfo exception: %s", e.what());
        return env != nullptr ? env->NewStringUTF("{}") : nullptr;
    } catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeGetModelInfo unknown exception");
        return env != nullptr ? env->NewStringUTF("{}") : nullptr;
    }
}

JNIEXPORT jfloatArray JNICALL
Java_com_opi5p_rknnyolo_nativebridge_RknnNativeBridge_nativeDetectNv21(JNIEnv* env,
                                                                       jobject,
                                                                       jlong handle,
                                                                       jbyteArray nv21,
                                                                       jint width,
                                                                       jint height,
                                                                       jint rotation_degrees,
                                                                       jboolean mirror_horizontal,
                                                                       jfloat conf_threshold,
                                                                       jfloat nms_threshold) {
    try {
        RknnEngine* engine = EngineFromHandle(handle);
        if (engine == nullptr || nv21 == nullptr || width <= 0 || height <= 0 ||
            (width % 2) != 0 || (height % 2) != 0 ||
            !std::isfinite(conf_threshold) || !std::isfinite(nms_threshold)) {
            return MakeErrorWire(env);
        }

        const uint64_t required_bytes =
            (static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 3ULL) / 2ULL;
        ScopedByteArrayReadOnly bytes(env, nv21);
        if (bytes.Data() == nullptr || !ValidBufferSize(bytes.Length(), required_bytes)) {
            __android_log_print(ANDROID_LOG_ERROR,
                                kLogTag,
                                "nativeDetectNv21: invalid buffer len=%d expected>=%llu",
                                bytes.Length(),
                                static_cast<unsigned long long>(required_bytes));
            return MakeErrorWire(env);
        }

        const InferenceResult res = engine->DetectNv21(bytes.Data(),
                                                       width,
                                                       height,
                                                       rotation_degrees,
                                                       mirror_horizontal == JNI_TRUE,
                                                       conf_threshold,
                                                       nms_threshold);
        return PackInferenceResult(env, res);
    } catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeDetectNv21 exception: %s", e.what());
        return MakeErrorWire(env);
    } catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeDetectNv21 unknown exception");
        return MakeErrorWire(env);
    }
}

JNIEXPORT jfloatArray JNICALL
Java_com_opi5p_rknnyolo_nativebridge_RknnNativeBridge_nativeDetectRgba(JNIEnv* env,
                                                                       jobject,
                                                                       jlong handle,
                                                                       jbyteArray rgba,
                                                                       jint width,
                                                                       jint height,
                                                                       jfloat conf_threshold,
                                                                       jfloat nms_threshold) {
    try {
        RknnEngine* engine = EngineFromHandle(handle);
        if (engine == nullptr || rgba == nullptr || width <= 0 || height <= 0 ||
            !std::isfinite(conf_threshold) || !std::isfinite(nms_threshold)) {
            return MakeErrorWire(env);
        }

        const uint64_t required_bytes =
            static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4ULL;
        ScopedByteArrayReadOnly bytes(env, rgba);
        if (bytes.Data() == nullptr || !ValidBufferSize(bytes.Length(), required_bytes)) {
            __android_log_print(ANDROID_LOG_ERROR,
                                kLogTag,
                                "nativeDetectRgba: invalid buffer len=%d expected>=%llu",
                                bytes.Length(),
                                static_cast<unsigned long long>(required_bytes));
            return MakeErrorWire(env);
        }

        const InferenceResult res =
            engine->DetectRgba(bytes.Data(), width, height, conf_threshold, nms_threshold);
        return PackInferenceResult(env, res);
    } catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeDetectRgba exception: %s", e.what());
        return MakeErrorWire(env);
    } catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeDetectRgba unknown exception");
        return MakeErrorWire(env);
    }
}

JNIEXPORT jstring JNICALL
Java_com_opi5p_rknnyolo_nativebridge_RknnNativeBridge_nativeRunBenchmarkRgba(JNIEnv* env,
                                                                             jobject,
                                                                             jlong handle,
                                                                             jbyteArray rgba,
                                                                             jint width,
                                                                             jint height,
                                                                             jint warmup_runs,
                                                                             jint timed_runs,
                                                                             jfloat conf_threshold,
                                                                             jfloat nms_threshold) {
    try {
        if (env == nullptr) return nullptr;
        RknnEngine* engine = EngineFromHandle(handle);
        if (engine == nullptr) {
            return env->NewStringUTF("{\"ok\":false,\"error\":\"Invalid engine handle\"}");
        }
        if (rgba == nullptr || width <= 0 || height <= 0 || warmup_runs < 0 || timed_runs <= 0 ||
            !std::isfinite(conf_threshold) || !std::isfinite(nms_threshold)) {
            return env->NewStringUTF("{\"ok\":false,\"error\":\"Invalid benchmark parameters\"}");
        }

        const uint64_t required_bytes =
            static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4ULL;
        ScopedByteArrayReadOnly bytes(env, rgba);
        if (bytes.Data() == nullptr || !ValidBufferSize(bytes.Length(), required_bytes)) {
            return env->NewStringUTF("{\"ok\":false,\"error\":\"RGBA buffer too small\"}");
        }

        const std::string json = engine->RunBenchmarkRgba(
            bytes.Data(), width, height, warmup_runs, timed_runs, conf_threshold, nms_threshold);
        return env->NewStringUTF(json.c_str());
    } catch (const std::exception& e) {
        __android_log_print(
            ANDROID_LOG_ERROR, kLogTag, "nativeRunBenchmarkRgba exception: %s", e.what());
        return env != nullptr
                   ? env->NewStringUTF("{\"ok\":false,\"error\":\"Native benchmark exception\"}")
                   : nullptr;
    } catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeRunBenchmarkRgba unknown exception");
        return env != nullptr
                   ? env->NewStringUTF("{\"ok\":false,\"error\":\"Unknown native exception\"}")
                   : nullptr;
    }
}

}  // extern "C"
