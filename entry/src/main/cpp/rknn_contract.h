#ifndef OPI5P_RKNN_CONTRACT_H_
#define OPI5P_RKNN_CONTRACT_H_

#include <cstdint>
#include <string>
#include <vector>

namespace rknnyolo {

enum class CoreMode : int32_t {
    AUTO = 0,
    CORE_0 = 1,
    CORE_0_1 = 2,
    CORE_0_1_2 = 3,
    POOL_3_CORES = 4,
};

enum class PreprocessBackend : int32_t {
    UNKNOWN = 0,
    RGA = 1,
    CPU_FALLBACK = 2,
};

enum class LowLightMode : int32_t {
    OFF = 0,
    AUTO = 1,
    ON = 2,
};

struct LetterboxMeta {
    int src_w = 0;
    int src_h = 0;
    int dst_w = 640;
    int dst_h = 640;
    float scale = 1.0f;
    int pad_x = 0;
    int pad_y = 0;
};

struct DetectionBox {
    float left = 0.0f;   // Normalized [0, 1] in post-rotation upright image space
    float top = 0.0f;
    float right = 0.0f;
    float bottom = 0.0f;
    float score = 0.0f;
    int32_t class_id = -1;
};

struct InferenceResult {
    bool ok = false;
    float preprocess_ms = 0.0f;
    float infer_ms = 0.0f;
    float postprocess_ms = 0.0f;
    float enhance_ms = 0.0f;
    float mean_luma = 0.0f;
    bool lowlight_applied = false;
    PreprocessBackend backend = PreprocessBackend::UNKNOWN;
    std::vector<DetectionBox> detections;
    std::string error;
};

constexpr int kWireHeaderFloats = 9;
constexpr int kWireBoxFloats = 6;

inline const char* CoreModeName(CoreMode mode) {
    switch (mode) {
        case CoreMode::AUTO: return "AUTO";
        case CoreMode::CORE_0: return "CORE_0";
        case CoreMode::CORE_0_1: return "CORE_0_1";
        case CoreMode::CORE_0_1_2: return "CORE_0_1_2";
        case CoreMode::POOL_3_CORES: return "POOL_3_CORES";
    }
    return "AUTO";
}

inline const char* BackendName(PreprocessBackend backend) {
    switch (backend) {
        case PreprocessBackend::RGA: return "RGA";
        case PreprocessBackend::CPU_FALLBACK: return "CPU_FALLBACK";
        case PreprocessBackend::UNKNOWN: return "UNKNOWN";
    }
    return "UNKNOWN";
}

}  // namespace rknnyolo

#endif  // OPI5P_RKNN_CONTRACT_H_
