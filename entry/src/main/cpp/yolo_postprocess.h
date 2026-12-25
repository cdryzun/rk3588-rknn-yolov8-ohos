#ifndef OPI5P_YOLO_POSTPROCESS_H_
#define OPI5P_YOLO_POSTPROCESS_H_

#include <cstdint>
#include <vector>

#include "rknn_contract.h"

namespace rknnyolo {

struct OutputTensorView {
    const void* data = nullptr;
    bool is_int8 = false;
    int32_t zp = 0;
    float scale = 1.0f;
    int dims[4] = {0, 0, 0, 0};
    int n_dims = 0;
};

enum class OutputLayout : int32_t {
    UNKNOWN = 0,
    RKNN_ZOO_9_TENSOR = 1,
    DFL_6_TENSOR = 2,
    RAW_1_TENSOR = 3,
};

inline const char* OutputLayoutName(OutputLayout layout) {
    switch (layout) {
        case OutputLayout::RKNN_ZOO_9_TENSOR: return "RKNN_ZOO_9_TENSOR";
        case OutputLayout::DFL_6_TENSOR: return "DFL_6_TENSOR";
        case OutputLayout::RAW_1_TENSOR: return "RAW_1_TENSOR";
        case OutputLayout::UNKNOWN: return "UNKNOWN";
    }
    return "UNKNOWN";
}

OutputLayout DetectOutputLayout(const std::vector<OutputTensorView>& outputs);

std::vector<DetectionBox> PostprocessYolov8(const std::vector<OutputTensorView>& outputs,
                                            const LetterboxMeta& meta,
                                            float conf_threshold,
                                            float nms_threshold,
                                            int max_detections = 64);

}  // namespace rknnyolo

#endif  // OPI5P_YOLO_POSTPROCESS_H_
