#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "ocr_postprocess.h"
#include "rknn_loader.h"

namespace rknn_yolo {

struct OcrFrameResult {
    bool ok = false;
    double det_ms = 0.0;
    double rec_ms = 0.0;
    double total_ms = 0.0;
    std::vector<OcrTextResult> items;
    std::string error;
};

class RknnOcrEngine {
public:
    RknnOcrEngine() = default;
    ~RknnOcrEngine();

    RknnOcrEngine(const RknnOcrEngine&) = delete;
    RknnOcrEngine& operator=(const RknnOcrEngine&) = delete;

    bool Init(
        const std::string& det_model_path,
        const std::string& rec_model_path,
        const std::string& dict_path,
        std::string& out_error);

    void Release();

    OcrFrameResult DetectYuv420Sp(
        const uint8_t* yuv_data,
        size_t yuv_size,
        int width,
        int height,
        int row_stride,
        bool is_nv12,
        int rotation_deg,
        bool mirror_horizontal,
        float min_rec_score = 0.50f,
        int max_boxes = 8);

    std::string last_error() const { return last_error_; }

private:
    bool InitSingleModel(
        const std::string& path,
        rknn_context& out_ctx,
        rknn_tensor_attr& out_in_attr,
        rknn_tensor_attr& out_out_attr,
        std::string& out_error);

    std::mutex mutex_;
    rknn_context det_ctx_ = 0;
    rknn_context rec_ctx_ = 0;
    rknn_tensor_attr det_in_attr_{};
    rknn_tensor_attr det_out_attr_{};
    rknn_tensor_attr rec_in_attr_{};
    rknn_tensor_attr rec_out_attr_{};
    int det_w_ = 480;
    int det_h_ = 480;
    int rec_w_ = 320;
    int rec_h_ = 48;
    int rec_seq_len_ = 40;
    int rec_num_classes_ = 6625;
    std::vector<std::string> dict_;
    std::vector<uint8_t> upright_rgb_;
    std::vector<uint8_t> det_rgb_;
    std::vector<uint8_t> rec_rgb_;
    std::vector<float> rec_float_;
    std::string last_error_;
    bool initialized_ = false;
};

}  // namespace rknn_yolo
