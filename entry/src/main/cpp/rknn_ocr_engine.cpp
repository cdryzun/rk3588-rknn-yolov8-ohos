#include "rknn_ocr_engine.h"

#include <chrono>
#include <cstring>
#include <fstream>

#include "ohos_log.h"

namespace rknn_yolo {

namespace {

constexpr const char* kOcrTag = "RknnOcrEngine";
using SteadyClock = std::chrono::steady_clock;

double ElapsedMs(SteadyClock::time_point t0, SteadyClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

bool ReadFileToBytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

}  // namespace

RknnOcrEngine::~RknnOcrEngine() {
    Release();
}

bool RknnOcrEngine::InitSingleModel(
    const std::string& path,
    rknn_context& out_ctx,
    rknn_tensor_attr& out_in_attr,
    rknn_tensor_attr& out_out_attr,
    std::string& out_error) {
    auto& loader = rknnyolo::RknnRuntimeLoader::Instance();
    const auto& api = loader.Api();
    std::vector<uint8_t> model_bytes;
    if (!ReadFileToBytes(path, model_bytes)) {
        out_error = "Failed to read OCR model: " + path;
        return false;
    }
    rknn_context ctx = 0;
    const int rc = api.init(&ctx, model_bytes.data(), static_cast<uint32_t>(model_bytes.size()), 0, nullptr);
    if (rc != RKNN_SUCC) {
        out_error = "rknn_init failed for " + path + " (rc=" + std::to_string(rc) + ")";
        return false;
    }
    if (api.set_core_mask) {
        api.set_core_mask(ctx, RKNN_NPU_CORE_0_1_2);
    }

    rknn_input_output_num io{};
    if (api.query(ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) != RKNN_SUCC ||
        io.n_input < 1 || io.n_output < 1) {
        api.destroy(ctx);
        out_error = "Invalid IO count for OCR model: " + path;
        return false;
    }
    std::memset(&out_in_attr, 0, sizeof(out_in_attr));
    out_in_attr.index = 0;
    std::memset(&out_out_attr, 0, sizeof(out_out_attr));
    out_out_attr.index = 0;
    if (api.query(ctx, RKNN_QUERY_INPUT_ATTR, &out_in_attr, sizeof(out_in_attr)) != RKNN_SUCC ||
        api.query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_out_attr, sizeof(out_out_attr)) != RKNN_SUCC) {
        api.destroy(ctx);
        out_error = "Failed to query tensor attrs for OCR model: " + path;
        return false;
    }
    out_ctx = ctx;
    return true;
}

bool RknnOcrEngine::Init(
    const std::string& det_model_path,
    const std::string& rec_model_path,
    const std::string& dict_path,
    std::string& out_error) {
    std::lock_guard<std::mutex> lock(mutex_);
    Release();

    auto& loader = rknnyolo::RknnRuntimeLoader::Instance();
    if (!loader.EnsureLoaded(&out_error)) {
        last_error_ = out_error;
        return false;
    }
    if (!LoadOcrDictionary(dict_path, dict_)) {
        out_error = "Failed to load OCR dictionary: " + dict_path;
        last_error_ = out_error;
        return false;
    }
    if (!InitSingleModel(det_model_path, det_ctx_, det_in_attr_, det_out_attr_, out_error)) {
        last_error_ = out_error;
        Release();
        return false;
    }
    if (!InitSingleModel(rec_model_path, rec_ctx_, rec_in_attr_, rec_out_attr_, out_error)) {
        last_error_ = out_error;
        Release();
        return false;
    }

    if (det_in_attr_.n_dims == 4) {
        det_h_ = static_cast<int>(det_in_attr_.dims[1]);
        det_w_ = static_cast<int>(det_in_attr_.dims[2]);
    }
    if (rec_in_attr_.n_dims == 4) {
        rec_h_ = static_cast<int>(rec_in_attr_.dims[1]);
        rec_w_ = static_cast<int>(rec_in_attr_.dims[2]);
    }
    if (rec_out_attr_.n_dims >= 3) {
        rec_seq_len_ = static_cast<int>(rec_out_attr_.dims[1]);
        rec_num_classes_ = static_cast<int>(rec_out_attr_.dims[2]);
    }

    det_rgb_.resize(static_cast<size_t>(det_w_) * static_cast<size_t>(det_h_) * 3);
    rec_rgb_.resize(static_cast<size_t>(rec_w_) * static_cast<size_t>(rec_h_) * 3);
    rec_float_.resize(rec_rgb_.size());
    initialized_ = true;
    RKNN_LOGI(kOcrTag, "RKNN OCR ready: det=%dx%d rec=%dx%d out=[1,%d,%d] dict=%zu",
              det_w_, det_h_, rec_w_, rec_h_, rec_seq_len_, rec_num_classes_, dict_.size());
    return true;
}

void RknnOcrEngine::Release() {
    auto& loader = rknnyolo::RknnRuntimeLoader::Instance();
    const auto& api = loader.Api();
    if (det_ctx_ != 0 && api.destroy) {
        api.destroy(det_ctx_);
    }
    if (rec_ctx_ != 0 && api.destroy) {
        api.destroy(rec_ctx_);
    }
    det_ctx_ = 0;
    rec_ctx_ = 0;
    dict_.clear();
    initialized_ = false;
}

OcrFrameResult RknnOcrEngine::DetectYuv420Sp(
    const uint8_t* yuv_data,
    size_t yuv_size,
    int width,
    int height,
    int row_stride,
    bool is_nv12,
    int rotation_deg,
    bool mirror_horizontal,
    float min_rec_score,
    int max_boxes) {
    std::lock_guard<std::mutex> lock(mutex_);
    OcrFrameResult res;
    if (!initialized_) {
        res.error = "OCR engine not initialized";
        return res;
    }
    const int stride = (row_stride >= width) ? row_stride : width;
    const size_t min_bytes = static_cast<size_t>(stride) * static_cast<size_t>(height) * 3 / 2;
    if (!yuv_data || yuv_size < min_bytes || width <= 0 || height <= 0) {
        res.error = "Invalid YUV420SP buffer for OCR";
        return res;
    }

    const auto& api = rknnyolo::RknnRuntimeLoader::Instance().Api();
    const auto t_start = SteadyClock::now();

    int up_w = 0;
    int up_h = 0;
    ConvertYuv420SpToUprightRgb(
        yuv_data, width, height, stride, is_nv12, rotation_deg, mirror_horizontal,
        upright_rgb_, up_w, up_h);

    ResizeRgbBilinear(upright_rgb_.data(), up_w, up_h, det_rgb_.data(), det_w_, det_h_);

    const auto t_det0 = SteadyClock::now();
    rknn_input det_in{};
    det_in.index = 0;
    det_in.type = RKNN_TENSOR_UINT8;
    det_in.fmt = RKNN_TENSOR_NHWC;
    det_in.size = static_cast<uint32_t>(det_rgb_.size());
    det_in.buf = det_rgb_.data();

    if (api.inputs_set(det_ctx_, 1, &det_in) != RKNN_SUCC ||
        api.run(det_ctx_, nullptr) != RKNN_SUCC) {
        res.error = "PP-OCR det run failed";
        return res;
    }
    rknn_output det_out{};
    det_out.index = 0;
    det_out.want_float = 1;
    if (api.outputs_get(det_ctx_, 1, &det_out, nullptr) != RKNN_SUCC || !det_out.buf) {
        res.error = "PP-OCR det outputs_get failed";
        return res;
    }

    const int out_h = (det_out_attr_.n_dims == 4) ? static_cast<int>(det_out_attr_.dims[2]) : det_h_;
    const int out_w = (det_out_attr_.n_dims == 4) ? static_cast<int>(det_out_attr_.dims[3]) : det_w_;
    std::vector<OcrDetBox> boxes = ExtractDbTextBoxes(
        static_cast<const float*>(det_out.buf), out_w, out_h, 0.20f, 0.40f, 2.25f, max_boxes);
    api.outputs_release(det_ctx_, 1, &det_out);
    const auto t_det1 = SteadyClock::now();
    res.det_ms = ElapsedMs(t_det0, t_det1);

    const auto t_rec0 = SteadyClock::now();
    for (const auto& box : boxes) {
        CropAndResizeForOcrRec(
            upright_rgb_.data(), up_w, up_h, box, rec_rgb_.data(), rec_w_, rec_h_);

        rknn_input rec_in{};
        rec_in.index = 0;
        rec_in.fmt = RKNN_TENSOR_NHWC;
        // PP-OCRv6/v5 logits models fold normalization into the graph and take raw 0..255 UINT8;
        // PP-OCRv4 mobile (6625 classes) takes [0..1] FLOAT32.
        const bool is_logits_rec = (rec_num_classes_ > 10000);
        const bool rec_needs_float = !is_logits_rec &&
            (rec_in_attr_.type == RKNN_TENSOR_FLOAT16 || rec_in_attr_.type == RKNN_TENSOR_FLOAT32);
        if (rec_needs_float) {
            constexpr float kInv255 = 1.0f / 255.0f;
            for (size_t pi = 0; pi < rec_rgb_.size(); ++pi) {
                rec_float_[pi] = static_cast<float>(rec_rgb_[pi]) * kInv255;
            }
            rec_in.type = RKNN_TENSOR_FLOAT32;
            rec_in.size = static_cast<uint32_t>(rec_float_.size() * sizeof(float));
            rec_in.buf = rec_float_.data();
        } else {
            rec_in.type = RKNN_TENSOR_UINT8;
            rec_in.size = static_cast<uint32_t>(rec_rgb_.size());
            rec_in.buf = rec_rgb_.data();
        }

        if (api.inputs_set(rec_ctx_, 1, &rec_in) != RKNN_SUCC ||
            api.run(rec_ctx_, nullptr) != RKNN_SUCC) {
            continue;
        }
        rknn_output rec_out{};
        rec_out.index = 0;
        rec_out.want_float = 1;
        if (api.outputs_get(rec_ctx_, 1, &rec_out, nullptr) != RKNN_SUCC || !rec_out.buf) {
            continue;
        }

        float rec_score = 0.0f;
        std::string text = DecodeCtcGreedy(
            static_cast<const float*>(rec_out.buf), rec_seq_len_, rec_num_classes_, dict_, rec_score, is_logits_rec);
        api.outputs_release(rec_ctx_, 1, &rec_out);

        if (!text.empty() && rec_score >= min_rec_score) {
            OcrTextResult item;
            item.left = box.left;
            item.top = box.top;
            item.right = box.right;
            item.bottom = box.bottom;
            item.det_score = box.score;
            item.rec_score = rec_score;
            item.text = std::move(text);
            res.items.push_back(std::move(item));
        }
    }
    res.items = MergeAdjacentTextLines(res.items);
    const auto t_end = SteadyClock::now();
    res.rec_ms = ElapsedMs(t_rec0, t_end);
    res.total_ms = ElapsedMs(t_start, t_end);
    res.ok = true;
    return res;
}

}  // namespace rknn_yolo
