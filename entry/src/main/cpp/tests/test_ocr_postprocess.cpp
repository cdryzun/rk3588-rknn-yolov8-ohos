#include "ocr_postprocess.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace rknn_yolo;

static void TestExtractDbTextBoxes() {
    const int w = 120;
    const int h = 120;
    std::vector<float> prob(static_cast<size_t>(w * h), 0.01f);

    // Blob 1: strong text line at y=[20..30), x=[15..75)
    for (int y = 20; y < 30; ++y) {
        for (int x = 15; x < 75; ++x) {
            prob[y * w + x] = 0.85f;
        }
    }
    // Blob 2: second text line at y=[70..82), x=[30..95)
    for (int y = 70; y < 82; ++y) {
        for (int x = 30; x < 95; ++x) {
            prob[y * w + x] = 0.78f;
        }
    }
    // Tiny noise blob (3x3 = 9 px < 14) must be filtered out
    for (int y = 5; y < 8; ++y) {
        for (int x = 5; x < 8; ++x) {
            prob[y * w + x] = 0.95f;
        }
    }

    auto boxes = ExtractDbTextBoxes(prob.data(), w, h, 0.30f, 0.50f, 1.65f, 8);
    assert(boxes.size() == 2);
    // Reading order: Blob 1 before Blob 2
    assert(boxes[0].top < boxes[1].top);
    // Unclip should expand beyond raw [15/120 .. 75/120]
    assert(boxes[0].left < 15.0f / 120.0f);
    assert(boxes[0].right > 75.0f / 120.0f);
    assert(boxes[0].score > 0.80f);
    std::printf("[PASS] TestExtractDbTextBoxes\n");
}

static void TestDecodeCtcGreedy() {
    std::vector<std::string> dict = {
        "blank", "M", "e", "r", "y", " ", "C", "h", "i", "s", "t", "m", "a"
    };
    // Target: "Merry Christmas" with CTC repeats and blank separators between 'r','r'
    const std::vector<int> seq = {
        0, 1, 1, 2, 3, 0, 3, 4, 5, 6, 7, 3, 8, 9, 10, 11, 12, 9, 0
    };
    const int T = static_cast<int>(seq.size());
    const int C = static_cast<int>(dict.size());
    std::vector<float> probs(static_cast<size_t>(T * C), 0.001f);
    for (int t = 0; t < T; ++t) {
        probs[t * C + seq[t]] = 0.92f;
    }

    float avg_score = 0.0f;
    std::string decoded = DecodeCtcGreedy(probs.data(), T, C, dict, avg_score);
    assert(decoded == "Merry Christmas");
    assert(std::fabs(avg_score - 0.92f) < 1e-3f);
    std::printf("[PASS] TestDecodeCtcGreedy\n");
}

static void TestCropAndResizeForOcrRec() {
    const int src_w = 100;
    const int src_h = 100;
    std::vector<uint8_t> src(static_cast<size_t>(src_w * src_h * 3), 200);
    OcrDetBox box{0.1f, 0.2f, 0.5f, 0.4f, 0.9f};  // 40x20 (aspect 2:1)
    const int dst_w = 320;
    const int dst_h = 48;
    std::vector<uint8_t> dst(static_cast<size_t>(dst_w * dst_h * 3), 77);

    CropAndResizeForOcrRec(src.data(), src_w, src_h, box, dst.data(), dst_w, dst_h);
    // Left region (width ~96 px) filled with ~200, right padded region (>=120 px) must be 0
    assert(dst[(24 * dst_w + 10) * 3] == 200);
    assert(dst[(24 * dst_w + 250) * 3] == 0);
    std::printf("[PASS] TestCropAndResizeForOcrRec\n");
}


static void TestDecodeCtcLogitsSoftmax() {
    std::vector<std::string> dict = {"blank", "O", "K"};
    // Raw logits where winning logit is 6.0 and others are 0.0 -> softmax prob ~ 0.995
    std::vector<float> logits = {
        0.0f, 6.0f, 0.0f,
        0.0f, 0.0f, 6.0f
    };
    float score = 0.0f;
    std::string decoded = DecodeCtcGreedy(logits.data(), 2, 3, dict, score, true);
    assert(decoded == "OK");
    assert(score > 0.99f && score <= 1.0f);
    std::printf("[PASS] TestDecodeCtcLogitsSoftmax\n");
}

static void TestMergeAdjacentTextLines() {
    std::vector<OcrTextResult> lines = {
        {0.52f, 0.42f, 0.72f, 0.48f, 0.85f, 0.91f, "Merry"},
        {0.48f, 0.47f, 0.78f, 0.54f, 0.88f, 0.95f, "Christmas"},
        {0.05f, 0.10f, 0.25f, 0.15f, 0.90f, 0.96f, "Header"}
    };
    auto merged = MergeAdjacentTextLines(lines);
    assert(merged.size() == 2);
    assert(merged[0].text == "Header");
    assert(merged[1].text == "Merry Christmas");
    assert(std::fabs(merged[1].left - 0.48f) < 1e-4f);
    assert(std::fabs(merged[1].right - 0.78f) < 1e-4f);
    std::printf("[PASS] TestMergeAdjacentTextLines\n");
}

int main() {
    TestExtractDbTextBoxes();
    TestDecodeCtcGreedy();
    TestCropAndResizeForOcrRec();
    TestDecodeCtcLogitsSoftmax();
    TestMergeAdjacentTextLines();
    std::printf("All ocr_postprocess host unit tests passed.\n");
    return 0;
}
