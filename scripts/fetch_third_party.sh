#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CPP_DIR="${PROJECT_DIR}/entry/src/main/cpp"
RAWFILE_DIR="${PROJECT_DIR}/entry/src/main/resources/rawfile"

RKNN_INC_DIR="${CPP_DIR}/third_party/rknn/include"
RGA_INC_DIR="${CPP_DIR}/third_party/rga/include"
MODELS_DIR="${RAWFILE_DIR}/models"
IMAGES_DIR="${RAWFILE_DIR}/test_images"
LABELS_DIR="${RAWFILE_DIR}/labels"

mkdir -p "${RKNN_INC_DIR}" "${RGA_INC_DIR}" "${MODELS_DIR}" "${IMAGES_DIR}" "${LABELS_DIR}"

CURRENT_TMP=""
cleanup_tmp() {
    if [[ -n "${CURRENT_TMP}" ]]; then
        rm -f "${CURRENT_TMP}"
        CURRENT_TMP=""
    fi
}
trap cleanup_tmp EXIT INT TERM

RKNN_TAG="v2.3.2"
ZOO_COMMIT="837db8e992815ff8647eadb709f07067f4bc3a71"
HF_COMMIT="2da13883d02a35bdbfa6a56f2e5e8ddbb684e58d"
HF_YOLO11_COMMIT="fb22e5128607a21640afd4a93dc2ac80fe8a3fd9"
HF_PPOCR_COMMIT="c5470a91f883a7437d1225ba04c09d4cdbf4de13"
RKNN_BASE="https://raw.githubusercontent.com/airockchip/rknn-toolkit2/${RKNN_TAG}/rknpu2/runtime/Linux/librknn_api"
ZOO_BASE="https://raw.githubusercontent.com/airockchip/rknn_model_zoo/${ZOO_COMMIT}"
HF_MODEL_URL="https://huggingface.co/HanzoHuang/YOLOv8-RKNN2-Ultralytics/resolve/${HF_COMMIT}/models/v2.3.2/detect/yolov8n/rk3588/int8/model.rknn"

HF_YOLO11S_URL="https://huggingface.co/HanzoHuang/YOLO11-RKNN2-Ultralytics/resolve/${HF_YOLO11_COMMIT}/models/v2.3.2/detect/yolo11s/rk3588/int8/model.rknn"
SHA256_YOLOV8N_MODEL="e8533fbd9351772435fdbe881087bc975c09fcf3f319880bd8dd18cf007134b2"
HF_YOLO11S_FP16_URL="https://huggingface.co/HanzoHuang/YOLO11-RKNN2-Ultralytics/resolve/${HF_YOLO11_COMMIT}/models/v2.3.2/detect/yolo11s/rk3588/fp16/model.rknn"
HF_PPOCR_BASE="https://huggingface.co/ruisv/rcdl-ppocr/resolve/${HF_PPOCR_COMMIT}"
SHA256_YOLO11S_MODEL="37d2da11edef1db6f5375240b2e11b76019d2801417ccd6e45bb8397a07e88db"
SHA256_YOLO11S_FP16_MODEL="5050e9dad74fb93fb0edca3a79c6b439a23a179a37089fa06feb7fe7230d06a4"
SHA256_PPOCR_DET="339fa8840518b89f67b584b6de27c4d2983e6034b4b00d4ff67ec546a70d5dbc"
SHA256_PPOCR_REC="c0388378c2979b605d1be7df7e0259f687edd18b22850517e99715eb143910e8"
SHA256_PPOCR_KEYS="f950725a97cb6b1a6636d16784aa05720517686581fa8b680ed04f1530a6ab90"
SHA256_BUS_JPG="fb4914d123d97c440cd127ef0e98d4bdc68cd88e2683657528928b4a34014e16"
SHA256_COCO_LABELS="bd17f1ee35d5f3c862a4894605855abbb9dda4b0621fdb0ac4c2c8c7bb7e730a"

compute_sha256() {
    local file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "${file}" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "${file}" | awk '{print $1}'
    else
        echo "[ERROR] Neither sha256sum nor shasum is installed" >&2
        return 1
    fi
}

download_if_missing() {
    local url="$1"
    local dest="$2"
    local min_bytes="${3:-100}"
    local expected_sha256="${4:-}"

    if [[ -f "${dest}" ]] && [[ "$(wc -c < "${dest}")" -ge "${min_bytes}" ]]; then
        if [[ -n "${expected_sha256}" ]]; then
            local actual_sha
            actual_sha="$(compute_sha256 "${dest}")"
            if [[ "${actual_sha}" == "${expected_sha256}" ]]; then
                echo "[SKIP] ${dest} already present ($(wc -c < "${dest}") bytes, sha256 verified)"
                return 0
            fi
            echo "[WARN] SHA-256 mismatch for ${dest}; redownloading" >&2
        else
            echo "[SKIP] ${dest} already present ($(wc -c < "${dest}") bytes)"
            return 0
        fi
    fi

    echo "[FETCH] ${url} -> ${dest}"
    local tmp="${dest}.tmp.$$"
    CURRENT_TMP="${tmp}"
    curl -fsSL --http1.1 --retry 4 --retry-delay 2 --connect-timeout 15 --max-time 180 -o "${tmp}" "${url}"

    local size
    size="$(wc -c < "${tmp}")"
    if [[ "${size}" -lt "${min_bytes}" ]]; then
        cleanup_tmp
        echo "[ERROR] Downloaded file too small (${size} < ${min_bytes}): ${url}" >&2
        return 1
    fi

    if [[ -n "${expected_sha256}" ]]; then
        local actual_sha
        actual_sha="$(compute_sha256 "${tmp}")"
        if [[ "${actual_sha}" != "${expected_sha256}" ]]; then
            cleanup_tmp
            echo "[ERROR] SHA-256 mismatch for ${url}" >&2
            return 1
        fi
    fi

    mv -f "${tmp}" "${dest}"
    CURRENT_TMP=""
}

# 1. RKNN & RGA headers (libraries are dlopen-loaded at runtime for OHOS 6.1 / 7.0+ compatibility)
for hdr in rknn_api.h rknn_custom_op.h rknn_matmul_api.h; do
    download_if_missing "${RKNN_BASE}/include/${hdr}" "${RKNN_INC_DIR}/${hdr}" 100
done

for hdr in GrallocOps.h RgaApi.h RgaMutex.h RgaSingleton.h RgaUtils.h RockchipRga.h drmrga.h im2d.h im2d.hpp im2d_buffer.h im2d_common.h im2d_expand.h im2d_mpi.h im2d_single.h im2d_task.h im2d_type.h im2d_version.h rga.h; do
    download_if_missing "${ZOO_BASE}/3rdparty/librga/include/${hdr}" "${RGA_INC_DIR}/${hdr}" 50
done

# 2. Pre-quantized RK3588 INT8 YOLOv8n model (640x640, COCO-80)
download_if_missing "${HF_MODEL_URL}" "${MODELS_DIR}/yolov8n_rk3588_i8.rknn" 1000000 "${SHA256_YOLOV8N_MODEL}"
download_if_missing "${HF_YOLO11S_URL}" "${MODELS_DIR}/yolo11s_rk3588_i8.rknn" 5000000 "${SHA256_YOLO11S_MODEL}"
download_if_missing "${HF_YOLO11S_FP16_URL}" "${MODELS_DIR}/yolo11s_rk3588_fp16.rknn" 10000000 "${SHA256_YOLO11S_FP16_MODEL}"
download_if_missing "${HF_PPOCR_BASE}/ppocrv4_det_rk3588.rknn" "${MODELS_DIR}/ppocrv4_det_rk3588.rknn" 1000000 "${SHA256_PPOCR_DET}"
download_if_missing "${HF_PPOCR_BASE}/ppocrv6_medium_rec_logits_rk3588.rknn" "${MODELS_DIR}/ppocrv6_medium_rec_logits_rk3588.rknn" 10000000 "${SHA256_PPOCR_REC}"
download_if_missing "${HF_PPOCR_BASE}/ppocr_keys_v6_18710.txt" "${LABELS_DIR}/ppocr_keys_v6_18710.txt" 50000 "${SHA256_PPOCR_KEYS}"

# 3. Official YOLOv8 test image & COCO-80 labels
download_if_missing "${ZOO_BASE}/examples/yolov8/model/bus.jpg" "${IMAGES_DIR}/bus.jpg" 10000 "${SHA256_BUS_JPG}"
download_if_missing "${ZOO_BASE}/examples/yolov8/model/coco_80_labels_list.txt" "${LABELS_DIR}/coco_80_labels_list.txt" 200 "${SHA256_COCO_LABELS}"

echo "[OK] All RKNN/RGA headers, YOLOv8n INT8 model, and test assets are ready."
