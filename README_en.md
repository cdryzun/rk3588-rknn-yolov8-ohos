# RK3588 OpenHarmony RKNN YOLO + PP-OCR Real-Time Detection App

[简体中文](README.md) | English

Real-time on-device object detection and OCR demo for Orange Pi 5 Plus (RK3588) running OpenHarmony standard system (bundle `com.opi5p.rknnyolo`, ability `EntryAbility`), ported from [rk3588-rknn-yolov8-android](https://github.com/cdryzun/rk3588-rknn-yolov8-android).

Verified on **OpenHarmony 6.1 LTS (API 23, Linux 6.6.101, RKNPU v0.9.8)** with static 3-core NPU benchmarks and live OV13855 camera dual-engine inference (`YOLO11s FP16/INT8`, `YOLOv8n INT8`, `PP-OCRv4 det + PP-OCRv6 medium rec`), and designed for **OpenHarmony 7.0+** forward compatibility.

![Orange Pi 5 Plus OpenHarmony 6.1 LTS 3-Core Pool Benchmark](docs/images/benchmark_bus_3pool_ohos.jpg)

![Orange Pi 5 Plus OpenHarmony 6.1 LTS Dual-Engine Live Detection](docs/images/live_camera_ov13855_ohos.jpg)

## Contents

- [0. Architecture and OpenHarmony 6.1 / 7.0+ Design](#0-architecture-and-openharmony-61--70-design)
- [1. Real-Device Benchmarks (Orange Pi 5 Plus / OpenHarmony 6.1.0.35)](#1-real-device-benchmarks-orange-pi-5-plus--openharmony-61035)
- [2. Fetching Assets, Building, and Signing](#2-fetching-assets-building-and-signing)
- [3. Installation, CLI Launch Parameters, and HIL Verification](#3-installation-cli-launch-parameters-and-hil-verification)
- [4. Known Boundaries and Troubleshooting](#4-known-boundaries-and-troubleshooting)

---

## 0. Architecture and OpenHarmony 6.1 / 7.0+ Design

### 0.1 Pipeline Overview

```mermaid
flowchart LR
    HIL["verify_rknn_hap_hil.py (HDC / SSH)"] -->|aa start Want| UI["Index.ets (ArkUI + Canvas Overlay)"]
    CAM["CameraKit (OV13855) + ImageReceiver"] -->|YUV420SP / NV21| NAPI["librknn_yolo_napi.so (Async NAPI)"]
    UI -->|RGBA bus.jpg| NAPI
    NAPI --> PRE["RgaPreprocessor (dlopen librga / CPU_FALLBACK)"]
    PRE --> NPU["RknnEngine (dlopen librknnrt -> RK3588 3-Core NPU)"]
    NPU --> POST["YOLO Postprocess + NMS + TemporalSmoother"]
    NAPI --> OCR["RknnOcrEngine (PP-OCRv4 det + PP-OCRv6 rec + Line Merge)"]
    POST -->|Float32Array / JSON| UI
    OCR -->|JSON UTF-8| UI
    UI -->|RknnYoloDemo Tag| LOG["hilog structured markers"]
    HIL -->|0.3s polling| SYSFS["/sys/kernel/debug/rknpu/load"]
```

### 0.2 Forward Compatibility (OpenHarmony 6.1 LTS -> 7.0+)

1. **Dynamic `dlopen` for `librknnrt`**: `rknn_loader.cpp` loads `librknnrt.so` at runtime instead of linking a versioned SONAME (`librknnrt_v1.6.0_ohos_arm64.so`), so the same NAPI binary runs across OHOS 6.1 (`v1.6.0`) and OHOS 7.0+ (`v2.x`).
2. **Dynamic `dlopen` for `librga` with automatic fallback**: `rga_loader.cpp` probes `librga.so` / `librga.z.so` and falls back to `CPU_FALLBACK` when `/dev/rga` is restricted by app sandbox permissions.
3. **Public Stage Model Kit APIs only**: ArkTS code uses only public `@kit.ArkUI`, `@kit.AbilityKit`, `@kit.CameraKit`, `@kit.ImageKit`, `@kit.CoreFileKit`, and `@kit.PerformanceAnalysisKit` APIs.
4. **Zero-OpenCV C++17 OCR engine**: DBNet text extraction, aspect-preserving crop/resize, CTC logits softmax decoding, and multi-line block linking (`MergeAdjacentTextLines`) are pure C++17 with host unit tests.

---

## 1. Real-Device Benchmarks (Orange Pi 5 Plus / OpenHarmony 6.1.0.35)

Test setup:
- Hardware: Orange Pi 5 Plus (RK3588, 3-core NPU @ 1.0 GHz), 5.5" WKS55FHD001 MIPI landscape panel (`1920x1080@60Hz`), OV13855 MIPI camera
- OS: `OpenHarmony-6.1.0.35` (API 23), `Linux 6.6.101`, `RKNPU driver v0.9.8`, `/vendor/lib64/librknnrt.so` (`1.6.0`)
- Models: `yolo11s_rk3588_fp16.rknn` (default), `yolo11s_rk3588_i8.rknn`, `yolov8n_rk3588_i8.rknn`, `ppocrv4_det_rk3588.rknn`, `ppocrv6_medium_rec_logits_rk3588.rknn`

| Scenario / Mode | Preprocess Backend | Throughput / FPS | Avg Infer (`avgInferMs`) | Avg Postprocess | Verified Output / NPU Observation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `bus.jpg` (`YOLOv8n INT8`, `CORE_0`, 30 runs) | `CPU_FALLBACK` | **23.29 FPS** | 21.50 ms | 1.67 ms | 5 objects (1 bus + 4 person) |
| `bus.jpg` (`YOLOv8n INT8`, `CORE_0_1_2`, 30 runs) | `CPU_FALLBACK` | **24.73 FPS** | 21.05 ms | 1.43 ms | 5 objects (1 bus + 4 person) |
| `bus.jpg` (`YOLOv8n INT8`, `POOL_3_CORES`, 30~60 runs) | `CPU_FALLBACK` | **111.97 ~ 114.99 FPS** | 23.1 ~ 24.1 ms | 1.8 ~ 2.3 ms | 5 objects; 3-core load `Core0 40% / Core1 41% / Core2 39%` |
| `bus.jpg` (`YOLO11s INT8`, `POOL_3_CORES`, 30 runs) | `CPU_FALLBACK` | **66.44 FPS** | 41.39 ms | 2.44 ms | 5 objects (`bus 0.95`, 4 persons `0.62 ~ 0.91`) |
| Live OV13855 (`YOLO11s INT8`, `CORE_0_1_2`, `640x480` + Stabilizer) | `CPU_FALLBACK` | **8.1 ~ 8.6 FPS** | 36.8 ~ 40.3 ms | 1.3 ~ 2.5 ms | Upright `270°` preview/NPU sync, zero-flicker model switch |
| Live OV13855 Dual-Engine (`YOLO11s FP16` + `PP-OCRv4 det` / `PP-OCRv6 rec`, `640x480`) | `CPU_FALLBACK` | **5.5 ~ 7.1 FPS** | YOLO `80 ~ 109 ms` / OCR `155 ~ 215 ms` | 2 ~ 7 ms | Simultaneous `cup 0.69`, `cell phone 0.54~0.69`, linked `OCR: Merry Christmes 0.98` |

Note: All measurements above were collected with default board `/dev/rga` permissions (`0660`, `CPU_FALLBACK`). Opening `/dev/rga` in system `ueventd` automatically enables RGA hardware preprocessing without code changes.

---

## 2. Fetching Assets, Building, and Signing

### 2.1 Prerequisites

- OpenHarmony SDK (Linux API 23 for OHOS 6.1 LTS, or API 24+ for OHOS 7.0+)
- OpenHarmony Command Line Tools (`hvigorw`, `ohpm`) and Node.js 18+
- JDK 17 (for `app_packing_tool.jar` and `hap-sign-tool.jar`)

### 2.2 Fetch Third-Party Headers and Models

Model weights and vendor headers are not committed to Git. Run once before building:

```bash
./scripts/fetch_third_party.sh
```

Verify downloaded files (SHA-256 verified automatically by the script):

```bash
ls -lh entry/src/main/resources/rawfile/models/yolo11s_rk3588_fp16.rknn        entry/src/main/resources/rawfile/models/yolo11s_rk3588_i8.rknn        entry/src/main/resources/rawfile/models/yolov8n_rk3588_i8.rknn        entry/src/main/resources/rawfile/models/ppocrv4_det_rk3588.rknn        entry/src/main/resources/rawfile/models/ppocrv6_medium_rec_logits_rk3588.rknn        entry/src/main/resources/rawfile/test_images/bus.jpg        entry/src/main/cpp/third_party/rknn/include/rknn_api.h
```

### 2.3 Build and Sign Locally

Query target device UDID:

```bash
hdc shell bm get -u
```

Build and debug-sign the HAP:

```bash
export OHOS_BASE_SDK_HOME=/path/to/ohos-sdk/linux
./scripts/build_and_sign.sh   --udid <DEVICE_UDID>   --sdk-api 23   --hapsigner-dist /path/to/hapsigner/dist   --app-feature hos_system_app
```

Output: `entry/build/default/outputs/default/entry-default-signed.hap`.

### 2.4 Quick-Sign from GitHub Releases

Pushing a `v*` tag (or dispatching `Release HAP`) publishes an unsigned `arm64-v8a` HAP, HIL tool bundle, and `SHA256SUMS.txt`. Because OpenHarmony debug profiles bind to the target board UDID, sign a downloaded release HAP directly without recompiling:

```bash
export OHOS_BASE_SDK_HOME=/path/to/ohos-sdk/linux
./scripts/build_and_sign.sh   --sign-only rk3588-rknn-yolov8-ohos-api23-arm64-release-unsigned.hap   --udid <DEVICE_UDID>   --sdk-api 23   --hapsigner-dist /path/to/hapsigner/dist   --app-feature hos_system_app
```

---

## 3. Installation, CLI Launch Parameters, and HIL Verification

### 3.1 Install and Launch via `hdc`

```bash
hdc install -r entry/build/default/outputs/default/entry-default-signed.hap

# Run 3-core parallel pool benchmark
hdc shell "aa start -a EntryAbility -b com.opi5p.rknnyolo   --ps mode benchmark --ps model yolo11s --ps core_mode POOL_3_CORES --pi warmup 5 --pi runs 30 --ps conf 0.25"

# Launch live OV13855 camera with YOLO11s FP16 + PP-OCRv6
hdc shell "aa start -a EntryAbility -b com.opi5p.rknnyolo   --ps mode camera --ps model yolo11s_fp16 --ps core_mode CORE_0_1_2 --ps conf 0.30 --ps ocr true"
```

Supported Want parameters:

| Parameter | `aa start` Flag | Default | Description |
| :--- | :---: | :--- | :--- |
| `mode` | `--ps` | `camera` | `camera` (live camera) or `benchmark` (`bus.jpg`) |
| `model` | `--ps` | `yolo11s_fp16` | `yolo11s_fp16` / `yolo11s` / `yolov8n` (supports zero-flicker live switch) |
| `ocr` | `--ps` | `true` | Enable or disable concurrent RKNN `PP-OCRv4 det + PP-OCRv6 rec` |
| `core_mode` | `--ps` | `CORE_0_1_2` | `AUTO` / `CORE_0` / `CORE_0_1` / `CORE_0_1_2` / `POOL_3_CORES` |
| `warmup` | `--pi` | `5` | Warmup runs before timed benchmark |
| `runs` | `--pi` | `30` | Timed benchmark iterations |
| `conf` | `--ps` | `0.30` | Detection confidence threshold (`[0.05, 0.95]`) |
| `auto_exit` | `--ps` | `false` | Terminate app automatically after benchmark completes |

Structured `hilog` markers (Tag: `RknnYoloDemo`, Domain: `0x3200`):
- `RKNN_ENGINE_READY <json>`
- `RKNN_OCR_READY handle=<id>`
- `RKNN_BENCHMARK_RESULT <json>`
- `RKNN_LIVE_STATS <json>`

### 3.2 Host Unit Tests and HIL Automation

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I entry/src/main/cpp   entry/src/main/cpp/tests/test_yolo_postprocess.cpp   entry/src/main/cpp/yolo_postprocess.cpp   -o /tmp/test_yolo_postprocess && /tmp/test_yolo_postprocess && rm -f /tmp/test_yolo_postprocess

g++ -std=c++17 -O2 -Wall -Wextra -Werror -I entry/src/main/cpp   entry/src/main/cpp/tests/test_ocr_postprocess.cpp   entry/src/main/cpp/ocr_postprocess.cpp   -o /tmp/test_ocr_postprocess && /tmp/test_ocr_postprocess && rm -f /tmp/test_ocr_postprocess

python3 -m unittest discover -s scripts/tests -p "test_*.py" -v
python3 scripts/verify_rknn_hap_hil.py --self-test
python3 scripts/verify_rknn_hap_hil.py --dry-run --report-dir /tmp/rknn_ohos_dryrun && rm -rf /tmp/rknn_ohos_dryrun
```

Run automated HIL acceptance against a live board:

```bash
python3 scripts/verify_rknn_hap_hil.py   --ssh-host <hil-host>   --hap entry/build/default/outputs/default/entry-default-signed.hap   --modes CORE_0,CORE_0_1_2,POOL_3_CORES   --warmup 5 --runs 30 --conf 0.25 --live-camera-sec 6   --report-dir reports
```

---

## 4. Known Boundaries and Troubleshooting

1. **Linux 6.6 Async Binder and `hos_system_app`**: On unpatched mainline Linux 6.6 OpenHarmony 6.1 images where async binder transactions report `callingPid = 0`, `render_service` drops UI commands for `hos_normal_app`. Sign with `--app-feature hos_system_app` on such images; switch back to `hos_normal_app` once the kernel/binder fix is present (e.g. OHOS 7.0+).
2. **`/dev/rga` Permissions and `CPU_FALLBACK`**: Default `/dev/rga` ownership (`0660 system:vendor_mpp_driver`) causes app-level `RGA` open to fall back cleanly to `CPU_FALLBACK`.
3. **OpenHarmony V4L2 `ForkNode` Resolution & Rotation Sync**: OpenHarmony V4L2 Camera HAL `ForkNode::CopyBufferToForkBuffer` copies preview frames to the analysis stream via `memcpy_s` without resizing; `CameraController` therefore shares a matching `640x480` profile across both streams. OpenHarmony `display.rotation` is clockwise (`(sensor + display) % 360` for back camera), and `CameraController.applyPreviewRotation()` synchronizes `XComponent` preview orientation with NPU inference frames.
4. **First-Launch Camera Permission**: Grant camera permission on the first `mode=camera` launch.
5. **Upstream Credits**: Core C++17 YOLO engine originates from [cdryzun/rk3588-rknn-yolov8-android](https://github.com/cdryzun/rk3588-rknn-yolov8-android); PP-OCR models are Apache-2.0 builds from PaddleOCR / `ruisv/rcdl-ppocr`.
