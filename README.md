# RK3588 OpenHarmony RKNN YOLO + PP-OCR 实时检测应用

简体中文 | [English](README_en.md)

面向 Orange Pi 5 Plus（RK3588）OpenHarmony 标准系统的端侧 YOLOv8n INT8 目标检测验证应用（包名 `com.opi5p.rknnyolo`，入口 `EntryAbility`），基于 [rk3588-rknn-yolov8-android](https://github.com/cdryzun/rk3588-rknn-yolov8-android) 的 C++17 推理与后处理核心移植。

当前已在 **OpenHarmony 6.1 LTS（API 23，Linux 6.6.101，RKNPU v0.9.8）** 真机完成静态基准与 OV13855 实时摄像头推理验收，并针对 **OpenHarmony 7.0+** 升级做了动态库与公开 Kit API 解耦。

![Orange Pi 5 Plus OpenHarmony 6.1 LTS 3-Core Pool Benchmark](docs/images/benchmark_bus_3pool_ohos.jpg)

## 目录

- [0. 架构与 OpenHarmony 6.1 / 7.0+ 演进设计](#0-架构与-openharmony-61--70-演进设计)
- [1. 真机实测数据（Orange Pi 5 Plus / OpenHarmony 6.1.0.35）](#1-真机实测数据orange-pi-5-plus--openharmony-61035)
- [2. 拉取资产、编译与签名](#2-拉取资产编译与签名)
- [3. 安装、命令行控制与 HIL 自动化验收](#3-安装命令行控制与-hil-自动化验收)
- [4. 已知边界与排障说明](#4-已知边界与排障说明)

---

## 0. 架构与 OpenHarmony 6.1 / 7.0+ 演进设计

### 0.1 数据流

```mermaid
flowchart LR
    HIL["verify_rknn_hap_hil.py (HDC / SSH)"] -->|aa start Want| UI["Index.ets (ArkUI + Canvas Overlay)"]
    CAM["CameraKit (OV13855) + ImageReceiver"] -->|YUV420SP / NV21| NAPI["librknn_yolo_napi.so (Async NAPI)"]
    UI -->|RGBA bus.jpg| NAPI
    NAPI --> PRE["RgaPreprocessor (dlopen librga / CPU_FALLBACK)"]
    PRE --> NPU["RknnEngine (dlopen librknnrt -> RK3588 3-Core NPU)"]
    NPU --> POST["YOLOv8n INT8 Postprocess + NMS"]
    POST -->|Float32Array / JSON| UI
    UI -->|RknnYoloDemo Tag| LOG["hilog 结构化标记"]
    HIL -->|0.3s 采样| SYSFS["/sys/kernel/debug/rknpu/load"]
```

### 0.2 面向 OpenHarmony 6.1 LTS 与 7.0+ 的兼容策略

1. **运行时 `dlopen` 解耦 `librknnrt` 版本 SONAME**：OpenHarmony 6.1 LTS 板端 `/vendor/lib64/librknnrt.so` 指向 `librknnrt_v1.6.0_ohos_arm64.so`（硬链接会把带版本号的 `SONAME` 写入 `DT_NEEDED`）。本仓库通过 `rknn_loader.cpp` 在运行时按顺序探测 `librknnrt.so`、`/vendor/lib64/librknnrt.so`、`/vendor/lib64/librknnrt.so.1`、`librknnrt_v1.6.0_ohos_arm64.so`，生成的 `librknn_yolo_napi.so` 仅依赖 `libace_napi.z.so`、`libhilog_ndk.z.so`、`libc++_shared.so` 与 `libc.so`，升级到 OpenHarmony 7.0（配套 `librknnrt v2.x`）或随 HAP 自带新库时无需修改源码。
2. **运行时 `dlopen` 探测 RGA 并自动回退**：`rga_loader.cpp` 按顺序探测 `librga.so`、`librga.z.so` 与 `/vendor/lib64/passthrough/indirect/librga.z.so`；当沙箱无 `/dev/rga` 权限或平台未部署 RGA 时，自动切换为 `CPU_FALLBACK` 预处理并在 HUD 中明确标注。
3. **仅使用公开 Stage Model Kit API**：ArkTS 层仅调用 `@kit.ArkUI`、`@kit.AbilityKit`、`@kit.CameraKit`、`@kit.ImageKit`、`@kit.CoreFileKit`、`@kit.PerformanceAnalysisKit`。升级 OpenHarmony 7.0 时只需在 `build-profile.json5` 与 `scripts/build_and_sign.sh --sdk-api` 中切换目标 API 版本。

---

## 1. 真机实测数据（Orange Pi 5 Plus / OpenHarmony 6.1.0.35）

测试环境：

- 硬件：Orange Pi 5 Plus（RK3588，3 核 NPU 1.0 GHz）、5.5 寸 WKS55FHD001 MIPI 横屏（`1920x1080@60Hz`）、OV13855 MIPI 摄像头
- 系统：`OpenHarmony-6.1.0.35`（API 23）、`Linux 6.6.101`、`RKNPU driver v0.9.8`、板端 `/vendor/lib64/librknnrt.so`（`1.6.0`）
- 模型：`yolov8n_rk3588_i8.rknn`（640x640 INT8，COCO-80，`conf=0.25`）

| 场景 / 核心模式 | 预处理后端 | 吞吐 / 帧率 | 平均单次推理 (`avgInferMs`) | 平均后处理 (`avgPostprocessMs`) | 检测结果 / 3 核 NPU 负载观测 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `bus.jpg` 基准 (`CORE_0`, 30 runs) | `CPU_FALLBACK` | **23.29 FPS** | 21.50 ms | 1.67 ms | 5 目标（1 bus + 4 person） |
| `bus.jpg` 基准 (`CORE_0_1_2`, 30 runs) | `CPU_FALLBACK` | **24.73 FPS** | 21.05 ms | 1.43 ms | 5 目标（1 bus + 4 person） |
| `bus.jpg` 基准 (`POOL_3_CORES`, 30~60 runs) | `CPU_FALLBACK` | **111.97 ~ 114.99 FPS** | 23.1 ~ 24.1 ms | 1.8 ~ 2.3 ms | 5 目标；NPU 负载峰值 `Core0: 40%, Core1: 41%, Core2: 39%` |
| `bus.jpg` 基准 (`YOLO11s INT8`, `POOL_3_CORES`, 30 runs) | `CPU_FALLBACK` | **66.44 FPS** | 41.39 ms | 2.44 ms | 5 目标（bus `0.95` + 4 person `0.62~0.91`） |
| OV13855 实时双引擎 (`YOLO11s FP16` + `PP-OCRv4 det` / `PP-OCRv6 medium rec`, `640x480` + 时序稳定) | `CPU_FALLBACK` | **5.5 ~ 7.1 FPS** | YOLO `80 ~ 109 ms` / OCR `155 ~ 215 ms` | 2 ~ 7 ms | 同屏准确识别 `cup 0.69`、`cell phone 0.54~0.69` 与多行联动 `OCR: Merry Christmes 0.98`（逐字还原贺卡实印拼写） |
| OV13855 实时预览 (`YOLO11s INT8`, `CORE_0_1_2`, `640x480` + 时序稳定) | `CPU_FALLBACK` | **8.1 ~ 8.6 FPS** | 36.8 ~ 40.3 ms | 1.3 ~ 2.5 ms | 预览与推理 `270°` 同步正显，支持 `11s/8n` 零闪断热切换与 `Stab` 滤波 |
| OV13855 实时预览 (`CORE_0_1_2`, `640x480` 共享预览/推理流) | `CPU_FALLBACK` | **8.1 ~ 9.8 FPS** | 20.5 ~ 21.7 ms | 1.6 ms | 预览与推理双路 `270°` 同步正显，检测框像素级对齐 |

说明：上述数据为板端 `/dev/rga` 保持默认 `0660` 权限（`CPU_FALLBACK`）下的实测值；若系统镜像在 `ueventd` 中对应用开放 `/dev/rga`，预处理将自动切换至 `RGA` 硬件加速，实时摄像头端到端帧率可进一步提升。

![Orange Pi 5 Plus OpenHarmony 6.1 LTS OV13855 Live Camera Detection](docs/images/live_camera_ov13855_ohos.jpg)

---

## 2. 拉取资产、编译与签名

### 2.1 前置工具链

- OpenHarmony SDK（Linux API 23，或后续 OpenHarmony 7.0+ SDK）
- OpenHarmony Command Line Tools（`hvigorw`、`ohpm`）与 Node.js 18+
- JDK 11/17（运行 `hap-sign-tool.jar`）

### 2.2 拉取第三方头文件与模型资产

模型权重与第三方头文件不入库，首次编译前执行：

```bash
./scripts/fetch_third_party.sh
```

验证落盘：

```bash
ls -lh entry/src/main/resources/rawfile/models/yolo11s_rk3588_fp16.rknn \
       entry/src/main/resources/rawfile/models/yolo11s_rk3588_i8.rknn \
       entry/src/main/resources/rawfile/models/yolov8n_rk3588_i8.rknn \
       entry/src/main/resources/rawfile/models/ppocrv4_det_rk3588.rknn \
       entry/src/main/resources/rawfile/models/ppocrv6_medium_rec_logits_rk3588.rknn \
       entry/src/main/resources/rawfile/test_images/bus.jpg \
       entry/src/main/cpp/third_party/rknn/include/rknn_api.h
```

### 2.3 一键编译并签名 HAP

先获取目标开发板 UDID：

```bash
hdc shell bm get -u
```

再执行编译与调试签名：

```bash
export OHOS_BASE_SDK_HOME=/path/to/ohos-sdk/linux
./scripts/build_and_sign.sh \
  --udid <DEVICE_UDID> \
  --sdk-api 23 \
  --app-feature hos_system_app
```

产物路径：`entry/build/default/outputs/default/entry-default-signed.hap`。

### 2.4 使用 GitHub Releases 制品快速签名

推送 `v*` 标签或手动触发 `Release HAP` 工作流会自动产出未签名 `arm64-v8a` HAP、HIL 验收脚本包与 `SHA256SUMS.txt`。由于 OpenHarmony 调试签名绑定单板 UDID，下载 Release 中的未签名 HAP 后可直接跳过编译、一步签名：

```bash
export OHOS_BASE_SDK_HOME=/path/to/ohos-sdk/linux
./scripts/build_and_sign.sh \
  --sign-only rk3588-rknn-yolov8-ohos-api23-arm64-release-unsigned.hap \
  --udid <DEVICE_UDID> \
  --sdk-api 23 \
  --hapsigner-dist /path/to/hapsigner/dist \
  --app-feature hos_system_app
```

---

## 3. 安装、命令行控制与 HIL 自动化验收

### 3.1 安装与命令行启动参数

```bash
hdc install -r entry/build/default/outputs/default/entry-default-signed.hap

# 启动 3 核并行池静态基准
hdc shell "aa start -a EntryAbility -b com.opi5p.rknnyolo \
  --ps mode benchmark --ps core_mode POOL_3_CORES --pi warmup 5 --pi runs 30 --ps conf 0.25"

# 启动 OV13855 实时摄像头检测
hdc shell "aa start -a EntryAbility -b com.opi5p.rknnyolo \
  --ps mode camera --ps core_mode CORE_0_1_2 --ps conf 0.25"
```

支持的 Want 参数：

| 参数名 | `aa start` 标志 | 默认值 | 说明 |
| :--- | :---: | :--- | :--- |
| `mode` | `--ps` | `camera` | `camera`（实时摄像头推理）或 `benchmark`（`bus.jpg` 压测） |
| `model` | `--ps` | `yolo11s_fp16` | `yolo11s_fp16`（零量化掉点默认）/ `yolo11s`（INT8）/ `yolov8n`（轻量高帧率），支持 UI 零闪断热切换 |
| `ocr` | `--ps` | `true` | `true`（同步运行 RKNN `PP-OCRv4 det + PP-OCRv6 medium rec` 文本检测识别与多行块联动）或 `false` |
| `core_mode` | `--ps` | `CORE_0_1_2` | `AUTO` / `CORE_0` / `CORE_0_1` / `CORE_0_1_2` / `POOL_3_CORES` |
| `warmup` | `--pi` | `5` | 基准预热次数 |
| `runs` | `--pi` | `30` | 基准计时次数 |
| `conf` | `--ps` | `0.25` | 置信度阈值（`[0.05, 0.95]`） |
| `auto_exit` | `--ps` | `false` | 基准结束后是否自动退出 |

结构化 `hilog` 标记（Tag：`RknnYoloDemo`，Domain：`0x3200`）：

- `RKNN_ENGINE_READY <json>`
- `RKNN_BENCHMARK_RESULT <json>`
- `RKNN_LIVE_STATS <json>`

### 3.2 单元测试与 HIL 自动化脚本

离线单测与干跑：

```bash
g++ -std=c++17 -O2 -Wall -Wextra -I entry/src/main/cpp \
  entry/src/main/cpp/tests/test_yolo_postprocess.cpp \
  entry/src/main/cpp/yolo_postprocess.cpp \
  -o /tmp/test_yolo_postprocess && /tmp/test_yolo_postprocess && rm -f /tmp/test_yolo_postprocess
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I entry/src/main/cpp \
  entry/src/main/cpp/tests/test_ocr_postprocess.cpp \
  entry/src/main/cpp/ocr_postprocess.cpp \
  -o /tmp/test_ocr_postprocess && /tmp/test_ocr_postprocess && rm -f /tmp/test_ocr_postprocess

python3 -m unittest discover -s scripts/tests -p "test_*.py" -v
python3 scripts/verify_rknn_hap_hil.py --self-test
python3 scripts/verify_rknn_hap_hil.py --dry-run --report-dir /tmp/rknn_ohos_dryrun && rm -rf /tmp/rknn_ohos_dryrun
```

真机一键 HIL 验收（经上位机 SSH 或本机直连 `hdc`）：

```bash
python3 scripts/verify_rknn_hap_hil.py \
  --ssh-host <hil-host> \
  --hap entry/build/default/outputs/default/entry-default-signed.hap \
  --modes CORE_0,CORE_0_1_2,POOL_3_CORES \
  --warmup 5 --runs 30 --conf 0.25 --live-camera-sec 6 \
  --report-dir reports
```

---

## 4. 已知边界与排障说明

1. **Linux 6.6 主线 Binder 与 `hos_system_app` 签名说明**：在未合入异步 Binder `sender_pid` 补丁的 Linux 6.6 OpenHarmony 6.1 镜像上，`render_service` 的 `COMMIT_TRANSACTION` 对普通三方应用（`hos_normal_app`）校验 `callingPid == commandPid` 时会读到 `callingPid = 0`，导致窗口绘制命令被拦截而停留在启动页。在镜像修复该内核/RS 问题前，构建调试包请使用 `--app-feature hos_system_app`（脚本默认）；在已修复内核或 OpenHarmony 7.0+ 镜像上可直接切换回 `--app-feature hos_normal_app`。
2. **`/dev/rga` 沙箱权限与 `CPU_FALLBACK`**：当前 OpenHarmony 6.1 镜像中 `/dev/rga` 权限为 `crw-rw---- system vendor_mpp_driver`，普通应用沙箱无法直接打开，应用会记录一次告警并自动回退至 `CPU_FALLBACK`。
3. **OpenHarmony V4L2 `ForkNode` 分辨率约束与预览/推理同步旋转**：OpenHarmony 标准系统 V4L2 Camera HAL 的 `ForkNode::CopyBufferToForkBuffer` 直接以 `memcpy_s` 将主预览流拷贝到分析流，不支持跨分辨率缩放；当预览流与分析流分辨率不一致时分析流缓冲区会被清零，因此 `CameraController` 固定对双路流使用一致的 `640x480` 配置。同时，OpenHarmony `display.rotation` 采用顺时针定义（与 `PreviewOutput::GetPreviewRotation` 一致，后摄为 `(sensor + display) % 360`），`Index.ets` 与 `CameraController.applyPreviewRotation()` 会将自动或手动旋转角同步作用于 `XComponent` 预览表面与 NPU 输入张量，保证正显与检测框像素对齐。
4. **首次运行摄像头权限弹窗**：首次在真机启动 `mode=camera` 时会弹出系统相机权限确认框，点击允许后即可持续实时推理。
5. **上游开源致谢**：核心 C++17 引擎与后处理源自 [cdryzun/rk3588-rknn-yolov8-android](https://github.com/cdryzun/rk3588-rknn-yolov8-android)；模型权重与样例资产来自 `airockchip/rknn-toolkit2`、`airockchip/rknn_model_zoo` 与 `HanzoHuang/YOLOv8-RKNN2-Ultralytics`。
