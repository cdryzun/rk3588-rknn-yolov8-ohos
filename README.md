# RK3588 Android 14 RKNN YOLOv8 Real-Time Demo

[![CI](https://github.com/cdryzun/rk3588-rknn-yolov8-android/actions/workflows/ci.yml/badge.svg)](https://github.com/cdryzun/rk3588-rknn-yolov8-android/actions/workflows/ci.yml)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

面向 RK3588 Android 14 设备的 YOLOv8n INT8 实时目标检测与多核 NPU 基准测试 APK。应用使用 Camera2 双路流、Rockchip RGA 硬件预处理和 `librknnrt.so`（v2.3.2），在 Orange Pi 5 Plus（Android 14 / Linux 6.1.99 / RKNPU v0.9.8 / 5.5 寸 1920x1080 MIPI 屏 + OV13855 摄像头）上完成真机验证。

在 `640x640` INT8 模型下，三核权重共享池（`POOL_3_CORES`）在真机上测得 **106.86 FPS**（`Core0 30% / Core1 29% / Core2 33%`），单核与三核单上下文模式达到 **30+ FPS**，RGA 硬件预处理耗时 **1.2~3.6 ms**，后处理耗时 **0.8~2.4 ms**。

![RK3588 3-Core Pool Benchmark on bus.jpg](docs/images/benchmark_bus_3pool.png)

## 目录

- [0. 数据流与设计取舍](#0-数据流与设计取舍)
- [1. 真机实测数据](#1-真机实测数据)
- [2. 获取源码与编译](#2-获取源码与编译)
- [3. 上板验证与自动化脚本](#3-上板验证与自动化脚本)
- [4. Intent 启动参数与 Logcat 协议](#4-intent-启动参数与-logcat-协议)
- [5. 已知边界与第三方许可](#5-已知边界与第三方许可)

---

## 0. 数据流与设计取舍

```mermaid
flowchart LR
    CAM["Camera2 (YUV_420_888)"] --> PREV["SurfaceView 硬件预览"]
    CAM --> IR["ImageReader 忙时丢帧 (双缓冲 NV21)"]
    IR --> JNI["JNI 边界 (RknnNativeBridge)"]
    BENCH["内置 bus.jpg 静态样图"] --> JNI
    JNI --> RGA["librga im2d 硬件转 RGB + Letterbox 640x640 (失败回退 CPU)"]
    RGA --> NPU["librknnrt.so (AUTO / CORE_0 / 0_1 / 0_1_2 / POOL_3_CORES)"]
    NPU --> POST["C++17 YOLOv8 后处理 (兼容 9/6/1 张量输出)"]
    POST --> OVL["OverlayView Canvas 绘制检测框与 HUD"]
```

工程直接结合以下上游接口与实践，不沿用旧版 Camera1 示例：

- **RKNN 运行时**：拉取 [airockchip/rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2) `v2.3.2` 的 `arm64-v8a` `librknnrt.so` 与头文件，适配 RK3588 RKNPU `v0.9.8` 驱动。
- **RGA 硬件预处理**：拉取 [airockchip/rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo) 的 `librga.so` 与 `im2d` 头文件；虚拟地址调用外加互斥锁，单步转换不支持旋转叠加镜像时自动切多步 RGA，异常时回退 CPU 双线性缩放。
- **多核 NPU 调度**：应用内可直接切换 `CORE_0`、`CORE_0_1`、`CORE_0_1_2` 单上下文模式，以及基于 `rknn_dup_context` 的 `POOL_3_CORES` 三线程权重共享池模式。
- **三布局后处理**：[yolo_postprocess.cpp](app/src/main/cpp/yolo_postprocess.cpp) 不依赖 Android/JNI 头文件，自动识别 9 张量 DFL、6 张量 DFL 及单张量 `[1, 84, 8400]` 输出，可在桌面端用 `g++`/`clang++` 直接跑单测。

---

## 1. 真机实测数据

测试硬件为 Orange Pi 5 Plus（RK3588，Android 14 / SDK 34，Linux `6.1.99`，RKNPU `v0.9.8`，NPU 频率 `1000 MHz`，OV13855 MIPI 摄像头），执行 `warmup=5`、`runs=60`、`conf=0.25`：

| 阶段 / 模式 | 状态 | 平均推理 (ms) | 单帧总耗时 (ms) | 吞吐 / 帧率 (FPS) | 目标数 | 预处理后端 | NPU 峰值负载 (Core0/1/2) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `benchmark:CORE_0` | PASS | 27.49 | 32.72 | 30.55 | 5 | RGA | 63% / 0% / 0% |
| `benchmark:CORE_0_1_2` | PASS | 27.30 | 32.99 | 30.30 | 5 | RGA | 54% / 5% / 5% |
| `benchmark:POOL_3_CORES` | PASS | 25.16 | 28.75 | 106.86 | 5 | RGA | 30% / 29% / 33% |
| `camera:CORE_0_1_2` | PASS | 25.08 | 31.62 | 16.39 | 1 | RGA | 25% / 1% / 2% |

实时摄像头单帧原生耗时约 29~31 ms，叠加 Java 层 `YuvConverter` 复制后略超 30 FPS 传感器的 33.3 ms 帧间隔，忙时丢帧机制会将实景推理帧率稳定在 15~16.4 FPS，而预览画面仍走 `SurfaceView` 硬件通路保持流畅。

---

## 2. 获取源码与编译

### 2.1 下载仓库

推荐使用 SSH 克隆（公开仓库使用 SSH 同样需要先在 GitHub 账号登记公钥）：

```bash
git clone git@github.com:cdryzun/rk3588-rknn-yolov8-android.git
cd rk3588-rknn-yolov8-android
```

匿名只读场景可使用 HTTPS：

```bash
git clone https://github.com/cdryzun/rk3588-rknn-yolov8-android.git
cd rk3588-rknn-yolov8-android
```

### 2.2 拉取运行时库与量化模型

仓库不提交约 13 MB 的第三方 `.so` 与 `.rknn` 二进制文件，运行以下脚本按固定版本与 SHA-256 摘要下载并校验：

```bash
./scripts/fetch_third_party.sh
```

脚本会校验并落盘：

- `app/src/main/jniLibs/arm64-v8a/librknnrt.so`
- `app/src/main/jniLibs/arm64-v8a/librga.so`
- `app/src/main/cpp/third_party/{rknn,rga}/include/`
- `app/src/main/assets/models/yolov8n_rk3588_i8.rknn`
- `app/src/main/assets/test_images/bus.jpg` 与 `assets/labels/coco_80_labels_list.txt`

### 2.3 本地编译与单元测试

前置依赖：JDK 17、Android SDK 34、NDK `26.2.11394342`、CMake `3.22.1`。

```bash
# 1. C++17 纯后处理主机单测（5 项用例）
clang++ -std=c++17 -Wall -Wextra -Werror -O2 \
  -Iapp/src/main/cpp \
  app/src/main/cpp/yolo_postprocess.cpp \
  app/src/main/cpp/tests/test_yolo_postprocess.cpp \
  -o /tmp/test_yolo_postprocess && /tmp/test_yolo_postprocess

# 2. Android JVM 单元测试（30 项用例）与 Debug APK 编译
./gradlew :app:testDebugUnitTest :app:assembleDebug --no-daemon

# 3. 验证脚本单元测试与离线干跑（17 项用例）
python3 -m unittest discover -s scripts/tests -p 'test_verify_rknn_apk_hil.py' -v
python3 scripts/verify_rknn_apk_hil.py --dry-run
```

编译产物位于 `app/build/outputs/apk/debug/app-debug.apk`。

---

## 3. 上板验证与自动化脚本

### 3.1 手动安装运行

```bash
adb install -r -g app/build/outputs/apk/debug/app-debug.apk
adb shell am start -n com.opi5p.rknnyolo/.MainActivity
```

应用支持在板子本地替换自定义模型：将模型推到 `/data/local/tmp/custom_yolov8.rknn` 并重启应用即可优先加载。

### 3.2 自动化多核验收

[scripts/verify_rknn_apk_hil.py](scripts/verify_rknn_apk_hil.py) 会自动安装 APK、依次执行 `CORE_0` / `CORE_0_1_2` / `POOL_3_CORES` 基准测试、后台采样 `/sys/kernel/debug/rknpu/load`、校验实景摄像头帧率与原生崩溃日志并截屏取证。

直连本机 ADB：

```bash
python3 scripts/verify_rknn_apk_hil.py \
  --apk app/build/outputs/apk/debug/app-debug.apk \
  --adb-serial <device-serial> \
  --modes CORE_0,CORE_0_1_2,POOL_3_CORES \
  --warmup 5 \
  --runs 60 \
  --live-camera-sec 10 \
  --report-dir reports
```

通过远端宿主机（如树莓派测试机）SSH 透传 ADB：

```bash
python3 scripts/verify_rknn_apk_hil.py \
  --apk app/build/outputs/apk/debug/app-debug.apk \
  --ssh-host <adb-host> \
  --adb-serial <device-serial> \
  --report-dir reports
```

---

## 4. Intent 启动参数与 Logcat 协议

| Extra 键名 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `mode` | String | `camera` | `camera`（实时摄像头）或 `benchmark`（`bus.jpg` 压测，跳过相机权限） |
| `core_mode` | String | `CORE_0_1_2` | `AUTO`、`CORE_0`、`CORE_0_1`、`CORE_0_1_2`、`POOL_3_CORES` |
| `warmup` | Int | `5` | 预热推理轮数 |
| `runs` | Int | `30` | 正式计时推理轮数 |
| `conf` | Float | `0.25` | 置信度阈值（内部限制在 `[0.05, 0.95]`） |
| `auto_exit` | Boolean | `false` | 基准测试完成后自动退出 Activity |

Logcat 标记（Tag `RknnYoloDemo`）：

- `RKNN_ENGINE_READY <json>`：模型尺寸、输出布局、SDK 与驱动版本号。
- `RKNN_BENCHMARK_RESULT <json>`：各阶段平均耗时、`throughputFps`、`detectionsCount` 与 `topDetections`。
- `RKNN_LIVE_STATS <json>`：实景模式下每秒输出一次 `fps`、`inferMs`、`preprocessMs`、`postprocessMs`、`totalMs`、`backend`、`coreMode`、`detectionsCount`。

---

## 5. 已知边界与第三方许可

1. **Android 14 SELinux 权限**：实测系统处于 `Permissive` 模式，`/dev/dri/renderD129` 与 `/dev/rga` 节点权限为 `0666`。若部署到 `Enforcing` 固件且未放行 `untrusted_app` 对 `/dev/rga` 的 `sepolicy`，预处理会自动回退 `CPU SW` 并在 HUD 中标出。
2. **驱动版本匹配**：打包的 `librknnrt.so` 为 `v2.3.2`，需搭配 RK3588 内核 `RKNPU >= 0.9.6`（实测 `v0.9.8`）。
3. **仅支持 `arm64-v8a`**：`app/build.gradle.kts` 仅构建 64 位 ARM 原生库。
4. **许可证说明**：本仓库源码采用 [MITNC-1.0](LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`，源自 [the-shop/mitnc](https://github.com/the-shop/mitnc)，面向除 Anthropic, PBC 及其关联方以外的所有个人与组织授予 MIT 风格使用、修改与再分发权限，属于 source-available 协议而非 OSI 认证开源协议）；通过 `scripts/fetch_third_party.sh` 拉取的 Rockchip 运行时二进制（`librknnrt.so`、`librga.so`）与预量化 Ultralytics YOLOv8n 模型分别受各自上游仓库对应协议约束，不随本仓库源码直接分发。
