import { abilityAccessCtrl, common, Permissions } from "@kit.AbilityKit";
import { display } from "@kit.ArkUI";
import { image } from "@kit.ImageKit";
import { hilog } from "@kit.PerformanceAnalysisKit";
import { CameraController, CameraStreamInfo } from "../camera/CameraController";
import { AssetExtractor, BenchmarkImageData, DEFAULT_MODEL_ID, ModelPresetId, getModelPreset } from "../model/AssetExtractor";
import { TemporalSmoother } from "../model/TemporalSmoother";
import { CocoLabels } from "../model/CocoLabels";
import {
  computeDefaultCameraRotation,
  computeViewportRect,
  effectiveContentSize,
  mapNormalizedBoxToView
} from "../model/CoordinateMapper";
import {
  BenchmarkSummary,
  DEFAULT_NMS_THRESHOLD,
  LaunchOptions,
  ModelSummary,
  PhaseKind,
  defaultLaunchOptions,
  formatBenchmarkBanner,
  formatModelHudLine,
  nextConfThreshold,
  nextCoreMode,
  nextLowLightMode,
  nextModelPreset,
  nextRotationOverride,
  parseBenchmarkSummaryJson,
  parseModelSummaryJson
} from "../model/DemoState";
import {
  Detection,
  InferenceFrameResult,
  LowLightMode,
  NpuCoreMode,
  OcrFrameResult,
  OcrTextItem,
  PreprocessBackend,
  RknnNativeBridge,
  backendLabel,
  coreModeCliName,
  coreModeLabel,
  lowLightModeLabel
} from "../nativebridge/RknnNativeBridge";

const LOG_DOMAIN = 0x3200;
const LOG_TAG = "RknnYoloDemo";

@Entry
@Component
struct Index {
  @State phase: PhaseKind = "initializing";
  @State coreMode: NpuCoreMode = NpuCoreMode.CORE_0_1_2;
  @State confThreshold: number = 0.30;
  @State modelId: ModelPresetId = DEFAULT_MODEL_ID;
  @State temporalSmooth: boolean = true;
  @State ocrEnabled: boolean = true;
  @State ocrCount: number = 0;
  @State ocrMs: number = 0;
  @State lowLightMode: LowLightMode = LowLightMode.AUTO;
  @State lowLightApplied: boolean = false;
  @State enhanceMs: number = 0;
  @State meanLuma: number = 0;
  @State rotationOverrideDeg: number = -1;
  @State mirrorHorizontal: boolean = false;
  @State effectiveRotationDeg: number = 0;

  @State fps: number = 0;
  @State preprocessMs: number = 0;
  @State inferMs: number = 0;
  @State postprocessMs: number = 0;
  @State backend: PreprocessBackend = PreprocessBackend.UNKNOWN;
  @State detectionCount: number = 0;
  @State modelSummaryText: string = "YOLO11s FP16 (640x640)";
  @State bannerText: string = "";
  @State errorMessage: string = "";
  @State cameraLabel: string = "Camera";
  @State previewAspectRatio: number = 4 / 3;
  @State benchmarkPixelMap: image.PixelMap | undefined = undefined;

  @StorageProp("launchSeq") @Watch("onLaunchSeqChanged") launchSeq: number = 0;

  private xComponentController: XComponentController = new XComponentController();
  private canvasSettings: RenderingContextSettings = new RenderingContextSettings(true);
  private canvasCtx: CanvasRenderingContext2D = new CanvasRenderingContext2D(this.canvasSettings);

  private abilityCtx: common.UIAbilityContext | undefined = undefined;
  private cameraController: CameraController | undefined = undefined;
  private labels: CocoLabels = CocoLabels.createDefault();
  private launchOptions: LaunchOptions = defaultLaunchOptions();

  private nativeHandle: number = 0;
  private ocrHandle: number = 0;
  private ocrItems: OcrTextItem[] = [];
  private ocrBusy: boolean = false;
  private lastOcrMs: number = 0;
  private ocrEmptyStreak: number = 0;
  private cachedBenchmark: BenchmarkImageData | undefined = undefined;
  private previewSurfaceId: string = "";
  private activeCameraInfo: CameraStreamInfo | undefined = undefined;
  private detections: Detection[] = [];
  private smoother: TemporalSmoother = new TemporalSmoother();
  private switchingModel: boolean = false;
  private contentWidth: number = 0;
  private contentHeight: number = 0;
  private canvasWidth: number = 0;
  private canvasHeight: number = 0;

  private inferenceBusy: boolean = false;
  private destroyed: boolean = false;
  private fpsWindowStartMs: number = 0;
  private fpsWindowFrames: number = 0;
  private lastLiveLogMs: number = 0;

  aboutToAppear(): void {
    this.abilityCtx = this.getUIContext().getHostContext() as common.UIAbilityContext;
    const stored = AppStorage.get<LaunchOptions>("launchOptions");
    this.launchOptions = stored ? stored : defaultLaunchOptions();
    this.coreMode = this.launchOptions.coreMode;
    this.confThreshold = this.launchOptions.confThreshold;
    this.modelId = this.launchOptions.modelId;
    this.ocrEnabled = this.launchOptions.ocrEnabled;
    this.lowLightMode = this.launchOptions.lowLightMode;

    this.cameraController = new CameraController(
      this.abilityCtx,
      (yuv: ArrayBuffer, w: number, h: number, stride: number, isNv12: boolean) => {
        this.onCameraFrame(yuv, w, h, stride, isNv12);
      },
      (info: CameraStreamInfo) => {
        this.activeCameraInfo = info;
        this.cameraLabel = info.label;
        const dispRot = this.getDisplayRotationDeg();
        this.effectiveRotationDeg = this.rotationOverrideDeg >= 0
          ? this.rotationOverrideDeg
          : computeDefaultCameraRotation(info.sensorOrientation, dispRot, info.isFrontFacing);
        const eff = effectiveContentSize(info.analyzeWidth, info.analyzeHeight, this.effectiveRotationDeg);
        this.contentWidth = eff.width;
        this.contentHeight = eff.height;
        if (eff.width > 0 && eff.height > 0) {
          this.previewAspectRatio = eff.width / eff.height;
        }
        if (this.cameraController) {
          this.cameraController.applyPreviewRotation(this.effectiveRotationDeg);
        }
        this.redrawOverlay();
      },
      (message: string) => {
        this.phase = "error";
        this.errorMessage = message;
        this.redrawOverlay();
      }
    );

    this.bootstrapEngine();
  }

  aboutToDisappear(): void {
    this.destroyed = true;
    if (this.cameraController) {
      this.cameraController.close();
    }
    if (this.nativeHandle > 0) {
      const h = this.nativeHandle;
      this.nativeHandle = 0;
      RknnNativeBridge.releaseEngine(h);
    }
    if (this.ocrHandle > 0) {
      const oh = this.ocrHandle;
      this.ocrHandle = 0;
      RknnNativeBridge.releaseOcrEngine(oh);
    }
    if (this.cachedBenchmark) {
      try {
        this.cachedBenchmark.pixelMap.release();
      } catch (_err) {}
      this.cachedBenchmark = undefined;
    }
  }

  onLaunchSeqChanged(): void {
    if (this.nativeHandle <= 0 || this.phase === "initializing") {
      return;
    }
    const stored = AppStorage.get<LaunchOptions>("launchOptions");
    if (!stored) {
      return;
    }
    this.launchOptions = stored;
    this.confThreshold = stored.confThreshold;
    this.ocrEnabled = stored.ocrEnabled;
    if (!this.ocrEnabled) { this.ocrItems = []; this.ocrCount = 0; }
    this.lowLightMode = stored.lowLightMode;
    RknnNativeBridge.setLowLightMode(this.nativeHandle, this.lowLightMode);
    if (stored.modelId !== this.modelId) {
      this.switchModel(stored.modelId, stored.mode, stored.autoExit);
      return;
    }
    if (stored.coreMode !== this.coreMode) {
      if (RknnNativeBridge.setCoreMode(this.nativeHandle, stored.coreMode)) {
        this.coreMode = stored.coreMode;
      }
    }
    if (stored.mode === "benchmark") {
      this.switchToBenchmark(stored.autoExit);
    } else {
      this.switchToCamera();
    }
  }

  private getDisplayRotationDeg(): number {
    try {
      const disp = display.getDefaultDisplaySync();
      const rot = disp.rotation;
      if (rot === 1) return 90;
      if (rot === 2) return 180;
      if (rot === 3) return 270;
      return 0;
    } catch (_err) {
      return 0;
    }
  }

  private async bootstrapEngine(): Promise<void> {
    if (!this.abilityCtx) {
      return;
    }
    try {
      this.labels = await CocoLabels.loadFromRawfile(this.abilityCtx);
      const modelPath = await AssetExtractor.extractModelToSandbox(this.abilityCtx, this.modelId);
      const handle = await RknnNativeBridge.initEngine(modelPath, this.coreMode);
      if (this.destroyed) {
        if (handle > 0) {
          RknnNativeBridge.releaseEngine(handle);
        }
        return;
      }
      if (handle <= 0) {
        const err = RknnNativeBridge.getLastError(0);
        this.phase = "error";
        this.errorMessage = err.length > 0 ? err : "RKNN engine init failed";
        hilog.error(LOG_DOMAIN, LOG_TAG, "RKNN_ENGINE_FAILED %{public}s", this.errorMessage);
        this.redrawOverlay();
        return;
      }

      this.nativeHandle = handle;
      try {
        const llPath = await AssetExtractor.extractLowLightModelToSandbox(this.abilityCtx);
        const llOk = await RknnNativeBridge.initLowLight(handle, llPath);
        RknnNativeBridge.setLowLightMode(handle, this.lowLightMode);
        hilog.info(LOG_DOMAIN, LOG_TAG, "RKNN_LOWLIGHT_READY ok=%{public}s mode=%{public}s",
          llOk ? "true" : "false", lowLightModeLabel(this.lowLightMode));
      } catch (llErr) {
        hilog.warn(LOG_DOMAIN, LOG_TAG, "RKNN_LOWLIGHT_UNAVAILABLE %{public}s", String(llErr));
      }
      const modelInfoRaw = RknnNativeBridge.getModelInfo(handle);
      const summary: ModelSummary = parseModelSummaryJson(modelInfoRaw);
      this.modelSummaryText = formatModelHudLine(summary, this.modelId);
      hilog.info(LOG_DOMAIN, LOG_TAG, "RKNN_ENGINE_READY %{public}s", modelInfoRaw);
      try {
        const ocrAssets = await AssetExtractor.extractOcrAssetsToSandbox(this.abilityCtx);
        const oh = await RknnNativeBridge.initOcrEngine(ocrAssets.detPath, ocrAssets.recPath, ocrAssets.dictPath);
        if (!this.destroyed && oh > 0) {
          this.ocrHandle = oh;
          hilog.info(LOG_DOMAIN, LOG_TAG, "RKNN_OCR_READY handle=%{public}d", oh);
        } else if (oh > 0) {
          RknnNativeBridge.releaseOcrEngine(oh);
        }
      } catch (ocrErr) {
        hilog.warn(LOG_DOMAIN, LOG_TAG, "RKNN_OCR_UNAVAILABLE %{public}s", String(ocrErr));
      }

      if (this.launchOptions.mode === "benchmark") {
        await this.switchToBenchmark(this.launchOptions.autoExit);
      } else {
        await this.switchToCamera();
      }
    } catch (err) {
      this.phase = "error";
      this.errorMessage = `Init exception: ${String(err)}`;
      hilog.error(LOG_DOMAIN, LOG_TAG, "%{public}s", this.errorMessage);
      this.redrawOverlay();
    }
  }

  private async ensureCameraPermission(): Promise<boolean> {
    if (!this.abilityCtx) {
      return false;
    }
    try {
      const atMgr = abilityAccessCtrl.createAtManager();
      const permissions: Array<Permissions> = ["ohos.permission.CAMERA"];
      const res = await atMgr.requestPermissionsFromUser(this.abilityCtx, permissions);
      return res.authResults.length > 0 && res.authResults[0] === 0;
    } catch (err) {
      hilog.warn(LOG_DOMAIN, LOG_TAG, "Permission request error: %{public}s", String(err));
      return false;
    }
  }

  private async waitForInferenceIdle(timeoutMs: number = 1500): Promise<void> {
    const start = Date.now();
    while (this.inferenceBusy && Date.now() - start < timeoutMs) {
      await new Promise<void>((resolve) => setTimeout(resolve, 15));
    }
  }

  private async switchModel(
    nextId: ModelPresetId,
    targetMode?: "camera" | "benchmark",
    autoExitAfter: boolean = false
  ): Promise<void> {
    if (!this.abilityCtx || this.switchingModel) {
      return;
    }
    const prevPhase = this.phase;
    const desired = targetMode ? targetMode : (prevPhase === "benchmark_done" ? "benchmark" : "camera");
    const keepLiveCamera = prevPhase === "camera" && desired === "camera" &&
      this.cameraController !== undefined && this.cameraController.isRunning();
    this.switchingModel = true;
    this.smoother.reset();
    this.detections = [];
    this.detectionCount = 0;
    this.errorMessage = "";
    if (!keepLiveCamera) {
      this.phase = "initializing";
      this.previewSurfaceId = "";
    }
    this.redrawOverlay();
    try {
      await this.waitForInferenceIdle();
      if (!keepLiveCamera && this.cameraController && this.cameraController.isRunning()) {
        await this.cameraController.close();
      }
      if (this.nativeHandle > 0) {
        const oldHandle = this.nativeHandle;
        this.nativeHandle = 0;
        RknnNativeBridge.releaseEngine(oldHandle);
      }
      this.modelId = nextId;
      const modelPath = await AssetExtractor.extractModelToSandbox(this.abilityCtx, nextId);
      const handle = await RknnNativeBridge.initEngine(modelPath, this.coreMode);
      if (this.destroyed) {
        if (handle > 0) {
          RknnNativeBridge.releaseEngine(handle);
        }
        return;
      }
      if (handle <= 0) {
        const err = RknnNativeBridge.getLastError(0);
        this.phase = "error";
        this.errorMessage = err.length > 0 ? err : `Failed to load ${nextId}`;
        this.redrawOverlay();
        return;
      }
      this.nativeHandle = handle;
      try {
        const llPath = await AssetExtractor.extractLowLightModelToSandbox(this.abilityCtx);
        await RknnNativeBridge.initLowLight(handle, llPath);
        RknnNativeBridge.setLowLightMode(handle, this.lowLightMode);
      } catch (_llErr) {}
      const modelInfoRaw = RknnNativeBridge.getModelInfo(handle);
      const summary: ModelSummary = parseModelSummaryJson(modelInfoRaw);
      this.modelSummaryText = formatModelHudLine(summary, this.modelId);
      hilog.info(LOG_DOMAIN, LOG_TAG, "RKNN_MODEL_SWITCHED %{public}s %{public}s", this.modelId, modelInfoRaw);
      if (keepLiveCamera) {
        this.fps = 0;
        this.fpsWindowStartMs = Date.now();
        this.fpsWindowFrames = 0;
        this.redrawOverlay();
      } else if (desired === "benchmark") {
        await this.switchToBenchmark(autoExitAfter);
      } else {
        await this.switchToCamera();
      }
    } catch (err) {
      this.phase = "error";
      this.errorMessage = `Model switch failed: ${String(err)}`;
      this.redrawOverlay();
    } finally {
      this.switchingModel = false;
    }
  }

  private async switchToCamera(): Promise<void> {
    this.phase = "camera";
    this.smoother.reset();
    this.detections = [];
    this.bannerText = "";
    this.errorMessage = "";
    this.fps = 0;
    this.fpsWindowStartMs = Date.now();
    this.fpsWindowFrames = 0;
    this.redrawOverlay();

    const granted = await this.ensureCameraPermission();
    if (!granted) {
      this.phase = "error";
      this.errorMessage = "CAMERA permission denied. Tap Mode to run Bus Bench.";
      this.redrawOverlay();
      return;
    }
    if (this.previewSurfaceId.length > 0 && this.cameraController) {
      await this.cameraController.open(this.previewSurfaceId);
    }
  }

  private async switchToBenchmark(autoExitAfter: boolean): Promise<void> {
    if (!this.abilityCtx || this.nativeHandle <= 0) {
      return;
    }
    if (this.cameraController) {
      await this.cameraController.close();
    }
    this.previewSurfaceId = "";
    this.phase = "benchmark_running";
    this.smoother.reset();
    this.detections = [];
    this.ocrItems = [];
    this.ocrCount = 0;
    this.bannerText = "";
    this.errorMessage = "";
    this.redrawOverlay();

    try {
      if (!this.cachedBenchmark) {
        this.cachedBenchmark = await AssetExtractor.loadBenchmarkImage(this.abilityCtx);
      }
      const benchImg = this.cachedBenchmark;
      this.benchmarkPixelMap = benchImg.pixelMap;
      this.contentWidth = benchImg.width;
      this.contentHeight = benchImg.height;

      const jsonStr = await RknnNativeBridge.runBenchmarkRgba(
        this.nativeHandle,
        benchImg.rgbaBuffer,
        benchImg.width,
        benchImg.height,
        this.launchOptions.warmupRuns,
        this.launchOptions.timedRuns,
        this.confThreshold,
        DEFAULT_NMS_THRESHOLD
      );
      if (this.destroyed) {
        return;
      }

      hilog.info(LOG_DOMAIN, LOG_TAG, "RKNN_BENCHMARK_RESULT %{public}s", jsonStr);
      const summary: BenchmarkSummary = parseBenchmarkSummaryJson(jsonStr);
      if (!summary.ok) {
        this.phase = "error";
        this.errorMessage = summary.error.length > 0 ? summary.error : "Benchmark failed";
        this.redrawOverlay();
        return;
      }

      this.fps = summary.throughputFps;
      this.preprocessMs = summary.avgPreprocessMs;
      this.inferMs = summary.avgInferMs;
      this.postprocessMs = summary.avgPostprocessMs;
      this.backend = summary.backend;
      this.detectionCount = summary.detectionsCount;
      this.detections = summary.topDetections;
      this.bannerText = formatBenchmarkBanner(summary);
      this.phase = "benchmark_done";
      this.redrawOverlay();

      if (autoExitAfter && this.abilityCtx) {
        setTimeout(() => {
          if (this.abilityCtx) {
            this.abilityCtx.terminateSelf();
          }
        }, 500);
      }
    } catch (err) {
      this.phase = "error";
      this.errorMessage = `Benchmark exception: ${String(err)}`;
      hilog.error(LOG_DOMAIN, LOG_TAG, "%{public}s", this.errorMessage);
      this.redrawOverlay();
    }
  }

  private onCameraFrame(
    yuv: ArrayBuffer,
    width: number,
    height: number,
    rowStride: number,
    isNv12: boolean
  ): void {
    if (this.destroyed || this.phase !== "camera" || this.nativeHandle <= 0 || this.inferenceBusy || this.switchingModel) {
      return;
    }
    this.inferenceBusy = true;

    const rot = this.rotationOverrideDeg >= 0
      ? this.rotationOverrideDeg
      : (this.activeCameraInfo
          ? computeDefaultCameraRotation(
              this.activeCameraInfo.sensorOrientation,
              this.getDisplayRotationDeg(),
              this.activeCameraInfo.isFrontFacing
            )
          : 0);
    const mirror = this.mirrorHorizontal;
    const conf = this.confThreshold;
    const nowOcr = Date.now();
    if (this.ocrEnabled && this.ocrHandle > 0 && !this.ocrBusy && (nowOcr - this.lastOcrMs >= 350)) {
      this.ocrBusy = true;
      this.lastOcrMs = nowOcr;
      const ocrYuv = yuv.slice(0);
      RknnNativeBridge.detectOcrYuv420Sp(
        this.ocrHandle, ocrYuv, width, height, rot, mirror, rowStride, isNv12, 0.42
      ).then((ores: OcrFrameResult) => {
        if (!this.destroyed && this.phase === "camera" && this.ocrEnabled && ores.ok) {
          this.ocrMs = ores.totalMs;
          if (ores.items.length > 0) {
            this.ocrItems = ores.items;
            this.ocrCount = ores.items.length;
            this.ocrEmptyStreak = 0;
          } else {
            this.ocrEmptyStreak += 1;
            if (this.ocrEmptyStreak >= 3) {
              this.ocrItems = [];
              this.ocrCount = 0;
            }
          }
          this.redrawOverlay();
        }
      }).catch(() => {}).finally(() => {
        this.ocrBusy = false;
      });
    }

    RknnNativeBridge.detectYuv420Sp(
      this.nativeHandle,
      yuv,
      width,
      height,
      rot,
      mirror,
      conf,
      DEFAULT_NMS_THRESHOLD,
      rowStride,
      isNv12
    ).then((res: InferenceFrameResult) => {
      if (!this.destroyed && this.phase === "camera" && res.ok) {
        const now = Date.now();
        if (this.fpsWindowStartMs === 0) {
          this.fpsWindowStartMs = now;
        }
        this.fpsWindowFrames += 1;
        const elapsed = now - this.fpsWindowStartMs;
        if (elapsed >= 500) {
          this.fps = (this.fpsWindowFrames * 1000.0) / elapsed;
          this.fpsWindowFrames = 0;
          this.fpsWindowStartMs = now;
        }

        const eff = effectiveContentSize(width, height, rot);
        this.contentWidth = eff.width;
        this.contentHeight = eff.height;
        if (eff.width > 0 && eff.height > 0) {
          this.previewAspectRatio = eff.width / eff.height;
        }
        this.effectiveRotationDeg = rot;
        this.preprocessMs = res.preprocessMs;
        this.inferMs = res.inferMs;
        this.postprocessMs = res.postprocessMs;
        this.enhanceMs = res.enhanceMs;
        this.meanLuma = res.meanLuma;
        this.lowLightApplied = res.lowLightApplied;
        this.backend = res.backend;
        const finalDets = this.temporalSmooth ? this.smoother.update(res.detections) : res.detections;
        this.detectionCount = finalDets.length;
        this.detections = finalDets;
        this.redrawOverlay();

        if (now - this.lastLiveLogMs >= 1000) {
          this.lastLiveLogMs = now;
          const stats = `{"fps":${this.fps.toFixed(2)},"model":"${this.modelId}","stabilizer":${this.temporalSmooth},"coreMode":"${coreModeCliName(this.coreMode)}","backend":"${backendLabel(this.backend)}","inferMs":${this.inferMs.toFixed(2)},"preprocessMs":${this.preprocessMs.toFixed(2)},"postprocessMs":${this.postprocessMs.toFixed(2)},"detectionsCount":${this.detectionCount},"ocrCount":${this.ocrCount},"ocrMs":${this.ocrMs.toFixed(1)},"ocrTexts":${JSON.stringify(this.ocrItems.map((it: OcrTextItem) => it.text))},"rotationDeg":${rot}}`;
          const llStats = stats.slice(0, -1) + `,"lowlight":"${lowLightModeLabel(this.lowLightMode)}","ll_applied":${this.lowLightApplied},"ll_ms":${this.enhanceMs.toFixed(1)},"luma":${this.meanLuma.toFixed(1)}}`;
          hilog.info(LOG_DOMAIN, LOG_TAG, "RKNN_LIVE_STATS %{public}s", llStats);
        }
      }
    }).catch(() => {}).finally(() => {
      this.inferenceBusy = false;
    });
  }

  private async refreshBenchmarkDetections(): Promise<void> {
    if (this.phase !== "benchmark_done" || !this.cachedBenchmark || this.nativeHandle <= 0) {
      return;
    }
    const img = this.cachedBenchmark;
    const res = await RknnNativeBridge.detectRgba(
      this.nativeHandle,
      img.rgbaBuffer,
      img.width,
      img.height,
      this.confThreshold,
      DEFAULT_NMS_THRESHOLD
    );
    if (res.ok && this.phase === "benchmark_done") {
      this.detections = res.detections;
      this.detectionCount = res.detections.length;
      this.redrawOverlay();
    }
  }

  private redrawOverlay(): void {
    const w = this.canvasWidth;
    const h = this.canvasHeight;
    if (w <= 0 || h <= 0) {
      return;
    }
    const ctx = this.canvasCtx;
    ctx.clearRect(0, 0, w, h);

    if ((this.detections.length > 0 || (this.phase === "camera" && this.ocrItems.length > 0)) && this.contentWidth > 0 && this.contentHeight > 0) {
      const vp = computeViewportRect(w, h, this.contentWidth, this.contentHeight);
      if (!vp.isEmpty) {
        for (let i = 0; i < this.detections.length; i++) {
          const det = this.detections[i];
          const box = mapNormalizedBoxToView(det, vp);
          if (box.right - box.left < 2 || box.bottom - box.top < 2) {
            continue;
          }
          const color = this.labels.colorFor(det.classId);
          ctx.strokeStyle = color;
          ctx.lineWidth = 3;
          ctx.strokeRect(box.left, box.top, box.right - box.left, box.bottom - box.top);

          const caption = `${this.labels.labelFor(det.classId)} ${box.score.toFixed(2)}`;
          ctx.font = "bold 14vp sans-serif";
          const tw = ctx.measureText(caption).width;
          const pillW = tw + 12;
          const pillH = 22;
          const pillX = Math.max(0, Math.min(w - pillW, box.left));
          const pillY = box.top >= pillH ? box.top - pillH : Math.min(h - pillH, box.top);

          ctx.fillStyle = color;
          ctx.fillRect(pillX, pillY, pillW, pillH);
          ctx.fillStyle = "#0F172A";
          ctx.fillText(caption, pillX + 6, pillY + 16);
        }
        if (this.phase === "camera" && this.ocrEnabled && this.ocrItems.length > 0) {
          for (let j = 0; j < this.ocrItems.length; j++) {
            const oit = this.ocrItems[j];
            const obox = mapNormalizedBoxToView({
              classId: -1,
              score: oit.score,
              left: oit.left,
              top: oit.top,
              right: oit.right,
              bottom: oit.bottom
            }, vp);
            if (obox.right - obox.left < 4 || obox.bottom - obox.top < 4) {
              continue;
            }
            ctx.strokeStyle = "#22D3EE";
            ctx.lineWidth = 2.5;
            ctx.strokeRect(obox.left, obox.top, obox.right - obox.left, obox.bottom - obox.top);
            const ocap = `OCR: ${oit.text} ${oit.score.toFixed(2)}`;
            ctx.font = "bold 14vp sans-serif";
            const otw = ctx.measureText(ocap).width;
            const opillW = otw + 12;
            const opillH = 22;
            const opillX = Math.max(0, Math.min(w - opillW, obox.left));
            const opillY = obox.top >= opillH ? obox.top - opillH : Math.min(h - opillH, obox.bottom);
            ctx.fillStyle = "#0E7490";
            ctx.fillRect(opillX, opillY, opillW, opillH);
            ctx.fillStyle = "#ECFEFF";
            ctx.fillText(ocap, opillX + 6, opillY + 16);
          }
        }
      }
    }
  }

  private lowLightHudText(): string {
    const modeName = lowLightModeLabel(this.lowLightMode);
    if (this.lowLightApplied) {
      return `${modeName} -> ON (${this.enhanceMs.toFixed(1)}ms Core1)  |  Y=${this.meanLuma.toFixed(0)}`;
    }
    return `${modeName} (OFF)  |  Y=${this.meanLuma.toFixed(0)}`;
  }

  private phaseTitle(): string {
    if (this.phase === "initializing") return "INITIALIZING RKNN...";
    if (this.phase === "camera") return `LIVE ${this.cameraLabel}`;
    if (this.phase === "benchmark_running") return "BENCHMARK bus.jpg (RUNNING)";
    if (this.phase === "benchmark_done") return "BENCHMARK bus.jpg";
    return "ERROR";
  }

  build() {
    Stack({ alignContent: Alignment.Bottom }) {
      // Layer 1: Camera XComponent or Benchmark Image
      if (this.phase === "camera") {
        Column() {
          XComponent({
            id: "cameraPreview",
            type: XComponentType.SURFACE,
            controller: this.xComponentController
          })
            .height("100%")
            .aspectRatio(this.previewAspectRatio)
            .onLoad(() => {
              this.previewSurfaceId = this.xComponentController.getXComponentSurfaceId();
              if (this.phase === "camera" && this.cameraController && !this.cameraController.isRunning()) {
                this.ensureCameraPermission().then((ok: boolean) => {
                  if (ok && this.cameraController && this.previewSurfaceId.length > 0) {
                    this.cameraController.open(this.previewSurfaceId);
                  }
                });
              }
            })
            .onDestroy(() => {
              this.previewSurfaceId = "";
            })
        }
        .width("100%")
        .height("100%")
        .justifyContent(FlexAlign.Center)
        .alignItems(HorizontalAlign.Center)
        .backgroundColor("#0B1120")
      } else if (this.benchmarkPixelMap) {
        Image(this.benchmarkPixelMap)
          .width("100%")
          .height("100%")
          .objectFit(ImageFit.Contain)
          .backgroundColor("#0B1120")
      } else {
        Column()
          .width("100%")
          .height("100%")
          .backgroundColor("#0B1120")
      }

      // Layer 2: Bounding-Box Canvas Overlay
      Canvas(this.canvasCtx)
        .width("100%")
        .height("100%")
        .hitTestBehavior(HitTestMode.None)
        .onAreaChange((_oldVal: Area, newVal: Area) => {
          this.canvasWidth = Number(newVal.width);
          this.canvasHeight = Number(newVal.height);
          this.redrawOverlay();
        })
        .onReady(() => {
          this.redrawOverlay();
        })

      // Layer 3: Top-Left HUD Card
      Column({ space: 4 }) {
        Text(this.phaseTitle())
          .fontSize(15)
          .fontWeight(FontWeight.Bold)
          .fontColor(this.phase === "error" ? "#F87171" : (this.phase === "benchmark_done" ? "#34D399" : "#38BDF8"))
        Text(`NPU: ${coreModeLabel(this.coreMode)}  |  Backend: ${backendLabel(this.backend)}`)
          .fontSize(13)
          .fontColor("#F1F5F9")
        Text(`FPS: ${this.fps.toFixed(1)}  |  Objects: ${this.detectionCount}  |  Conf: ${this.confThreshold.toFixed(2)}`)
          .fontSize(13)
          .fontColor("#F1F5F9")
        Text(`Infer: ${this.inferMs.toFixed(1)}ms  |  Pre: ${this.preprocessMs.toFixed(1)}ms  |  Post: ${this.postprocessMs.toFixed(1)}ms`)
          .fontSize(13)
          .fontColor("#F1F5F9")
        Text(`Model: ${this.modelSummaryText}`)
          .fontSize(12)
          .fontColor("#CBD5E1")
        if (this.phase === "camera") {
          Text(`Rot: ${this.rotationOverrideDeg >= 0 ? this.rotationOverrideDeg + "°" : "Auto(" + this.effectiveRotationDeg + "°)"}  |  OCR: ${this.ocrEnabled ? (this.ocrHandle > 0 ? this.ocrCount + " (" + this.ocrMs.toFixed(0) + "ms)" : "LOADING") : "OFF"}`)
            .fontSize(12)
            .fontColor("#CBD5E1")
          Text(`LowLight: ${this.lowLightHudText()}`)
            .fontSize(12)
            .fontColor(this.lowLightApplied ? "#FBBF24" : "#CBD5E1")
        }
        if (this.bannerText.length > 0) {
          Text(this.bannerText)
            .fontSize(13)
            .fontWeight(FontWeight.Bold)
            .fontColor("#ECFDF5")
            .backgroundColor("#064E3B")
            .padding({ left: 8, right: 8, top: 4, bottom: 4 })
            .borderRadius(6)
        }
        if (this.errorMessage.length > 0) {
          Text(this.errorMessage)
            .fontSize(13)
            .fontColor("#FECACA")
            .backgroundColor("#7F1D1D")
            .padding({ left: 8, right: 8, top: 4, bottom: 4 })
            .borderRadius(6)
        }
      }
      .alignItems(HorizontalAlign.Start)
      .padding(12)
      .backgroundColor("#CC0F172A")
      .borderRadius(12)
      .border({ width: 1, color: "#6638BDF8" })
      .position({ x: 16, y: 16 })

      // Layer 4: Bottom Control Bar
      Row({ space: 8 }) {
        Button(this.phase === "camera" ? "Mode: Live" : "Mode: Bench")
          .fontSize(13)
          .backgroundColor("#1E293B")
          .onClick(() => {
            if (this.phase === "initializing" || this.phase === "benchmark_running") return;
            if (this.phase === "camera" || this.phase === "error") {
              this.switchToBenchmark(false);
            } else {
              this.switchToCamera();
            }
          })

        Button(`NPU: ${coreModeCliName(this.coreMode)}`)
          .fontSize(13)
          .backgroundColor("#1E293B")
          .onClick(() => {
            if (this.phase === "initializing" || this.phase === "benchmark_running" || this.nativeHandle <= 0) return;
            const next = nextCoreMode(this.coreMode);
            if (RknnNativeBridge.setCoreMode(this.nativeHandle, next)) {
              this.coreMode = next;
              if (this.phase === "benchmark_done") {
                this.switchToBenchmark(false);
              }
            }
          })

        Button("Run Bench")
          .fontSize(13)
          .backgroundColor("#0F766E")
          .onClick(() => {
            if (this.phase === "initializing" || this.phase === "benchmark_running") return;
            this.switchToBenchmark(false);
          })

        Button(`Conf ${this.confThreshold.toFixed(2)}`)
          .fontSize(13)
          .backgroundColor("#1E293B")
          .onClick(() => {
            if (this.phase === "initializing" || this.phase === "benchmark_running") return;
            this.confThreshold = nextConfThreshold(this.confThreshold);
            if (this.phase === "benchmark_done") {
              this.refreshBenchmarkDetections();
            }
          })

        Button(`Rot ${this.rotationOverrideDeg >= 0 ? this.rotationOverrideDeg + "°" : "Auto"}`)
          .fontSize(13)
          .backgroundColor("#1E293B")
          .onClick(() => {
            this.rotationOverrideDeg = nextRotationOverride(this.rotationOverrideDeg);
            this.smoother.reset();
            const nextRot = this.rotationOverrideDeg >= 0
              ? this.rotationOverrideDeg
              : (this.activeCameraInfo
                  ? computeDefaultCameraRotation(
                      this.activeCameraInfo.sensorOrientation,
                      this.getDisplayRotationDeg(),
                      this.activeCameraInfo.isFrontFacing
                    )
                  : 0);
            this.effectiveRotationDeg = nextRot;
            if (this.activeCameraInfo) {
              const eff = effectiveContentSize(
                this.activeCameraInfo.analyzeWidth,
                this.activeCameraInfo.analyzeHeight,
                nextRot
              );
              this.contentWidth = eff.width;
              this.contentHeight = eff.height;
              if (eff.width > 0 && eff.height > 0) {
                this.previewAspectRatio = eff.width / eff.height;
              }
            }
            if (this.cameraController) {
              this.cameraController.applyPreviewRotation(nextRot);
            }
            this.redrawOverlay();
          })

        Button(`Model ${getModelPreset(this.modelId).shortLabel}`)
          .fontSize(13)
          .backgroundColor("#1D4ED8")
          .onClick(() => {
            if (this.phase === "initializing" || this.phase === "benchmark_running" || this.switchingModel) return;
            this.switchModel(nextModelPreset(this.modelId));
          })
        Button(`Stab ${this.temporalSmooth ? "ON" : "OFF"}`)
          .fontSize(13)
          .backgroundColor(this.temporalSmooth ? "#0F766E" : "#1E293B")
          .onClick(() => {
            this.temporalSmooth = !this.temporalSmooth;
            this.smoother.reset();
          })
        Button(`OCR ${this.ocrEnabled ? "ON" : "OFF"}`)
          .fontSize(13)
          .backgroundColor(this.ocrEnabled ? "#0E7490" : "#1E293B")
          .onClick(() => {
            this.ocrEnabled = !this.ocrEnabled;
            if (!this.ocrEnabled) {
              this.ocrItems = [];
              this.ocrCount = 0;
              this.redrawOverlay();
            }
          })
        Button(`LL ${lowLightModeLabel(this.lowLightMode)}`)
          .fontSize(13)
          .backgroundColor(
            this.lowLightMode === LowLightMode.ON
              ? "#B45309"
              : (this.lowLightApplied ? "#0F766E" : "#1E293B")
          )
          .onClick(() => {
            const next = nextLowLightMode(this.lowLightMode);
            this.lowLightMode = next;
            if (this.nativeHandle > 0) {
              RknnNativeBridge.setLowLightMode(this.nativeHandle, next);
            }
            this.smoother.reset();
          })
        Button(`Mir ${this.mirrorHorizontal ? "ON" : "OFF"}`)
          .fontSize(13)
          .backgroundColor("#1E293B")
          .onClick(() => {
            this.mirrorHorizontal = !this.mirrorHorizontal;
            this.smoother.reset();
          })
      }
      .padding({ left: 12, right: 12, top: 8, bottom: 8 })
      .margin({ bottom: 16 })
      .backgroundColor("#CC0F172A")
      .borderRadius(12)
      .border({ width: 1, color: "#4438BDF8" })
    }
    .width("100%")
    .height("100%")
    .backgroundColor("#0B1120")
  }
}
