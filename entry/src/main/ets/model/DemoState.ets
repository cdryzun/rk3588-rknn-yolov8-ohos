import {
  DEFAULT_MODEL_ID,
  ModelPresetId,
  getModelPreset
} from "./AssetExtractor";
import {
  Detection,
  LowLightMode,
  NpuCoreMode,
  PreprocessBackend,
  parseBackendFromName,
  parseCoreMode,
  parseLowLightMode
} from "../nativebridge/RknnNativeBridge";

export type LaunchMode = "camera" | "benchmark";
export type PhaseKind = "initializing" | "camera" | "benchmark_running" | "benchmark_done" | "error";

export interface LaunchOptions {
  mode: LaunchMode;
  coreMode: NpuCoreMode;
  modelId: ModelPresetId;
  ocrEnabled: boolean;
  lowLightMode: LowLightMode;
  warmupRuns: number;
  timedRuns: number;
  confThreshold: number;
  autoExit: boolean;
}

export interface ModelSummary {
  inputWidth: number;
  inputHeight: number;
  quant: string;
  sdkVersion: string;
  driverVersion: string;
  runtimePath: string;
}

export interface BenchmarkSummary {
  ok: boolean;
  coreMode: string;
  backend: PreprocessBackend;
  timedRuns: number;
  avgPreprocessMs: number;
  avgInferMs: number;
  avgPostprocessMs: number;
  throughputFps: number;
  detectionsCount: number;
  topDetections: Detection[];
  error: string;
}

export const DEFAULT_WARMUP_RUNS = 5;
export const DEFAULT_TIMED_RUNS = 30;
export const DEFAULT_CONF_THRESHOLD = 0.30;
export const DEFAULT_NMS_THRESHOLD = 0.45;

export const CORE_MODE_CYCLE: NpuCoreMode[] = [
  NpuCoreMode.CORE_0_1_2,
  NpuCoreMode.POOL_3_CORES,
  NpuCoreMode.CORE_0_1,
  NpuCoreMode.CORE_0,
  NpuCoreMode.AUTO
];

export const CONF_THRESHOLD_CYCLE: number[] = [0.30, 0.45, 0.25, 0.15];
export const MODEL_PRESET_CYCLE: ModelPresetId[] = ["yolo11s_fp16", "yolo11s", "yolov8n"];
export const ROTATION_OVERRIDE_CYCLE: number[] = [-1, 0, 90, 180, 270];

export function defaultLaunchOptions(): LaunchOptions {
  return {
    mode: "camera",
    coreMode: NpuCoreMode.CORE_0_1_2,
    modelId: DEFAULT_MODEL_ID,
    ocrEnabled: true,
    lowLightMode: LowLightMode.AUTO,
    warmupRuns: DEFAULT_WARMUP_RUNS,
    timedRuns: DEFAULT_TIMED_RUNS,
    confThreshold: DEFAULT_CONF_THRESHOLD,
    autoExit: false
  };
}

export function parseModelPreset(raw: string | undefined): ModelPresetId {
  if (!raw) {
    return DEFAULT_MODEL_ID;
  }
  const s = raw.trim().toLowerCase();
  if (s === "yolov8n" || s === "v8n" || s === "8n") {
    return "yolov8n";
  }
  if (s === "yolo11s" || s === "11s" || s === "yolo11s_i8") {
    return "yolo11s";
  }
  return "yolo11s_fp16";
}

export function nextModelPreset(current: ModelPresetId): ModelPresetId {
  const idx = MODEL_PRESET_CYCLE.indexOf(current);
  return idx < 0 ? MODEL_PRESET_CYCLE[0] : MODEL_PRESET_CYCLE[(idx + 1) % MODEL_PRESET_CYCLE.length];
}

export function parseLaunchMode(raw: string | undefined): LaunchMode {
  if (raw && raw.trim().toLowerCase() === "benchmark") {
    return "benchmark";
  }
  return "camera";
}

export function parseLaunchOptionsFromParams(params: Record<string, Object> | undefined): LaunchOptions {
  const opts = defaultLaunchOptions();
  if (!params) {
    return opts;
  }
  const modeVal = params["mode"];
  if (typeof modeVal === "string") {
    opts.mode = parseLaunchMode(modeVal);
  }
  const coreVal = params["core_mode"];
  if (typeof coreVal === "string") {
    opts.coreMode = parseCoreMode(coreVal);
  }
  const modelVal = params["model"];
  if (typeof modelVal === "string") {
    opts.modelId = parseModelPreset(modelVal);
  }
  const ocrVal = params["ocr"];
  if (typeof ocrVal === "boolean") {
    opts.ocrEnabled = ocrVal;
  } else if (typeof ocrVal === "string") {
    const low = ocrVal.trim().toLowerCase();
    opts.ocrEnabled = !(low === "false" || low === "0" || low === "off" || low === "no");
  }
  const llVal = params["lowlight"];
  if (typeof llVal === "string") {
    opts.lowLightMode = parseLowLightMode(llVal);
  }
  const warmupVal = params["warmup"];
  if (typeof warmupVal === "number" && isFinite(warmupVal)) {
    opts.warmupRuns = Math.max(0, Math.min(50, Math.round(warmupVal)));
  } else if (typeof warmupVal === "string") {
    const n = parseInt(warmupVal, 10);
    if (!isNaN(n)) {
      opts.warmupRuns = Math.max(0, Math.min(50, n));
    }
  }
  const runsVal = params["runs"];
  if (typeof runsVal === "number" && isFinite(runsVal)) {
    opts.timedRuns = Math.max(1, Math.min(300, Math.round(runsVal)));
  } else if (typeof runsVal === "string") {
    const n = parseInt(runsVal, 10);
    if (!isNaN(n)) {
      opts.timedRuns = Math.max(1, Math.min(300, n));
    }
  }
  const confVal = params["conf"];
  if (typeof confVal === "number" && isFinite(confVal)) {
    opts.confThreshold = Math.max(0.05, Math.min(0.95, confVal));
  } else if (typeof confVal === "string") {
    const f = parseFloat(confVal);
    if (!isNaN(f)) {
      opts.confThreshold = Math.max(0.05, Math.min(0.95, f));
    }
  }
  const autoExitVal = params["auto_exit"];
  if (typeof autoExitVal === "boolean") {
    opts.autoExit = autoExitVal;
  } else if (typeof autoExitVal === "string") {
    const low = autoExitVal.trim().toLowerCase();
    opts.autoExit = low === "true" || low === "1" || low === "yes";
  }
  return opts;
}

export function nextCoreMode(current: NpuCoreMode): NpuCoreMode {
  const idx = CORE_MODE_CYCLE.indexOf(current);
  return idx < 0 ? CORE_MODE_CYCLE[0] : CORE_MODE_CYCLE[(idx + 1) % CORE_MODE_CYCLE.length];
}

export function nextConfThreshold(current: number): number {
  let idx = -1;
  for (let i = 0; i < CONF_THRESHOLD_CYCLE.length; i++) {
    if (Math.abs(CONF_THRESHOLD_CYCLE[i] - current) < 0.001) {
      idx = i;
      break;
    }
  }
  return idx < 0 ? CONF_THRESHOLD_CYCLE[0] : CONF_THRESHOLD_CYCLE[(idx + 1) % CONF_THRESHOLD_CYCLE.length];
}

export function nextRotationOverride(current: number): number {
  const idx = ROTATION_OVERRIDE_CYCLE.indexOf(current);
  return idx < 0 ? -1 : ROTATION_OVERRIDE_CYCLE[(idx + 1) % ROTATION_OVERRIDE_CYCLE.length];
}

export function nextLowLightMode(current: LowLightMode): LowLightMode {
  if (current === LowLightMode.AUTO) return LowLightMode.ON;
  if (current === LowLightMode.ON) return LowLightMode.OFF;
  return LowLightMode.AUTO;
}

export function formatModelHudLine(m: ModelSummary, modelId: ModelPresetId = DEFAULT_MODEL_ID): string {
  const preset = getModelPreset(modelId);
  const parts: string[] = [`${preset.displayName} (${m.inputWidth}x${m.inputHeight})`];
  if (m.sdkVersion.length > 0) {
    const shortSdk = m.sdkVersion.split(" ")[0];
    parts.push(`SDK ${shortSdk}`);
  }
  if (m.driverVersion.length > 0) {
    parts.push(`DRV ${m.driverVersion}`);
  }
  return parts.join(" | ");
}

export function formatBenchmarkBanner(b: BenchmarkSummary): string {
  const parts: string[] = [];
  if (b.timedRuns > 0) {
    parts.push(`${b.timedRuns}x`);
  }
  if (b.throughputFps > 0) {
    parts.push(`${b.throughputFps.toFixed(1)} FPS`);
  }
  if (b.avgInferMs > 0) {
    parts.push(`avg ${b.avgInferMs.toFixed(1)}ms`);
  }
  return parts.length > 0 ? `BENCH ${parts.join(" | ")}` : "BENCH DONE";
}

function readNum(obj: Record<string, Object>, key: string, fallback: number): number {
  const v = obj[key];
  return typeof v === "number" && isFinite(v) ? v : fallback;
}

function readStr(obj: Record<string, Object>, key: string, fallback: string): string {
  const v = obj[key];
  return typeof v === "string" ? v : fallback;
}

function readBool(obj: Record<string, Object>, key: string, fallback: boolean): boolean {
  const v = obj[key];
  return typeof v === "boolean" ? v : fallback;
}

export function parseModelSummaryJson(rawJson: string): ModelSummary {
  const fallback: ModelSummary = {
    inputWidth: 640,
    inputHeight: 640,
    quant: "INT8",
    sdkVersion: "",
    driverVersion: "",
    runtimePath: ""
  };
  try {
    const obj = JSON.parse(rawJson) as Record<string, Object>;
    return {
      inputWidth: readNum(obj, "inputW", 640),
      inputHeight: readNum(obj, "inputH", 640),
      quant: "INT8",
      sdkVersion: readStr(obj, "sdkVersion", ""),
      driverVersion: readStr(obj, "driverVersion", ""),
      runtimePath: readStr(obj, "runtimePath", "")
    };
  } catch (_err) {
    return fallback;
  }
}

export function parseBenchmarkSummaryJson(rawJson: string): BenchmarkSummary {
  try {
    const obj = JSON.parse(rawJson) as Record<string, Object>;
    const topDetections: Detection[] = [];
    const rawList = obj["topDetections"];
    if (Array.isArray(rawList)) {
      const arr = rawList as Object[];
      for (let i = 0; i < arr.length; i++) {
        const item = arr[i] as Record<string, Object>;
        topDetections.push({
          classId: Math.round(readNum(item, "classId", -1)),
          score: readNum(item, "score", 0),
          left: readNum(item, "left", 0),
          top: readNum(item, "top", 0),
          right: readNum(item, "right", 0),
          bottom: readNum(item, "bottom", 0)
        });
      }
    }
    return {
      ok: readBool(obj, "ok", false),
      coreMode: readStr(obj, "coreMode", ""),
      backend: parseBackendFromName(readStr(obj, "backend", "UNKNOWN")),
      timedRuns: Math.round(readNum(obj, "timedRuns", 0)),
      avgPreprocessMs: readNum(obj, "avgPreprocessMs", 0),
      avgInferMs: readNum(obj, "avgInferMs", 0),
      avgPostprocessMs: readNum(obj, "avgPostprocessMs", 0),
      throughputFps: readNum(obj, "throughputFps", 0),
      detectionsCount: Math.round(readNum(obj, "detectionsCount", 0)),
      topDetections: topDetections,
      error: readStr(obj, "error", "")
    };
  } catch (_err) {
    return {
      ok: false,
      coreMode: "",
      backend: PreprocessBackend.UNKNOWN,
      timedRuns: 0,
      avgPreprocessMs: 0,
      avgInferMs: 0,
      avgPostprocessMs: 0,
      throughputFps: 0,
      detectionsCount: 0,
      topDetections: [],
      error: "Failed to parse benchmark JSON"
    };
  }
}
