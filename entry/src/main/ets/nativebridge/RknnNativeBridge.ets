import rknnNapi from "librknn_yolo_napi.so";

export enum NpuCoreMode {
  AUTO = 0,
  CORE_0 = 1,
  CORE_0_1 = 2,
  CORE_0_1_2 = 3,
  POOL_3_CORES = 4
}

export enum PreprocessBackend {
  UNKNOWN = 0,
  RGA = 1,
  CPU_FALLBACK = 2
}

export enum LowLightMode {
  OFF = 0,
  AUTO = 1,
  ON = 2
}

export function lowLightModeLabel(mode: LowLightMode): string {
  switch (mode) {
    case LowLightMode.ON:
      return "ON";
    case LowLightMode.AUTO:
      return "Auto";
    default:
      return "OFF";
  }
}

export function parseLowLightMode(raw: string | undefined): LowLightMode {
  if (!raw) {
    return LowLightMode.AUTO;
  }
  const s = raw.trim().toLowerCase();
  if (s === "off" || s === "0" || s === "false") {
    return LowLightMode.OFF;
  }
  if (s === "on" || s === "2" || s === "true") {
    return LowLightMode.ON;
  }
  return LowLightMode.AUTO;
}

export interface Detection {
  left: number;
  top: number;
  right: number;
  bottom: number;
  score: number;
  classId: number;
}

export interface InferenceFrameResult {
  ok: boolean;
  preprocessMs: number;
  inferMs: number;
  postprocessMs: number;
  enhanceMs: number;
  meanLuma: number;
  lowLightApplied: boolean;
  backend: PreprocessBackend;
  detections: Detection[];
}

export function coreModeCliName(mode: NpuCoreMode): string {
  switch (mode) {
    case NpuCoreMode.CORE_0:
      return "CORE_0";
    case NpuCoreMode.CORE_0_1:
      return "CORE_0_1";
    case NpuCoreMode.CORE_0_1_2:
      return "CORE_0_1_2";
    case NpuCoreMode.POOL_3_CORES:
      return "POOL_3_CORES";
    default:
      return "AUTO";
  }
}

export function coreModeLabel(mode: NpuCoreMode): string {
  switch (mode) {
    case NpuCoreMode.CORE_0:
      return "Core 0";
    case NpuCoreMode.CORE_0_1:
      return "Core 0+1";
    case NpuCoreMode.CORE_0_1_2:
      return "3-Core (0+1+2)";
    case NpuCoreMode.POOL_3_CORES:
      return "3-Pool Parallel";
    default:
      return "Auto";
  }
}

export function parseCoreMode(raw: string | undefined): NpuCoreMode {
  if (!raw) {
    return NpuCoreMode.CORE_0_1_2;
  }
  const normalized = raw.trim().toUpperCase();
  if (normalized === "AUTO" || normalized === "0") {
    return NpuCoreMode.AUTO;
  }
  if (normalized === "CORE_0" || normalized === "1") {
    return NpuCoreMode.CORE_0;
  }
  if (normalized === "CORE_0_1" || normalized === "2") {
    return NpuCoreMode.CORE_0_1;
  }
  if (normalized === "CORE_0_1_2" || normalized === "3") {
    return NpuCoreMode.CORE_0_1_2;
  }
  if (normalized === "POOL_3_CORES" || normalized === "4") {
    return NpuCoreMode.POOL_3_CORES;
  }
  return NpuCoreMode.CORE_0_1_2;
}

export function backendLabel(backend: PreprocessBackend): string {
  switch (backend) {
    case PreprocessBackend.RGA:
      return "RGA";
    case PreprocessBackend.CPU_FALLBACK:
      return "CPU_FALLBACK";
    default:
      return "UNKNOWN";
  }
}

export function parseBackendFromCode(code: number): PreprocessBackend {
  if (code === 1) {
    return PreprocessBackend.RGA;
  }
  if (code === 2) {
    return PreprocessBackend.CPU_FALLBACK;
  }
  return PreprocessBackend.UNKNOWN;
}

export function parseBackendFromName(name: string): PreprocessBackend {
  const upper = name.trim().toUpperCase();
  if (upper === "RGA") {
    return PreprocessBackend.RGA;
  }
  if (upper === "CPU_FALLBACK") {
    return PreprocessBackend.CPU_FALLBACK;
  }
  return PreprocessBackend.UNKNOWN;
}

const WIRE_HEADER_FLOATS = 9;
const WIRE_BOX_FLOATS = 6;

export function parseWireResult(wire: Float32Array): InferenceFrameResult {
  if (!wire || wire.length < WIRE_HEADER_FLOATS || wire[0] <= 0) {
    return {
      ok: false,
      preprocessMs: 0,
      inferMs: 0,
      postprocessMs: 0,
      enhanceMs: 0,
      meanLuma: 0,
      lowLightApplied: false,
      backend: PreprocessBackend.UNKNOWN,
      detections: []
    };
  }
  const rawCount = Math.max(0, Math.round(wire[5]));
  const maxByLen = Math.floor((wire.length - WIRE_HEADER_FLOATS) / WIRE_BOX_FLOATS);
  const count = Math.min(rawCount, maxByLen);
  const detections: Detection[] = [];
  let offset = WIRE_HEADER_FLOATS;
  for (let i = 0; i < count; i++) {
    detections.push({
      left: wire[offset + 0],
      top: wire[offset + 1],
      right: wire[offset + 2],
      bottom: wire[offset + 3],
      score: wire[offset + 4],
      classId: Math.round(wire[offset + 5])
    });
    offset += WIRE_BOX_FLOATS;
  }
  return {
    ok: true,
    preprocessMs: wire[1],
    inferMs: wire[2],
    postprocessMs: wire[3],
    enhanceMs: wire[6],
    meanLuma: wire[7],
    lowLightApplied: wire[8] > 0.5,
    backend: parseBackendFromCode(Math.round(wire[4])),
    detections: detections
  };
}

export interface OcrTextItem {
  text: string;
  score: number;
  detScore: number;
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface OcrFrameResult {
  ok: boolean;
  detMs: number;
  recMs: number;
  totalMs: number;
  items: OcrTextItem[];
}

export class RknnNativeBridge {
  static async initEngine(modelPath: string, coreMode: NpuCoreMode): Promise<number> {
    return await rknnNapi.initEngine(modelPath, coreMode);
  }

  static releaseEngine(handle: number): void {
    rknnNapi.releaseEngine(handle);
  }

  static setCoreMode(handle: number, coreMode: NpuCoreMode): boolean {
    return rknnNapi.setCoreMode(handle, coreMode);
  }

  static async initLowLight(handle: number, modelPath: string): Promise<boolean> {
    return await rknnNapi.initLowLight(handle, modelPath);
  }

  static setLowLightMode(handle: number, mode: LowLightMode): boolean {
    return rknnNapi.setLowLightMode(handle, mode);
  }

  static getLastError(handle: number): string {
    return rknnNapi.getLastError(handle);
  }

  static getModelInfo(handle: number): string {
    return rknnNapi.getModelInfo(handle);
  }

  static async detectYuv420Sp(
    handle: number,
    yuvBuffer: ArrayBuffer,
    width: number,
    height: number,
    rotationDeg: number,
    mirrorH: boolean,
    confThreshold: number,
    nmsThreshold: number,
    rowStride: number,
    isNv12: boolean
  ): Promise<InferenceFrameResult> {
    const wire = await rknnNapi.detectYuv420Sp(
      handle,
      yuvBuffer,
      width,
      height,
      rotationDeg,
      mirrorH,
      confThreshold,
      nmsThreshold,
      rowStride,
      isNv12
    );
    return parseWireResult(wire);
  }

  static async detectRgba(
    handle: number,
    rgbaBuffer: ArrayBuffer,
    width: number,
    height: number,
    confThreshold: number,
    nmsThreshold: number
  ): Promise<InferenceFrameResult> {
    const wire = await rknnNapi.detectRgba(
      handle,
      rgbaBuffer,
      width,
      height,
      confThreshold,
      nmsThreshold
    );
    return parseWireResult(wire);
  }

  static async runBenchmarkRgba(
    handle: number,
    rgbaBuffer: ArrayBuffer,
    width: number,
    height: number,
    warmupRuns: number,
    timedRuns: number,
    confThreshold: number,
    nmsThreshold: number
  ): Promise<string> {
    return await rknnNapi.runBenchmarkRgba(
      handle,
      rgbaBuffer,
      width,
      height,
      warmupRuns,
      timedRuns,
      confThreshold,
      nmsThreshold
    );
  }

  static async initOcrEngine(detPath: string, recPath: string, dictPath: string): Promise<number> {
    return await rknnNapi.initOcrEngine(detPath, recPath, dictPath);
  }

  static releaseOcrEngine(handle: number): void {
    rknnNapi.releaseOcrEngine(handle);
  }

  static async detectOcrYuv420Sp(
    handle: number,
    yuvBuffer: ArrayBuffer,
    width: number,
    height: number,
    rotationDeg: number,
    mirrorH: boolean,
    rowStride: number,
    isNv12: boolean,
    minRecScore: number = 0.50
  ): Promise<OcrFrameResult> {
    const raw = await rknnNapi.detectOcrYuv420Sp(
      handle, yuvBuffer, width, height, rotationDeg, mirrorH, rowStride, isNv12, minRecScore
    );
    try {
      const obj = JSON.parse(raw) as Record<string, Object>;
      const items: OcrTextItem[] = [];
      const arr = obj["items"];
      if (Array.isArray(arr)) {
        for (let i = 0; i < arr.length; i++) {
          const it = arr[i] as Record<string, Object>;
          const txt = typeof it["text"] === "string" ? (it["text"] as string) : "";
          if (txt.length > 0) {
            items.push({
              text: txt,
              score: typeof it["score"] === "number" ? (it["score"] as number) : 0,
              detScore: typeof it["detScore"] === "number" ? (it["detScore"] as number) : 0,
              left: typeof it["left"] === "number" ? (it["left"] as number) : 0,
              top: typeof it["top"] === "number" ? (it["top"] as number) : 0,
              right: typeof it["right"] === "number" ? (it["right"] as number) : 0,
              bottom: typeof it["bottom"] === "number" ? (it["bottom"] as number) : 0
            });
          }
        }
      }
      return {
        ok: obj["ok"] === true,
        detMs: typeof obj["detMs"] === "number" ? (obj["detMs"] as number) : 0,
        recMs: typeof obj["recMs"] === "number" ? (obj["recMs"] as number) : 0,
        totalMs: typeof obj["totalMs"] === "number" ? (obj["totalMs"] as number) : 0,
        items: items
      };
    } catch (_err) {
      return { ok: false, detMs: 0, recMs: 0, totalMs: 0, items: [] };
    }
  }
}
