export const initEngine: (modelPath: string, coreMode: number) => Promise<number>;
export const releaseEngine: (handle: number) => void;
export const setCoreMode: (handle: number, coreMode: number) => boolean;
export const initLowLight: (handle: number, modelPath: string) => Promise<boolean>;
export const setLowLightMode: (handle: number, mode: number) => boolean;
export const getLastError: (handle: number) => string;
export const getModelInfo: (handle: number) => string;
export const detectYuv420Sp: (
  handle: number,
  yuvBuffer: ArrayBuffer,
  width: number,
  height: number,
  rotationDeg: number,
  mirrorH: boolean,
  confThreshold: number,
  nmsThreshold: number,
  rowStride?: number,
  isNv12?: boolean
) => Promise<Float32Array>;
export const detectRgba: (
  handle: number,
  rgbaBuffer: ArrayBuffer,
  width: number,
  height: number,
  confThreshold: number,
  nmsThreshold: number
) => Promise<Float32Array>;
export const runBenchmarkRgba: (
  handle: number,
  rgbaBuffer: ArrayBuffer,
  width: number,
  height: number,
  warmupRuns: number,
  timedRuns: number,
  confThreshold: number,
  nmsThreshold: number
) => Promise<string>;
export const initOcrEngine: (detPath: string, recPath: string, dictPath: string) => Promise<number>;
export const releaseOcrEngine: (handle: number) => void;
export const detectOcrYuv420Sp: (
  handle: number,
  yuvBuffer: ArrayBuffer,
  width: number,
  height: number,
  rotationDeg: number,
  mirrorH: boolean,
  rowStride: number,
  isNv12: boolean,
  minRecScore: number
) => Promise<string>;
