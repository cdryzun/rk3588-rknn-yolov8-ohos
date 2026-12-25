import { Detection } from "../nativebridge/RknnNativeBridge";

export interface ViewportRect {
  left: number;
  top: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
  isEmpty: boolean;
}

export interface MappedBox {
  left: number;
  top: number;
  right: number;
  bottom: number;
  score: number;
  classId: number;
}

export interface ContentSize {
  width: number;
  height: number;
}

export function normalizeRightAngle(degrees: number): number {
  const wrapped = ((degrees % 360) + 360) % 360;
  return (Math.floor((wrapped + 45) / 90) * 90) % 360;
}

export function computeDefaultCameraRotation(
  sensorOrientation: number,
  displayRotationDeg: number,
  isFrontFacing: boolean
): number {
  const sensor = normalizeRightAngle(sensorOrientation);
  const display = normalizeRightAngle(displayRotationDeg);
  // OpenHarmony display.rotation is clockwise (PreviewOutput::GetPreviewRotation uses (display + sensor) % 360 for back camera).
  const raw = isFrontFacing ? (sensor - display + 360) % 360 : (sensor + display) % 360;
  return normalizeRightAngle(raw);
}

export function effectiveContentSize(srcW: number, srcH: number, rotationDeg: number): ContentSize {
  if (srcW <= 0 || srcH <= 0) {
    return { width: 0, height: 0 };
  }
  const normalized = normalizeRightAngle(rotationDeg);
  if (normalized === 90 || normalized === 270) {
    return { width: srcH, height: srcW };
  }
  return { width: srcW, height: srcH };
}

export function computeViewportRect(
  viewW: number,
  viewH: number,
  contentW: number,
  contentH: number
): ViewportRect {
  if (viewW <= 0 || viewH <= 0 || contentW <= 0 || contentH <= 0) {
    return { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0, isEmpty: true };
  }
  const scale = Math.min(viewW / contentW, viewH / contentH);
  const scaledW = contentW * scale;
  const scaledH = contentH * scale;
  const left = (viewW - scaledW) * 0.5;
  const top = (viewH - scaledH) * 0.5;
  return {
    left: left,
    top: top,
    right: left + scaledW,
    bottom: top + scaledH,
    width: scaledW,
    height: scaledH,
    isEmpty: scaledW <= 0 || scaledH <= 0
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function mapNormalizedBoxToView(det: Detection, viewport: ViewportRect): MappedBox {
  if (viewport.isEmpty) {
    return { left: 0, top: 0, right: 0, bottom: 0, score: clamp(det.score, 0, 1), classId: det.classId };
  }
  const nLeft = clamp(det.left, 0, 1);
  const nTop = clamp(det.top, 0, 1);
  const nRight = clamp(det.right, 0, 1);
  const nBottom = clamp(det.bottom, 0, 1);

  const minX = Math.min(nLeft, nRight);
  const maxX = Math.max(nLeft, nRight);
  const minY = Math.min(nTop, nBottom);
  const maxY = Math.max(nTop, nBottom);

  return {
    left: clamp(viewport.left + minX * viewport.width, viewport.left, viewport.right),
    top: clamp(viewport.top + minY * viewport.height, viewport.top, viewport.bottom),
    right: clamp(viewport.left + maxX * viewport.width, viewport.left, viewport.right),
    bottom: clamp(viewport.top + maxY * viewport.height, viewport.top, viewport.bottom),
    score: clamp(det.score, 0, 1),
    classId: det.classId
  };
}
