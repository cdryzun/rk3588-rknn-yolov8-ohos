import { common } from "@kit.AbilityKit";
import { fileIo } from "@kit.CoreFileKit";
import { image } from "@kit.ImageKit";

export type ModelPresetId = "yolo11s_fp16" | "yolo11s" | "yolov8n";

export interface ModelPreset {
  id: ModelPresetId;
  shortLabel: string;
  displayName: string;
  fileName: string;
  rawfilePath: string;
}

export interface OcrAssetPaths {
  detPath: string;
  recPath: string;
  dictPath: string;
}

export interface BenchmarkImageData {
  pixelMap: image.PixelMap;
  rgbaBuffer: ArrayBuffer;
  width: number;
  height: number;
}

export const MODEL_PRESET_YOLO11S_FP16: ModelPreset = {
  id: "yolo11s_fp16",
  shortLabel: "11s-FP16",
  displayName: "YOLO11s FP16",
  fileName: "yolo11s_rk3588_fp16.rknn",
  rawfilePath: "models/yolo11s_rk3588_fp16.rknn"
};

export const MODEL_PRESET_YOLO11S: ModelPreset = {
  id: "yolo11s",
  shortLabel: "11s-I8",
  displayName: "YOLO11s INT8",
  fileName: "yolo11s_rk3588_i8.rknn",
  rawfilePath: "models/yolo11s_rk3588_i8.rknn"
};

export const MODEL_PRESET_YOLOV8N: ModelPreset = {
  id: "yolov8n",
  shortLabel: "8n-I8",
  displayName: "YOLOv8n INT8",
  fileName: "yolov8n_rk3588_i8.rknn",
  rawfilePath: "models/yolov8n_rk3588_i8.rknn"
};

export const DEFAULT_MODEL_ID: ModelPresetId = "yolo11s_fp16";
export const BUS_RAWFILE_PATH = "test_images/bus.jpg";

export function getModelPreset(id: ModelPresetId): ModelPreset {
  if (id === "yolov8n") return MODEL_PRESET_YOLOV8N;
  if (id === "yolo11s") return MODEL_PRESET_YOLO11S;
  return MODEL_PRESET_YOLO11S_FP16;
}

async function extractRawFile(
  context: common.UIAbilityContext,
  rawfilePath: string,
  subDir: string,
  fileName: string
): Promise<string> {
  const destDir = `${context.filesDir}/${subDir}`;
  const destPath = `${destDir}/${fileName}`;
  try {
    if (!fileIo.accessSync(destDir)) {
      fileIo.mkdirSync(destDir, true);
    }
  } catch (_err) {
    try {
      fileIo.mkdirSync(destDir, true);
    } catch (_e2) {}
  }

  let rawBytes: Uint8Array;
  try {
    rawBytes = await context.resourceManager.getRawFileContent(rawfilePath);
  } catch (err) {
    throw new Error(`Failed to read rawfile ${rawfilePath}: ${String(err)}`);
  }

  let needWrite = true;
  try {
    if (fileIo.accessSync(destPath)) {
      const stat = fileIo.statSync(destPath);
      if (stat.size === rawBytes.byteLength) {
        needWrite = false;
      }
    }
  } catch (_err) {
    needWrite = true;
  }

  if (needWrite) {
    let fd = -1;
    try {
      const file = fileIo.openSync(
        destPath,
        fileIo.OpenMode.CREATE | fileIo.OpenMode.WRITE_ONLY | fileIo.OpenMode.TRUNC
      );
      fd = file.fd;
      fileIo.writeSync(fd, rawBytes.buffer);
    } catch (err) {
      throw new Error(`Failed to write asset to ${destPath}: ${String(err)}`);
    } finally {
      if (fd >= 0) {
        try {
          fileIo.closeSync(fd);
        } catch (_closeErr) {}
      }
    }
  }
  return destPath;
}

export class AssetExtractor {
  static async extractModelToSandbox(
    context: common.UIAbilityContext,
    modelId: ModelPresetId = DEFAULT_MODEL_ID
  ): Promise<string> {
    const preset = getModelPreset(modelId);
    return await extractRawFile(context, preset.rawfilePath, "models", preset.fileName);
  }

  static async extractLowLightModelToSandbox(context: common.UIAbilityContext): Promise<string> {
    return await extractRawFile(
      context,
      "models/sci_medium_illum_320_rk3588_fp16.rknn",
      "models",
      "sci_medium_illum_320_rk3588_fp16.rknn"
    );
  }

  static async extractOcrAssetsToSandbox(context: common.UIAbilityContext): Promise<OcrAssetPaths> {
    const detPath = await extractRawFile(context, "models/ppocrv4_det_rk3588.rknn", "models", "ppocrv4_det_rk3588.rknn");
    const recPath = await extractRawFile(context, "models/ppocrv6_medium_rec_logits_rk3588.rknn", "models", "ppocrv6_medium_rec_logits_rk3588.rknn");
    const dictPath = await extractRawFile(context, "labels/ppocr_keys_v6_18710.txt", "labels", "ppocr_keys_v6_18710.txt");
    return { detPath, recPath, dictPath };
  }

  static async loadBenchmarkImage(context: common.UIAbilityContext): Promise<BenchmarkImageData> {
    let rawBytes: Uint8Array;
    try {
      rawBytes = await context.resourceManager.getRawFileContent(BUS_RAWFILE_PATH);
    } catch (err) {
      throw new Error(`Failed to read rawfile ${BUS_RAWFILE_PATH}: ${String(err)}`);
    }
    const imgSource = image.createImageSource(rawBytes.buffer);
    try {
      const decodingOptions: image.DecodingOptions = {
        desiredPixelFormat: image.PixelMapFormat.RGBA_8888,
        editable: false
      };
      const pixelMap = await imgSource.createPixelMap(decodingOptions);
      const imgInfo = await pixelMap.getImageInfo();
      const width = imgInfo.size.width;
      const height = imgInfo.size.height;
      const byteSize = width * height * 4;
      const rgbaBuffer = new ArrayBuffer(byteSize);
      try {
        pixelMap.readPixelsToBufferSync(rgbaBuffer);
      } catch (err) {
        throw new Error(`Failed to read benchmark pixels: ${String(err)}`);
      }
      return {
        pixelMap: pixelMap,
        rgbaBuffer: rgbaBuffer,
        width: width,
        height: height
      };
    } finally {
      try {
        await imgSource.release();
      } catch (_relErr) {}
    }
  }
}
