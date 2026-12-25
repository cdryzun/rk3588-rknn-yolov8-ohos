import { common } from "@kit.AbilityKit";
import { fileIo } from "@kit.CoreFileKit";
import { image } from "@kit.ImageKit";

export interface BenchmarkImageData {
  pixelMap: image.PixelMap;
  rgbaBuffer: ArrayBuffer;
  width: number;
  height: number;
}

export const MODEL_RAWFILE_PATH = "models/yolov8n_rk3588_i8.rknn";
export const BUS_RAWFILE_PATH = "test_images/bus.jpg";

export class AssetExtractor {
  static async extractModelToSandbox(context: common.UIAbilityContext): Promise<string> {
    const destDir = `${context.filesDir}/models`;
    const destPath = `${destDir}/yolov8n_rk3588_i8.rknn`;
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
      rawBytes = await context.resourceManager.getRawFileContent(MODEL_RAWFILE_PATH);
    } catch (err) {
      throw new Error(`Failed to read rawfile ${MODEL_RAWFILE_PATH}: ${String(err)}`);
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
        throw new Error(`Failed to write model to ${destPath}: ${String(err)}`);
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
