import { common } from "@kit.AbilityKit";
import { camera } from "@kit.CameraKit";
import { image } from "@kit.ImageKit";
import { hilog } from "@kit.PerformanceAnalysisKit";

const LOG_DOMAIN = 0x3200;
const LOG_TAG = "RknnYoloDemo";

export interface CameraStreamInfo {
  cameraId: string;
  label: string;
  sensorOrientation: number;
  isFrontFacing: boolean;
  previewWidth: number;
  previewHeight: number;
  analyzeWidth: number;
  analyzeHeight: number;
}

export type FrameCallback = (
  yuvBuffer: ArrayBuffer,
  width: number,
  height: number,
  rowStride: number,
  isNv12: boolean
) => void;

export type CameraStartedCallback = (info: CameraStreamInfo) => void;
export type CameraErrorCallback = (message: string) => void;

function selectProfile(profiles: camera.Profile[], targetW: number, targetH: number): camera.Profile {
  let best = profiles[0];
  let bestScore = Number.MAX_SAFE_INTEGER;
  for (let i = 0; i < profiles.length; i++) {
    const p = profiles[i];
    const diff = Math.abs(p.size.width - targetW) + Math.abs(p.size.height - targetH);
    const formatBonus = p.format === camera.CameraFormat.CAMERA_FORMAT_YUV_420_SP ? 0 : 10000;
    const score = diff + formatBonus;
    if (score < bestScore) {
      bestScore = score;
      best = p;
    }
  }
  return best;
}

export class CameraController {
  private context: common.UIAbilityContext;
  private onFrame: FrameCallback;
  private onStarted: CameraStartedCallback;
  private onError: CameraErrorCallback;

  private cameraInput: camera.CameraInput | undefined = undefined;
  private previewOutput: camera.PreviewOutput | undefined = undefined;
  private analyzeOutput: camera.PreviewOutput | undefined = undefined;
  private session: camera.PhotoSession | undefined = undefined;
  private receiver: image.ImageReceiver | undefined = undefined;
  private running: boolean = false;
  private opening: boolean = false;
  private readingImage: boolean = false;

  constructor(
    context: common.UIAbilityContext,
    onFrame: FrameCallback,
    onStarted: CameraStartedCallback,
    onError: CameraErrorCallback
  ) {
    this.context = context;
    this.onFrame = onFrame;
    this.onStarted = onStarted;
    this.onError = onError;
  }

  isRunning(): boolean {
    return this.running;
  }

  applyPreviewRotation(rotationDeg: number): void {
    if (!this.previewOutput) {
      return;
    }
    const normalized = ((Math.round(rotationDeg / 90) * 90) % 360 + 360) % 360;
    let imgRot = camera.ImageRotation.ROTATION_0;
    if (normalized === 90) {
      imgRot = camera.ImageRotation.ROTATION_90;
    } else if (normalized === 180) {
      imgRot = camera.ImageRotation.ROTATION_180;
    } else if (normalized === 270) {
      imgRot = camera.ImageRotation.ROTATION_270;
    }
    try {
      this.previewOutput.setPreviewRotation(imgRot, false);
      hilog.info(LOG_DOMAIN, LOG_TAG, "Applied preview rotation: %{public}d", normalized);
    } catch (err) {
      hilog.warn(LOG_DOMAIN, LOG_TAG, "setPreviewRotation(%{public}d) unsupported: %{public}s", normalized, String(err));
    }
  }

  async open(previewSurfaceId: string): Promise<void> {
    if (this.running || this.opening) {
      return;
    }
    this.opening = true;
    try {
      const mgr = camera.getCameraManager(this.context);
      const cameras = mgr.getSupportedCameras();
      if (!cameras || cameras.length === 0) {
        this.onError("No camera device found on this board");
        return;
      }

      let selected = cameras[0];
      for (let i = 0; i < cameras.length; i++) {
        if (cameras[i].cameraPosition === camera.CameraPosition.CAMERA_POSITION_BACK) {
          selected = cameras[i];
          break;
        }
      }

      const sceneModes = mgr.getSupportedSceneModes(selected);
      let sceneMode = camera.SceneMode.NORMAL_PHOTO;
      if (sceneModes && sceneModes.length > 0 && sceneModes.indexOf(camera.SceneMode.NORMAL_PHOTO) < 0) {
        sceneMode = sceneModes[0];
      }

      const capability = mgr.getSupportedOutputCapability(selected, sceneMode);
      const previewProfiles = capability.previewProfiles;
      if (!previewProfiles || previewProfiles.length === 0) {
        this.onError("Camera reported no preview profiles");
        return;
      }

      // Match preview and analyze profile size so OpenHarmony V4L2 ForkNode memcpy_s
      // copies full frames cleanly without destMax < srcSize truncation/zeroing.
      const sharedProfile = selectProfile(previewProfiles, 640, 480);
      const previewProfile = sharedProfile;
      const analyzeProfile = sharedProfile;

      const receiverSize: image.Size = {
        width: analyzeProfile.size.width,
        height: analyzeProfile.size.height
      };
      const receiver = image.createImageReceiver(receiverSize, image.ImageFormat.JPEG, 4);
      const analyzeSurfaceId = await receiver.getReceivingSurfaceId();

      receiver.on("imageArrival", () => {
        this.handleImageArrival();
      });

      const cameraInput = mgr.createCameraInput(selected);
      await cameraInput.open();

      const previewOutput = mgr.createPreviewOutput(previewProfile, previewSurfaceId);
      const analyzeOutput = mgr.createPreviewOutput(analyzeProfile, analyzeSurfaceId);

      const session = mgr.createSession(sceneMode) as camera.PhotoSession;
      session.beginConfig();
      session.addInput(cameraInput);
      session.addOutput(previewOutput);
      session.addOutput(analyzeOutput);
      await session.commitConfig();
      await session.start();

      this.receiver = receiver;
      this.cameraInput = cameraInput;
      this.previewOutput = previewOutput;
      this.analyzeOutput = analyzeOutput;
      this.session = session;
      this.running = true;
      this.opening = false;

      const isFront = selected.cameraPosition === camera.CameraPosition.CAMERA_POSITION_FRONT;
      const info: CameraStreamInfo = {
        cameraId: selected.cameraId,
        label: isFront ? `Front(${selected.cameraId})` : `Back(${selected.cameraId})`,
        sensorOrientation: selected.cameraOrientation,
        isFrontFacing: isFront,
        previewWidth: previewProfile.size.width,
        previewHeight: previewProfile.size.height,
        analyzeWidth: analyzeProfile.size.width,
        analyzeHeight: analyzeProfile.size.height
      };
      hilog.info(
        LOG_DOMAIN,
        LOG_TAG,
        "Camera opened: id=%{public}s orient=%{public}d preview=%{public}dx%{public}d analyze=%{public}dx%{public}d",
        info.cameraId,
        info.sensorOrientation,
        info.previewWidth,
        info.previewHeight,
        info.analyzeWidth,
        info.analyzeHeight
      );
      this.onStarted(info);
    } catch (err) {
      this.opening = false;
      await this.close();
      const msg = `Camera open failed: ${String(err)}`;
      hilog.error(LOG_DOMAIN, LOG_TAG, "%{public}s", msg);
      this.onError(msg);
    }
  }

  private handleImageArrival(): void {
    if (!this.running || !this.receiver || this.readingImage) {
      return;
    }
    this.readingImage = true;
    const activeReceiver = this.receiver;
    activeReceiver.readLatestImage().then(async (img: image.Image) => {
      try {
        const w = img.size.width;
        const h = img.size.height;
        let comp: image.Component | undefined = undefined;
        try {
          comp = await img.getComponent(image.ComponentType.JPEG);
        } catch (_e1) {
          comp = await img.getComponent(image.ComponentType.YUV_Y);
        }
        if (comp && comp.byteBuffer && comp.byteBuffer.byteLength >= w * h * 3 / 2) {
          const copy = comp.byteBuffer.slice(0);
          const stride = comp.rowStride >= w ? comp.rowStride : w;
          // Rockchip OHOS camera HAL outputs NV21 (YCrCb_420_SP) on preview streams
          this.onFrame(copy, w, h, stride, false);
        }
      } catch (_err) {
        // Drop single malformed frame without crashing stream
      } finally {
        try {
          await img.release();
        } catch (_relErr) {
          // Ignore release failure
        }
        this.readingImage = false;
      }
    }).catch(() => {
      this.readingImage = false;
    });
  }

  async close(): Promise<void> {
    this.running = false;
    this.opening = false;
    const sess = this.session;
    this.session = undefined;
    if (sess) {
      try {
        await sess.stop();
      } catch (_e) {}
      try {
        await sess.release();
      } catch (_e) {}
    }

    const pre = this.previewOutput;
    this.previewOutput = undefined;
    if (pre) {
      try {
        await pre.release();
      } catch (_e) {}
    }

    const ana = this.analyzeOutput;
    this.analyzeOutput = undefined;
    if (ana) {
      try {
        await ana.release();
      } catch (_e) {}
    }

    const inp = this.cameraInput;
    this.cameraInput = undefined;
    if (inp) {
      try {
        await inp.close();
      } catch (_e) {}
    }

    const rec = this.receiver;
    this.receiver = undefined;
    if (rec) {
      try {
        await rec.release();
      } catch (_e) {}
    }
    this.readingImage = false;
  }
}
