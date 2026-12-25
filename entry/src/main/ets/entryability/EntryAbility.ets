import { AbilityConstant, ConfigurationConstant, UIAbility, Want } from "@kit.AbilityKit";
import { hilog } from "@kit.PerformanceAnalysisKit";
import { window } from "@kit.ArkUI";
import { LaunchOptions, parseLaunchOptionsFromParams } from "../model/DemoState";

const LOG_DOMAIN = 0x3200;
const LOG_TAG = "RknnYoloDemo";

export default class EntryAbility extends UIAbility {
  private updateLaunchOptions(want: Want): void {
    const opts: LaunchOptions = parseLaunchOptionsFromParams(want.parameters);
    AppStorage.setOrCreate<LaunchOptions>("launchOptions", opts);
    const seq = (AppStorage.get<number>("launchSeq") ?? 0) + 1;
    AppStorage.setOrCreate<number>("launchSeq", seq);
    hilog.info(
      LOG_DOMAIN,
      LOG_TAG,
      "Launch options: mode=%{public}s core=%{public}d warmup=%{public}d runs=%{public}d conf=%{public}s autoExit=%{public}s",
      opts.mode,
      opts.coreMode,
      opts.warmupRuns,
      opts.timedRuns,
      opts.confThreshold.toFixed(2),
      opts.autoExit ? "true" : "false"
    );
  }

  onCreate(want: Want, _launchParam: AbilityConstant.LaunchParam): void {
    try {
      this.context.getApplicationContext().setColorMode(ConfigurationConstant.ColorMode.COLOR_MODE_NOT_SET);
    } catch (_err) {}
    this.updateLaunchOptions(want);
  }

  onNewWant(want: Want, _launchParam: AbilityConstant.LaunchParam): void {
    this.updateLaunchOptions(want);
  }

  onWindowStageCreate(windowStage: window.WindowStage): void {
    windowStage.loadContent("pages/Index", (err) => {
      if (err.code) {
        hilog.error(LOG_DOMAIN, LOG_TAG, "Failed to load pages/Index: %{public}s", JSON.stringify(err));
        return;
      }
      windowStage.getMainWindow().then((win: window.Window) => {
        try {
          win.setWindowKeepScreenOn(true);
        } catch (_e) {}
        try {
          win.setWindowDecorVisible(false);
        } catch (_e) {}
        try {
          win.setWindowLayoutFullScreen(true);
        } catch (_e) {}
        try {
          win.setWindowSystemBarEnable([]);
        } catch (_e) {}
      }).catch(() => {});
    });
  }
}
