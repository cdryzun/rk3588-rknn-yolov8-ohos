#!/usr/bin/env python3
"""Orange Pi 5 Plus (RK3588) RKNN YOLOv8 Android APK HIL 自动化验证工具。

支持本地 ADB 或经树莓派 5 (`--ssh-host adb-host`) 远程透传，优先使用 `adb -t <transport_id>`
定向寻址（无 `transport_id` 时回退 `-s <serial>`），全链路零第三方 pip 依赖。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import subprocess
import sys
import threading
import time
import unittest
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PACKAGE_ID = "com.opi5p.rknnyolo"
MAIN_ACTIVITY = f"{PACKAGE_ID}/.MainActivity"
LOGCAT_TAG = "RknnYoloDemo"
LOGCAT_FILTER_SPECS = (f"{LOGCAT_TAG}:V", "AndroidRuntime:E", "libc:F", "DEBUG:F")

DEFAULT_APK_PATH = "app/build/outputs/apk/debug/app-debug.apk"
DEFAULT_MODES = "CORE_0,CORE_0_1_2,POOL_3_CORES"
DEFAULT_LIVE_CAMERA_CORE_MODE = "CORE_0_1_2"
VALID_CORE_MODES = ("AUTO", "CORE_0", "CORE_0_1", "CORE_0_1_2", "POOL_3_CORES")
VALID_APP_MODES = ("benchmark", "camera")

SYSFS_NPU_VERSION = "/sys/kernel/debug/rknpu/version"
SYSFS_NPU_LOAD = "/sys/kernel/debug/rknpu/load"
SYSFS_NPU_CUR_FREQ = "/sys/class/devfreq/fdab0000.npu/cur_freq"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
RK3588_DEVICE_HINTS = ("rk3588", "orangepi", "opi5", "orange_pi")

_CORE_LOAD_RE = re.compile(r"Core\s*(\d+)\s*:\s*(\d+)\s*%", re.IGNORECASE)
_SINGLE_LOAD_RE = re.compile(r"NPU\s+load\s*:\s*(\d+)\s*%", re.IGNORECASE)
_DEBUG_LINE_RE = re.compile(r"(?:\b[VDIWEFA]\s+DEBUG\b|\b[VDIWEFA]/DEBUG\b|\bDEBUG\s*:)")
_SIGNAL_RE = re.compile(r"\bsignal\s+\d+\b")


@dataclass
class StageEntry:
    core_mode: str
    status: str
    ok: bool
    reasons: list[str] = field(default_factory=list)
    engine_ready: Optional[dict[str, Any]] = None
    npu_load: dict[str, Any] = field(default_factory=lambda: summarize_npu_samples([]))
    crashes: list[str] = field(default_factory=list)
    screenshot: Optional[dict[str, Any]] = None


def parse_npu_load_line(raw: str) -> dict[str, int]:
    """解析 `/sys/kernel/debug/rknpu/load` 输出，返回各 NPU 核心占用率百分比字典。"""
    if not raw or not raw.strip():
        return {}
    loads = {f"Core{int(m.group(1))}": int(m.group(2)) for m in _CORE_LOAD_RE.finditer(raw)}
    if loads:
        return loads
    single = _SINGLE_LOAD_RE.search(raw)
    return {"Core0": int(single.group(1))} if single else {}


def summarize_npu_samples(samples: list[dict[str, int]]) -> dict[str, Any]:
    """统计一组 NPU 负载采样点的峰值、均值、非零采样次数与活跃核心列表。"""
    valid = [s for s in samples if s]
    if not valid:
        return {"sample_count": 0, "peak_percent": {}, "avg_percent": {}, "nonzero_samples": {}, "active_cores": []}
    cores = sorted({k for s in valid for k in s}, key=lambda name: (len(name), name))
    peak, avg, nonzero = {}, {}, {}
    for core in cores:
        vals = [s[core] for s in valid if core in s]
        peak[core] = max(vals) if vals else 0
        avg[core] = round(sum(vals) / len(vals), 1) if vals else 0.0
        nonzero[core] = sum(1 for v in vals if v > 0)
    return {
        "sample_count": len(valid), "peak_percent": peak, "avg_percent": avg,
        "nonzero_samples": nonzero, "active_cores": [c for c in cores if peak.get(c, 0) > 0],
    }


def parse_logcat_marker_json(
    logcat_text: str, marker: str, tag: Optional[str] = LOGCAT_TAG
) -> list[dict[str, Any]]:
    """从 logcat 文本中提取指定标记后的 JSON 对象列表（兼容 threadtime/brief/raw）。"""
    if not logcat_text or not marker:
        return []
    decoder, results = json.JSONDecoder(), []
    for line in logcat_text.splitlines():
        if marker not in line or (tag and not line.lstrip().startswith(marker) and tag not in line):
            continue
        tail = line[line.find(marker) + len(marker):]
        brace = tail.find("{")
        if brace < 0:
            continue
        try:
            obj, _ = decoder.raw_decode(tail[brace:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            results.append(obj)
    return results


def build_am_start_cmd(
    mode: str, core_mode: str, warmup: int = 5, runs: int = 30,
    conf: float = 0.25, auto_exit: bool = False, activity: str = MAIN_ACTIVITY,
) -> list[str]:
    """构造在 Android 设备内执行的 `am start` 参数列表。"""
    if mode not in VALID_APP_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_APP_MODES}")
    if core_mode not in VALID_CORE_MODES:
        raise ValueError(f"Unsupported core_mode {core_mode!r}; expected one of {VALID_CORE_MODES}")
    if warmup < 0 or runs < 1 or not (0.0 < conf < 1.0):
        raise ValueError(f"Invalid benchmark params: warmup={warmup}, runs={runs}, conf={conf}")
    cmd = ["am", "start", "-n", activity, "--es", "mode", mode, "--es", "core_mode", core_mode]
    if mode == "benchmark":
        cmd.extend([
            "--ei", "warmup", str(warmup), "--ei", "runs", str(runs),
            "--ef", "conf", f"{conf:g}", "--ez", "auto_exit", "true" if auto_exit else "false",
        ])
    else:
        cmd.extend(["--ef", "conf", f"{conf:g}"])
    return cmd


def parse_adb_devices_output(raw: str) -> list[dict[str, str]]:
    """解析 `adb devices -l` 输出为结构化设备列表。"""
    devices: list[dict[str, str]] = []
    for line in raw.splitlines():
        text = line.strip()
        if not text or text.startswith(("List of devices", "*")):
            continue
        parts = text.split()
        if len(parts) < 2:
            continue
        entry = {"serial": parts[0], "state": parts[1]}
        entry.update(token.split(":", 1) for token in parts[2:] if ":" in token)
        devices.append(entry)
    return devices


def select_adb_target(
    devices: list[dict[str, str]],
    requested_serial: Optional[str] = None,
    requested_transport_id: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    """解析唯一目标在线设备，返回 `(serial, transport_id)`。"""
    online = [d for d in devices if d.get("state") == "device"]
    seen = [f"{d.get('serial')}({d.get('state')},tid={d.get('transport_id', '-')})" for d in devices]

    if requested_transport_id:
        dev = next((d for d in online if d.get("transport_id") == requested_transport_id), None)
        if dev is None:
            raise RuntimeError(f"Requested ADB transport_id {requested_transport_id!r} is not online. Connected: {seen}")
        if requested_serial and dev.get("serial") != requested_serial:
            raise RuntimeError(
                f"ADB transport_id {requested_transport_id!r} belongs to {dev.get('serial')!r}, not {requested_serial!r}."
            )
        return dev["serial"], requested_transport_id

    if requested_serial:
        dev = next((d for d in online if d.get("serial") == requested_serial), None)
        if dev is None:
            raise RuntimeError(f"Requested ADB serial {requested_serial!r} is not online. Connected: {seen}")
        return requested_serial, dev.get("transport_id") or None

    if not online:
        raise RuntimeError(f"No online ADB devices found. Raw devices: {seen}")
    if len(online) == 1:
        return online[0]["serial"], online[0].get("transport_id") or None

    matched = [
        d for d in online
        if any(h in " ".join(d.get(k, "") for k in ("product", "model", "device", "serial")).lower() for h in RK3588_DEVICE_HINTS)
    ]
    if len(matched) == 1:
        return matched[0]["serial"], matched[0].get("transport_id") or None
    raise RuntimeError(
        f"Multiple online ADB devices found ({[d['serial'] for d in online]}); specify --adb-transport-id or --adb-serial."
    )


def select_adb_serial(devices: list[dict[str, str]], requested_serial: Optional[str] = None) -> str:
    """兼容旧调用方：解析唯一目标设备序列号。"""
    return select_adb_target(devices, requested_serial=requested_serial)[0]


def detect_fatal_android_crash(logcat_text: str, package: str = PACKAGE_ID) -> list[str]:
    """检测目标包的 Java `AndroidRuntime` 致命异常、原生 `libc` 信号崩溃与 `DEBUG` tombstone。"""
    if not logcat_text or not package:
        return []
    lines, hits = logcat_text.splitlines(), []
    comm_tail = package[-15:] if len(package) > 15 else package

    for idx, line in enumerate(lines):
        if "AndroidRuntime" in line and "FATAL EXCEPTION" in line:
            window = "\n".join(lines[idx: min(len(lines), idx + 8)])
            if package in window or "Process:" not in window:
                hits.append(window)
        elif "Fatal signal" in line and (package in line or comm_tail in line):
            hits.append(line.strip())

    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if not _DEBUG_LINE_RE.search(line):
            continue
        if current and ("*** *** ***" in line or ("Cmdline:" in line and any("Cmdline:" in p for p in current))):
            blocks.append(current)
            current = []
        current.append(line.strip())
    if current:
        blocks.append(current)

    pkg_re = re.compile(rf"(?:Cmdline:\s*|>>>\s*){re.escape(package)}(?:\s|$|<<<)")
    for block in blocks:
        text = "\n".join(block)
        if pkg_re.search(text) and (_SIGNAL_RE.search(text) or "Abort message:" in text):
            hits.append("\n".join(block[:20]))
    return hits


def _first_present(payload: dict[str, Any], keys: tuple[str, ...]) -> Any:
    return next((payload[k] for k in keys if k in payload and payload[k] is not None), None)


def _as_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def extract_detections_count(payload: dict[str, Any]) -> Optional[int]:
    """从基准或实时结果 JSON 提取检测框数量，兼容整数与列表字段。"""
    val = _first_present(payload, ("detectionsCount", "detections_count", "detectionCount", "detections"))
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return int(val)
    return len(val) if isinstance(val, list) else None


def extract_fps(payload: dict[str, Any]) -> Optional[float]:
    """从基准或实时统计 JSON 提取 FPS 数值。"""
    return _as_float(_first_present(payload, ("fps", "avgFps", "avg_fps", "throughputFps", "throughput_fps")))


def extract_total_ms(payload: dict[str, Any]) -> Optional[float]:
    """提取单帧总耗时；缺失 `totalMs` 时自动按 `preprocessMs + inferMs + postprocessMs` 求和。"""
    direct = _as_float(_first_present(payload, ("avgTotalMs", "avg_total_ms", "totalMs", "total_ms")))
    if direct is not None:
        return direct
    parts = [
        _as_float(_first_present(payload, ("preprocessMs", "preprocess_ms"))),
        _as_float(_first_present(payload, ("inferMs", "infer_ms"))),
        _as_float(_first_present(payload, ("postprocessMs", "postprocess_ms"))),
    ]
    return round(sum(p for p in parts if p is not None), 2) if all(p is not None for p in parts) else None


def _filter_by_core_mode(items: list[dict[str, Any]], core_mode: str) -> list[dict[str, Any]]:
    target = core_mode.upper()
    return [i for i in items if (m := _first_present(i, ("coreMode", "core_mode"))) is None or str(m).upper() == target]


def _is_valid_box(det: Any) -> bool:
    if not isinstance(det, dict):
        return False
    coords = [_as_float(det.get(k)) for k in ("left", "right", "top", "bottom")]
    if any(c is None for c in coords):
        return False
    left, right, top, bottom = (c for c in coords if c is not None)
    return (right - left) >= 0.02 and (bottom - top) >= 0.02


def evaluate_benchmark_result(
    payload: Optional[dict[str, Any]], crashes: list[str],
    timed_out: bool = False, expected_core_mode: Optional[str] = None,
) -> tuple[bool, list[str]]:
    """判定单次基准模式执行是否通过。"""
    reasons: list[str] = []
    if crashes:
        reasons.append(f"detected {len(crashes)} fatal Android crash(es)")
    if timed_out:
        reasons.append("timed out waiting for RKNN_BENCHMARK_RESULT")
    if payload is None:
        return False, [*reasons, "missing RKNN_BENCHMARK_RESULT JSON payload"]
    if payload.get("ok") is False:
        reasons.append(str(payload.get("error") or "benchmark reported ok=false"))
    actual_mode = _first_present(payload, ("coreMode", "core_mode"))
    if expected_core_mode and actual_mode is not None and str(actual_mode).upper() != expected_core_mode.upper():
        reasons.append(f"coreMode mismatch: expected {expected_core_mode}, got {actual_mode}")
    det_count = extract_detections_count(payload)
    if det_count is None:
        reasons.append("missing detectionsCount in RKNN_BENCHMARK_RESULT")
    elif det_count <= 0:
        reasons.append(f"detectionsCount={det_count} on bus.jpg (expected > 0)")
    top_dets = payload.get("topDetections")
    if isinstance(top_dets, list) and top_dets and not any(_is_valid_box(d) for d in top_dets):
        reasons.append("all topDetections boxes are degenerate (< 2% width/height; check coordinate scaling)")
    return (not reasons), reasons


def evaluate_live_camera_result(
    stats_frames: list[dict[str, Any]], crashes: list[str]
) -> tuple[bool, list[str], float]:
    """判定 OV13855 实时摄像头推理是否通过，并返回观测到的最高 FPS。"""
    reasons = [f"detected {len(crashes)} fatal Android crash(es)"] if crashes else []
    positive_fps = [fps for f in stats_frames if (fps := extract_fps(f)) is not None and fps > 0.0]
    if not stats_frames:
        reasons.append("captured 0 RKNN_LIVE_STATS frames")
    elif not positive_fps:
        reasons.append("no RKNN_LIVE_STATS frame reported fps > 0")
    return (not reasons), reasons, (max(positive_fps) if positive_fps else 0.0)


def parse_modes_csv(modes_csv: str) -> list[str]:
    """解析并校验 `--modes` 逗号分隔列表。"""
    modes = [item.strip().upper() for item in modes_csv.split(",") if item.strip()]
    if not modes:
        raise ValueError("--modes must contain at least one core mode")
    invalid = [m for m in modes if m not in VALID_CORE_MODES]
    if invalid:
        raise ValueError(f"Invalid core mode(s) {invalid}; expected subset of {VALID_CORE_MODES}")
    return modes


class AdbRunner:
    """封装本地 ADB 与经 SSH 远端主机透传 ADB 的统一执行器。"""

    def __init__(
        self, ssh_host: Optional[str] = None, adb_serial: Optional[str] = None,
        adb_transport_id: Optional[str] = None, dry_run: bool = False,
    ) -> None:
        self.ssh_host = ssh_host.strip() if ssh_host else None
        self.adb_serial = adb_serial.strip() if adb_serial else None
        self.adb_transport_id = adb_transport_id.strip() if adb_transport_id else None
        self.dry_run = dry_run
        self.planned_commands: list[str] = []

    def _wrap_host_cmd(self, cmd: list[str]) -> list[str]:
        if not self.ssh_host:
            return cmd
        return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", self.ssh_host, shlex.join(cmd)]

    def _record_plan(self, cmd: list[str]) -> str:
        rendered = shlex.join(cmd)
        self.planned_commands.append(rendered)
        return rendered

    def _exec_cmd(self, cmd: list[str], timeout: int = 30, binary: bool = False) -> dict[str, Any]:
        rendered = self._record_plan(cmd)
        empty: Any = b"" if binary else ""
        if self.dry_run:
            return {"rc": 0, "stdout": b"" if binary else f"[DRY-RUN] {rendered}", "stderr": empty, "cmd": cmd}
        try:
            proc = subprocess.run(cmd, capture_output=True, text=not binary, timeout=timeout, check=False)
            return {
                "rc": proc.returncode,
                "stdout": empty if proc.stdout is None else proc.stdout,
                "stderr": empty if proc.stderr is None else proc.stderr,
                "cmd": cmd,
            }
        except (subprocess.TimeoutExpired, OSError) as exc:
            msg = f"timeout after {timeout}s" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
            return {"rc": -1, "stdout": empty, "stderr": msg.encode("utf-8") if binary else msg, "cmd": cmd}

    def run_host_cmd(self, cmd: list[str], timeout: int = 30, binary: bool = False) -> dict[str, Any]:
        return self._exec_cmd(self._wrap_host_cmd(cmd), timeout=timeout, binary=binary)

    def run_local_cmd(self, cmd: list[str], timeout: int = 60) -> dict[str, Any]:
        return self._exec_cmd(cmd, timeout=timeout, binary=False)

    def _scp(self, src: str, dst: str, timeout: int = 120) -> dict[str, Any]:
        return self.run_local_cmd(["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", src, dst], timeout)

    def resolve_device_target(self) -> tuple[str, Optional[str]]:
        res = self.run_host_cmd(["adb", "devices", "-l"], timeout=15)
        if self.dry_run:
            self.adb_serial = self.adb_serial or "DRYRUN_RK3588_SERIAL"
            self.adb_transport_id = self.adb_transport_id or "DRYRUN_TID"
            return self.adb_serial, self.adb_transport_id
        if res["rc"] != 0:
            raise RuntimeError(f"Failed to query adb devices (rc={res['rc']}): {res['stderr'].strip()}")
        self.adb_serial, self.adb_transport_id = select_adb_target(
            parse_adb_devices_output(str(res["stdout"])), self.adb_serial, self.adb_transport_id,
        )
        return self.adb_serial, self.adb_transport_id

    def resolve_device_serial(self) -> str:
        return self.resolve_device_target()[0]

    def _adb_prefix(self) -> list[str]:
        if self.adb_transport_id:
            return ["adb", "-t", self.adb_transport_id]
        if self.adb_serial:
            return ["adb", "-s", self.adb_serial]
        raise RuntimeError("ADB target not resolved; refusing bare adb command.")

    def adb(self, args: list[str], timeout: int = 30, binary: bool = False) -> dict[str, Any]:
        return self.run_host_cmd(self._adb_prefix() + args, timeout=timeout, binary=binary)

    def adb_shell(self, shell_cmd: str, timeout: int = 20) -> dict[str, Any]:
        return self.adb(["shell", shell_cmd], timeout=timeout)

    def read_device_sysfs(self, path: str, timeout: int = 10) -> str:
        q = shlex.quote(path)
        res = self.adb_shell(f"cat {q} 2>/dev/null || su 0 cat {q} 2>/dev/null", timeout=timeout)
        return "" if (self.dry_run or res["rc"] != 0) else str(res["stdout"]).strip()

    def get_prop(self, prop_name: str, timeout: int = 10) -> str:
        res = self.adb_shell(f"getprop {shlex.quote(prop_name)}", timeout=timeout)
        return "" if (self.dry_run or res["rc"] != 0) else str(res["stdout"]).strip()

    def install_apk(self, apk_path: Path) -> dict[str, Any]:
        if self.ssh_host:
            remote_tmp = f"/tmp/rknn_yolo_demo_{uuid.uuid4().hex}.apk"
            try:
                scp_res = self._scp(str(apk_path), f"{self.ssh_host}:{remote_tmp}", timeout=120)
                if not self.dry_run and scp_res["rc"] != 0:
                    return {"ok": False, "stage": "scp_apk", "error": scp_res["stderr"].strip() or scp_res["stdout"].strip()}
                inst = self.adb(["install", "-r", "-g", remote_tmp], timeout=120)
            finally:
                self.run_host_cmd(["rm", "-f", "--", remote_tmp], timeout=15)
        else:
            inst = self.adb(["install", "-r", "-g", str(apk_path)], timeout=120)
        out = ((inst.get("stdout") or "") + "\n" + (inst.get("stderr") or "")).strip()
        return {"ok": self.dry_run or (inst["rc"] == 0 and "Success" in out), "stage": "adb_install", "rc": inst["rc"], "output": out}

    def capture_screenshot(self, local_dest: Path, tag_name: str) -> dict[str, Any]:
        """抓取 Android 屏幕截图并保存到本地路径，优先 exec-out 流式传输并带回退清理。"""
        if self.dry_run:
            self._record_plan(self._wrap_host_cmd(self._adb_prefix() + ["exec-out", "screencap", "-p"]))
            return {"ok": True, "path": str(local_dest), "method": "dry_run", "bytes": 0}

        local_dest.parent.mkdir(parents=True, exist_ok=True)
        res = self.adb(["exec-out", "screencap", "-p"], timeout=30, binary=True)
        raw = res["stdout"] if isinstance(res["stdout"], (bytes, bytearray)) else b""
        if res["rc"] == 0 and raw.startswith(PNG_MAGIC) and len(raw) > 100:
            local_dest.write_bytes(raw)
            return {"ok": True, "path": str(local_dest), "method": "exec-out", "bytes": len(raw)}

        safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag_name)
        token = uuid.uuid4().hex
        dev_tmp, remote_tmp = f"/data/local/tmp/rknn_cap_{safe_tag}_{token}.png", f"/tmp/rknn_cap_{safe_tag}_{token}.png"
        try:
            steps = [lambda: self.adb_shell(f"screencap -p {shlex.quote(dev_tmp)}", timeout=30)]
            if self.ssh_host:
                steps.extend([
                    lambda: self.adb(["pull", dev_tmp, remote_tmp], timeout=30),
                    lambda: self._scp(f"{self.ssh_host}:{remote_tmp}", str(local_dest), timeout=30),
                ])
            else:
                steps.append(lambda: self.adb(["pull", dev_tmp, str(local_dest)], timeout=30))
            for step in steps:
                r = step()
                if r["rc"] != 0:
                    return {"ok": False, "path": str(local_dest), "error": str(r["stderr"]).strip()}
        finally:
            self.adb_shell(f"rm -f -- {shlex.quote(dev_tmp)}", timeout=10)
            if self.ssh_host:
                self.run_host_cmd(["rm", "-f", "--", remote_tmp], timeout=10)

        if local_dest.is_file():
            data = local_dest.read_bytes()
            if data.startswith(PNG_MAGIC) and len(data) > 100:
                return {"ok": True, "path": str(local_dest), "method": "pull_fallback", "bytes": len(data)}
        return {"ok": False, "path": str(local_dest), "error": "captured file missing or invalid PNG header"}


class NpuLoadSampler:
    """在独立线程中周期性采样 `/sys/kernel/debug/rknpu/load`。"""

    def __init__(self, runner: AdbRunner, interval_sec: float = 0.3) -> None:
        self.runner, self.interval_sec = runner, max(0.1, interval_sec)
        self.samples: list[dict[str, int]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _worker(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            parsed = parse_npu_load_line(self.runner.read_device_sysfs(SYSFS_NPU_LOAD, timeout=5))
            if parsed:
                self.samples.append(parsed)
            wait = self.interval_sec - (time.monotonic() - t0)
            if wait > 0:
                self._stop.wait(wait)

    def start(self) -> None:
        if self.runner.dry_run:
            self.runner.read_device_sysfs(SYSFS_NPU_LOAD, timeout=5)
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, name="rknpu-load-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=6.0)
            self._thread = None
        return summarize_npu_samples(self.samples)


def _launch_stage(runner: AdbRunner, stage_label: str, am_cmd: list[str]) -> dict[str, Any]:
    runner.adb_shell(f"am force-stop {shlex.quote(PACKAGE_ID)}", timeout=15)
    clear_res = runner.adb(["logcat", "-c"], timeout=15)
    if not runner.dry_run and clear_res["rc"] != 0:
        err = str(clear_res.get("stderr") or clear_res.get("stdout") or "").strip()
        print(f"[WARN] {stage_label}: adb logcat -c failed (rc={clear_res['rc']}): {err}", file=sys.stderr)
    return runner.adb_shell(shlex.join(am_cmd), timeout=20)


def _stage_dict(entry: StageEntry, **extra: Any) -> dict[str, Any]:
    out = asdict(entry)
    out.update(extra)
    return out


def run_benchmark_mode(
    runner: AdbRunner, core_mode: str, warmup: int, runs: int, conf: float,
    timeout_sec: int, sample_interval_sec: float, capture_screenshot: bool, report_dir: Path,
) -> dict[str, Any]:
    """在目标设备上执行单个 NPU 核心模式的基准推理与负载采样。"""
    am_cmd = build_am_start_cmd("benchmark", core_mode, warmup=warmup, runs=runs, conf=conf, auto_exit=False)
    start_res = _launch_stage(runner, f"benchmark:{core_mode}", am_cmd)
    sampler = NpuLoadSampler(runner, interval_sec=sample_interval_sec)
    shot_path = report_dir / f"rknn_benchmark_{core_mode}.png"
    shot_info: Optional[dict[str, Any]] = None

    if runner.dry_run:
        sampler.start()
        sampler.stop()
        runner.adb(["logcat", "-d", "-s", *LOGCAT_FILTER_SPECS], timeout=15)
        if capture_screenshot:
            shot_info = runner.capture_screenshot(shot_path, f"benchmark_{core_mode}")
        return _stage_dict(StageEntry(core_mode, "DRY_RUN", True, screenshot=shot_info), result=None)

    if start_res["rc"] != 0:
        err = f"am start failed (rc={start_res['rc']}): {start_res['stderr'].strip()}"
        return _stage_dict(StageEntry(core_mode, "FAIL", False, reasons=[err]), result=None)

    engine_ready: Optional[dict[str, Any]] = None
    payload: Optional[dict[str, Any]] = None
    crashes: list[str] = []
    timed_out = False

    sampler.start()
    try:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            log_text = str(runner.adb(["logcat", "-d", "-s", *LOGCAT_FILTER_SPECS], timeout=15).get("stdout") or "")
            ready = _filter_by_core_mode(parse_logcat_marker_json(log_text, "RKNN_ENGINE_READY"), core_mode)
            if ready:
                engine_ready = ready[-1]
            crashes = detect_fatal_android_crash(log_text)
            benches = _filter_by_core_mode(parse_logcat_marker_json(log_text, "RKNN_BENCHMARK_RESULT"), core_mode)
            if benches:
                payload = benches[-1]
                break
            if crashes:
                break
            time.sleep(0.5)
        else:
            timed_out = True
    finally:
        npu_summary = sampler.stop()

    if capture_screenshot and not crashes:
        time.sleep(0.5)
        shot_info = runner.capture_screenshot(shot_path, f"benchmark_{core_mode}")

    passed, reasons = evaluate_benchmark_result(payload, crashes, timed_out=timed_out, expected_core_mode=core_mode)
    entry = StageEntry(core_mode, "PASS" if passed else "FAIL", passed, reasons, engine_ready, npu_summary, crashes, shot_info)
    return _stage_dict(entry, result=payload)


def run_live_camera_check(
    runner: AdbRunner, duration_sec: int, conf: float, sample_interval_sec: float,
    report_dir: Path, core_mode: str = DEFAULT_LIVE_CAMERA_CORE_MODE,
) -> dict[str, Any]:
    """拉起实时摄像头推理模式，采样 NPU 负载、统计 `RKNN_LIVE_STATS` 并抓取截图。"""
    start_res = _launch_stage(runner, f"camera:{core_mode}", build_am_start_cmd("camera", core_mode, conf=conf))
    sampler = NpuLoadSampler(runner, interval_sec=sample_interval_sec)
    shot_path = report_dir / "rknn_live_camera.png"

    if runner.dry_run:
        sampler.start()
        sampler.stop()
        runner.adb(["logcat", "-d", "-s", *LOGCAT_FILTER_SPECS], timeout=15)
        shot = runner.capture_screenshot(shot_path, "live_camera")
        runner.adb_shell(f"am force-stop {shlex.quote(PACKAGE_ID)}", timeout=15)
        return _stage_dict(
            StageEntry(core_mode, "DRY_RUN", True, screenshot=shot),
            duration_sec=duration_sec, frames_observed=0, max_fps=None, last_stats=None,
        )

    if start_res["rc"] != 0:
        err = f"am start camera failed (rc={start_res['rc']}): {start_res['stderr'].strip()}"
        return _stage_dict(
            StageEntry(core_mode, "FAIL", False, reasons=[err]),
            duration_sec=duration_sec, frames_observed=0, max_fps=0.0, last_stats=None,
        )

    sampler.start()
    try:
        time.sleep(duration_sec)
    finally:
        npu_summary = sampler.stop()

    shot = runner.capture_screenshot(shot_path, "live_camera")
    log_text = str(runner.adb(["logcat", "-d", "-s", *LOGCAT_FILTER_SPECS], timeout=15).get("stdout") or "")
    runner.adb_shell(f"am force-stop {shlex.quote(PACKAGE_ID)}", timeout=15)

    ready = _filter_by_core_mode(parse_logcat_marker_json(log_text, "RKNN_ENGINE_READY"), core_mode)
    frames = _filter_by_core_mode(parse_logcat_marker_json(log_text, "RKNN_LIVE_STATS"), core_mode)
    crashes = detect_fatal_android_crash(log_text)
    passed, reasons, max_fps = evaluate_live_camera_result(frames, crashes)
    entry = StageEntry(
        core_mode, "PASS" if passed else "FAIL", passed, reasons,
        ready[-1] if ready else None, npu_summary, crashes, shot,
    )
    return _stage_dict(
        entry, duration_sec=duration_sec, frames_observed=len(frames),
        max_fps=round(max_fps, 2), last_stats=frames[-1] if frames else None,
    )


def _fmt_num(value: Any, digits: int = 2) -> str:
    if isinstance(value, bool) or value is None:
        return "-"
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else str(value)


def _fmt_npu_peak(npu_load: dict[str, Any]) -> str:
    peak = npu_load.get("peak_percent") or {}
    return "/".join(f"{peak.get(f'Core{i}', 0)}%" for i in (0, 1, 2)) if peak else "-"


def _fmt_stage_row(label: str, status: str, stats: dict[str, Any], fps: Any, npu_load: dict[str, Any]) -> str:
    infer_ms = _first_present(stats, ("avgInferMs", "avg_infer_ms", "inferMs", "infer_ms"))
    dets = extract_detections_count(stats)
    backend = _first_present(stats, ("backend", "preprocessBackend", "preprocess_backend")) or "-"
    return (
        f"| {label} | {status} | {_fmt_num(infer_ms)} | {_fmt_num(extract_total_ms(stats))} | "
        f"{_fmt_num(fps)} | {dets if dets is not None else '-'} | {backend} | {_fmt_npu_peak(npu_load)} |"
    )


def format_summary_table(report: dict[str, Any]) -> str:
    """将验证结果渲染为简洁的纯文本表格（无装饰符号）。"""
    dev = report.get("device") or {}
    lines = [
        f"Device: {dev.get('model') or '-'} (SDK {dev.get('sdk') or '-'}, "
        f"serial={dev.get('adb_serial') or '-'}, transport_id={dev.get('adb_transport_id') or '-'}, "
        f"rknpu={dev.get('rknpu_version') or '-'}, npu_freq={dev.get('npu_cur_freq') or '-'})",
        "",
        "| Stage / Mode | Status | Infer(ms) | Total(ms) | FPS | Detections | Backend | NPU Peak (C0/C1/C2) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for item in report.get("benchmarks") or []:
        res = item.get("result") or {}
        lines.append(_fmt_stage_row(f"benchmark:{item['core_mode']}", item["status"], res, extract_fps(res), item.get("npu_load") or {}))
    cam = report.get("live_camera")
    if cam is not None:
        lines.append(_fmt_stage_row(f"camera:{cam['core_mode']}", cam["status"], cam.get("last_stats") or {}, cam.get("max_fps"), cam.get("npu_load") or {}))
    lines.extend(["", f"Overall: {report.get('overall_status')} | Report: {report.get('report_path')}"])
    return "\n".join(lines)


def run_self_test() -> int:
    """委托标准库 unittest 执行离线确定性单元测试。"""
    tests_dir = Path(__file__).resolve().parent / "tests"
    suite = unittest.TestLoader().discover(start_dir=str(tests_dir), pattern="test_verify_rknn_apk_hil.py")
    if suite.countTestCases() == 0:
        print(f"[ERROR] No unit tests found in {tests_dir}", file=sys.stderr)
        return 1
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Orange Pi 5 Plus (RK3588) RKNN YOLOv8 Android APK HIL 自动化验证工具")
    parser.add_argument("--apk", default=DEFAULT_APK_PATH, help=f"待安装 APK 路径 (默认: {DEFAULT_APK_PATH})")
    parser.add_argument("--ssh-host", default="", help="可选远端 ADB 主机别名（如 adb-host）；留空使用本机 adb")
    parser.add_argument("--adb-serial", default="", help="可选目标设备 ADB 序列号；留空自动选择唯一在线 RK3588 设备")
    parser.add_argument("--adb-transport-id", default="", help="可选目标设备 ADB transport_id，优先生效 (`adb -t`)")
    parser.add_argument("--modes", default=DEFAULT_MODES, help=f"逗号分隔的 NPU 核心模式列表 (默认: {DEFAULT_MODES})")
    parser.add_argument("--warmup", type=int, default=5, help="基准预热轮次 (默认: 5)")
    parser.add_argument("--runs", type=int, default=30, help="基准计时轮次 (默认: 30)")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值 (默认: 0.25)")
    parser.add_argument("--live-camera-sec", type=int, default=8, help="OV13855 实时摄像头观测秒数；0 跳过 (默认: 8)")
    parser.add_argument("--report-dir", default="reports", help="JSON 报告与 screencap 输出目录 (默认: reports)")
    parser.add_argument("--benchmark-timeout", type=int, default=90, help="单模式基准等待超时秒数 (默认: 90)")
    parser.add_argument("--sample-interval", type=float, default=0.3, help="NPU 负载采样间隔秒数 (默认: 0.3)")
    parser.add_argument("--skip-install", action="store_true", help="跳过 APK 安装步骤")
    parser.add_argument("--dry-run", action="store_true", help="离线演练模式：规划命令并写出报告，不访问 SSH/ADB")
    parser.add_argument("--self-test", action="store_true", help="运行离线单元测试后退出")
    return parser


def _build_report(
    args: argparse.Namespace, modes: list[str], device_info: dict[str, Any], install_info: dict[str, Any],
    benchmarks: list[dict[str, Any]], live_camera: Optional[dict[str, Any]], overall_status: str,
    report_path: Path, planned_commands: Optional[list[str]] = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "dry_run": args.dry_run,
        "package": PACKAGE_ID, "activity": MAIN_ACTIVITY,
        "params": {
            "modes": modes, "warmup": args.warmup, "runs": args.runs,
            "conf": args.conf, "live_camera_sec": args.live_camera_sec, "skip_install": args.skip_install,
        },
        "device": device_info, "install": install_info, "benchmarks": benchmarks,
        "live_camera": live_camera, "overall_status": overall_status, "report_path": str(report_path),
    }
    if planned_commands is not None:
        report["planned_commands"] = planned_commands
    return report


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()

    try:
        modes = parse_modes_csv(args.modes)
        for cond, msg in (
            (args.warmup >= 0, "--warmup must be >= 0"),
            (args.runs >= 1, "--runs must be >= 1"),
            (0.0 < args.conf < 1.0, "--conf must be strictly between 0.0 and 1.0"),
            (args.live_camera_sec >= 0, "--live-camera-sec must be >= 0"),
            (args.benchmark_timeout >= 5, "--benchmark-timeout must be >= 5"),
            (args.sample_interval > 0, "--sample-interval must be > 0"),
        ):
            if not cond:
                raise ValueError(msg)
    except ValueError as exc:
        print(f"[ERROR] Invalid arguments: {exc}", file=sys.stderr)
        return 2

    apk_path = Path(args.apk)
    if not args.skip_install and not args.dry_run and not apk_path.is_file():
        print(f"[ERROR] APK not found: {apk_path}", file=sys.stderr)
        return 1

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "rknn_apk_hil_report.json"

    runner = AdbRunner(args.ssh_host or None, args.adb_serial or None, args.adb_transport_id or None, args.dry_run)
    try:
        serial, transport_id = runner.resolve_device_target()
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    model, sdk = runner.get_prop("ro.product.model"), runner.get_prop("ro.build.version.sdk")
    rknpu_ver, npu_freq = runner.read_device_sysfs(SYSFS_NPU_VERSION), runner.read_device_sysfs(SYSFS_NPU_CUR_FREQ)
    device_info = {
        "ssh_host": runner.ssh_host, "adb_serial": serial, "adb_transport_id": transport_id,
        "model": "DRY_RUN_OPI5P" if args.dry_run else model, "sdk": "34" if args.dry_run else sdk,
        "rknpu_version": "DRY_RUN" if args.dry_run else rknpu_ver, "npu_cur_freq": "DRY_RUN" if args.dry_run else npu_freq,
    }

    if args.skip_install:
        install_info: dict[str, Any] = {"skipped": True, "ok": True, "apk": str(apk_path)}
    else:
        install_info = runner.install_apk(apk_path)
        install_info.update({"skipped": False, "apk": str(apk_path), "apk_exists": apk_path.is_file()})
        if not install_info["ok"]:
            report_path.write_text(json.dumps(
                _build_report(args, modes, device_info, install_info, [], None, "FAIL", report_path),
                ensure_ascii=False, indent=2,
            ), encoding="utf-8")
            print(f"[ERROR] APK install failed: {install_info}", file=sys.stderr)
            return 1

    benchmarks = [
        run_benchmark_mode(
            runner, mode, args.warmup, args.runs, args.conf, args.benchmark_timeout,
            args.sample_interval, idx == len(modes) - 1, report_dir,
        )
        for idx, mode in enumerate(modes)
    ]
    live_camera = (
        run_live_camera_check(runner, args.live_camera_sec, args.conf, args.sample_interval, report_dir)
        if args.live_camera_sec > 0
        else None
    )

    overall_ok = all(item["ok"] for item in benchmarks) and (True if live_camera is None else bool(live_camera["ok"]))
    overall_status = "DRY_RUN_PASS" if args.dry_run else ("PASS" if overall_ok else "FAIL")
    report = _build_report(
        args, modes, device_info, install_info, benchmarks, live_camera, overall_status,
        report_path, runner.planned_commands if args.dry_run else None,
    )
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(format_summary_table(report))

    if not overall_ok:
        for item in benchmarks:
            if not item["ok"]:
                print(f"[FAIL] benchmark:{item['core_mode']}: {'; '.join(item['reasons'])}", file=sys.stderr)
        if live_camera is not None and not live_camera["ok"]:
            print(f"[FAIL] camera:{live_camera['core_mode']}: {'; '.join(live_camera['reasons'])}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
