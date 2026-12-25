#!/usr/bin/env python3
"""Automated OpenHarmony HDC HIL verifier for com.opi5p.rknnyolo."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BUNDLE_NAME = "com.opi5p.rknnyolo"
ABILITY_NAME = "EntryAbility"
HILOG_TAG = "RknnYoloDemo"
VALID_MODES = ("AUTO", "CORE_0", "CORE_0_1", "CORE_0_1_2", "POOL_3_CORES")

NPU_LOAD_RE = re.compile(r"Core0:\s*(\d+)%,\s*Core1:\s*(\d+)%,\s*Core2:\s*(\d+)%")
MARKER_RE = re.compile(r"(RKNN_ENGINE_READY|RKNN_BENCHMARK_RESULT|RKNN_LIVE_STATS)\s+(\{.*\})")


def parse_npu_load_line(text: str) -> Optional[Tuple[int, int, int]]:
    m = NPU_LOAD_RE.search(text or "")
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def parse_hilog_markers(text: str) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {
        "RKNN_ENGINE_READY": [],
        "RKNN_BENCHMARK_RESULT": [],
        "RKNN_LIVE_STATS": [],
    }
    for line in (text or "").splitlines():
        m = MARKER_RE.search(line)
        if not m:
            continue
        marker, raw_json = m.group(1), m.group(2)
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            out[marker].append(payload)
    return out


def summarize_npu_samples(samples: List[Tuple[int, int, int]]) -> Dict[str, Any]:
    if not samples:
        return {"count": 0, "nonzeroCount": 0, "peak": [0, 0, 0], "avg": [0.0, 0.0, 0.0]}
    peak = [max(s[i] for s in samples) for i in range(3)]
    avg = [round(sum(s[i] for s in samples) / len(samples), 2) for i in range(3)]
    nonzero = sum(1 for s in samples if any(v > 0 for v in s))
    return {"count": len(samples), "nonzeroCount": nonzero, "peak": peak, "avg": avg}


@dataclass
class HdcRunner:
    ssh_host: Optional[str] = None
    target: Optional[str] = None
    dry_run: bool = False
    recorded_commands: List[str] = field(default_factory=list)

    def _hdc_prefix(self) -> List[str]:
        cmd = ["hdc"]
        if self.target:
            cmd += ["-t", self.target]
        return cmd

    def run_host(self, args: List[str], timeout: int = 60) -> Tuple[int, str, str]:
        if self.ssh_host:
            remote_cmd = " ".join(shlex.quote(a) for a in args)
            full_cmd = ["ssh", self.ssh_host, remote_cmd]
        else:
            full_cmd = args
        cmd_str = " ".join(shlex.quote(c) for c in full_cmd)
        self.recorded_commands.append(cmd_str)
        if self.dry_run:
            return 0, "", ""
        proc = subprocess.run(full_cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout, proc.stderr

    def hdc_shell(self, shell_cmd: str, timeout: int = 30) -> Tuple[int, str, str]:
        return self.run_host(self._hdc_prefix() + ["shell", shell_cmd], timeout=timeout)

    def install_hap(self, local_hap: Path) -> Tuple[int, str, str]:
        if self.ssh_host:
            remote_tmp = f"/tmp/{local_hap.name}"
            scp_cmd = ["scp", "-q", str(local_hap), f"{self.ssh_host}:{remote_tmp}"]
            self.recorded_commands.append(" ".join(shlex.quote(c) for c in scp_cmd))
            if not self.dry_run:
                res = subprocess.run(scp_cmd, capture_output=True, text=True, timeout=60)
                if res.returncode != 0:
                    return res.returncode, res.stdout, res.stderr
            rc, out, err = self.run_host(self._hdc_prefix() + ["install", "-r", remote_tmp], timeout=90)
            self.run_host(["rm", "-f", remote_tmp], timeout=15)
            return rc, out, err
        return self.run_host(self._hdc_prefix() + ["install", "-r", str(local_hap)], timeout=90)

    def capture_screenshot(self, dest_path: Path) -> bool:
        board_tmp = f"/data/local/tmp/{dest_path.name}"
        rc, _, _ = self.hdc_shell(f"snapshot_display -f {board_tmp}", timeout=20)
        if rc != 0:
            return False
        if self.ssh_host:
            remote_tmp = f"/tmp/{dest_path.name}"
            rc, _, _ = self.run_host(self._hdc_prefix() + ["file", "recv", board_tmp, remote_tmp], timeout=30)
            self.hdc_shell(f"rm -f {board_tmp}", timeout=15)
            if rc != 0:
                return False
            scp_cmd = ["scp", "-q", f"{self.ssh_host}:{remote_tmp}", str(dest_path)]
            self.recorded_commands.append(" ".join(shlex.quote(c) for c in scp_cmd))
            ok = True
            if not self.dry_run:
                res = subprocess.run(scp_cmd, capture_output=True, text=True, timeout=30)
                ok = res.returncode == 0
            self.run_host(["rm", "-f", remote_tmp], timeout=15)
            return ok
        rc, _, _ = self.run_host(self._hdc_prefix() + ["file", "recv", board_tmp, str(dest_path)], timeout=30)
        self.hdc_shell(f"rm -f {board_tmp}", timeout=15)
        return rc == 0


def parse_modes(raw: str) -> List[str]:
    modes = [m.strip().upper() for m in raw.split(",") if m.strip()]
    if not modes:
        raise ValueError("modes must not be empty")
    for m in modes:
        if m not in VALID_MODES:
            raise ValueError(f"Unsupported mode: {m}; expected one of {VALID_MODES}")
    return modes


def run_self_test() -> int:
    assert parse_npu_load_line("NPU load:  Core0: 40%, Core1: 41%, Core2: 39%,") == (40, 41, 39)
    assert parse_npu_load_line("invalid") is None
    sample_log = (
        "12-25 11:21:38.468 7235 7235 I A03200/RknnYoloDemo: RKNN_ENGINE_READY {\"inputW\":640}\n"
        "12-25 11:21:38.927 7235 7235 I A03200/RknnYoloDemo: RKNN_BENCHMARK_RESULT {\"ok\":true,\"throughputFps\":114.9,\"detectionsCount\":5}\n"
        "12-25 11:31:14.737 8716 8716 I A03200/RknnYoloDemo: RKNN_LIVE_STATS {\"fps\":10.53,\"detectionsCount\":1}\n"
    )
    parsed = parse_hilog_markers(sample_log)
    assert len(parsed["RKNN_ENGINE_READY"]) == 1
    assert parsed["RKNN_BENCHMARK_RESULT"][0]["detectionsCount"] == 5
    assert parsed["RKNN_LIVE_STATS"][0]["fps"] == 10.53
    summary = summarize_npu_samples([(0, 0, 0), (40, 41, 39)])
    assert summary["nonzeroCount"] == 1 and summary["peak"] == [40, 41, 39]
    print("[SELF-TEST PASS] All parser and summary assertions passed.")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify RK3588 OpenHarmony RKNN YOLOv8 HAP via HDC.")
    parser.add_argument("--ssh-host", default=None, help="Optional SSH host running hdc (e.g. rpi5-hil)")
    parser.add_argument("--target", default=None, help="Optional hdc target ID")
    parser.add_argument("--hap", default="entry/build/default/outputs/default/entry-default-signed.hap")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--modes", default="CORE_0,CORE_0_1_2,POOL_3_CORES")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--live-camera-sec", type=int, default=6)
    parser.add_argument("--timeout-sec", type=int, default=60)
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    modes = parse_modes(args.modes)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    runner = HdcRunner(ssh_host=args.ssh_host, target=args.target, dry_run=args.dry_run)

    report: Dict[str, Any] = {
        "dryRun": args.dry_run,
        "bundle": BUNDLE_NAME,
        "device": {},
        "benchmarks": {},
        "liveCamera": {},
        "ok": True,
        "errors": [],
    }

    if not args.dry_run:
        rc, os_ver, _ = runner.hdc_shell(
            "echo FULLNAME=$(param get const.ohos.fullname); "
            "echo API=$(param get const.ohos.apiversion); "
            "echo KERNEL=$(uname -r); "
            "echo RKNPU=$(cat /sys/kernel/debug/rknpu/version 2>/dev/null || echo unknown)"
        )
        if rc != 0:
            report["ok"] = False
            report["errors"].append("Failed to query OHOS device metadata via hdc")
        else:
            for line in os_ver.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    report["device"][k.strip()] = v.strip()

    if not args.skip_install:
        hap_path = Path(args.hap)
        if not args.dry_run and not hap_path.is_file():
            report["ok"] = False
            report["errors"].append(f"HAP not found: {hap_path}")
        else:
            rc, out, err = runner.install_hap(hap_path)
            if not args.dry_run and (rc != 0 or "successfully" not in (out + err).lower()):
                report["ok"] = False
                report["errors"].append(f"HAP install failed: {out.strip()} {err.strip()}")

    for mode in modes:
        if not report["ok"] and not args.dry_run:
            break
        runner.hdc_shell(f"aa force-stop {BUNDLE_NAME}")
        runner.hdc_shell("hilog -r")

        samples: List[Tuple[int, int, int]] = []
        stop_evt = threading.Event()

        def poll_npu() -> None:
            while not stop_evt.is_set():
                if not args.dry_run:
                    _, out, _ = runner.hdc_shell("cat /sys/kernel/debug/rknpu/load", timeout=5)
                    parsed = parse_npu_load_line(out)
                    if parsed:
                        samples.append(parsed)
                stop_evt.wait(0.3)

        poller = threading.Thread(target=poll_npu, daemon=True)
        poller.start()

        start_cmd = (
            f"aa start -a {ABILITY_NAME} -b {BUNDLE_NAME} "
            f"--ps mode benchmark --ps core_mode {mode} "
            f"--pi warmup {args.warmup} --pi runs {args.runs} --ps conf {args.conf:.2f}"
        )
        runner.hdc_shell(start_cmd)

        bench_payload: Optional[Dict[str, Any]] = None
        if not args.dry_run:
            deadline = time.monotonic() + args.timeout_sec
            while time.monotonic() < deadline:
                _, log_out, _ = runner.hdc_shell(f"hilog -x -T {HILOG_TAG}", timeout=10)
                markers = parse_hilog_markers(log_out)
                if markers["RKNN_BENCHMARK_RESULT"]:
                    bench_payload = markers["RKNN_BENCHMARK_RESULT"][-1]
                    break
                time.sleep(0.5)

        stop_evt.set()
        poller.join(timeout=2.0)

        if args.dry_run:
            report["benchmarks"][mode] = {"dryRun": True}
        elif bench_payload is None:
            report["ok"] = False
            report["errors"].append(f"Benchmark {mode} timed out without RKNN_BENCHMARK_RESULT")
            report["benchmarks"][mode] = {"ok": False, "npuLoad": summarize_npu_samples(samples)}
        else:
            bench_payload["npuLoad"] = summarize_npu_samples(samples)
            report["benchmarks"][mode] = bench_payload
            if not bench_payload.get("ok") or bench_payload.get("detectionsCount", 0) <= 0:
                report["ok"] = False
                report["errors"].append(f"Benchmark {mode} failed validation")

        if mode == modes[-1]:
            runner.capture_screenshot(report_dir / f"rknn_benchmark_{mode}.jpeg")

    if args.live_camera_sec > 0 and (report["ok"] or args.dry_run):
        runner.hdc_shell(f"aa force-stop {BUNDLE_NAME}")
        runner.hdc_shell("hilog -r")
        runner.hdc_shell(
            f"aa start -a {ABILITY_NAME} -b {BUNDLE_NAME} "
            f"--ps mode camera --ps core_mode CORE_0_1_2 --ps conf {args.conf:.2f}"
        )
        if not args.dry_run:
            time.sleep(args.live_camera_sec)
            _, log_out, _ = runner.hdc_shell(f"hilog -x -T {HILOG_TAG}", timeout=10)
            markers = parse_hilog_markers(log_out)
            live_stats = markers["RKNN_LIVE_STATS"]
            max_fps = max((float(x.get("fps", 0.0)) for x in live_stats), default=0.0)
            report["liveCamera"] = {
                "samples": len(live_stats),
                "maxFps": round(max_fps, 2),
                "last": live_stats[-1] if live_stats else None,
            }
            if max_fps <= 0.0:
                report["ok"] = False
                report["errors"].append("Live camera stage produced no fps > 0 RKNN_LIVE_STATS")
        else:
            report["liveCamera"] = {"dryRun": True}
        runner.capture_screenshot(report_dir / "rknn_live_camera.jpeg")

    if args.dry_run:
        report["commands"] = runner.recorded_commands

    report_path = report_dir / "rknn_hap_hil_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[REPORT] Written to {report_path} (ok={report['ok']})")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
