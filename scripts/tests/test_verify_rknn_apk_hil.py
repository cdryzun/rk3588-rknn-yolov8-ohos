#!/usr/bin/env python3
"""Unit tests for platform/scripts/verify_rknn_apk_hil.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_rknn_apk_hil as hil  # noqa: E402


class TestParsersAndSelectors(unittest.TestCase):
    def test_parse_npu_load_line(self) -> None:
        self.assertEqual(
            hil.parse_npu_load_line("NPU load:  Core0: 42%, Core1: 38%, Core2: 41%,"),
            {"Core0": 42, "Core1": 38, "Core2": 41},
        )
        self.assertEqual(
            hil.parse_npu_load_line("NPU load:  Core0:  0%, Core1:  0%, Core2:  0%,"),
            {"Core0": 0, "Core1": 0, "Core2": 0},
        )
        self.assertEqual(hil.parse_npu_load_line("NPU load:  67%"), {"Core0": 67})
        self.assertEqual(hil.parse_npu_load_line(""), {})
        self.assertEqual(hil.parse_npu_load_line("cat: Permission denied"), {})

    def test_summarize_npu_samples(self) -> None:
        summary = hil.summarize_npu_samples([
            {"Core0": 10, "Core1": 0, "Core2": 0},
            {"Core0": 50, "Core1": 40, "Core2": 0},
            {},
        ])
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["peak_percent"], {"Core0": 50, "Core1": 40, "Core2": 0})
        self.assertEqual(summary["avg_percent"], {"Core0": 30.0, "Core1": 20.0, "Core2": 0.0})
        self.assertEqual(summary["nonzero_samples"], {"Core0": 2, "Core1": 1, "Core2": 0})
        self.assertEqual(summary["active_cores"], ["Core0", "Core1"])

    def test_parse_logcat_marker_json(self) -> None:
        sample_logcat = "\n".join([
            '12-22 10:00:01.001  3100  3120 I RknnYoloDemo: RKNN_ENGINE_READY {"model":"yolov8n","coreMode":"CORE_0_1_2"}',
            '12-22 10:00:02.100  3100  3120 I OtherTag: RKNN_BENCHMARK_RESULT {"coreMode":"FAKE","detectionsCount":99}',
            '12-22 10:00:03.200  3100  3120 I RknnYoloDemo: RKNN_BENCHMARK_RESULT {"coreMode":"CORE_0_1_2","avgInferMs":11.5,"fps":86.9,"detectionsCount":5,"backend":"RGA"}',
            '12-22 10:00:04.000  3100  3120 I RknnYoloDemo: RKNN_BENCHMARK_RESULT {truncated_json',
            'I/RknnYoloDemo( 3100): RKNN_LIVE_STATS {"fps":31.4,"inferMs":12.1,"preprocessMs":2.3,"postprocessMs":1.1,"detections":2}',
            'RKNN_LIVE_STATS {"fps":33.0,"inferMs":11.8,"preprocessMs":2.0,"postprocessMs":1.2,"detections":3}',
        ])
        ready = hil.parse_logcat_marker_json(sample_logcat, "RKNN_ENGINE_READY")
        self.assertEqual(len(ready), 1)
        self.assertEqual(ready[0]["model"], "yolov8n")

        bench = hil.parse_logcat_marker_json(sample_logcat, "RKNN_BENCHMARK_RESULT")
        self.assertEqual(len(bench), 1)
        self.assertEqual(bench[0]["coreMode"], "CORE_0_1_2")
        self.assertEqual(bench[0]["detectionsCount"], 5)

        live = hil.parse_logcat_marker_json(sample_logcat, "RKNN_LIVE_STATS")
        self.assertEqual(len(live), 2)
        self.assertEqual(live[1]["fps"], 33.0)

    def test_build_am_start_cmd(self) -> None:
        bm_cmd = hil.build_am_start_cmd("benchmark", "POOL_3_CORES", warmup=5, runs=30, conf=0.25, auto_exit=False)
        self.assertEqual(
            bm_cmd,
            [
                "am", "start", "-n", hil.MAIN_ACTIVITY,
                "--es", "mode", "benchmark",
                "--es", "core_mode", "POOL_3_CORES",
                "--ei", "warmup", "5",
                "--ei", "runs", "30",
                "--ef", "conf", "0.25",
                "--ez", "auto_exit", "false",
            ],
        )
        cam_cmd = hil.build_am_start_cmd("camera", "CORE_0_1_2", conf=0.3)
        self.assertEqual(
            cam_cmd,
            [
                "am", "start", "-n", hil.MAIN_ACTIVITY,
                "--es", "mode", "camera",
                "--es", "core_mode", "CORE_0_1_2",
                "--ef", "conf", "0.3",
            ],
        )
        for bad_args in (("invalid_mode", "CORE_0"), ("benchmark", "CORE_9")):
            with self.assertRaises(ValueError):
                hil.build_am_start_cmd(*bad_args)

    def test_adb_target_selection_and_transport_id(self) -> None:
        devs_raw = (
            "List of devices attached\n"
            "RK3588_DEMO_SERIAL       device usb:3-2.3 product:rk3588_t model:OrangePi5Plus device:rk3588_t transport_id:2\n"
            "deadbeef00000001       offline usb:1-1.1\n"
        )
        devs = hil.parse_adb_devices_output(devs_raw)
        self.assertEqual(len(devs), 2)
        self.assertEqual(hil.select_adb_target(devs), ("RK3588_DEMO_SERIAL", "2"))
        self.assertEqual(hil.select_adb_target(devs, requested_serial="RK3588_DEMO_SERIAL"), ("RK3588_DEMO_SERIAL", "2"))
        self.assertEqual(hil.select_adb_target(devs, requested_transport_id="2"), ("RK3588_DEMO_SERIAL", "2"))
        self.assertEqual(hil.select_adb_serial(devs), "RK3588_DEMO_SERIAL")

        with self.assertRaises(RuntimeError):
            hil.select_adb_target(devs, requested_serial="wrong_serial", requested_transport_id="2")

        no_tid_devs = hil.parse_adb_devices_output(
            "List of devices attached\n"
            "px30serial01 device product:px30_evb model:PX30\n"
            "RK3588_DEMO_SERIAL device product:rk3588_t model:OrangePi5Plus\n"
        )
        self.assertEqual(hil.select_adb_target(no_tid_devs), ("RK3588_DEMO_SERIAL", None))

        runner_tid = hil.AdbRunner(adb_serial="RK3588_DEMO_SERIAL", adb_transport_id="2")
        self.assertEqual(runner_tid._adb_prefix(), ["adb", "-t", "2"])

        runner_fallback = hil.AdbRunner(adb_serial="RK3588_DEMO_SERIAL")
        self.assertEqual(runner_fallback._adb_prefix(), ["adb", "-s", "RK3588_DEMO_SERIAL"])

    def test_parse_modes_csv(self) -> None:
        self.assertEqual(
            hil.parse_modes_csv("core_0, CORE_0_1_2, POOL_3_CORES"),
            ["CORE_0", "CORE_0_1_2", "POOL_3_CORES"],
        )


class TestCrashDetection(unittest.TestCase):
    def test_java_fatal_exception(self) -> None:
        crash_log = (
            "12-22 10:01:00.000  3100  3100 E AndroidRuntime: FATAL EXCEPTION: main\n"
            f"12-22 10:01:00.001  3100  3100 E AndroidRuntime: Process: {hil.PACKAGE_ID}, PID: 3100\n"
            "12-22 10:01:00.002  3100  3100 E AndroidRuntime: java.lang.UnsatisfiedLinkError\n"
        )
        self.assertEqual(len(hil.detect_fatal_android_crash(crash_log)), 1)

    def test_truncated_15char_comm_sigsegv(self) -> None:
        # Android truncates com.opi5p.rknnyolo (18 chars) to last 15 chars: .opi5p.rknnyolo
        truncated_log = (
            "12-22 10:02:00.000  4100  4123 F libc    : "
            "Fatal signal 11 (SIGSEGV), code 1 (SEGV_MAPERR), fault addr 0x0 "
            "in tid 4123 (RknnInferenceWo), pid 4100 (.opi5p.rknnyolo)\n"
        )
        hits = hil.detect_fatal_android_crash(truncated_log)
        self.assertEqual(len(hits), 1)
        self.assertIn(".opi5p.rknnyolo", hits[0])

    def test_debug_tombstone_signal_and_abort(self) -> None:
        tombstone_sigsegv = "\n".join([
            "12-22 10:02:01.000  4200  4200 F DEBUG   : *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** ***",
            "12-22 10:02:01.001  4200  4200 F DEBUG   : Build fingerprint: 'OrangePi/rk3588_t/rk3588_t:14'",
            f"12-22 10:02:01.002  4200  4200 F DEBUG   : Cmdline: {hil.PACKAGE_ID}",
            "12-22 10:02:01.003  4100  4123 I RknnYoloDemo: interleaved noise",
            "12-22 10:02:01.004  4200  4200 F DEBUG   : signal 11 (SIGSEGV), code 1 (SEGV_MAPERR), fault addr 0x0",
        ])
        hits = hil.detect_fatal_android_crash(tombstone_sigsegv)
        self.assertEqual(len(hits), 1)
        self.assertIn("signal 11", hits[0])

        tombstone_abort = "\n".join([
            f"12-22 10:03:00.001  4300  4300 F DEBUG   : Cmdline: {hil.PACKAGE_ID}",
            "12-22 10:03:00.002  4300  4300 F DEBUG   : Abort message: 'JNI DETECTED ERROR IN APPLICATION'",
        ])
        hits_abort = hil.detect_fatal_android_crash(tombstone_abort)
        self.assertEqual(len(hits_abort), 1)
        self.assertIn("Abort message:", hits_abort[0])

    def test_other_package_tombstone_ignored(self) -> None:
        other_tombstone = "\n".join([
            "12-22 10:04:00.000  4400  4400 F DEBUG   : *** *** *** *** *** *** *** ***",
            "12-22 10:04:00.001  4400  4400 F DEBUG   : Cmdline: com.example.unrelated",
            "12-22 10:04:00.002  4400  4400 F DEBUG   : signal 11 (SIGSEGV), code 1",
        ])
        self.assertEqual(hil.detect_fatal_android_crash(other_tombstone), [])


class TestJsonContractAndEvaluators(unittest.TestCase):
    def test_extract_detections_count_variants(self) -> None:
        self.assertEqual(hil.extract_detections_count({"detectionsCount": 5}), 5)
        self.assertEqual(hil.extract_detections_count({"detections_count": 4}), 4)
        self.assertEqual(hil.extract_detections_count({"detectionCount": 3}), 3)
        self.assertEqual(hil.extract_detections_count({"detections": 2}), 2)
        self.assertEqual(hil.extract_detections_count({"detections": [{"id": 1}, {"id": 2}]}), 2)
        self.assertIsNone(hil.extract_detections_count({"detections": True}))
        self.assertIsNone(hil.extract_detections_count({}))

    def test_extract_total_ms_and_summary_table_camera_row(self) -> None:
        live_stats = {
            "fps": 33.0,
            "inferMs": 11.8,
            "preprocessMs": 2.1,
            "postprocessMs": 1.1,
            "backend": "RGA",
            "coreMode": "CORE_0_1_2",
            "detections": 3,
        }
        self.assertEqual(hil.extract_total_ms(live_stats), 15.0)
        self.assertEqual(hil.extract_total_ms({"totalMs": 18.5, "inferMs": 10.0}), 18.5)

        summary = hil.summarize_npu_samples([{"Core0": 50, "Core1": 40, "Core2": 0}])
        table = hil.format_summary_table({
            "device": {
                "model": "OrangePi5Plus",
                "sdk": "34",
                "adb_serial": "RK3588_DEMO_SERIAL",
                "adb_transport_id": "2",
            },
            "benchmarks": [{
                "core_mode": "CORE_0_1_2",
                "status": "PASS",
                "result": {"coreMode": "CORE_0_1_2", "avgInferMs": 11.5, "avgTotalMs": 14.2, "fps": 70.4, "detectionsCount": 5, "backend": "RGA"},
                "npu_load": summary,
            }],
            "live_camera": {
                "core_mode": "CORE_0_1_2",
                "status": "PASS",
                "max_fps": 33.0,
                "last_stats": live_stats,
                "npu_load": summary,
            },
            "overall_status": "PASS",
            "report_path": "reports/rknn_apk_hil_report.json",
        })
        self.assertIn("| benchmark:CORE_0_1_2 | PASS | 11.50 | 14.20 | 70.40 | 5 | RGA | 50%/40%/0% |", table)
        self.assertIn("| camera:CORE_0_1_2 | PASS | 11.80 | 15.00 | 33.00 | 3 | RGA | 50%/40%/0% |", table)

    def test_evaluate_benchmark_null_coords_and_core_mode(self) -> None:
        payload_null_coords = {
            "coreMode": "CORE_0_1_2",
            "detectionsCount": 2,
            "topDetections": [{"left": None, "right": 0.5, "top": "bad", "bottom": 0.6}],
        }
        ok, reasons = hil.evaluate_benchmark_result(payload_null_coords, [], expected_core_mode="CORE_0_1_2")
        self.assertFalse(ok)
        self.assertTrue(any("degenerate" in r for r in reasons))

        payload_valid = {
            "coreMode": "CORE_0_1_2",
            "detectionsCount": 2,
            "topDetections": [{"left": 0.1, "right": 0.4, "top": 0.2, "bottom": 0.7}],
        }
        ok_good, reasons_good = hil.evaluate_benchmark_result(payload_valid, [], expected_core_mode="CORE_0_1_2")
        self.assertTrue(ok_good)
        self.assertEqual(reasons_good, [])

        ok_mismatch, reasons_mismatch = hil.evaluate_benchmark_result(payload_valid, [], expected_core_mode="POOL_3_CORES")
        self.assertFalse(ok_mismatch)
        self.assertTrue(any("coreMode mismatch" in r for r in reasons_mismatch))

    def test_evaluate_live_camera_result(self) -> None:
        ok, reasons, max_fps = hil.evaluate_live_camera_result([{"fps": 28.5}, {"fps": 33.0}], [])
        self.assertTrue(ok)
        self.assertEqual(reasons, [])
        self.assertEqual(max_fps, 33.0)

        ok_zero, _, _ = hil.evaluate_live_camera_result([{"fps": 0.0}], [])
        self.assertFalse(ok_zero)

    def test_filter_by_core_mode_blocks_stale_results(self) -> None:
        items = [
            {"coreMode": "CORE_0", "fps": 25.0, "detectionsCount": 4},
            {"coreMode": "POOL_3_CORES", "fps": 75.0, "detectionsCount": 5},
            {"fps": 30.0},
        ]
        filtered = hil._filter_by_core_mode(items, "POOL_3_CORES")
        self.assertEqual(len(filtered), 2)
        self.assertEqual(filtered[0]["coreMode"], "POOL_3_CORES")
        self.assertNotIn("coreMode", filtered[1])


class TestRunnerCleanupAndSafety(unittest.TestCase):
    def test_install_apk_cleans_remote_tmp_on_scp_failure_and_uses_dashdash(self) -> None:
        runner = hil.AdbRunner(ssh_host="adb-host", adb_serial="RK3588_DEMO_SERIAL", adb_transport_id="2")
        calls: list[list[str]] = []

        def fake_exec(cmd: list[str], timeout: int = 30, binary: bool = False) -> dict[str, object]:
            calls.append(cmd)
            if cmd[0] == "scp":
                return {"rc": 1, "stdout": "", "stderr": "scp interrupted", "cmd": cmd}
            return {"rc": 0, "stdout": "", "stderr": "", "cmd": cmd}

        with mock.patch.object(runner, "_exec_cmd", side_effect=fake_exec):
            res = runner.install_apk(Path("/tmp/app-debug.apk"))

        self.assertFalse(res["ok"])
        self.assertEqual(res["stage"], "scp_apk")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], "scp")
        self.assertIn("--", calls[0])
        self.assertEqual(calls[1][0], "ssh")
        self.assertIn("--", calls[1])
        self.assertIn("rm -f -- /tmp/rknn_yolo_demo_", calls[1][-1])

    def test_capture_screenshot_cleans_temps_on_pull_failure(self) -> None:
        runner = hil.AdbRunner(ssh_host="adb-host", adb_serial="RK3588_DEMO_SERIAL", adb_transport_id="2")
        calls: list[list[str]] = []

        def fake_exec(cmd: list[str], timeout: int = 30, binary: bool = False) -> dict[str, object]:
            calls.append(cmd)
            remote_cmd = cmd[-1] if cmd[0] == "ssh" else ""
            if "exec-out" in remote_cmd:
                return {"rc": 1, "stdout": b"", "stderr": b"fail", "cmd": cmd}
            if "pull" in remote_cmd:
                return {"rc": 1, "stdout": "", "stderr": "pull error", "cmd": cmd}
            return {"rc": 0, "stdout": "", "stderr": "", "cmd": cmd}

        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "shot.png"
            with mock.patch.object(runner, "_exec_cmd", side_effect=fake_exec):
                res = runner.capture_screenshot(dest, "bench")

        self.assertFalse(res["ok"])
        remote_cmds = [c[-1] for c in calls if c[0] == "ssh"]
        self.assertTrue(any("rm -f -- /data/local/tmp/rknn_cap_bench_" in c for c in remote_cmds))
        self.assertTrue(any("rm -f -- /tmp/rknn_cap_bench_" in c for c in remote_cmds))


if __name__ == "__main__":
    unittest.main()
