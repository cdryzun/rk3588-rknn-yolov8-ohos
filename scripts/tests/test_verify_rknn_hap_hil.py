import json
import tempfile
import unittest
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import verify_rknn_hap_hil as hil  # noqa: E402


class TestVerifyRknnHapHil(unittest.TestCase):
    def test_parse_npu_load_line(self) -> None:
        self.assertEqual(
            hil.parse_npu_load_line("NPU load:  Core0: 40%, Core1: 41%, Core2: 39%,"),
            (40, 41, 39),
        )
        self.assertIsNone(hil.parse_npu_load_line("NPU idle"))

    def test_parse_hilog_markers(self) -> None:
        raw = (
            "12-25 11:21:38.468 7235 7235 I A03200/RknnYoloDemo: "
            "RKNN_ENGINE_READY {\"inputW\":640,\"driverVersion\":\"0.9.8\"}\n"
            "12-25 11:21:38.927 7235 7235 I A03200/RknnYoloDemo: "
            "RKNN_BENCHMARK_RESULT {\"ok\":true,\"throughputFps\":114.9,\"detectionsCount\":5}\n"
            "12-25 11:31:14.737 8716 8716 I A03200/RknnYoloDemo: "
            "RKNN_LIVE_STATS {\"fps\":10.53,\"detectionsCount\":0}\n"
        )
        parsed = hil.parse_hilog_markers(raw)
        self.assertEqual(parsed["RKNN_ENGINE_READY"][0]["driverVersion"], "0.9.8")
        self.assertEqual(parsed["RKNN_BENCHMARK_RESULT"][0]["detectionsCount"], 5)
        self.assertAlmostEqual(parsed["RKNN_LIVE_STATS"][0]["fps"], 10.53, places=2)

    def test_parse_modes_validation(self) -> None:
        self.assertEqual(hil.parse_modes("core_0,POOL_3_CORES"), ["CORE_0", "POOL_3_CORES"])
        with self.assertRaises(ValueError):
            hil.parse_modes("INVALID_MODE")

    def test_dry_run_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc = hil.main(["--dry-run", "--report-dir", tmp, "--modes", "CORE_0,POOL_3_CORES"])
            self.assertEqual(rc, 0)
            report = json.loads((Path(tmp) / "rknn_hap_hil_report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])
            self.assertTrue(report["dryRun"])
            self.assertIn("POOL_3_CORES", report["benchmarks"])
            self.assertGreater(len(report["commands"]), 5)


if __name__ == "__main__":
    unittest.main()
