"""一键训练结果分析入口的命令行测试。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analyze_blind_search_training.py"


class AnalyzeBlindSearchTrainingCliTests(unittest.TestCase):
    def test_run_directory_generates_dashboard_and_prints_latest_delta(self):
        records = [
            {"record_type": "run_start", "resume": False},
            {
                "record_type": "validation",
                "scene": 0,
                "score": 0.55,
                "baseline_score": 0.50,
                "score_delta": 0.05,
            },
        ]
        with tempfile.TemporaryDirectory() as temporary_dir:
            run_directory = Path(temporary_dir)
            (run_directory / "metrics.jsonl").write_text(
                "\n".join(json.dumps(record) for record in records),
                encoding="utf-8",
            )

            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--run-dir", str(run_directory)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("最新差值：+0.0500", result.stdout)
            self.assertTrue((run_directory / "training_dashboard.png").is_file())
            self.assertTrue((run_directory / "training_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
