"""无先验扫描基线配对评价命令的回归测试。"""

from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "evaluate_blind_search_baselines.py"


class BlindSearchBaselineCliTests(unittest.TestCase):
    def test_cli_reports_all_three_baselines_on_the_same_seed(self):
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--feedback-mode",
                "smoke",
                "--slots",
                "4",
                "--initial-targets",
                "1",
                "--seed",
                "41",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("配对场景种子：41", result.stdout)
        self.assertIn("random-without-replacement", result.stdout)
        self.assertIn("sequential-round-robin", result.stdout)
        self.assertIn("staggered-round-robin", result.stdout)


if __name__ == "__main__":
    unittest.main()
