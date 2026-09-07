"""多 seed 信用权重消融入口的命令行测试。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "run_blind_search_credit_ablation.py"


class BlindSearchCreditAblationCliTests(unittest.TestCase):
    def test_smoke_mode_writes_trials_and_paired_summaries(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            output_path = Path(temporary_dir) / "result.json"
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--feedback-mode",
                    "smoke",
                    "--scene-seeds",
                    "11,13",
                    "--credit-weights",
                    "0:1,1:0",
                    "--iterations",
                    "1",
                    "--evaluation-slots",
                    "4",
                    "--initial-targets",
                    "2",
                    "--hidden-dim",
                    "8",
                    "--ppo-epochs",
                    "1",
                    "--minibatch-size",
                    "2048",
                    "--device",
                    "cpu",
                    "--output-json",
                    str(output_path),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
                check=False,
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("多 seed 信用权重消融", result.stdout)
        self.assertIn("配对汇总", result.stdout)
        self.assertEqual(len(payload["trials"]), 4)
        self.assertEqual(len(payload["summaries"]), 2)


if __name__ == "__main__":
    unittest.main()
