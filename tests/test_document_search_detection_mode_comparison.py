"""两种检测责任机制一键配对比较入口测试。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DocumentSearchDetectionModeComparisonTests(unittest.TestCase):
    def test_one_scene_smoke_comparison_generates_summary_and_plot(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "comparison"
            result = subprocess.run(
                [
                    sys.executable,
                    str(
                        ROOT
                        / "scripts"
                        / "run_document_search_detection_mode_comparison.py"
                    ),
                    "--scenes",
                    "1",
                    "--initial-targets",
                    "19",
                    "--feedback-mode",
                    "smoke",
                    "--device",
                    "cpu",
                    "--hidden-dim",
                    "16",
                    "--ppo-epochs",
                    "1",
                    "--output-root",
                    str(output_root),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=180,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            summary_path = output_root / "detection_mode_comparison.json"
            plot_path = output_root / "detection_mode_comparison.png"
            self.assertTrue(summary_path.exists())
            self.assertTrue(plot_path.exists())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(
                set(summary["modes"]),
                {"unique-responsibility", "multi-station-fusion"},
            )
            self.assertEqual(summary["shared_seed"], 20260807)


if __name__ == "__main__":
    unittest.main()
