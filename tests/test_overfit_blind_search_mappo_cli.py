"""固定少目标场景 MAPPO 过拟合入口的命令行回归测试。"""

from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "overfit_blind_search_mappo.py"


class BlindSearchMAPPOOverfitCliTests(unittest.TestCase):
    def test_smoke_mode_reports_paired_before_after_and_baselines(self):
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--feedback-mode",
                "smoke",
                "--iterations",
                "1",
                "--test-seed",
                "20260732",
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
                "--entropy-coefficient",
                "0.0",
                "--local-advantage-weight",
                "1.0",
                "--team-advantage-weight",
                "0.0",
                "--device",
                "cpu",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("固定首窗口过拟合", result.stdout)
        self.assertIn("训练前 MAPPO", result.stdout)
        self.assertIn("训练后 MAPPO", result.stdout)
        self.assertIn(
            "训练前 MAPPO 执行策略（固定种子采样）",
            result.stdout,
        )
        self.assertIn(
            "训练后 MAPPO 执行策略（固定种子采样）",
            result.stdout,
        )
        self.assertIn("MAPPO 执行策略", result.stdout)
        self.assertIn("策略熵=", result.stdout)
        self.assertIn("逐站波束=", result.stdout)
        self.assertIn("random-without-replacement", result.stdout)
        self.assertIn("sequential-round-robin", result.stdout)
        self.assertIn("staggered-round-robin", result.stdout)
        self.assertIn("重放窗口：slot 0→64", result.stdout)
        self.assertIn("训练场景种子：20260731", result.stdout)
        self.assertIn("独立测试种子：20260732", result.stdout)
        self.assertIn("独立测试 MAPPO 执行策略", result.stdout)
        self.assertIn(
            "独立测试 random-without-replacement",
            result.stdout,
        )
        self.assertIn("熵系数：0.0000", result.stdout)
        self.assertIn("信用权重：局部=1.00，团队=0.00", result.stdout)


if __name__ == "__main__":
    unittest.main()
