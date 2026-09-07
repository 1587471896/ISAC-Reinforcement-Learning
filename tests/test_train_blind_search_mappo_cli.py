"""无先验 MAPPO 训练入口的命令行回归测试。"""

from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "train_blind_search_mappo.py"


class BlindSearchMAPPOCliTests(unittest.TestCase):
    """验证物理模式不会与快速冒烟模式混淆。"""

    def test_physical_mode_builds_profile_and_uses_separate_checkpoint(self):
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--feedback-mode",
                "physical",
                "--physics-device",
                "cpu",
                "--scenes",
                "0",
                "--initial-targets",
                "1",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("物理测量反馈", result.stdout)
        self.assertIn("reference-20MHz-v1", result.stdout)
        self.assertIn("experimental-reference", result.stdout)
        self.assertIn(
            "mappo_physical_observable_v2_hybrid_credit",
            result.stdout,
        )
        self.assertIn("observable-reward-v2", result.stdout)
        self.assertIn("可观测物理奖励", result.stdout)
        self.assertIn("权重仍是实验假设", result.stdout)
        self.assertIn("逐站/团队混合信用分配", result.stdout)
        self.assertIn("局部=0.50，团队=0.50", result.stdout)

    def test_counterfactual_credit_can_be_enabled_explicitly(self):
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--feedback-mode",
                "smoke",
                "--scenes",
                "0",
                "--initial-targets",
                "1",
                "--hidden-dim",
                "8",
                "--counterfactual-advantage-weight",
                "0.5",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("反事实信用分配：已启用（β=0.50）", result.stdout)
        self.assertIn("预热=8次更新，升权=16次更新", result.stdout)
        self.assertIn("mappo_smoke_counterfactual_credit", result.stdout)

    def test_vscode_has_pure_mappo_new_and_resume_buttons(self):
        launch = json.loads(
            (ROOT / ".vscode" / "launch.json").read_text(encoding="utf-8")
        )
        configurations = {
            item["name"]: item for item in launch["configurations"]
        }

        for name in (
            "盲扫训练：32目标纯MAPPO（2场景）",
            "盲扫训练：32目标纯MAPPO继续训练",
        ):
            arguments = configurations[name]["args"]
            self.assertIn("--local-advantage-weight", arguments)
            self.assertEqual(
                arguments[arguments.index("--local-advantage-weight") + 1],
                "0",
            )
            self.assertEqual(
                arguments[arguments.index("--team-advantage-weight") + 1],
                "1",
            )
            self.assertEqual(
                arguments[
                    arguments.index("--counterfactual-advantage-weight") + 1
                ],
                "0",
            )

    def test_profile_run_writes_window_validation_and_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            output_dir = Path(temporary_dir)
            log_path = output_dir / "metrics.jsonl"
            checkpoint_path = output_dir / "latest.pt"
            best_path = output_dir / "best.pt"
            command = [
                sys.executable,
                str(SCRIPT_PATH),
                "--training-profile",
                str(
                    ROOT
                    / "configs"
                    / "blind_search"
                    / "training_debug_32_v1.json"
                ),
                "--feedback-mode",
                "smoke",
                "--device",
                "cpu",
                "--scenes",
                "1",
                "--initial-targets",
                "1",
                "--hidden-dim",
                "8",
                "--ppo-epochs",
                "1",
                "--minibatch-size",
                "2048",
                "--validation-seeds",
                "701",
                "--validation-slots",
                "4",
                "--log-path",
                str(log_path),
                "--checkpoint",
                str(checkpoint_path),
                "--best-checkpoint",
                str(best_path),
            ]
            result = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            records = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
            ]
            record_types = [record["record_type"] for record in records]
            self.assertEqual(record_types.count("window"), 8)
            self.assertEqual(record_types.count("validation"), 2)
            validations = [
                record
                for record in records
                if record["record_type"] == "validation"
            ]
            self.assertEqual(
                [record["scene"] for record in validations],
                [0, 1],
            )
            self.assertTrue(
                all("baseline_score" in record for record in validations)
            )
            self.assertTrue(
                all("score_delta" in record for record in validations)
            )
            self.assertTrue(checkpoint_path.is_file())
            self.assertTrue(best_path.is_file())
            self.assertIn("blind-search-debug-32-v1", result.stdout)
            self.assertIn("独立验证", result.stdout)

            repeated = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
                check=False,
            )

            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("实验文件已存在", repeated.stderr)

    def test_resume_requires_an_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            missing = Path(temporary_dir) / "missing.pt"
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--feedback-mode",
                    "smoke",
                    "--scenes",
                    "1",
                    "--initial-targets",
                    "1",
                    "--checkpoint",
                    str(missing),
                    "--resume",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
                check=False,
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("恢复断点不存在", result.stderr)


if __name__ == "__main__":
    unittest.main()
