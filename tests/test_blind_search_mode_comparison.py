import sys
from pathlib import Path
import json
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_mode_comparison import (  # noqa: E402
    ComparisonRunConfig,
    build_three_mode_training_commands,
    generate_three_mode_comparison_report,
)


class BlindSearchModeComparisonTests(unittest.TestCase):
    def test_formal_comparison_defaults_to_608_targets_and_64_slots(self):
        config = ComparisonRunConfig()

        self.assertEqual(config.initial_targets, 608)
        self.assertEqual(config.validation_slots, 64)

    def test_three_modes_share_seed_and_scenes_but_use_distinct_credit(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            commands = build_three_mode_training_commands(
                python_executable="python",
                training_script=ROOT / "scripts" / "train_blind_search_mappo.py",
                training_profile=(
                    ROOT
                    / "configs"
                    / "blind_search"
                    / "training_debug_32_v1.json"
                ),
                output_root=Path(temporary_dir),
                config=ComparisonRunConfig(
                    scenes=8,
                    seed=20260731,
                    validation_seeds=(20261731, 20261732),
                ),
            )

        self.assertEqual(
            set(commands),
            {"pure_mappo", "hybrid_credit", "counterfactual_credit"},
        )

        def value(arguments, option):
            return arguments[arguments.index(option) + 1]

        expected_credit = {
            "pure_mappo": ("0", "1", "0"),
            "hybrid_credit": ("0.5", "0.5", "0"),
            "counterfactual_credit": ("0.5", "0.5", "0.5"),
        }
        checkpoint_paths = set()
        for mode, command in commands.items():
            arguments = command[2:]
            self.assertEqual(value(arguments, "--scenes"), "8")
            self.assertEqual(value(arguments, "--seed"), "20260731")
            self.assertEqual(
                (
                    value(arguments, "--local-advantage-weight"),
                    value(arguments, "--team-advantage-weight"),
                    value(arguments, "--counterfactual-advantage-weight"),
                ),
                expected_credit[mode],
            )
            self.assertEqual(
                command[
                    command.index("--validation-seeds") + 1:
                    command.index("--validation-slots")
                ],
                ["20261731", "20261732"],
            )
            checkpoint_paths.add(value(arguments, "--checkpoint"))
        self.assertEqual(len(checkpoint_paths), 3)

    def test_report_compares_independent_metrics_and_ranks_last_validations(self):
        mode_scores = {
            "pure_mappo": (0.50, 0.55, 0.58),
            "hybrid_credit": (0.50, 0.60, 0.63),
            "counterfactual_credit": (0.50, 0.65, 0.70),
        }
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            log_paths = {}
            for mode, scores in mode_scores.items():
                mode_directory = root / mode
                mode_directory.mkdir()
                records = [
                    {
                        "record_type": "run_start",
                        "resolved": {
                            "seed": 20260731,
                            "scenes": 8,
                            "validation_seeds": [20261731, 20261732],
                        },
                    }
                ]
                for scene, score in zip((0, 4, 8), scores):
                    auc = score - 0.10
                    records.append(
                        {
                            "record_type": "validation",
                            "scene": scene,
                            "score": score,
                            "baseline_score": 0.60,
                            "score_delta": score - 0.60,
                            "reports": [
                                {
                                    "observable": {"iot_p95_db": 4.0},
                                    "privileged": {
                                        "early_detection_rate_16": score - 0.2,
                                        "final_detection_rate": score,
                                        "discovery_auc": auc,
                                        "cumulative_detection_rate": [
                                            score - 0.2,
                                            score,
                                        ],
                                        "target_iot_p95_db": 3.0,
                                        "target_sinr_p05_db": -12.0,
                                        "detection_event_rate": 0.1,
                                    },
                                    "action": {
                                        "immediate_repeat_rate": 0.02,
                                        "beam_coverage_rate": 0.8,
                                    },
                                    "policy_distribution": {
                                        "mean_entropy": 4.9,
                                    },
                                }
                            ],
                            "baseline_reports": [
                                {
                                    "privileged": {
                                        "discovery_auc": 0.40,
                                        "cumulative_detection_rate": [
                                            0.30,
                                            0.50,
                                        ],
                                    }
                                }
                            ],
                        }
                    )
                path = mode_directory / "metrics.jsonl"
                path.write_text(
                    "\n".join(
                        json.dumps(record, ensure_ascii=False)
                        for record in records
                    ),
                    encoding="utf-8",
                )
                log_paths[mode] = path

            artifacts = generate_three_mode_comparison_report(
                log_paths=log_paths,
                output_directory=root,
            )
            summary = json.loads(
                artifacts.summary_path.read_text(encoding="utf-8")
            )

            self.assertTrue(artifacts.dashboard_path.is_file())
            self.assertGreater(artifacts.dashboard_path.stat().st_size, 0)
            self.assertEqual(
                summary["ranking"][0]["mode"],
                "counterfactual_credit",
            )
            self.assertTrue(summary["fairness"]["same_training_seed"])
            self.assertTrue(summary["fairness"]["same_validation_seeds"])
            self.assertTrue(summary["fairness"]["same_random_baseline"])
            self.assertEqual(
                summary["series"]["pure_mappo"]["final_detection_rate"],
                list(mode_scores["pure_mappo"]),
            )
            self.assertAlmostEqual(
                summary["series"]["counterfactual_credit"][
                    "discovery_auc_delta"
                ][-1],
                0.20,
            )
            self.assertEqual(
                summary["series"]["hybrid_credit"][
                    "target_iot_p95_db"
                ],
                [3.0, 3.0, 3.0],
            )

    def test_comparison_cli_dry_run_lists_modes_without_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            output_root = Path(temporary_dir) / "comparison"
            result = subprocess.run(
                [
                    sys.executable,
                    str(
                        ROOT
                        / "scripts"
                        / "run_blind_search_three_mode_comparison.py"
                    ),
                    "--output-root",
                    str(output_root),
                    "--feedback-mode",
                    "smoke",
                    "--device",
                    "cpu",
                    "--physics-device",
                    "cpu",
                    "--dry-run",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("纯 MAPPO", result.stdout)
            self.assertIn("原混合方案", result.stdout)
            self.assertIn("渐进反事实方案", result.stdout)
            self.assertIn("每种模式：8 个场景", result.stdout)
            self.assertFalse(output_root.exists())

    def test_vscode_has_one_click_eight_scene_comparison_button(self):
        launch = json.loads(
            (ROOT / ".vscode" / "launch.json").read_text(encoding="utf-8")
        )
        configurations = {
            item["name"]: item for item in launch["configurations"]
        }

        comparison = configurations["盲扫对比：三模式各8场景并生成图"]

        self.assertTrue(
            comparison["program"].endswith(
                "scripts/run_blind_search_three_mode_comparison.py"
            )
        )
        self.assertIn("${input:comparisonRunName}", comparison["args"])
        self.assertEqual(
            comparison["args"][
                comparison["args"].index("--initial-targets") + 1
            ],
            "608",
        )
        self.assertEqual(
            comparison["args"][
                comparison["args"].index("--validation-slots") + 1
            ],
            "64",
        )
        self.assertIn("--open", comparison["args"])
        self.assertIn(
            "comparisonRunName",
            {item["id"] for item in launch["inputs"]},
        )

    def test_vscode_has_four_scene_short_comparison_button(self):
        launch = json.loads(
            (ROOT / ".vscode" / "launch.json").read_text(encoding="utf-8")
        )
        configurations = {
            item["name"]: item for item in launch["configurations"]
        }

        comparison = configurations[
            "盲扫对比：三模式各4场景短训并生成图"
        ]

        self.assertTrue(
            comparison["program"].endswith(
                "scripts/run_blind_search_three_mode_comparison.py"
            )
        )
        self.assertEqual(
            comparison["args"][comparison["args"].index("--scenes") + 1],
            "4",
        )
        self.assertEqual(
            comparison["args"][
                comparison["args"].index("--initial-targets") + 1
            ],
            "608",
        )
        self.assertEqual(
            comparison["args"][
                comparison["args"].index("--validation-slots") + 1
            ],
            "64",
        )
        self.assertIn("${input:comparisonShortRunName}", comparison["args"])
        self.assertIn("--open", comparison["args"])


if __name__ == "__main__":
    unittest.main()
