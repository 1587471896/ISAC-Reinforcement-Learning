"""文档式搜索训练入口的短程运行测试。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class TrainDocumentSearchMappoCliTests(unittest.TestCase):
    def test_v9_smoke_run_validates_all_cycles_and_saves_identity(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "v9-smoke"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "train_document_search_mappo.py"),
                    "--scenes", "1",
                    "--initial-targets", "19",
                    "--hidden-dim", "8",
                    "--ppo-epochs", "1",
                    "--minibatch-size", "512",
                    "--feedback-mode", "smoke",
                    "--device", "cpu",
                    "--moving-targets",
                    "--inter-cycle-tracking-interval-s", "0.020",
                    "--subslot-context",
                    "--subslot-critic",
                    "--subslot-credit-weight", "0.0",
                    "--intent-sharing",
                    "--intent-sharing-version", "2",
                    "--smooth-interference-penalty",
                    "--shared-subslot-interference-penalty",
                    "--validation-cycles", "8",
                    "--validation-seeds", "20360818",
                    "--validation-min-eligible-seeds", "1",
                    "--validation-min-conditional-auc", "0",
                    "--output-dir", str(output_dir),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=180,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            records = [
                json.loads(line)
                for line in (output_dir / "metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            validation = next(row for row in records if row["event"] == "validation")
            self.assertEqual(validation["evaluation_cycles"], 8)
            self.assertEqual(
                len(validation["seed_results"][0]["mappo_cycle_new_detection_counts"]),
                8,
            )
            payload = __import__("torch").load(
                output_dir / "checkpoints" / "latest.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(payload["scenario_profile"], "legacy-608")

    def test_vscode_exposes_complete_v9_train_and_evaluation_entries(self):
        launch = json.loads(
            (ROOT / ".vscode" / "launch.json").read_text(encoding="utf-8")
        )
        train = next(
            item for item in launch["configurations"]
            if item["name"] == "V9：真正子槽MAPPO移动目标训练（400 MHz/1000 W）"
        )["args"]
        for required in (
            "--moving-targets",
            "--subslot-context",
            "--subslot-critic",
            "--intent-sharing",
            "--smooth-interference-penalty",
            "--shared-subslot-interference-penalty",
            "--validation-cycles",
        ):
            self.assertIn(required, train)
        self.assertEqual(train[train.index("--subslot-credit-weight") + 1], "0.0")
        self.assertEqual(train[train.index("--validation-cycles") + 1], "8")
        evaluate = next(
            item for item in launch["configurations"]
            if item["name"] == "V9：真正子槽MAPPO三策略10seed评价"
        )["args"]
        self.assertIn("--require-true-subslot-v9", evaluate)
        self.assertEqual(evaluate[evaluate.index("--evaluation-cycles") + 1], "8")

    def test_vscode_exposes_v4_measurement_observation_short_run(self):
        launch = json.loads(
            (ROOT / ".vscode" / "launch.json").read_text(encoding="utf-8")
        )
        configuration = next(
            item
            for item in launch["configurations"]
            if item["name"]
            == "文档搜索：随机1095距离—多普勒可疑测量v4短训（可选场景数）"
        )
        arguments = configuration["args"]
        self.assertIn("--suspicious-observation", arguments)
        self.assertIn("--suspicious-measurement-observation", arguments)
        self.assertNotIn("--suspicious-coverage-observation", arguments)
        self.assertEqual(
            arguments[arguments.index("--suspicious-measurement-top-k") + 1],
            "8",
        )
        self.assertEqual(arguments[arguments.index("--validation-every") + 1], "1")

    def test_vscode_exposes_five_seed_suspicious_observation_ablation(self):
        launch = json.loads(
            (ROOT / ".vscode" / "launch.json").read_text(encoding="utf-8")
        )
        configuration = next(
            item
            for item in launch["configurations"]
            if item["name"] == "文档搜索：可疑信号观测5种子屏蔽消融"
        )
        arguments = configuration["args"]
        policies_index = arguments.index("--policies")
        seeds_index = arguments.index("--seeds")
        self.assertEqual(
            arguments[policies_index + 1],
            "mappo_suspicious_measured,mappo_suspicious_zero",
        )
        self.assertEqual(len(arguments[seeds_index + 1].split(",")), 5)
        self.assertIn("--deterministic", arguments)

    def test_vscode_exposes_random_1095_suspicious_observation_run(self):
        launch = json.loads(
            (ROOT / ".vscode" / "launch.json").read_text(encoding="utf-8")
        )
        configuration = next(
            item
            for item in launch["configurations"]
            if item["name"]
            == "文档搜索：随机1095可疑信号观测实验（200 MHz）"
        )
        arguments = configuration["args"]
        self.assertIn("--suspicious-observation", arguments)
        false_alarm_index = arguments.index(
            "--suspicious-false-alarm-probability"
        )
        background_index = arguments.index("--suspicious-background-cell-count")
        self.assertEqual(arguments[false_alarm_index + 1], "0.001")
        self.assertEqual(arguments[background_index + 1], "64")
        self.assertNotIn("--inter-bs-interference-gain-db", arguments)

    def test_vscode_exposes_ten_scene_suspicious_neighbour_run(self):
        launch = json.loads(
            (ROOT / ".vscode" / "launch.json").read_text(encoding="utf-8")
        )
        configuration = next(
            item
            for item in launch["configurations"]
            if item["name"]
            == "文档搜索：随机1095可疑邻近波束观测短训（10场景）"
        )
        arguments = configuration["args"]
        self.assertIn("--suspicious-observation", arguments)
        self.assertIn("--suspicious-neighbor-observation", arguments)
        radius_index = arguments.index("--suspicious-neighbor-radius")
        decay_index = arguments.index("--suspicious-neighbor-decay")
        validation_index = arguments.index("--validation-every")
        scenes_index = arguments.index("--scenes")
        self.assertEqual(arguments[radius_index + 1], "2")
        self.assertEqual(arguments[decay_index + 1], "0.5")
        self.assertEqual(arguments[validation_index + 1], "1")
        self.assertEqual(arguments[scenes_index + 1], "10")

    def test_vscode_exposes_selectable_scene_main_coverage_run(self):
        launch = json.loads(
            (ROOT / ".vscode" / "launch.json").read_text(encoding="utf-8")
        )
        configuration = next(
            item
            for item in launch["configurations"]
            if item["name"]
            == "文档搜索：随机1095可疑主覆盖波束观测短训（可选场景数）"
        )
        arguments = configuration["args"]
        self.assertIn("--suspicious-observation", arguments)
        self.assertIn("--suspicious-coverage-observation", arguments)
        self.assertNotIn("--suspicious-neighbor-observation", arguments)
        self.assertEqual(arguments[arguments.index("--validation-every") + 1], "1")
        self.assertEqual(
            arguments[arguments.index("--scenes") + 1],
            "${input:documentSearchShortScenes}",
        )
        scene_input = next(
            item
            for item in launch["inputs"]
            if item["id"] == "documentSearchShortScenes"
        )
        self.assertEqual(scene_input["default"], "2")

    def test_vscode_exposes_selectable_scene_main_coverage_resume(self):
        launch = json.loads(
            (ROOT / ".vscode" / "launch.json").read_text(encoding="utf-8")
        )
        configuration = next(
            item
            for item in launch["configurations"]
            if item["name"]
            == "文档搜索：继续可疑主覆盖波束观测训练（可选累计场景数）"
        )
        arguments = configuration["args"]
        self.assertIn("--resume", arguments)
        self.assertIn("--suspicious-coverage-observation", arguments)
        self.assertEqual(
            arguments[arguments.index("--scenes") + 1],
            "${input:documentSearchShortScenes}",
        )
        self.assertEqual(arguments[arguments.index("--validation-every") + 1], "1")

    def test_vscode_exposes_lambda_point_one_interference_stress_run(self):
        launch = json.loads(
            (ROOT / ".vscode" / "launch.json").read_text(encoding="utf-8")
        )
        configuration = next(
            item
            for item in launch["configurations"]
            if item["name"]
            == "文档搜索：随机1095增强邻站干扰λ0.1压力测试（200 MHz）"
        )
        arguments = configuration["args"]
        weight_index = arguments.index("--interference-penalty-weight")
        gain_index = arguments.index("--inter-bs-interference-gain-db")
        self.assertEqual(arguments[weight_index + 1], "0.1")
        self.assertEqual(arguments[gain_index + 1], "6.0")

    def test_vscode_exposes_range1000_interference_weight_ablation_runs(self):
        launch = json.loads(
            (ROOT / ".vscode" / "launch.json").read_text(encoding="utf-8")
        )
        expected = {
            "文档搜索：300-1000m干扰消融λ0（10场景）": "0.0",
            "文档搜索：300-1000m干扰消融λ0.05（10场景）": "0.05",
            "文档搜索：300-1000m干扰消融λ0.10（10场景）": "0.10",
        }
        for name, weight in expected.items():
            configuration = next(
                item
                for item in launch["configurations"]
                if item["name"] == name
            )
            arguments = configuration["args"]
            self.assertEqual(
                arguments[arguments.index("--interference-penalty-weight") + 1],
                weight,
            )
            self.assertEqual(
                arguments[
                    arguments.index("--other-target-interference-penalty-weight")
                    + 1
                ],
                "0.0",
            )
            self.assertEqual(
                arguments[arguments.index("--validation-every") + 1], "2"
            )
        self.assertEqual(
            arguments[
                arguments.index(
                    "--other-target-interference-loss-scale-db"
                )
                + 1
            ],
            "0.02",
        )

    def test_interference_reward_configuration_and_components_are_logged(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "document-search-interference"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "train_document_search_mappo.py"),
                    "--scenes",
                    "1",
                    "--initial-targets",
                    "19",
                    "--hidden-dim",
                    "8",
                    "--ppo-epochs",
                    "1",
                    "--feedback-mode",
                    "smoke",
                    "--device",
                    "cpu",
                    "--interference-penalty-weight",
                    "0.03",
                    "--other-target-interference-penalty-weight",
                    "0.04",
                    "--interference-tail-fraction",
                    "0.05",
                    "--inter-bs-interference-gain-db",
                    "6.0",
                    "--output-dir",
                    str(output_dir),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            records = [
                json.loads(line)
                for line in (output_dir / "metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            run_start = next(row for row in records if row["event"] == "run_start")
            self.assertEqual(run_start["interference_penalty_weight"], 0.03)
            self.assertEqual(
                run_start["other_target_interference_penalty_weight"], 0.04
            )
            self.assertEqual(run_start["interference_tail_fraction"], 0.05)
            self.assertEqual(run_start["inter_bs_interference_gain_db"], 6.0)
            cycle = next(row for row in records if row["event"] == "cycle_update")
            self.assertIn("mean_discovery_reward", cycle)
            self.assertIn("mean_interference_penalty", cycle)
            self.assertIn("mean_inter_bs_pd_loss_tail", cycle)
            self.assertIn("mean_inter_bs_sinr_loss_tail_db", cycle)
            self.assertIn("mean_other_target_sinr_loss_tail_db", cycle)
            self.assertIn("mean_interference_avoidance_score", cycle)
            validation = next(
                row for row in records if row["event"] == "validation"
            )
            self.assertIn("interference_cost_delta_vs_sequential", validation)
            self.assertIn("mappo_interference_avoidance_score", validation)
            self.assertIn("selection_score", validation)
            if validation["selection_eligible"]:
                self.assertAlmostEqual(
                    validation["selection_score"],
                    validation["avoidance_score_delta_vs_sequential"],
                )
            else:
                self.assertLess(validation["selection_score"], -99.0)

    def test_validation_interval_keeps_training_updates_and_validates_final_scene(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "document-search-validation-interval"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "train_document_search_mappo.py"),
                    "--scenes",
                    "3",
                    "--initial-targets",
                    "19",
                    "--hidden-dim",
                    "8",
                    "--ppo-epochs",
                    "1",
                    "--minibatch-size",
                    "512",
                    "--feedback-mode",
                    "smoke",
                    "--device",
                    "cpu",
                    "--validation-every",
                    "2",
                    "--output-dir",
                    str(output_dir),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            records = [
                json.loads(line)
                for line in (output_dir / "metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            cycle_rows = [row for row in records if row["event"] == "cycle_update"]
            validation_rows = [row for row in records if row["event"] == "validation"]
            self.assertEqual(len(cycle_rows), 24)
            self.assertEqual([row["scene"] for row in validation_rows], [2, 3])
            self.assertTrue(
                (output_dir / "checkpoints" / "latest.pt").exists()
            )

    def test_smoke_run_saves_checkpoint_and_paired_sequential_metrics(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "document-search-smoke"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "train_document_search_mappo.py"),
                    "--scenes",
                    "1",
                    "--initial-targets",
                    "19",
                    "--hidden-dim",
                    "16",
                    "--ppo-epochs",
                    "1",
                    "--minibatch-size",
                    "256",
                    "--feedback-mode",
                    "smoke",
                    "--detection-mode",
                    "multi-station-fusion",
                    "--moving-targets",
                    "--inter-cycle-tracking-interval-s",
                    "0.020",
                    "--device",
                    "cpu",
                    "--output-dir",
                    str(output_dir),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue((output_dir / "checkpoints" / "latest.pt").exists())
            records = [
                json.loads(line)
                for line in (output_dir / "metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            validations = [row for row in records if row["event"] == "validation"]
            run_start = next(row for row in records if row["event"] == "run_start")
            self.assertFalse(run_start["static_target_positions"])
            self.assertFalse(run_start["clear_oracle_tracks_each_cycle"])
            self.assertEqual(len(validations), 1)
            if validations[0]["selection_eligible"]:
                self.assertTrue(
                    (output_dir / "checkpoints" / "best.pt").exists()
                )
            self.assertIn("mappo_conditional_discovery_auc_mean", validations[0])
            self.assertIn("seed_results", validations[0])
            self.assertEqual(
                validations[0]["detection_mode"],
                "multi-station-fusion",
            )
            self.assertIn(
                "mappo_duplicate_detection_count",
                validations[0]["seed_results"][0],
            )
            self.assertIn(
                "random_conditional_discovery_auc",
                validations[0]["seed_results"][0],
            )
            self.assertIn(
                "random_interference_avoidance_score_mean",
                validations[0],
            )
            self.assertIn("selection_eligible", validations[0])
            self.assertEqual(
                validations[0]["selection_metric"],
                "paired_inter_bs_avoidance_delta_mean_minus_k_std_"
                "subject_to_detection_and_nonnegative_gain_constraints",
            )
            cycle_updates = [
                row for row in records if row["event"] == "cycle_update"
            ]
            self.assertGreaterEqual(cycle_updates[0]["rollout_elapsed_s"], 0.0)
            self.assertGreaterEqual(cycle_updates[0]["update_elapsed_s"], 0.0)
            self.assertGreaterEqual(cycle_updates[0]["cycle_elapsed_s"], 0.0)
            self.assertGreaterEqual(
                validations[0]["mappo_validation_elapsed_s"], 0.0
            )
            self.assertGreaterEqual(
                validations[0]["sequential_validation_elapsed_s"], 0.0
            )
            self.assertGreaterEqual(
                validations[0]["validation_elapsed_s"], 0.0
            )

    def test_fixed_1095_debug_profile_is_logged_and_replays_each_cycle(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "document-search-1095-debug"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "train_document_search_mappo.py"),
                    "--scenes",
                    "1",
                    "--scenario-profile",
                    "fixed-1095-debug",
                    "--hidden-dim",
                    "16",
                    "--ppo-epochs",
                    "1",
                    "--minibatch-size",
                    "512",
                    "--feedback-mode",
                    "smoke",
                    "--device",
                    "cpu",
                    "--output-dir",
                    str(output_dir),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            records = [
                json.loads(line)
                for line in (output_dir / "metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            run_start = next(row for row in records if row["event"] == "run_start")
            self.assertEqual(run_start["scenario_profile"], "fixed-1095-debug")
            self.assertEqual(run_start["initial_target_count"], 1095)
            self.assertEqual(run_start["bandwidth_hz"], 200e6)
            self.assertTrue(run_start["static_target_positions"])
            self.assertTrue(run_start["fixed_cycle_replay"])
            cycle_rows = [row for row in records if row["event"] == "cycle_update"]
            self.assertEqual(len(cycle_rows), 8)
            self.assertTrue(all(row["scene_seed"] == 20260807 for row in cycle_rows))

    def test_random_1095_training_profile_changes_seed_between_scenes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "document-search-1095-train"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "train_document_search_mappo.py"),
                    "--scenes",
                    "2",
                    "--scenario-profile",
                    "random-1095-train",
                    "--hidden-dim",
                    "16",
                    "--ppo-epochs",
                    "1",
                    "--minibatch-size",
                    "512",
                    "--feedback-mode",
                    "smoke",
                    "--device",
                    "cpu",
                    "--output-dir",
                    str(output_dir),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            records = [
                json.loads(line)
                for line in (output_dir / "metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            run_start = next(row for row in records if row["event"] == "run_start")
            self.assertEqual(run_start["scenario_profile"], "random-1095-train")
            self.assertEqual(run_start["initial_target_count"], 1095)
            self.assertEqual(run_start["bandwidth_hz"], 200e6)
            self.assertTrue(run_start["static_target_positions"])
            self.assertFalse(run_start["fixed_cycle_replay"])
            cycle_rows = [row for row in records if row["event"] == "cycle_update"]
            self.assertEqual(len(cycle_rows), 16)
            self.assertEqual(
                {row["scene_seed"] for row in cycle_rows if row["scene"] == 1},
                {20260807},
            )
            self.assertEqual(
                {row["scene_seed"] for row in cycle_rows if row["scene"] == 2},
                {20260808},
            )


if __name__ == "__main__":
    unittest.main()
