"""盲扫训练日志分析的行为测试。"""

import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_training_analysis import (  # noqa: E402
    analyze_training_log,
    generate_training_report,
)


class BlindSearchTrainingAnalysisTests(unittest.TestCase):
    def test_summary_reports_progress_baseline_and_duplicate_new_runs(self):
        records = [
            {"record_type": "run_start", "resume": False},
            {
                "record_type": "validation",
                "scene": 0,
                "score": 0.50,
                "baseline_score": 0.60,
                "score_delta": -0.10,
            },
            {
                "record_type": "window",
                "scene": 1,
                "window": 1,
                "mean_team_reward": 0.01,
            },
            {
                "record_type": "validation",
                "scene": 1,
                "score": 0.70,
                "baseline_score": 0.60,
                "score_delta": 0.10,
            },
            {"record_type": "run_start", "resume": False},
        ]
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "metrics.jsonl"
            path.write_text(
                "\n".join(json.dumps(record) for record in records),
                encoding="utf-8",
            )

            summary = analyze_training_log(path)

        self.assertEqual(summary.window_count, 1)
        self.assertEqual(summary.validation_count, 2)
        self.assertEqual(summary.new_run_count, 2)
        self.assertTrue(summary.has_mixed_new_runs)
        self.assertEqual(summary.best_score, 0.70)
        self.assertEqual(summary.latest_score, 0.70)
        self.assertEqual(summary.latest_baseline_score, 0.60)
        self.assertAlmostEqual(summary.latest_score_delta, 0.10)

    def test_report_writes_dashboard_and_machine_readable_summary(self):
        records = [
            {"record_type": "run_start", "resume": False},
            {
                "record_type": "window",
                "scene": 1,
                "window": 1,
                "update_count": 1,
                "mean_team_reward": 0.01,
                "actor_loss": -0.02,
                "critic_loss": 0.03,
                "reward_local_new_detection_mean": 0.02,
                "reward_local_iot_penalty_mean": -0.005,
                "reward_local_short_repeat_penalty_mean": -0.001,
                "reward_local_immediate_repeat_penalty_mean": -0.002,
            },
            {
                "record_type": "validation",
                "scene": 0,
                "score": 0.50,
                "baseline_score": 0.60,
                "score_delta": -0.10,
                "reports": [
                    {
                        "action": {"beam_coverage_rate": 0.8},
                        "policy_distribution": {"mean_entropy": 4.9},
                    }
                ],
            },
        ]
        with tempfile.TemporaryDirectory() as temporary_dir:
            directory = Path(temporary_dir)
            log_path = directory / "metrics.jsonl"
            log_path.write_text(
                "\n".join(json.dumps(record) for record in records),
                encoding="utf-8",
            )

            artifacts = generate_training_report(log_path, directory)

            self.assertTrue(artifacts.dashboard_path.is_file())
            self.assertGreater(artifacts.dashboard_path.stat().st_size, 0)
            summary_data = json.loads(
                artifacts.summary_path.read_text(encoding="utf-8")
            )
        self.assertEqual(summary_data["window_count"], 1)
        self.assertEqual(summary_data["latest_score_delta"], -0.10)


if __name__ == "__main__":
    unittest.main()
