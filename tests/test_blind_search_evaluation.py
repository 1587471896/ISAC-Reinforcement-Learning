"""无先验盲扫独立评价器的行为测试。"""

from pathlib import Path
import sys
import unittest

import numpy as np


RL_DIR = Path(__file__).resolve().parents[1] / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_environment import (  # noqa: E402
    BlindSearchConfig,
    BlindSearchEnvironment,
    PrivilegedScanEvaluation,
    ScanFeedback,
)
from blind_search_evaluation import (  # noqa: E402
    evaluate_action_sequence,
    evaluate_observable_sequence,
    evaluate_policy,
    evaluate_privileged_sequence,
)
from blind_search_baselines import SequentialRoundRobinPolicy  # noqa: E402


class BlindSearchEvaluationTests(unittest.TestCase):
    """评价指标不得依赖训练奖励实现。"""

    def test_action_metrics_report_coverage_repeats_concentration_and_entropy(
        self,
    ):
        actions = np.array(
            [
                [0, 0],
                [1, 0],
                [1, 2],
                [1, 2],
            ],
            dtype=np.int64,
        )

        metrics = evaluate_action_sequence(actions, action_count=149)

        self.assertEqual(metrics.used_beam_count, 3)
        self.assertAlmostEqual(metrics.beam_coverage_rate, 3.0 / 149.0)
        self.assertAlmostEqual(metrics.immediate_repeat_rate, 4.0 / 6.0)
        self.assertAlmostEqual(metrics.max_beam_share, 3.0 / 8.0)
        self.assertEqual(metrics.mean_unique_beams_per_agent, 2.0)
        self.assertEqual(metrics.min_unique_beams_per_agent, 2)
        expected_entropy = -(
            0.375 * np.log(0.375)
            + 0.375 * np.log(0.375)
            + 0.25 * np.log(0.25)
        )
        self.assertAlmostEqual(metrics.action_entropy, expected_entropy)

    def test_observable_metrics_summarize_detection_sinr_and_iot(self):
        config = BlindSearchConfig(initial_target_count=1)
        environment = BlindSearchEnvironment(config)
        environment.reset(seed=21)
        actions = np.zeros(19, dtype=np.int64)
        first, _, _, _, _ = environment.step(
            actions,
            feedback=ScanFeedback(
                detection_count=np.ones(19, dtype=np.float32),
                new_detection_count=np.ones(19, dtype=np.float32),
                mean_measured_sinr_db=np.full(19, -5.0, dtype=np.float32),
                max_measured_sinr_db=np.full(19, -3.0, dtype=np.float32),
                iot_db=np.zeros(19, dtype=np.float32),
            ),
        )
        second, _, _, _, _ = environment.step(
            actions,
            feedback=ScanFeedback(
                detection_count=np.full(19, 2.0, dtype=np.float32),
                new_detection_count=np.zeros(19, dtype=np.float32),
                mean_measured_sinr_db=np.full(19, 5.0, dtype=np.float32),
                max_measured_sinr_db=np.full(19, 7.0, dtype=np.float32),
                iot_db=np.full(19, 10.0, dtype=np.float32),
            ),
        )

        metrics = evaluate_observable_sequence(
            observations_after=np.stack((first, second)),
            actions=np.stack((actions, actions)),
            observation_layout=environment.observation_layout,
        )

        self.assertEqual(metrics.total_detection_count, 57)
        self.assertEqual(metrics.total_new_detection_count, 19)
        self.assertEqual(metrics.detected_scan_rate, 1.0)
        self.assertEqual(metrics.measured_sinr_p05_db, -5.0)
        self.assertEqual(metrics.measured_sinr_mean_db, 0.0)
        self.assertEqual(metrics.iot_p50_db, 5.0)
        self.assertEqual(metrics.iot_p95_db, 10.0)

    def test_privileged_metrics_audit_target_sinr_detection_and_handover(self):
        records = [
            PrivilegedScanEvaluation(
                target_ids=np.array([1, 2]),
                responsible_base_stations=np.array([0, 1]),
                sinr_db=np.array([-10.0, 0.0]),
                detected=np.array([True, False]),
                iot_db=np.array([1.0, 3.0]),
            ),
            PrivilegedScanEvaluation(
                target_ids=np.array([1, 2]),
                responsible_base_stations=np.array([1, 1]),
                sinr_db=np.array([-5.0, 5.0]),
                detected=np.array([False, True]),
                iot_db=np.array([2.0, 4.0]),
            ),
        ]

        metrics = evaluate_privileged_sequence(
            records,
            slots_per_window=2,
        )

        self.assertEqual(metrics.target_sinr_min_db, -10.0)
        self.assertEqual(metrics.target_sinr_p05_db, -9.25)
        self.assertEqual(metrics.target_sinr_mean_db, -2.5)
        self.assertEqual(metrics.detection_event_rate, 0.5)
        self.assertEqual(metrics.mean_cycle_detection_rate, 1.0)
        self.assertEqual(metrics.early_detection_rate_16, 1.0)
        self.assertEqual(metrics.final_detection_rate, 1.0)
        self.assertEqual(metrics.discovery_auc, 0.75)
        self.assertEqual(metrics.cumulative_detection_rate, (0.5, 1.0))
        self.assertEqual(metrics.target_iot_p50_db, 2.5)
        self.assertAlmostEqual(metrics.target_iot_p95_db, 3.85)
        self.assertEqual(metrics.responsibility_switch_count, 1)

    def test_policy_evaluation_runs_environment_and_combines_metrics(self):
        class ConstantFeedback:
            def reset_scene(self, seed):
                self.seed = seed

            def measure(self, **kwargs):
                count = len(kwargs["base_station_positions_m"])
                return ScanFeedback(
                    detection_count=np.ones(count),
                    new_detection_count=np.ones(count),
                    mean_measured_sinr_db=np.full(count, -4.0),
                    max_measured_sinr_db=np.full(count, -2.0),
                    iot_db=np.full(count, 3.0),
                )

        config = BlindSearchConfig(initial_target_count=1)
        environment = BlindSearchEnvironment(
            config,
            feedback_provider=ConstantFeedback(),
        )
        policy = SequentialRoundRobinPolicy(
            config.num_base_stations,
            config.action_count,
        )

        report = evaluate_policy(
            environment=environment,
            policy=policy,
            seed=22,
            slots=4,
        )

        self.assertEqual(report.slots, 4)
        self.assertFalse(report.terminated)
        self.assertEqual(report.action.used_beam_count, 4)
        self.assertEqual(report.observable.total_detection_count, 76)
        self.assertIsNone(report.privileged)
        self.assertIsNone(report.policy_distribution)

    def test_policy_evaluation_reports_action_distribution_concentration(self):
        class UniformPolicy(SequentialRoundRobinPolicy):
            def action_probabilities(self, observations, action_masks):
                masks = np.asarray(action_masks, dtype=np.float64)
                return masks / np.sum(masks, axis=1, keepdims=True)

        config = BlindSearchConfig(initial_target_count=1)
        report = evaluate_policy(
            environment=BlindSearchEnvironment(config),
            policy=UniformPolicy(
                config.num_base_stations,
                config.action_count,
            ),
            seed=23,
            slots=2,
        )

        diagnostics = report.policy_distribution
        self.assertIsNotNone(diagnostics)
        self.assertAlmostEqual(
            diagnostics.mean_entropy,
            np.log(config.action_count),
        )
        self.assertAlmostEqual(
            diagnostics.mean_top_action_probability,
            1.0 / config.action_count,
        )
        self.assertAlmostEqual(diagnostics.mean_top_two_margin, 0.0)


if __name__ == "__main__":
    unittest.main()
