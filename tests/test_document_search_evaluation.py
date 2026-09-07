"""文档式搜索独立评价不得混入训练奖励塑形项。"""

from pathlib import Path
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))

from document_search_environment import (  # noqa: E402
    DocumentGroupFeedback,
    DocumentSearchConfig,
    DocumentSearchEnvironment,
)
from document_search_evaluation import (  # noqa: E402
    _summarize,
    evaluate_random_without_replacement_cycle,
    evaluate_sequential_cycle,
    prepare_actor_observations,
)


class OneImmediateDetectionWithInterference:
    """首组发现一个目标，同时持续返回训练用干扰惩罚。"""

    def __init__(self, config):
        self.config = config
        self.group = 0

    def reset_scene(self, seed):
        del seed
        self.group = 0

    def measure_group(self, target_ids, **kwargs):
        del kwargs
        shape = (
            self.config.beams_per_group,
            self.config.num_base_stations,
        )
        new = np.zeros(shape, dtype=np.float32)
        detected_ids = np.empty(0, dtype=np.int64)
        if self.group == 0:
            new[0, 0] = 1.0
            detected_ids = np.asarray([target_ids[0]], dtype=np.int64)
        self.group += 1
        return DocumentGroupFeedback(
            new_detection_count=new,
            detection_count=new.copy(),
            mean_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            max_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            iot_db=np.zeros(shape, dtype=np.float32),
            detected_target_ids=detected_ids,
            inter_bs_pd_loss_tail=np.full(shape, 0.5, dtype=np.float32),
            inter_bs_sinr_loss_tail_db=np.full(
                shape, 0.5, dtype=np.float32
            ),
            other_target_sinr_loss_tail_db=np.full(
                shape, 0.25, dtype=np.float32
            ),
            combined_interference_sinr_loss_tail_db=np.full(
                shape, 0.75, dtype=np.float32
            ),
        )


class DocumentSearchEvaluationTests(unittest.TestCase):
    def test_baseline_can_evaluate_all_eight_continuous_cycles(self):
        config = DocumentSearchConfig(initial_target_count=19)
        environment = DocumentSearchEnvironment(config)

        result = evaluate_sequential_cycle(
            environment,
            seed=20260903,
            evaluation_cycles=8,
        )

        self.assertEqual(result.evaluation_cycle_count, 8)
        self.assertEqual(len(result.cumulative_detections), 19 * 8)
        self.assertEqual(len(result.cycle_new_detection_counts), 8)
        self.assertEqual(len(result.cycle_conditional_discovery_auc), 8)

    def test_zero_ablation_hides_only_suspicious_signal_from_actor(self):
        config = DocumentSearchConfig(
            initial_target_count=19,
            suspicious_observation_enabled=True,
            suspicious_neighbor_observation_enabled=True,
            suspicious_coverage_observation_enabled=True,
            suspicious_measurement_observation_enabled=True,
        )
        environment = DocumentSearchEnvironment(config)
        observations, _ = environment.reset(seed=20260807)
        observations.fill(0.25)
        suspicious_slice = environment.observation_layout[
            "beam_suspicious_signal_score"
        ]
        neighbour_slice = environment.observation_layout[
            "beam_suspicious_neighbor_score"
        ]
        coverage_slice = environment.observation_layout[
            "beam_suspicious_coverage_score"
        ]
        measurement_slice = environment.observation_layout[
            "beam_suspicious_measurement_posterior"
        ]

        actor_observations = prepare_actor_observations(
            observations,
            environment,
            suspicious_observation_mode="zero",
        )

        self.assertEqual(float(actor_observations[:, suspicious_slice].sum()), 0.0)
        self.assertEqual(float(actor_observations[:, neighbour_slice].sum()), 0.0)
        self.assertEqual(float(actor_observations[:, coverage_slice].sum()), 0.0)
        self.assertEqual(float(actor_observations[:, measurement_slice].sum()), 0.0)
        np.testing.assert_array_equal(
            actor_observations[:, : suspicious_slice.start],
            observations[:, : suspicious_slice.start],
        )
        self.assertEqual(float(observations[:, suspicious_slice].min()), 0.25)
        self.assertEqual(float(observations[:, neighbour_slice].min()), 0.25)

    def test_discovery_auc_uses_unique_detections_not_shaped_reward(self):
        config = DocumentSearchConfig(
            initial_target_count=1,
            oracle_count_normalization=1.0,
            interference_penalty_weight=0.1,
        )
        environment = DocumentSearchEnvironment(
            config,
            OneImmediateDetectionWithInterference(config),
        )

        result = evaluate_sequential_cycle(environment, seed=20260807)

        self.assertEqual(result.detection_rate, 1.0)
        self.assertEqual(result.discovery_auc, 1.0)
        self.assertEqual(result.full_cycle_redundant_detection_count, 0.0)
        self.assertEqual(result.inter_bs_pd_loss_tail_mean, 0.5)
        self.assertEqual(result.inter_bs_pd_loss_tail_max, 0.5)
        self.assertEqual(result.inter_bs_sinr_loss_tail_db_mean, 0.5)
        self.assertEqual(result.other_target_sinr_loss_tail_db_mean, 0.25)
        self.assertEqual(
            result.combined_interference_sinr_loss_tail_db_mean, 0.75
        )
        self.assertAlmostEqual(
            result.interference_avoidance_score,
            100.0 / 1.75,
        )

    def test_random_without_replacement_uses_same_cycle_evaluation_contract(self):
        config = DocumentSearchConfig(initial_target_count=1)
        environment = DocumentSearchEnvironment(
            config,
            OneImmediateDetectionWithInterference(config),
        )

        result = evaluate_random_without_replacement_cycle(
            environment,
            seed=20260903,
        )

        self.assertEqual(result.detection_rate, 1.0)
        self.assertEqual(result.discovery_auc, 1.0)
        self.assertEqual(result.inter_bs_sinr_loss_tail_db_mean, 0.5)

    def test_conditional_metrics_use_ever_coverable_target_count(self):
        result = _summarize(
            cumulative=[1.0, 2.0],
            target_count=4,
            raw_detection_count=2.0,
            duplicate_detection_count=0.0,
            inter_bs_pd_loss_tail_means=[0.0, 0.0],
            inter_bs_pd_loss_tail_maxima=[0.0, 0.0],
            inter_bs_loss_db_means=[0.0, 0.0],
            other_target_loss_db_means=[0.0, 0.0],
            combined_loss_db_means=[0.0, 0.0],
            coverable_target_count=2,
        )

        self.assertEqual(result.coverable_target_count, 2)
        self.assertAlmostEqual(result.detection_rate, 0.5)
        self.assertAlmostEqual(result.discovery_auc, 0.375)
        self.assertAlmostEqual(result.conditional_detection_rate, 1.0)
        self.assertAlmostEqual(result.conditional_discovery_auc, 0.75)


if __name__ == "__main__":
    unittest.main()
