"""无先验盲扫可观测奖励的行为测试。"""

from pathlib import Path
import sys
import unittest

import numpy as np


RL_DIR = Path(__file__).resolve().parents[1] / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_environment import (  # noqa: E402
    BlindSearchConfig,
    BlindSearchEnvironment,
    ScanFeedback,
)
from blind_search_rewards import (  # noqa: E402
    ObservableRewardConfig,
    ObservableRewardModel,
    load_observable_reward_profile,
)


class ObservableRewardTests(unittest.TestCase):
    """奖励只能从动作和执行阶段可见观测中计算。"""

    def test_new_detections_add_weighted_local_reward(self):
        config = BlindSearchConfig(initial_target_count=1)
        environment = BlindSearchEnvironment(config)
        before, _ = environment.reset(seed=11)
        actions = np.zeros(config.num_base_stations, dtype=np.int64)
        feedback = ScanFeedback(
            detection_count=np.arange(1, 20, dtype=np.float32),
            new_detection_count=np.arange(1, 20, dtype=np.float32),
            mean_measured_sinr_db=np.full(19, -5.0, dtype=np.float32),
            max_measured_sinr_db=np.full(19, -2.0, dtype=np.float32),
            iot_db=np.zeros(19, dtype=np.float32),
        )
        after, _, _, _, _ = environment.step(actions, feedback=feedback)
        reward_model = ObservableRewardModel(
            environment.observation_layout,
            config.action_count,
            ObservableRewardConfig(
                new_detection_weight=2.0,
                team_new_detection_weight=0.0,
                weak_measurement_weight=0.0,
                iot_penalty_weight=0.0,
                short_repeat_penalty_weight=0.0,
                immediate_repeat_penalty_weight=0.0,
            ),
        )

        result = reward_model.evaluate(before, actions, after)

        np.testing.assert_allclose(
            result.local_new_detection,
            2.0 * (1.0 - np.exp(-feedback.new_detection_count)),
        )
        self.assertTrue(np.all(result.local_new_detection <= 2.0))
        self.assertLess(result.local_new_detection[9], 2.0)
        np.testing.assert_allclose(result.total_by_agent, result.local_new_detection)

    def test_detected_weak_measurement_reward_improves_then_saturates(self):
        config = BlindSearchConfig(initial_target_count=1)
        environment = BlindSearchEnvironment(config)
        before, _ = environment.reset(seed=12)
        actions = np.zeros(19, dtype=np.int64)
        mean_sinr = np.zeros(19, dtype=np.float32)
        mean_sinr[:3] = (-10.0, -5.0, 15.0)
        after, _, _, _, _ = environment.step(
            actions,
            feedback=ScanFeedback(
                detection_count=np.ones(19, dtype=np.float32),
                new_detection_count=np.zeros(19, dtype=np.float32),
                mean_measured_sinr_db=mean_sinr,
                max_measured_sinr_db=mean_sinr + 2.0,
                iot_db=np.zeros(19, dtype=np.float32),
            ),
        )
        reward_model = ObservableRewardModel(
            environment.observation_layout,
            config.action_count,
            ObservableRewardConfig(
                new_detection_weight=0.0,
                weak_measurement_weight=2.0,
                weak_sinr_floor_db=-10.0,
                weak_sinr_saturation_db=0.0,
                iot_penalty_weight=0.0,
                short_repeat_penalty_weight=0.0,
                immediate_repeat_penalty_weight=0.0,
            ),
        )

        result = reward_model.evaluate(before, actions, after)

        np.testing.assert_allclose(
            result.local_weak_measurement,
            np.concatenate(
                (
                    np.array([0.0, 1.0, 2.0], dtype=np.float32),
                    np.full(16, 2.0, dtype=np.float32),
                )
            ),
        )

    def test_iot_penalty_starts_above_free_level_and_is_bounded(self):
        config = BlindSearchConfig(initial_target_count=1)
        environment = BlindSearchEnvironment(config)
        before, _ = environment.reset(seed=13)
        actions = np.zeros(19, dtype=np.int64)
        iot_db = np.zeros(19, dtype=np.float32)
        iot_db[:4] = (-5.0, 0.0, 5.0, 20.0)
        after, _, _, _, _ = environment.step(
            actions,
            feedback=ScanFeedback(
                detection_count=np.zeros(19, dtype=np.float32),
                new_detection_count=np.zeros(19, dtype=np.float32),
                mean_measured_sinr_db=np.zeros(19, dtype=np.float32),
                max_measured_sinr_db=np.zeros(19, dtype=np.float32),
                iot_db=iot_db,
            ),
        )
        reward_model = ObservableRewardModel(
            environment.observation_layout,
            config.action_count,
            ObservableRewardConfig(
                new_detection_weight=0.0,
                weak_measurement_weight=0.0,
                iot_penalty_weight=2.0,
                iot_free_db=0.0,
                iot_saturation_db=10.0,
                short_repeat_penalty_weight=0.0,
                immediate_repeat_penalty_weight=0.0,
            ),
        )

        result = reward_model.evaluate(before, actions, after)

        np.testing.assert_allclose(
            result.local_iot_penalty[:4],
            np.array([0.0, 0.0, -1.0, -2.0], dtype=np.float32),
        )

    def test_recent_repeat_is_light_and_immediate_repeat_is_stronger(self):
        config = BlindSearchConfig(initial_target_count=1)
        environment = BlindSearchEnvironment(config)
        initial, _ = environment.reset(seed=14)
        action_seven = np.full(19, 7, dtype=np.int64)
        after_seven, _, _, _, _ = environment.step(action_seven)
        action_eight = np.full(19, 8, dtype=np.int64)
        after_eight, _, _, _, _ = environment.step(action_eight)
        after_nine, _, _, _, _ = environment.step(
            np.full(19, 9, dtype=np.int64)
        )
        after_ten, _, _, _, _ = environment.step(
            np.full(19, 10, dtype=np.int64)
        )
        reward_model = ObservableRewardModel(
            environment.observation_layout,
            config.action_count,
            ObservableRewardConfig(
                new_detection_weight=0.0,
                weak_measurement_weight=0.0,
                iot_penalty_weight=0.0,
                short_repeat_penalty_weight=0.1,
                immediate_repeat_penalty_weight=0.5,
                short_repeat_horizon_slots=2.0,
                beam_freshness_decay_slots=64.0,
            ),
        )

        immediate = reward_model.evaluate(
            after_seven,
            action_seven,
            after_seven,
        )
        recent = reward_model.evaluate(
            after_eight,
            action_seven,
            after_nine,
        )
        expired = reward_model.evaluate(
            after_ten,
            action_seven,
            after_ten,
        )
        first_scan = reward_model.evaluate(
            initial,
            action_seven,
            after_seven,
        )

        np.testing.assert_allclose(first_scan.local_short_repeat_penalty, 0.0)
        np.testing.assert_allclose(
            immediate.local_immediate_repeat_penalty,
            -0.5,
        )
        np.testing.assert_allclose(
            recent.local_immediate_repeat_penalty,
            0.0,
        )
        self.assertTrue(np.all(immediate.total_by_agent < recent.total_by_agent))
        self.assertTrue(np.all(recent.local_short_repeat_penalty < 0.0))
        np.testing.assert_allclose(
            expired.local_short_repeat_penalty,
            0.0,
        )

    def test_team_detection_reward_is_shared_and_separately_reported(self):
        config = BlindSearchConfig(initial_target_count=1)
        environment = BlindSearchEnvironment(config)
        before, _ = environment.reset(seed=15)
        actions = np.zeros(19, dtype=np.int64)
        new_counts = np.zeros(19, dtype=np.float32)
        new_counts[:2] = (1.0, 3.0)
        after, _, _, _, _ = environment.step(
            actions,
            feedback=ScanFeedback(
                detection_count=new_counts,
                new_detection_count=new_counts,
                mean_measured_sinr_db=np.zeros(19, dtype=np.float32),
                max_measured_sinr_db=np.zeros(19, dtype=np.float32),
                iot_db=np.zeros(19, dtype=np.float32),
            ),
        )
        reward_model = ObservableRewardModel(
            environment.observation_layout,
            config.action_count,
            ObservableRewardConfig(
                new_detection_weight=0.0,
                team_new_detection_weight=1.9,
                weak_measurement_weight=0.0,
                iot_penalty_weight=0.0,
                short_repeat_penalty_weight=0.0,
                immediate_repeat_penalty_weight=0.0,
            ),
        )

        result = reward_model.evaluate(before, actions, after)

        expected = 1.9 * np.mean(1.0 - np.exp(-new_counts))
        np.testing.assert_allclose(result.team_new_detection, expected)
        np.testing.assert_allclose(result.total_by_agent, expected)

    def test_reward_profile_exposes_experimental_weights_and_assumptions(self):
        profile = load_observable_reward_profile(
            Path(__file__).resolve().parents[1]
            / "configs"
            / "blind_search"
            / "reward_observable_v1.json"
        )

        self.assertEqual(profile.profile_id, "observable-reward-v1")
        self.assertEqual(profile.status, "experimental-reference")
        self.assertGreater(profile.config.new_detection_weight, 0.0)
        self.assertGreater(
            profile.config.immediate_repeat_penalty_weight,
            profile.config.short_repeat_penalty_weight,
        )
        self.assertIn("weights", profile.assumptions)

    def test_recommended_v2_reduces_duplicate_and_easy_target_rewards(self):
        profile = load_observable_reward_profile(
            Path(__file__).resolve().parents[1]
            / "configs"
            / "blind_search"
            / "reward_observable_v2.json"
        )

        self.assertEqual(profile.profile_id, "observable-reward-v2")
        self.assertEqual(profile.config.team_new_detection_weight, 0.0)
        self.assertEqual(profile.config.weak_measurement_weight, 0.02)
        self.assertEqual(profile.config.short_repeat_penalty_weight, 0.03)
        self.assertEqual(
            profile.config.immediate_repeat_penalty_weight,
            0.20,
        )
        self.assertEqual(profile.config.short_repeat_horizon_slots, 8.0)
        self.assertEqual(profile.config.weak_sinr_floor_db, 5.0)
        self.assertEqual(profile.config.weak_sinr_saturation_db, 15.0)


if __name__ == "__main__":
    unittest.main()
