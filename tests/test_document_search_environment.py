"""文档式 19 站分组搜索环境的行为测试。"""

import sys
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))

from document_search_environment import (  # noqa: E402
    DocumentGroupFeedback,
    DocumentSearchConfig,
    DocumentSearchEnvironment,
    SuspiciousMeasurementBatch,
    shared_subslot_interference_penalties,
    smooth_subslot_interference_penalties,
)
from document_search_baselines import SequentialDocumentSearchPolicy  # noqa: E402
from document_search_physics import DocumentSearchSmokeFeedback  # noqa: E402


class DocumentSearchEnvironmentTests(unittest.TestCase):
    def test_shared_subslot_penalty_is_equal_and_preserves_team_scale(self):
        losses = np.array(
            [[0.0, 0.35, 0.70], [1.40, 0.0, 0.35], [999.0, 999.0, 999.0]],
            dtype=np.float32,
        )
        active = np.array([True, True, False])
        local = smooth_subslot_interference_penalties(
            losses, active, penalty_weight=0.02, scale_db=0.35
        )
        shared = shared_subslot_interference_penalties(
            losses, active, penalty_weight=0.02, scale_db=0.35
        )

        np.testing.assert_allclose(
            shared,
            np.repeat(shared[:, :1], shared.shape[1], axis=1),
            rtol=0.0,
            atol=1.0e-9,
        )
        np.testing.assert_allclose(shared[-1], 0.0, atol=0.0)
        np.testing.assert_allclose(
            shared.sum(axis=0),
            np.mean(local.sum(axis=0)),
            rtol=1.0e-6,
            atol=1.0e-8,
        )

    def test_shared_penalty_requires_smooth_penalty(self):
        with self.assertRaises(ValueError):
            DocumentSearchConfig(
                shared_subslot_interference_penalty_enabled=True
            )

    def test_half_shared_penalty_blends_team_and_victim_credit(self):
        losses = np.array([[0.0, 0.35], [0.7, 0.35]], dtype=np.float32)
        active = np.array([True, True])
        local = smooth_subslot_interference_penalties(
            losses, active, penalty_weight=0.02, scale_db=0.35
        )
        team = shared_subslot_interference_penalties(
            losses, active, penalty_weight=0.02, scale_db=0.35
        )
        mixed = shared_subslot_interference_penalties(
            losses,
            active,
            penalty_weight=0.02,
            scale_db=0.35,
            team_weight=0.5,
        )
        np.testing.assert_allclose(mixed, 0.5 * team + 0.5 * local)

    def test_smooth_subslot_penalty_is_masked_and_conservative(self):
        losses = np.array(
            [[0.0, 0.35], [0.35, 0.70], [0.70, 1.40], [999.0, 999.0]],
            dtype=np.float32,
        )
        penalties = smooth_subslot_interference_penalties(
            losses,
            np.array([True, True, True, False]),
            penalty_weight=0.02,
            scale_db=0.35,
        )
        expected = np.array(
            [[0.0, 0.5], [0.5, 2.0 / 3.0], [2.0 / 3.0, 0.8], [0.0, 0.0]],
            dtype=np.float32,
        ) * np.float32(0.02 / 3.0)
        np.testing.assert_allclose(penalties, expected, rtol=1.0e-6, atol=1.0e-8)

    def test_v4_associates_only_nearby_range_doppler_cells_before_beam_matching(self):
        """跨波束证据只有在测量单元邻近时才能形成联合方向后验。"""
        config = DocumentSearchConfig(
            initial_target_count=19,
            suspicious_observation_enabled=True,
            suspicious_measurement_observation_enabled=True,
            suspicious_measurement_top_k=4,
            suspicious_measurement_range_association_bins=1,
            suspicious_measurement_doppler_association_bins=1,
        )
        actions = np.tile(
            np.array([0, 2, 3, 6, 7, 10, 12, 16]),
            (config.num_base_stations, 1),
        )
        shape = (config.beams_per_group, config.num_base_stations)

        def run(second_cell):
            measurement_shape = shape + (config.suspicious_measurement_top_k,)
            range_bin = np.zeros(measurement_shape, dtype=np.int32)
            doppler_bin = np.zeros(measurement_shape, dtype=np.int32)
            score = np.zeros(measurement_shape, dtype=np.float32)
            valid = np.zeros(measurement_shape, dtype=bool)
            range_bin[0, 0, 0], doppler_bin[0, 0, 0] = (100, 16)
            range_bin[1, 0, 0], doppler_bin[1, 0, 0] = second_cell
            score[0, 0, 0], score[1, 0, 0] = (0.9, 0.5)
            valid[0, 0, 0] = valid[1, 0, 0] = True
            feedback = DocumentGroupFeedback(
                new_detection_count=np.zeros(shape, dtype=np.float32),
                detection_count=np.zeros(shape, dtype=np.float32),
                mean_measured_sinr_db=np.zeros(shape, dtype=np.float32),
                max_measured_sinr_db=np.zeros(shape, dtype=np.float32),
                iot_db=np.zeros(shape, dtype=np.float32),
                detected_target_ids=np.empty(0, dtype=np.int64),
                suspicious_signal_score=np.zeros(shape, dtype=np.float32),
                suspicious_measurements=SuspiciousMeasurementBatch(
                    range_bin=range_bin,
                    doppler_bin=doppler_bin,
                    score=score,
                    valid=valid,
                ),
            )
            environment = DocumentSearchEnvironment(config)
            environment.reset(seed=20260807)
            observations, _, _, _, info = environment.step(actions, feedback)
            posterior_slice = environment.observation_layout[
                "beam_suspicious_measurement_posterior"
            ]
            return (
                observations[0, posterior_slice],
                environment.action_masks()[0],
                info,
            )

        associated, available, associated_info = run((101, 17))
        separated, _, separated_info = run((120, 20))

        self.assertAlmostEqual(float(associated.sum()), 1.0, places=5)
        self.assertAlmostEqual(float(separated.sum()), 1.0, places=5)
        self.assertTrue(np.all(associated[~available] == 0.0))
        self.assertTrue(np.all(separated[~available] == 0.0))
        self.assertFalse(np.allclose(associated, separated))
        self.assertEqual(
            associated_info["group_valid_suspicious_measurement_count"], 2
        )
        self.assertEqual(
            separated_info["group_valid_suspicious_measurement_count"], 2
        )
        self.assertGreater(
            associated_info["group_max_suspicious_measurement_posterior"], 0.0
        )

    def test_fixed_1095_profile_uses_global_disk_and_static_gaussian_velocity_tags(self):
        config = DocumentSearchConfig.fixed_1095_debug()
        environment = DocumentSearchEnvironment(config)

        environment.reset(seed=20260807)
        state = environment.privileged_state()
        positions = state["target_positions_m"]
        velocities = state["target_velocities_mps"]

        self.assertEqual(config.initial_target_count, 1095)
        self.assertEqual(config.bandwidth_hz, 200e6)
        self.assertEqual(positions.shape, (1095, 3))
        radial_distance = np.linalg.norm(
            positions[:, :2] - environment.base_station_positions_m[0, :2],
            axis=1,
        )
        self.assertTrue(np.all(radial_distance <= 2400.0))
        self.assertTrue(np.all(radial_distance >= 0.0))
        self.assertTrue(np.all(positions[:, 2] == config.assumed_target_height_m))
        self.assertTrue(np.all(velocities[:, 2] == 0.0))
        self.assertTrue(np.all(np.linalg.norm(velocities[:, :2], axis=1) <= 20.0))

    def test_detection_candidates_include_every_covering_station(self):
        config = DocumentSearchConfig(
            initial_target_count=1,
            detection_mode="multi-station-fusion",
        )
        environment = DocumentSearchEnvironment(config)
        position = np.array([[-900.0, -1800.0, 125.0]])

        candidates = environment.detection_candidate_mask(position)
        responsible = environment.responsible_base_stations(position)

        self.assertEqual(candidates.shape, (1, 19))
        np.testing.assert_array_equal(
            np.flatnonzero(candidates[0]),
            np.array([7, 8, 18]),
        )
        self.assertTrue(candidates[0, responsible[0]])

    def test_fixed_1095_profile_limits_detection_to_300_1000_metres(self):
        config = DocumentSearchConfig.fixed_1095_debug()
        environment = DocumentSearchEnvironment(config)
        center = environment.base_station_positions_m[0]
        positions = np.array(
            [
                [center[0], center[1], 125.0],
                [center[0] + 900.0, center[1], 125.0],
                [center[0] + 1100.0, center[1], 125.0],
            ]
        )

        candidates = environment.detection_candidate_mask(positions)
        responsible = environment.responsible_base_stations(positions)

        self.assertFalse(candidates[0, 0])
        self.assertTrue(candidates[1, 0])
        self.assertFalse(candidates[2, 0])
        self.assertEqual(responsible[0], -1)
        self.assertEqual(responsible[1], 0)
        self.assertEqual(config.detection_range_min_m, 300.0)
        self.assertEqual(config.detection_range_max_m, 1000.0)
        self.assertEqual(config.assumed_responsibility_range_m, 1000.0)

    def test_one_cycle_scans_149_unique_beams_in_nineteen_groups(self):
        config = DocumentSearchConfig(initial_target_count=19)
        environment = DocumentSearchEnvironment(config)
        environment.reset(seed=20260807)

        for group_index in range(18):
            start = group_index * config.beams_per_group
            actions = np.tile(
                np.arange(start, start + config.beams_per_group),
                (config.num_base_stations, 1),
            )
            _, _, terminated, truncated, _ = environment.step(actions)
            self.assertFalse(terminated)
            self.assertFalse(truncated)

        masks = environment.action_masks()
        self.assertEqual(masks.shape, (19, 149))
        self.assertTrue(np.all(masks.sum(axis=1) == 5))

        final_actions = np.tile(
            np.array([144, 145, 146, 147, 148, -1, -1, -1]),
            (config.num_base_stations, 1),
        )
        _, _, terminated, truncated, info = environment.step(final_actions)

        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["search_cycle"], 1)
        self.assertEqual(info["group_in_cycle"], 0)
        self.assertEqual(info["elapsed_time_s"], 0.38)
        self.assertTrue(np.all(environment.action_masks()))

    def test_oracle_state_is_hidden_until_a_probability_detection_unlocks_it(self):
        config = DocumentSearchConfig(initial_target_count=1)
        environment = DocumentSearchEnvironment(config)
        observations, _ = environment.reset(
            seed=20260807,
            options={
                "target_positions_m": np.array([[500.0, 0.0, 125.0]]),
                "target_velocities_mps": np.array([[10.0, 0.0, 0.0]]),
            },
        )
        oracle_slice = environment.observation_layout[
            "oracle_predicted_beam_count"
        ]
        self.assertEqual(float(observations[:, oracle_slice].sum()), 0.0)

        actions = np.tile(np.arange(8), (config.num_base_stations, 1))
        shape = (config.beams_per_group, config.num_base_stations)
        feedback = DocumentGroupFeedback(
            new_detection_count=np.zeros(shape, dtype=np.float32),
            detection_count=np.zeros(shape, dtype=np.float32),
            mean_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            max_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            iot_db=np.zeros(shape, dtype=np.float32),
            detected_target_ids=np.array([0], dtype=np.int64),
        )
        observations, _, _, _, _ = environment.step(actions, feedback=feedback)

        oracle_counts = observations[:, oracle_slice]
        self.assertAlmostEqual(float(oracle_counts.sum()), 1.0 / 32.0)
        self.assertEqual(environment.unlocked_oracle_track_count, 1)

    def test_static_debug_keeps_positions_and_clears_oracle_at_cycle_boundary(self):
        config = DocumentSearchConfig(
            initial_target_count=1,
            static_target_positions=True,
            clear_oracle_tracks_each_cycle=True,
        )
        environment = DocumentSearchEnvironment(config)
        initial_position = np.array([[500.0, 0.0, 125.0]])
        environment.reset(
            seed=20260807,
            options={
                "target_positions_m": initial_position,
                "target_velocities_mps": np.array([[10.0, 0.0, 0.0]]),
            },
        )
        shape = (config.beams_per_group, config.num_base_stations)
        detected_feedback = DocumentGroupFeedback(
            new_detection_count=np.zeros(shape, dtype=np.float32),
            detection_count=np.zeros(shape, dtype=np.float32),
            mean_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            max_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            iot_db=np.zeros(shape, dtype=np.float32),
            detected_target_ids=np.array([0], dtype=np.int64),
        )

        for group_index in range(config.slots_per_window):
            start = group_index * config.beams_per_group
            remaining = np.arange(start, min(start + 8, config.action_count))
            row = np.full(config.beams_per_group, -1, dtype=np.int64)
            row[: len(remaining)] = remaining
            environment.step(
                np.tile(row, (config.num_base_stations, 1)),
                feedback=detected_feedback if group_index == 0 else None,
            )

        state = environment.privileged_state()
        np.testing.assert_array_equal(state["target_positions_m"], initial_position)
        np.testing.assert_array_equal(state["target_ids"], np.array([0]))
        self.assertEqual(environment.unlocked_oracle_track_count, 0)

    def test_static_debug_oracle_summary_does_not_extrapolate_velocity_tag(self):
        config = DocumentSearchConfig(
            initial_target_count=1,
            static_target_positions=True,
            clear_oracle_tracks_each_cycle=True,
        )
        environment = DocumentSearchEnvironment(config)
        environment.reset(
            seed=20260807,
            options={
                "target_positions_m": np.array([[500.0, 0.0, 125.0]]),
                "target_velocities_mps": np.array([[1.0e6, 0.0, 0.0]]),
            },
        )
        shape = (config.beams_per_group, config.num_base_stations)
        feedback = DocumentGroupFeedback(
            new_detection_count=np.zeros(shape, dtype=np.float32),
            detection_count=np.zeros(shape, dtype=np.float32),
            mean_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            max_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            iot_db=np.zeros(shape, dtype=np.float32),
            detected_target_ids=np.array([0], dtype=np.int64),
        )
        first_actions = np.tile(np.arange(8), (config.num_base_stations, 1))
        observations, _, _, _, _ = environment.step(first_actions, feedback)
        oracle_slice = environment.observation_layout[
            "oracle_predicted_beam_count"
        ]
        first_summary = observations[:, oracle_slice].copy()
        self.assertAlmostEqual(
            float(first_summary.sum()),
            1.0 / config.oracle_count_normalization,
        )

        second_actions = np.tile(np.arange(8, 16), (config.num_base_stations, 1))
        observations, _, _, _, _ = environment.step(second_actions)

        np.testing.assert_array_equal(
            observations[:, oracle_slice],
            first_summary,
        )

    def test_group_reward_uses_only_observable_new_detection_counts(self):
        config = DocumentSearchConfig(initial_target_count=19)
        environment = DocumentSearchEnvironment(config)
        environment.reset(seed=20260807)
        shape = (config.beams_per_group, config.num_base_stations)
        new_detections = np.zeros(shape, dtype=np.float32)
        new_detections[0, 0] = 2.0
        new_detections[3, 1] = 1.0
        feedback = DocumentGroupFeedback(
            new_detection_count=new_detections,
            detection_count=new_detections.copy(),
            mean_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            max_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            iot_db=np.zeros(shape, dtype=np.float32),
            detected_target_ids=np.empty(0, dtype=np.int64),
        )

        actions = np.tile(np.arange(8), (config.num_base_stations, 1))
        _, rewards, _, _, info = environment.step(actions, feedback=feedback)

        self.assertAlmostEqual(float(rewards[0]), 2.0 / 32.0)
        self.assertAlmostEqual(float(rewards[1]), 1.0 / 32.0)
        self.assertTrue(np.all(rewards[2:] == 0.0))
        subslot_rewards = info["subslot_rewards_by_agent"]
        self.assertEqual(subslot_rewards.shape, shape)
        self.assertAlmostEqual(float(subslot_rewards[0, 0]), 2.0 / 32.0)
        self.assertAlmostEqual(float(subslot_rewards[3, 1]), 1.0 / 32.0)
        np.testing.assert_allclose(
            subslot_rewards.sum(axis=0),
            rewards,
            rtol=1.0e-6,
            atol=1.0e-7,
        )

    def test_suspicious_signal_is_recorded_only_for_scanned_beams_without_changing_reward(self):
        config = DocumentSearchConfig(
            initial_target_count=19,
            suspicious_observation_enabled=True,
        )
        environment = DocumentSearchEnvironment(config)
        observations, _ = environment.reset(seed=20260807)
        suspicious_slice = environment.observation_layout[
            "beam_suspicious_signal_score"
        ]
        self.assertEqual(suspicious_slice.stop - suspicious_slice.start, 149)
        self.assertEqual(float(observations[:, suspicious_slice].sum()), 0.0)

        shape = (config.beams_per_group, config.num_base_stations)
        suspicious_score = np.zeros(shape, dtype=np.float32)
        suspicious_score[0, 0] = 0.75
        suspicious_score[3, 1] = 0.25
        new_detections = np.zeros(shape, dtype=np.float32)
        new_detections[0, 0] = 1.0
        feedback = DocumentGroupFeedback(
            new_detection_count=new_detections,
            detection_count=new_detections.copy(),
            mean_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            max_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            iot_db=np.zeros(shape, dtype=np.float32),
            detected_target_ids=np.empty(0, dtype=np.int64),
            suspicious_signal_score=suspicious_score,
        )
        actions = np.tile(np.arange(8), (config.num_base_stations, 1))

        observations, rewards, _, _, info = environment.step(actions, feedback)

        suspicious_memory = observations[:, suspicious_slice]
        self.assertAlmostEqual(float(suspicious_memory[0, 0]), 0.75)
        self.assertAlmostEqual(float(suspicious_memory[1, 3]), 0.25)
        self.assertEqual(int(np.count_nonzero(suspicious_memory)), 2)
        self.assertAlmostEqual(float(rewards[0]), 1.0 / 32.0)
        self.assertTrue(np.all(rewards[1:] == 0.0))
        self.assertAlmostEqual(
            float(info["group_mean_suspicious_signal_score"]),
            1.0 / (config.beams_per_group * config.num_base_stations),
        )

    def test_suspicious_signal_rejects_non_finite_or_out_of_range_scores(self):
        config = DocumentSearchConfig(
            initial_target_count=19,
            suspicious_observation_enabled=True,
        )
        environment = DocumentSearchEnvironment(config)
        environment.reset(seed=20260807)
        shape = (config.beams_per_group, config.num_base_stations)
        actions = np.tile(np.arange(8), (config.num_base_stations, 1))

        for invalid_value in (-0.01, 1.01, np.nan):
            suspicious_score = np.zeros(shape, dtype=np.float32)
            suspicious_score[0, 0] = invalid_value
            feedback = DocumentGroupFeedback(
                new_detection_count=np.zeros(shape, dtype=np.float32),
                detection_count=np.zeros(shape, dtype=np.float32),
                mean_measured_sinr_db=np.zeros(shape, dtype=np.float32),
                max_measured_sinr_db=np.zeros(shape, dtype=np.float32),
                iot_db=np.zeros(shape, dtype=np.float32),
                detected_target_ids=np.empty(0, dtype=np.int64),
                suspicious_signal_score=suspicious_score,
            )
            with self.subTest(invalid_value=invalid_value):
                with self.assertRaisesRegex(ValueError, "可疑信号分数"):
                    environment.step(actions, feedback)

    def test_suspicious_signal_guides_only_unscanned_dft_neighbours(self):
        config = DocumentSearchConfig(
            initial_target_count=19,
            suspicious_observation_enabled=True,
            suspicious_neighbor_observation_enabled=True,
            suspicious_neighbor_radius=1,
            suspicious_neighbor_decay=0.5,
        )
        environment = DocumentSearchEnvironment(config)
        environment.reset(seed=20260807)
        shape = (config.beams_per_group, config.num_base_stations)
        suspicious_score = np.zeros(shape, dtype=np.float32)
        suspicious_score[0, 0] = 0.75
        feedback = DocumentGroupFeedback(
            new_detection_count=np.zeros(shape, dtype=np.float32),
            detection_count=np.zeros(shape, dtype=np.float32),
            mean_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            max_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            iot_db=np.zeros(shape, dtype=np.float32),
            detected_target_ids=np.empty(0, dtype=np.int64),
            suspicious_signal_score=suspicious_score,
        )
        # 波束0和1在二维DFT网格上相邻；本组故意不扫描波束1。
        selected = np.array([0, 2, 3, 6, 7, 10, 12, 16])
        actions = np.tile(selected, (config.num_base_stations, 1))

        observations, rewards, _, _, info = environment.step(actions, feedback)

        raw_slice = environment.observation_layout[
            "beam_suspicious_signal_score"
        ]
        neighbour_slice = environment.observation_layout[
            "beam_suspicious_neighbor_score"
        ]
        self.assertAlmostEqual(float(observations[0, raw_slice][0]), 0.75)
        self.assertAlmostEqual(
            float(observations[0, neighbour_slice][1]),
            0.75 * config.suspicious_neighbor_decay,
        )
        self.assertEqual(float(observations[0, neighbour_slice][0]), 0.0)
        self.assertTrue(environment.action_masks()[0, 1])
        self.assertTrue(
            np.all(observations[:, neighbour_slice][~environment.action_masks()] == 0.0)
        )
        self.assertAlmostEqual(
            float(info["group_max_suspicious_neighbor_score"]),
            0.75 * config.suspicious_neighbor_decay,
        )
        self.assertTrue(np.all(rewards == 0.0))

    def test_suspicious_signal_projects_to_unscanned_main_coverage_beams(self):
        """弱响应应通过已知方向图指向未扫主覆盖波束，而不是要求回访。"""
        config = DocumentSearchConfig(
            initial_target_count=19,
            suspicious_observation_enabled=True,
            suspicious_coverage_observation_enabled=True,
        )
        environment = DocumentSearchEnvironment(config)
        environment.reset(seed=20260807)
        shape = (config.beams_per_group, config.num_base_stations)
        suspicious_score = np.zeros(shape, dtype=np.float32)
        suspicious_score[0, 0] = 0.75
        feedback = DocumentGroupFeedback(
            new_detection_count=np.zeros(shape, dtype=np.float32),
            detection_count=np.zeros(shape, dtype=np.float32),
            mean_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            max_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            iot_db=np.zeros(shape, dtype=np.float32),
            detected_target_ids=np.empty(0, dtype=np.int64),
            suspicious_signal_score=suspicious_score,
        )
        selected = np.array([0, 2, 3, 6, 7, 10, 12, 16])
        actions = np.tile(selected, (config.num_base_stations, 1))

        observations, rewards, _, _, _ = environment.step(actions, feedback)

        coverage_slice = environment.observation_layout[
            "beam_suspicious_coverage_score"
        ]
        coverage = observations[0, coverage_slice]
        available = environment.action_masks()[0]
        self.assertGreater(float(np.max(coverage[available])), 0.0)
        self.assertTrue(np.all(coverage[~available] == 0.0))
        self.assertTrue(available[int(np.argmax(coverage))])
        self.assertTrue(np.all(rewards == 0.0))

    def test_fixed_1095_reward_conserves_global_unique_target_credit(self):
        config = DocumentSearchConfig.fixed_1095_debug()
        environment = DocumentSearchEnvironment(config)
        environment.reset(seed=20260807)
        shape = (config.beams_per_group, config.num_base_stations)
        new_detections = np.zeros(shape, dtype=np.float32)
        new_detections[0, 3] = 0.5
        new_detections[0, 7] = 0.5
        feedback = DocumentGroupFeedback(
            new_detection_count=new_detections,
            detection_count=new_detections.copy(),
            mean_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            max_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            iot_db=np.zeros(shape, dtype=np.float32),
            detected_target_ids=np.empty(0, dtype=np.int64),
        )

        _, rewards, _, _, _ = environment.step(
            np.tile(np.arange(8), (config.num_base_stations, 1)),
            feedback=feedback,
        )

        self.assertAlmostEqual(float(rewards.sum()), 19.0 / 1095.0)
        self.assertAlmostEqual(float(rewards.mean()), 1.0 / 1095.0)

    def test_interference_penalty_reduces_only_the_affected_station_reward(self):
        config = DocumentSearchConfig(
            initial_target_count=19,
            interference_penalty_weight=0.03,
        )
        environment = DocumentSearchEnvironment(config)
        environment.reset(seed=20260807)
        shape = (config.beams_per_group, config.num_base_stations)
        new_detections = np.zeros(shape, dtype=np.float32)
        new_detections[0, 0] = 1.0
        inter_bs_pd_loss_tail = np.zeros(shape, dtype=np.float32)
        inter_bs_pd_loss_tail[:, 0] = 0.2
        feedback = DocumentGroupFeedback(
            new_detection_count=new_detections,
            detection_count=new_detections.copy(),
            mean_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            max_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            iot_db=np.zeros(shape, dtype=np.float32),
            detected_target_ids=np.empty(0, dtype=np.int64),
            inter_bs_pd_loss_tail=inter_bs_pd_loss_tail,
        )

        _, rewards, _, _, info = environment.step(
            np.tile(np.arange(8), (config.num_base_stations, 1)),
            feedback=feedback,
        )

        self.assertAlmostEqual(float(rewards[0]), 1.0 / 32.0 - 0.006)
        self.assertTrue(np.all(rewards[1:] == 0.0))
        self.assertAlmostEqual(
            float(info["group_mean_inter_bs_pd_loss_tail"]),
            0.2 / config.num_base_stations,
        )

    def test_two_interference_penalties_use_scene_calibrated_db_scales(self):
        config = DocumentSearchConfig(
            initial_target_count=19,
            interference_penalty_weight=0.05,
            other_target_interference_penalty_weight=0.05,
            inter_bs_interference_loss_scale_db=1.0,
            other_target_interference_loss_scale_db=0.02,
        )
        environment = DocumentSearchEnvironment(config)
        environment.reset(seed=20260824)
        shape = (config.beams_per_group, config.num_base_stations)
        zeros = np.zeros(shape, dtype=np.float32)
        inter_bs_loss = zeros.copy()
        other_target_loss = zeros.copy()
        combined_loss = zeros.copy()
        inter_bs_loss[:, 0] = 0.5
        other_target_loss[:, 0] = 0.01
        combined_loss[:, 0] = 0.51
        feedback = DocumentGroupFeedback(
            new_detection_count=zeros,
            detection_count=zeros,
            mean_measured_sinr_db=zeros,
            max_measured_sinr_db=zeros,
            iot_db=zeros,
            detected_target_ids=np.empty(0, dtype=np.int64),
            inter_bs_sinr_loss_tail_db=inter_bs_loss,
            other_target_sinr_loss_tail_db=other_target_loss,
            combined_interference_sinr_loss_tail_db=combined_loss,
        )

        _, rewards, _, _, info = environment.step(
            np.tile(np.arange(8), (config.num_base_stations, 1)),
            feedback=feedback,
        )

        self.assertAlmostEqual(float(rewards[0]), -0.05)
        self.assertTrue(np.all(rewards[1:] == 0.0))
        self.assertAlmostEqual(
            float(info["group_interference_avoidance_score"]),
            100.0 / (1.0 + 0.51 / config.num_base_stations),
            places=6,
        )
        np.testing.assert_allclose(
            info["subslot_rewards_by_agent"].sum(axis=0),
            rewards,
            rtol=1.0e-6,
            atol=1.0e-7,
        )

    def test_group_penalty_is_allocated_by_subslot_loss_without_changing_reward(self):
        config = DocumentSearchConfig(
            initial_target_count=19,
            interference_penalty_weight=0.1,
            inter_bs_interference_loss_scale_db=1.0,
        )
        environment = DocumentSearchEnvironment(config)
        environment.reset(seed=20260830)
        shape = (config.beams_per_group, config.num_base_stations)
        zeros = np.zeros(shape, dtype=np.float32)
        losses = zeros.copy()
        losses[0, 0] = 0.1
        losses[1, 0] = 0.3
        feedback = DocumentGroupFeedback(
            new_detection_count=zeros,
            detection_count=zeros,
            mean_measured_sinr_db=zeros,
            max_measured_sinr_db=zeros,
            iot_db=zeros,
            detected_target_ids=np.empty(0, dtype=np.int64),
            inter_bs_sinr_loss_tail_db=losses,
        )

        _, rewards, _, _, info = environment.step(
            np.tile(np.arange(8), (config.num_base_stations, 1)),
            feedback=feedback,
        )

        expected_group_penalty = 0.1 * ((0.1 + 0.3) / 8.0)
        subslot_penalties = info["subslot_inter_bs_penalties_by_agent"]
        self.assertAlmostEqual(float(rewards[0]), -expected_group_penalty)
        self.assertAlmostEqual(
            float(subslot_penalties[0, 0]),
            expected_group_penalty * 0.25,
        )
        self.assertAlmostEqual(
            float(subslot_penalties[1, 0]),
            expected_group_penalty * 0.75,
        )
        self.assertTrue(np.all(subslot_penalties[2:, 0] == 0.0))
        np.testing.assert_allclose(
            info["subslot_rewards_by_agent"].sum(axis=0),
            rewards,
            rtol=1.0e-6,
            atol=1.0e-7,
        )

    def test_penalty_fallback_ignores_silent_subslots(self):
        penalties = np.array([0.5], dtype=np.float32)
        signal = np.zeros((8, 1), dtype=np.float32)
        active = np.array(
            [True, True, True, True, True, False, False, False]
        )

        allocated = (
            DocumentSearchEnvironment._allocate_group_penalty_to_subslots(
                penalties,
                signal,
                active,
            )
        )

        np.testing.assert_allclose(allocated[:5, 0], 0.1)
        self.assertTrue(np.all(allocated[5:, 0] == 0.0))
        self.assertAlmostEqual(float(allocated[:, 0].sum()), 0.5)

    def test_sequential_smoke_baseline_discovers_every_responsible_target(self):
        config = DocumentSearchConfig(initial_target_count=19)
        environment = DocumentSearchEnvironment(
            config,
            feedback_provider=DocumentSearchSmokeFeedback(config),
        )
        policy = SequentialDocumentSearchPolicy(config.beams_per_group)
        environment.reset(seed=20260807)
        total_new_detections = 0.0

        for _ in range(config.slots_per_window):
            actions = policy.act_group(environment.action_masks())
            _, rewards, _, _, _ = environment.step(actions)
            total_new_detections += float(rewards.sum()) * 32.0

        self.assertEqual(total_new_detections, 19.0)
        self.assertEqual(environment.unlocked_oracle_track_count, 19)

    def test_multi_station_smoke_detection_fuses_duplicates_once(self):
        config = DocumentSearchConfig(
            initial_target_count=1,
            detection_mode="multi-station-fusion",
        )
        environment = DocumentSearchEnvironment(
            config,
            feedback_provider=DocumentSearchSmokeFeedback(config),
        )
        observations, _ = environment.reset(
            seed=20260807,
            options={
                "target_positions_m": np.array([[-900.0, -1800.0, 125.0]]),
                "target_velocities_mps": np.zeros((1, 3)),
            },
        )
        policy = SequentialDocumentSearchPolicy(config.beams_per_group)
        total_credit = 0.0

        for _ in range(config.slots_per_window):
            actions = policy.act_group(environment.action_masks())
            observations, rewards, _, _, _ = environment.step(actions)
            total_credit += float(rewards.sum()) * 32.0

        detection_slice = environment.observation_layout[
            "beam_detection_count"
        ]
        self.assertEqual(total_credit, 1.0)
        self.assertEqual(float(observations[:, detection_slice].sum()), 3.0)
        self.assertEqual(environment.unlocked_oracle_track_count, 1)

    def test_preserved_moving_target_keeps_identity_outside_coverage(self):
        config = DocumentSearchConfig(
            initial_target_count=1,
            static_target_positions=False,
            preserve_moving_targets_outside_surveillance=True,
            detection_range_min_m=300.0,
            detection_range_max_m=1000.0,
        )
        environment = DocumentSearchEnvironment(config)
        initial_position = np.array([[10000.0, 10000.0, 125.0]])
        velocity = np.array([[4.0, -2.0, 0.0]])
        environment.reset(
            seed=20260901,
            options={
                "target_positions_m": initial_position,
                "target_velocities_mps": velocity,
            },
        )
        before = environment.privileged_state()

        environment.step(
            np.tile(
                np.arange(config.beams_per_group),
                (config.num_base_stations, 1),
            )
        )
        after = environment.privileged_state()

        np.testing.assert_array_equal(after["target_ids"], before["target_ids"])
        np.testing.assert_allclose(
            after["target_positions_m"],
            initial_position + velocity * config.slot_duration_s,
        )
        np.testing.assert_allclose(after["target_velocities_mps"], velocity)

    def test_inter_cycle_tracking_interval_moves_targets_without_an_action_step(self):
        config = DocumentSearchConfig(
            initial_target_count=1,
            slots_per_window=1,
            windows_per_scene=2,
            static_target_positions=False,
            preserve_moving_targets_outside_surveillance=True,
            inter_cycle_tracking_interval_s=0.020,
        )
        environment = DocumentSearchEnvironment(config)
        initial_position = np.array([[500.0, 0.0, 125.0]])
        velocity = np.array([[10.0, 0.0, 0.0]])
        environment.reset(
            seed=20260902,
            options={
                "target_positions_m": initial_position,
                "target_velocities_mps": velocity,
            },
        )

        _, _, _, _, info = environment.step(
            np.tile(
                np.arange(config.beams_per_group),
                (config.num_base_stations, 1),
            )
        )
        after = environment.privileged_state()

        np.testing.assert_allclose(
            after["target_positions_m"],
            initial_position
            + velocity
            * (config.slot_duration_s + config.inter_cycle_tracking_interval_s),
        )
        self.assertAlmostEqual(info["decision_elapsed_time_s"], 0.020)
        self.assertAlmostEqual(info["elapsed_time_s"], 0.040)
        self.assertAlmostEqual(config.search_cycle_duration_s, 0.020)
        self.assertAlmostEqual(config.cycle_duration_s, 0.040)

    def test_unlocked_moving_track_survives_cycle_and_includes_tracking_gap(self):
        config = DocumentSearchConfig(
            initial_target_count=1,
            slots_per_window=1,
            windows_per_scene=2,
            static_target_positions=False,
            preserve_moving_targets_outside_surveillance=True,
            inter_cycle_tracking_interval_s=0.020,
            clear_oracle_tracks_each_cycle=False,
            oracle_count_normalization=1.0,
        )
        environment = DocumentSearchEnvironment(config)
        environment.reset(
            seed=20260903,
            options={
                "target_positions_m": np.array([[500.0, 0.0, 125.0]]),
                "target_velocities_mps": np.array([[10.0, 0.0, 0.0]]),
            },
        )
        shape = (config.beams_per_group, config.num_base_stations)
        feedback = DocumentGroupFeedback(
            new_detection_count=np.zeros(shape, dtype=np.float32),
            detection_count=np.zeros(shape, dtype=np.float32),
            mean_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            max_measured_sinr_db=np.zeros(shape, dtype=np.float32),
            iot_db=np.zeros(shape, dtype=np.float32),
            detected_target_ids=np.array([0], dtype=np.int64),
        )

        observations, _, _, truncated, _ = environment.step(
            np.tile(
                np.arange(config.beams_per_group),
                (config.num_base_stations, 1),
            ),
            feedback=feedback,
        )

        oracle_slice = environment.observation_layout[
            "oracle_predicted_beam_count"
        ]
        self.assertTrue(truncated)
        self.assertEqual(environment.unlocked_oracle_track_count, 1)
        self.assertAlmostEqual(float(observations[:, oracle_slice].sum()), 1.0)


if __name__ == "__main__":
    unittest.main()
