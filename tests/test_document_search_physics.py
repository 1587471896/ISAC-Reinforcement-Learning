"""文档式分组搜索与现有 Python 物理模型的集成测试。"""

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))

from blind_search_physics import (  # noqa: E402
    PhysicalBeamPattern,
    RangeDopplerInterferenceModel,
    RangeDopplerLinkParameters,
    RangeDopplerParameters,
    SceneHardwareImpairments,
    WienerPhaseNoise,
)
from blind_search_physical_profiles import load_physical_profile  # noqa: E402
from document_search_environment import (  # noqa: E402
    DocumentSearchConfig,
    DocumentSearchEnvironment,
)
from document_search_physics import (  # noqa: E402
    DocumentSearchPairDiagnostics,
    DocumentSearchPhysicalFeedback,
    allocate_fused_new_detection_credit,
    interference_sinr_loss_db,
    normalized_weak_cell_score,
    summarize_inter_bs_loss,
    summarize_group_diagnostics,
)


PATTERN_PATH = (
    ROOT
    / "Main_20260727_range_only_20MHz_reference_package"
    / "codebook_generation"
    / "单天线方向图原始数据.xlsx"
)


class DocumentSearchPhysicsTests(unittest.TestCase):
    def test_full_multipath_profile_adds_diffuse_inter_bs_energy(self):
        config = DocumentSearchConfig.fixed_1095_debug()
        old_profile = load_physical_profile(
            ROOT
            / "configs"
            / "document_search"
            / "reference_200mhz_v17_static_1095_v1.json",
            config,
        )
        full_profile = load_physical_profile(
            ROOT
            / "configs"
            / "document_search"
            / "reference_200mhz_v17_static_1095_full_multipath_v2.json",
            config,
        )
        self.assertIsNone(old_profile.link_parameters.diffuse_multipath)
        self.assertIsNotNone(full_profile.link_parameters.diffuse_multipath)

        hardware = SceneHardwareImpairments.sample(config, seed=123)
        old_model = RangeDopplerInterferenceModel(
            config, PATTERN_PATH, old_profile.link_parameters, hardware
        )
        full_model = RangeDopplerInterferenceModel(
            config, PATTERN_PATH, full_profile.link_parameters, hardware
        )
        wiener_slot = WienerPhaseNoise(config, 256, seed=456).advance_slot()
        base_stations = torch.as_tensor(
            DocumentSearchEnvironment(config).base_station_positions_m[:2],
            dtype=torch.float32,
        )
        inputs = dict(
            target_positions_m=torch.tensor([[500.0, 0.0, 125.0]]),
            target_velocities_mps=torch.zeros((1, 3)),
            base_station_positions_m=base_stations,
            responsible_base_stations=torch.tensor([0]),
            actions=torch.tensor([74, 74]),
            wiener_slot=wiener_slot,
        )
        old_result = old_model.evaluate(**inputs)
        full_result = full_model.evaluate(**inputs)

        self.assertGreater(
            float(full_result.direct_interference_power_w[0]),
            float(old_result.direct_interference_power_w[0]),
        )
        self.assertTrue(torch.isfinite(full_result.sinr_linear).all())

    def test_interference_loss_separates_inter_bs_and_other_target_reflections(self):
        losses = interference_sinr_loss_db(
            self_interference_power_w=torch.tensor([1.0]),
            direct_interference_power_w=torch.tensor([1.5]),
            bistatic_interference_power_w=torch.tensor([0.5]),
            phase_noise_interference_power_w=torch.tensor([0.0]),
            thermal_noise_power_w=torch.tensor([1.0]),
        )

        self.assertAlmostEqual(float(losses["inter_bs"].item()), 10.0 * np.log10(2.0), places=5)
        self.assertAlmostEqual(float(losses["other_target"].item()), 10.0 * np.log10(4.0 / 3.0), places=5)
        self.assertAlmostEqual(float(losses["combined"].item()), 10.0 * np.log10(4.0), places=5)

    def test_v4_measurement_strength_is_detector_cell_energy_margin(self):
        suspicious_threshold = 10.0
        detection_threshold = 20.0
        energy = torch.tensor([9.0, 10.0, 15.0, 20.0, 21.0])

        score = normalized_weak_cell_score(
            energy,
            suspicious_threshold=suspicious_threshold,
            detection_threshold=detection_threshold,
        )

        torch.testing.assert_close(
            score,
            torch.tensor([0.0, 0.0, 0.5, 0.0, 0.0]),
        )

    def test_v4_quantizes_target_weak_peak_into_measured_range_doppler_cell(self):
        """目标理论单元只能经过测量噪声和量化后进入Top-K。"""
        config = DocumentSearchConfig(
            initial_target_count=1,
            static_target_positions=True,
            suspicious_observation_enabled=True,
            suspicious_measurement_observation_enabled=True,
            suspicious_false_alarm_probability=0.9,
            suspicious_background_cell_count=1,
            suspicious_measurement_top_k=4,
            suspicious_measurement_range_noise_std_bins=0.0,
            suspicious_measurement_doppler_noise_std_bins=0.0,
        )
        parameters = RangeDopplerLinkParameters(
            transmit_power_w=1.0e-20,
            radar_cross_section_m2=0.01,
            noise_power_w=1.0,
            range_doppler=RangeDopplerParameters(
                chirp_duration_s=2.0e-6,
                fast_time_samples=64,
            ),
            self_path_extra_loss=1.0,
            direct_path_extra_loss=1.0,
            bistatic_path_extra_loss=1.0,
            iot_floor_db=-200.0,
        )
        provider = DocumentSearchPhysicalFeedback(
            config=config,
            pattern_path=PATTERN_PATH,
            parameters=parameters,
            device="cpu",
        )
        provider.reset_scene(20260807)
        environment = DocumentSearchEnvironment(config)
        base_stations = environment.base_station_positions_m
        target_position = np.array([[500.0, 0.0, 125.0]])
        candidates = np.zeros((1, 19), dtype=bool)
        candidates[0, 0] = True
        measurements = provider.measure_group(
            target_ids=np.array([42], dtype=np.int64),
            target_positions_m=target_position,
            target_velocities_mps=np.zeros((1, 3), dtype=np.float64),
            base_station_positions_m=base_stations,
            responsible_base_stations=np.array([0], dtype=np.int64),
            detection_candidate_mask=candidates,
            detection_mode="multi-station-fusion",
            actions=np.tile(np.arange(8), (19, 1)),
            cycle_index=0,
        ).suspicious_measurements

        range_resolution_m = config.speed_of_light_mps / (2.0 * config.bandwidth_hz)
        expected_range_bin = int(
            np.rint(np.linalg.norm(target_position[0] - base_stations[0]) / range_resolution_m)
        )
        expected_doppler_bin = config.coherent_pulses // 2
        station_zero_valid = measurements.valid[:, 0]
        observed_cells = set(
            zip(
                measurements.range_bin[:, 0][station_zero_valid].tolist(),
                measurements.doppler_bin[:, 0][station_zero_valid].tolist(),
            )
        )
        self.assertIn((expected_range_bin, expected_doppler_bin), observed_cells)

    def test_v4_emits_top_k_quantized_background_measurements_without_target_ids(self):
        """噪声假峰必须与目标峰共用公开测量格式，且不能携带仿真身份。"""
        config = DocumentSearchConfig(
            initial_target_count=0,
            static_target_positions=True,
            suspicious_observation_enabled=True,
            suspicious_measurement_observation_enabled=True,
            suspicious_false_alarm_probability=0.9,
            suspicious_background_cell_count=16,
            suspicious_measurement_top_k=4,
        )
        parameters = RangeDopplerLinkParameters(
            transmit_power_w=1.0e4,
            radar_cross_section_m2=0.01,
            noise_power_w=1.0e-15,
            range_doppler=RangeDopplerParameters(
                chirp_duration_s=2.0e-6,
                fast_time_samples=64,
            ),
            self_path_extra_loss=1.0,
            direct_path_extra_loss=1.0,
            bistatic_path_extra_loss=1.0,
            iot_floor_db=-200.0,
        )
        provider = DocumentSearchPhysicalFeedback(
            config=config,
            pattern_path=PATTERN_PATH,
            parameters=parameters,
            device="cpu",
        )
        provider.reset_scene(20260807)
        environment = DocumentSearchEnvironment(config)
        base_stations = environment.base_station_positions_m
        measurements = provider.measure_group(
            target_ids=np.empty(0, dtype=np.int64),
            target_positions_m=np.empty((0, 3), dtype=np.float64),
            target_velocities_mps=np.empty((0, 3), dtype=np.float64),
            base_station_positions_m=base_stations,
            responsible_base_stations=np.empty(0, dtype=np.int64),
            detection_candidate_mask=np.empty((0, 19), dtype=bool),
            detection_mode="multi-station-fusion",
            actions=np.tile(np.arange(8), (19, 1)),
            cycle_index=0,
        ).suspicious_measurements

        self.assertIsNotNone(measurements)
        expected_shape = (8, 19, config.suspicious_measurement_top_k)
        self.assertEqual(measurements.range_bin.shape, expected_shape)
        self.assertEqual(measurements.doppler_bin.shape, expected_shape)
        self.assertEqual(measurements.score.shape, expected_shape)
        self.assertEqual(measurements.valid.shape, expected_shape)
        self.assertFalse(hasattr(measurements, "target_ids"))
        self.assertTrue(np.issubdtype(measurements.range_bin.dtype, np.integer))
        self.assertTrue(np.issubdtype(measurements.doppler_bin.dtype, np.integer))
        self.assertTrue(np.any(measurements.valid))
        self.assertTrue(np.all(measurements.score[measurements.valid] > 0.0))
        self.assertTrue(np.all(measurements.score[measurements.valid] <= 1.0))

    def test_v4_measurement_observation_preserves_existing_feedback_and_rng(self):
        """v4必须使用独立随机流，不能扰动正式检测或v1原始弱峰。"""
        parameters = RangeDopplerLinkParameters(
            transmit_power_w=1.0e4,
            radar_cross_section_m2=0.01,
            noise_power_w=1.0e-15,
            range_doppler=RangeDopplerParameters(
                chirp_duration_s=2.0e-6,
                fast_time_samples=64,
            ),
            self_path_extra_loss=1.0,
            direct_path_extra_loss=1.0,
            bistatic_path_extra_loss=1.0,
            iot_floor_db=-200.0,
        )

        def run(v4_enabled):
            config = DocumentSearchConfig(
                initial_target_count=1,
                static_target_positions=True,
                suspicious_observation_enabled=True,
                suspicious_measurement_observation_enabled=v4_enabled,
                suspicious_false_alarm_probability=0.9,
                suspicious_background_cell_count=4,
                suspicious_measurement_top_k=4,
            )
            feedback = DocumentSearchPhysicalFeedback(
                config=config,
                pattern_path=PATTERN_PATH,
                parameters=parameters,
                device="cpu",
            )
            environment = DocumentSearchEnvironment(config, feedback)
            environment.reset(
                seed=20260807,
                options={
                    "target_positions_m": np.array([[500.0, 0.0, 125.0]]),
                    "target_velocities_mps": np.zeros((1, 3)),
                },
            )
            return environment, environment.step(np.tile(np.arange(8), (19, 1)))

        v1_environment, v1 = run(False)
        v4_environment, v4 = run(True)
        v1_observations, v1_rewards, _, _, v1_info = v1
        v4_observations, v4_rewards, _, _, v4_info = v4

        np.testing.assert_array_equal(
            v4_observations[:, : v1_observations.shape[1]],
            v1_observations,
        )
        np.testing.assert_array_equal(v4_rewards, v1_rewards)
        self.assertEqual(
            v4_info["group_raw_detection_count"],
            v1_info["group_raw_detection_count"],
        )
        posterior_slice = v4_environment.observation_layout[
            "beam_suspicious_measurement_posterior"
        ]
        self.assertEqual(posterior_slice.stop - posterior_slice.start, 149)
        self.assertNotIn(
            "beam_suspicious_measurement_posterior",
            v1_environment.observation_layout,
        )

    def test_suspicious_observation_adds_weak_peaks_without_changing_detection(self):
        parameters = RangeDopplerLinkParameters(
            transmit_power_w=1.0e4,
            radar_cross_section_m2=0.01,
            noise_power_w=1.0e-15,
            range_doppler=RangeDopplerParameters(
                chirp_duration_s=2.0e-6,
                fast_time_samples=64,
            ),
            self_path_extra_loss=1.0,
            direct_path_extra_loss=1.0,
            bistatic_path_extra_loss=1.0,
            iot_floor_db=-200.0,
        )

        def run(enabled):
            config = DocumentSearchConfig(
                initial_target_count=1,
                static_target_positions=True,
                suspicious_observation_enabled=enabled,
                suspicious_coverage_observation_enabled=enabled,
                suspicious_false_alarm_probability=0.9,
                suspicious_background_cell_count=4,
            )
            feedback = DocumentSearchPhysicalFeedback(
                config=config,
                pattern_path=PATTERN_PATH,
                parameters=parameters,
                device="cpu",
            )
            environment = DocumentSearchEnvironment(config, feedback)
            environment.reset(
                seed=20260807,
                options={
                    "target_positions_m": np.array([[500.0, 0.0, 125.0]]),
                    "target_velocities_mps": np.zeros((1, 3)),
                },
            )
            return environment, environment.step(np.tile(np.arange(8), (19, 1)))

        baseline_environment, baseline = run(False)
        suspicious_environment, suspicious = run(True)

        baseline_observations, baseline_rewards, _, _, baseline_info = baseline
        suspicious_observations, suspicious_rewards, _, _, suspicious_info = suspicious
        np.testing.assert_array_equal(
            suspicious_observations[:, : baseline_observations.shape[1]],
            baseline_observations,
        )
        np.testing.assert_array_equal(suspicious_rewards, baseline_rewards)
        self.assertEqual(
            suspicious_info["group_raw_detection_count"],
            baseline_info["group_raw_detection_count"],
        )
        score_slice = suspicious_environment.observation_layout[
            "beam_suspicious_signal_score"
        ]
        scores = suspicious_observations[:, score_slice]
        self.assertTrue(np.all((scores >= 0.0) & (scores <= 1.0)))
        self.assertGreater(float(scores.sum()), 0.0)
        self.assertEqual(
            int(np.count_nonzero(scores[:, 8:])),
            0,
        )
        coverage_slice = suspicious_environment.observation_layout[
            "beam_suspicious_coverage_score"
        ]
        coverage = suspicious_observations[:, coverage_slice]
        self.assertGreater(float(coverage[:, 8:].sum()), 0.0)
        self.assertEqual(float(coverage[:, :8].sum()), 0.0)
        self.assertNotIn(
            "beam_suspicious_signal_score",
            baseline_environment.observation_layout,
        )

    def test_inter_bs_stress_gain_increases_observable_pd_loss(self):
        parameters = RangeDopplerLinkParameters(
            transmit_power_w=1.0e4,
            radar_cross_section_m2=0.01,
            noise_power_w=1.0e-15,
            range_doppler=RangeDopplerParameters(
                chirp_duration_s=2.0e-6,
                fast_time_samples=64,
            ),
            self_path_extra_loss=1.0,
            direct_path_extra_loss=1.0,
            bistatic_path_extra_loss=1.0,
            iot_floor_db=-200.0,
        )

        def measure(gain_db):
            config = DocumentSearchConfig(
                initial_target_count=1,
                static_target_positions=True,
                detection_mode="multi-station-fusion",
                interference_penalty_weight=0.1,
                inter_bs_interference_gain_db=gain_db,
            )
            feedback = DocumentSearchPhysicalFeedback(
                config=config,
                pattern_path=PATTERN_PATH,
                parameters=parameters,
                device="cpu",
            )
            environment = DocumentSearchEnvironment(config, feedback)
            environment.reset(
                seed=20260807,
                options={
                    "target_positions_m": np.array(
                        [[-900.0, -1800.0, 125.0]]
                    ),
                    "target_velocities_mps": np.zeros((1, 3)),
                },
            )
            _, _, _, _, info = environment.step(
                np.tile(np.arange(8), (19, 1))
            )
            return info["group_mean_inter_bs_pd_loss_tail"]

        baseline_loss = measure(0.0)
        stressed_loss = measure(6.0)

        self.assertGreater(baseline_loss, 0.0)
        self.assertGreater(stressed_loss, baseline_loss)

    def test_interference_reward_uses_pd_loss_without_changing_detections(self):
        parameters = RangeDopplerLinkParameters(
            transmit_power_w=1.0e4,
            radar_cross_section_m2=0.01,
            noise_power_w=1.0e-15,
            range_doppler=RangeDopplerParameters(
                chirp_duration_s=2.0e-6,
                fast_time_samples=64,
            ),
            self_path_extra_loss=1.0,
            direct_path_extra_loss=1.0,
            bistatic_path_extra_loss=1.0,
            iot_floor_db=-200.0,
        )

        def run(weight):
            config = DocumentSearchConfig(
                initial_target_count=1,
                static_target_positions=True,
                detection_mode="multi-station-fusion",
                interference_penalty_weight=weight,
            )
            feedback = DocumentSearchPhysicalFeedback(
                config=config,
                pattern_path=PATTERN_PATH,
                parameters=parameters,
                device="cpu",
            )
            environment = DocumentSearchEnvironment(config, feedback)
            environment.reset(
                seed=20260807,
                options={
                    "target_positions_m": np.array(
                        [[-900.0, -1800.0, 125.0]]
                    ),
                    "target_velocities_mps": np.zeros((1, 3)),
                },
            )
            observations, rewards, _, _, info = environment.step(
                np.tile(np.arange(8), (19, 1))
            )
            return observations, rewards, info

        baseline_observations, baseline_rewards, baseline_info = run(0.0)
        penalized_observations, penalized_rewards, penalized_info = run(0.1)

        np.testing.assert_array_equal(
            baseline_observations, penalized_observations
        )
        self.assertEqual(
            baseline_info["group_raw_detection_count"],
            penalized_info["group_raw_detection_count"],
        )
        self.assertGreater(
            penalized_info["group_max_inter_bs_pd_loss_tail"], 0.0
        )
        self.assertTrue(np.all(penalized_rewards <= baseline_rewards))
        self.assertTrue(np.any(penalized_rewards < baseline_rewards))

    def test_candidate_station_batch_preserves_seeded_feedback(self):
        config = DocumentSearchConfig(
            initial_target_count=1,
            static_target_positions=True,
            detection_mode="multi-station-fusion",
        )
        parameters = RangeDopplerLinkParameters(
            transmit_power_w=1.0e4,
            radar_cross_section_m2=0.01,
            noise_power_w=1.0e-15,
            range_doppler=RangeDopplerParameters(
                chirp_duration_s=config.pulse_width_s,
                fast_time_samples=64,
            ),
            self_path_extra_loss=1.0,
            direct_path_extra_loss=1.0,
            bistatic_path_extra_loss=1.0,
            iot_floor_db=-200.0,
        )

        def run(batch_candidate_stations):
            feedback = DocumentSearchPhysicalFeedback(
                config=config,
                pattern_path=PATTERN_PATH,
                parameters=parameters,
                device="cpu",
                batch_candidate_stations=batch_candidate_stations,
            )
            environment = DocumentSearchEnvironment(
                config, feedback_provider=feedback
            )
            environment.reset(
                seed=20260807,
                options={
                    "target_positions_m": np.array(
                        [[-900.0, -1800.0, 125.0]]
                    ),
                    "target_velocities_mps": np.zeros((1, 3)),
                },
            )
            observations, rewards, _, _, info = environment.step(
                np.tile(np.arange(8), (19, 1))
            )
            return feedback, observations, rewards, info

        batched, batched_observations, batched_rewards, batched_info = run(True)
        ranked, ranked_observations, ranked_rewards, ranked_info = run(False)

        np.testing.assert_array_equal(batched_observations, ranked_observations)
        np.testing.assert_array_equal(batched_rewards, ranked_rewards)
        self.assertEqual(
            batched_info["group_raw_detection_count"],
            ranked_info["group_raw_detection_count"],
        )
        self.assertEqual(
            batched_info["group_duplicate_detection_count"],
            ranked_info["group_duplicate_detection_count"],
        )
        batched_audit = batched.privileged_evaluation_record()
        ranked_audit = ranked.privileged_evaluation_record()
        np.testing.assert_array_equal(
            batched_audit.target_ids, ranked_audit.target_ids
        )
        np.testing.assert_array_equal(
            batched_audit.responsible_base_stations,
            ranked_audit.responsible_base_stations,
        )
        np.testing.assert_array_equal(
            batched_audit.detected, ranked_audit.detected
        )
        np.testing.assert_allclose(batched_audit.sinr_db, ranked_audit.sinr_db)

    def test_deferred_gpu_result_transfer_preserves_seeded_feedback(self):
        config = DocumentSearchConfig(
            initial_target_count=1,
            static_target_positions=True,
            detection_mode="multi-station-fusion",
        )
        parameters = RangeDopplerLinkParameters(
            transmit_power_w=1.0e4,
            radar_cross_section_m2=0.01,
            noise_power_w=1.0e-15,
            range_doppler=RangeDopplerParameters(
                chirp_duration_s=config.pulse_width_s,
                fast_time_samples=64,
            ),
            self_path_extra_loss=1.0,
            direct_path_extra_loss=1.0,
            bistatic_path_extra_loss=1.0,
            iot_floor_db=-200.0,
        )

        def run(defer_result_transfer):
            feedback = DocumentSearchPhysicalFeedback(
                config=config,
                pattern_path=PATTERN_PATH,
                parameters=parameters,
                device="cpu",
                defer_result_transfer=defer_result_transfer,
            )
            environment = DocumentSearchEnvironment(
                config, feedback_provider=feedback
            )
            environment.reset(
                seed=20260807,
                options={
                    "target_positions_m": np.array(
                        [[-900.0, -1800.0, 125.0]]
                    ),
                    "target_velocities_mps": np.zeros((1, 3)),
                },
            )
            observations, rewards, _, _, info = environment.step(
                np.tile(np.arange(8), (19, 1))
            )
            return feedback, observations, rewards, info

        deferred, deferred_observations, deferred_rewards, deferred_info = run(
            True
        )
        immediate, immediate_observations, immediate_rewards, immediate_info = run(
            False
        )

        np.testing.assert_array_equal(
            deferred_observations, immediate_observations
        )
        np.testing.assert_array_equal(deferred_rewards, immediate_rewards)
        self.assertEqual(
            deferred_info["group_raw_detection_count"],
            immediate_info["group_raw_detection_count"],
        )
        self.assertEqual(
            deferred_info["group_duplicate_detection_count"],
            immediate_info["group_duplicate_detection_count"],
        )
        deferred_audit = deferred.privileged_evaluation_record()
        immediate_audit = immediate.privileged_evaluation_record()
        np.testing.assert_array_equal(
            deferred_audit.target_ids, immediate_audit.target_ids
        )
        np.testing.assert_array_equal(
            deferred_audit.responsible_base_stations,
            immediate_audit.responsible_base_stations,
        )
        np.testing.assert_array_equal(
            deferred_audit.detected, immediate_audit.detected
        )
        np.testing.assert_allclose(
            deferred_audit.sinr_db, immediate_audit.sinr_db
        )

    def test_static_geometry_cache_preserves_seeded_physical_feedback(self):
        config = DocumentSearchConfig(
            initial_target_count=1,
            static_target_positions=True,
            detection_mode="multi-station-fusion",
        )
        parameters = RangeDopplerLinkParameters(
            transmit_power_w=1.0e4,
            radar_cross_section_m2=0.01,
            noise_power_w=1.0e-15,
            range_doppler=RangeDopplerParameters(
                chirp_duration_s=config.pulse_width_s,
                fast_time_samples=64,
            ),
            self_path_extra_loss=1.0,
            direct_path_extra_loss=1.0,
            bistatic_path_extra_loss=1.0,
            iot_floor_db=-200.0,
        )

        def run(cache_static_geometry):
            feedback = DocumentSearchPhysicalFeedback(
                config=config,
                pattern_path=PATTERN_PATH,
                parameters=parameters,
                device="cpu",
                cache_static_geometry=cache_static_geometry,
            )
            environment = DocumentSearchEnvironment(
                config, feedback_provider=feedback
            )
            environment.reset(
                seed=20260807,
                options={
                    "target_positions_m": np.array(
                        [[-900.0, -1800.0, 125.0]]
                    ),
                    "target_velocities_mps": np.zeros((1, 3)),
                },
            )
            observations, rewards, _, _, info = environment.step(
                np.tile(np.arange(8), (19, 1))
            )
            return feedback, observations, rewards, info

        cached, cached_observations, cached_rewards, cached_info = run(True)
        uncached, uncached_observations, uncached_rewards, uncached_info = run(
            False
        )

        np.testing.assert_array_equal(cached_observations, uncached_observations)
        np.testing.assert_array_equal(cached_rewards, uncached_rewards)
        self.assertEqual(
            cached_info["group_raw_detection_count"],
            uncached_info["group_raw_detection_count"],
        )
        self.assertEqual(
            cached_info["group_duplicate_detection_count"],
            uncached_info["group_duplicate_detection_count"],
        )
        self.assertEqual(
            cached.static_geometry_cache_stats(),
            {"build_count": 1, "hit_count": 7},
        )
        self.assertEqual(
            uncached.static_geometry_cache_stats(),
            {"build_count": 8, "hit_count": 0},
        )

    def test_inter_bs_loss_uses_direct_and_bistatic_power_only(self):
        diagnostic = DocumentSearchPairDiagnostics(
            target_ids=np.array([1, 2]),
            station_ids=np.array([0, 1]),
            selected_beam=np.array([3, 4]),
            strongest_beam=np.array([3, 4]),
            selected_gain_db=np.zeros(2),
            strongest_gain_db=np.zeros(2),
            signal_power_w=np.ones(2),
            self_interference_power_w=np.array([1.0, 1.0]),
            direct_interference_power_w=np.array([3.0, 0.0]),
            bistatic_interference_power_w=np.array([5.0, 0.0]),
            phase_noise_interference_power_w=np.array([1.0, 1.0]),
            thermal_noise_power_w=np.array([2.0, 2.0]),
            sinr_db=np.zeros(2),
            detection_probability=np.zeros(2),
            detected=np.zeros(2, dtype=bool),
        )

        summary = summarize_inter_bs_loss([diagnostic])

        expected_first = 10.0 * np.log10(12.0 / 4.0)
        self.assertEqual(summary["eligible_pair_observation_count"], 2)
        self.assertAlmostEqual(summary["inter_bs_loss_db"]["max"], expected_first)
        self.assertAlmostEqual(
            summary["inter_bs_loss_db"]["p50"],
            expected_first / 2.0,
        )
        self.assertEqual(summary["fraction_above_db"]["3"], 0.5)
    def test_physical_feedback_exposes_pair_level_group_diagnostics(self):
        config = DocumentSearchConfig(initial_target_count=1)
        profile = load_physical_profile(
            ROOT / "configs" / "document_search" / "reference_400mhz_v1.json",
            config,
        )
        feedback = DocumentSearchPhysicalFeedback(
            config=config,
            pattern_path=PATTERN_PATH,
            parameters=profile.link_parameters,
            device="cpu",
            collect_diagnostics=True,
        )
        environment = DocumentSearchEnvironment(config, feedback_provider=feedback)
        environment.reset(seed=20260807)

        environment.step(np.tile(np.arange(8), (19, 1)))
        diagnostics = feedback.last_group_diagnostics()

        self.assertEqual(len(diagnostics), 8)
        first = diagnostics[0]
        self.assertTrue(np.all(first.selected_beam == 0))
        self.assertEqual(first.target_ids.shape, first.sinr_db.shape)
        self.assertEqual(first.target_ids.shape, first.detection_probability.shape)
        self.assertEqual(first.target_ids.shape, first.selected_gain_db.shape)
        self.assertEqual(first.target_ids.shape, first.strongest_gain_db.shape)
        self.assertTrue(np.all(first.strongest_gain_db >= first.selected_gain_db))
        self.assertEqual(first.target_ids.shape, first.strongest_beam.shape)
        self.assertTrue(np.all((first.detection_probability >= 0.0)))
        self.assertTrue(np.all((first.detection_probability <= 1.0)))

        summary = summarize_group_diagnostics(diagnostics)
        self.assertEqual(summary["evaluated_pair_count"], 8)
        self.assertEqual(summary["evaluated_target_count"], 1)
        self.assertEqual(
            summary["strongest_beam_in_group_target_count"]
            + summary["strongest_beam_outside_group_target_count"],
            1,
        )
        self.assertIn("sinr_db_quantiles", summary["strongest_beam_outside_group"])
        self.assertIn(
            "cumulative_detection_probability_quantiles",
            summary["strongest_beam_outside_group_targets"],
        )
        self.assertIn(
            "max_single_observation_detection_probability_quantiles",
            summary["strongest_beam_outside_group_targets"],
        )
        self.assertIn(
            "best_scanned_relative_gain_db_quantiles",
            summary["strongest_beam_outside_group_targets"],
        )

    def test_fusion_counts_one_new_target_and_splits_local_credit(self):
        credits, new_ids = allocate_fused_new_detection_credit(
            detected_target_ids=np.array([42, 42, 7, 7]),
            detecting_stations=np.array([0, 1, 1, 2]),
            previously_detected={7},
            station_count=19,
        )

        self.assertEqual(new_ids, {42})
        self.assertEqual(float(credits.sum()), 1.0)
        self.assertEqual(float(credits[0]), 0.5)
        self.assertEqual(float(credits[1]), 0.5)
        self.assertEqual(float(credits[2]), 0.0)

    def test_400mhz_profile_matches_the_confirmed_document_timing(self):
        config = DocumentSearchConfig(initial_target_count=1)
        profile = load_physical_profile(
            ROOT / "configs" / "document_search" / "reference_400mhz_v1.json",
            config,
        )

        self.assertEqual(config.bandwidth_hz, 400e6)
        self.assertEqual(
            profile.link_parameters.range_doppler.chirp_duration_s,
            2e-6,
        )
        self.assertEqual(config.pulse_width_s, 2e-6)
        self.assertAlmostEqual(
            config.beams_per_group * config.subslot_duration_s,
            config.pulse_repetition_interval_s,
        )
        self.assertLess(config.pulse_width_s, config.subslot_duration_s)

    def test_400mhz_1000w_full_multipath_profile_matches_matlab_power_and_bandwidth(self):
        config = DocumentSearchConfig(initial_target_count=1)
        profile = load_physical_profile(
            ROOT
            / "configs"
            / "document_search"
            / "reference_400mhz_v18_static_1095_full_multipath_1000w_v3.json",
            config,
        )

        method_one_peak_gain_db = 7.0 + 10.0 * math.log10(32 * 16)
        self.assertEqual(config.bandwidth_hz, 400e6)
        self.assertEqual(profile.effective_transmit_power_w, 1000.0)
        self.assertAlmostEqual(
            profile.transmit_array_peak_gain_db,
            method_one_peak_gain_db,
        )
        self.assertAlmostEqual(
            profile.max_eirp_dbm,
            60.0 + method_one_peak_gain_db,
        )
        self.assertIsNotNone(profile.link_parameters.diffuse_multipath)
        self.assertAlmostEqual(
            config.speed_of_light_mps / (2.0 * config.bandwidth_hz),
            0.375,
        )
        expected_processing_gain = 400e6 * 2e-6 * 32
        input_noise_w = 10.0 ** ((-105.0 + 10.0 * math.log10(400.0) - 30.0) / 10.0)
        self.assertAlmostEqual(
            profile.link_parameters.noise_power_w,
            input_noise_w / expected_processing_gain,
        )

    def test_200mhz_profile_does_not_apply_array_inclusive_gain_twice(self):
        config = DocumentSearchConfig.fixed_1095_debug()
        profile = load_physical_profile(
            ROOT
            / "configs"
            / "document_search"
            / "reference_200mhz_v17_static_1095_v1.json",
            config,
        )

        self.assertEqual(config.bandwidth_hz, 200e6)
        self.assertEqual(
            profile.profile_id,
            "document-search-200MHz-v17-static-1095-v4-range1000-port320w-method1",
        )
        method_one_peak_gain_db = 7.0 + 10.0 * math.log10(32 * 16)
        method_one_max_eirp_dbm = (
            10.0 * math.log10(1000.0 * 320.0) + method_one_peak_gain_db
        )
        self.assertEqual(profile.effective_transmit_power_w, 320.0)
        self.assertEqual(profile.link_parameters.transmit_power_w, 320.0)
        self.assertAlmostEqual(
            profile.transmit_array_peak_gain_db,
            method_one_peak_gain_db,
        )
        self.assertAlmostEqual(profile.max_eirp_dbm, method_one_max_eirp_dbm)
        self.assertAlmostEqual(
            profile.link_parameters.array_peak_gain_db,
            method_one_peak_gain_db,
        )
        self.assertEqual(profile.link_parameters.radar_cross_section_m2, 0.01)
        self.assertEqual(
            profile.link_parameters.range_doppler.chirp_duration_s,
            2e-6,
        )

    def test_200mhz_profile_has_method_one_peak_eirp(self):
        config = DocumentSearchConfig.fixed_1095_debug()
        profile = load_physical_profile(
            ROOT
            / "configs"
            / "document_search"
            / "reference_200mhz_v17_static_1095_v1.json",
            config,
        )
        pattern = PhysicalBeamPattern(
            config,
            PATTERN_PATH,
            peak_power_gain_db=profile.transmit_array_peak_gain_db,
        )

        peak_gain = pattern.power_gain(
            phi_deg=torch.tensor([90.0]),
            theta_deg=torch.tensor([90.0]),
        ).max()
        peak_eirp_dbm = 10.0 * torch.log10(
            1000.0 * profile.effective_transmit_power_w * peak_gain
        )

        expected_peak_eirp_dbm = 10.0 * math.log10(1000.0 * 320.0) + (
            7.0 + 10.0 * math.log10(32 * 16)
        )
        self.assertAlmostEqual(
            float(peak_eirp_dbm),
            expected_peak_eirp_dbm,
            places=4,
        )

    def test_eirp_calibration_changes_transmit_but_not_receive_gain(self):
        config = DocumentSearchConfig.fixed_1095_debug()
        hardware = SceneHardwareImpairments.sample(config, seed=20260824)
        native = PhysicalBeamPattern(config, PATTERN_PATH)
        calibrated = PhysicalBeamPattern(
            config,
            PATTERN_PATH,
            peak_power_gain_db=40.0,
        )
        phi = torch.tensor([90.0])
        theta = torch.tensor([90.0])
        station = torch.tensor([0])

        native_rx = native.receive_field_response(
            phi, theta, station_indices=station, hardware=hardware
        )
        calibrated_rx = calibrated.receive_field_response(
            phi, theta, station_indices=station, hardware=hardware
        )
        native_tx = native.transmit_field_response(
            phi, theta, station_indices=station, hardware=hardware
        )
        calibrated_tx = calibrated.transmit_field_response(
            phi, theta, station_indices=station, hardware=hardware
        )

        torch.testing.assert_close(calibrated_rx, native_rx)
        self.assertGreater(
            float(torch.abs(calibrated_tx).max()),
            float(torch.abs(native_tx).max()),
        )

    def test_eight_subslots_share_one_twenty_millisecond_physical_group(self):
        config = DocumentSearchConfig(initial_target_count=1)
        parameters = RangeDopplerLinkParameters(
            transmit_power_w=1.0e4,
            radar_cross_section_m2=0.01,
            noise_power_w=1.0e-15,
            range_doppler=RangeDopplerParameters(
                chirp_duration_s=config.pulse_width_s,
                fast_time_samples=64,
            ),
            self_path_extra_loss=1.0,
            direct_path_extra_loss=1.0,
            bistatic_path_extra_loss=1.0,
            iot_floor_db=-200.0,
        )
        feedback = DocumentSearchPhysicalFeedback(
            config=config,
            pattern_path=PATTERN_PATH,
            parameters=parameters,
            device="cpu",
        )
        environment = DocumentSearchEnvironment(config, feedback_provider=feedback)
        observations, _ = environment.reset(seed=20260807)
        before = environment.privileged_state()["target_positions_m"]

        actions = np.tile(np.arange(8), (config.num_base_stations, 1))
        observations, rewards, _, _, info = environment.step(actions)
        after = environment.privileged_state()["target_positions_m"]

        self.assertEqual(feedback.completed_group_count, 1)
        self.assertEqual(info["scene_slot"], 1)
        np.testing.assert_allclose(
            after - before,
            environment.privileged_state()["target_velocities_mps"]
            * config.slot_duration_s,
        )
        self.assertTrue(np.all(np.isfinite(observations)))
        self.assertTrue(np.all(np.isfinite(rewards)))

    def test_physical_feedback_evaluates_each_covering_station(self):
        config = DocumentSearchConfig(
            initial_target_count=1,
            detection_mode="multi-station-fusion",
        )
        parameters = RangeDopplerLinkParameters(
            transmit_power_w=1.0e4,
            radar_cross_section_m2=0.01,
            noise_power_w=1.0e-15,
            range_doppler=RangeDopplerParameters(
                chirp_duration_s=config.pulse_width_s,
                fast_time_samples=64,
            ),
            self_path_extra_loss=1.0,
            direct_path_extra_loss=1.0,
            bistatic_path_extra_loss=1.0,
            iot_floor_db=-200.0,
        )
        feedback = DocumentSearchPhysicalFeedback(
            config=config,
            pattern_path=PATTERN_PATH,
            parameters=parameters,
            device="cpu",
        )
        environment = DocumentSearchEnvironment(config, feedback_provider=feedback)
        environment.reset(
            seed=20260807,
            options={
                "target_positions_m": np.array([[-900.0, -1800.0, 125.0]]),
                "target_velocities_mps": np.zeros((1, 3)),
            },
        )

        environment.step(np.tile(np.arange(8), (19, 1)))
        audit = feedback.privileged_evaluation_record()

        np.testing.assert_array_equal(audit.target_ids, np.array([0, 0, 0]))
        np.testing.assert_array_equal(
            np.sort(audit.responsible_base_stations),
            np.array([7, 8, 18]),
        )


if __name__ == "__main__":
    unittest.main()
