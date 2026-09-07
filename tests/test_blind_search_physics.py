import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import ncx2
from scipy.io import loadmat
import torch


RL_DIR = Path(__file__).resolve().parents[1] / "src" / "rl"
sys.path.insert(0, str(RL_DIR))
PATTERN_PATH = (
    Path(__file__).resolve().parents[1]
    / "Main_20260727_range_only_20MHz_reference_package"
    / "codebook_generation"
    / "单天线方向图原始数据.xlsx"
)
GOLDEN_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "blind_search_physics_matlab_golden.mat"
)

from blind_search_environment import (  # noqa: E402
    BlindSearchConfig,
    BlindSearchEnvironment,
)
from blind_search_physics import (  # noqa: E402
    BlindSearchPhysicalFeedback,
    DFTBeamCodebook,
    LFMRangeDopplerProcessor,
    MeasuredElementPattern,
    MonostaticRangeOnlyModel,
    PhysicalBeamPattern,
    ProbabilityDetector,
    RangeDopplerInterferenceModel,
    RangeDopplerLinkParameters,
    RangeOnlyParameters,
    RangeDopplerParameters,
    SceneHardwareImpairments,
    WienerPhaseNoise,
    WienerKernel,
    WienerSlotPhase,
)


class BlindSearchPhysicsTests(unittest.TestCase):
    def test_composite_tx_rx_matches_matlab_golden_reference(self):
        golden = loadmat(GOLDEN_PATH)
        config = replace(
            BlindSearchConfig(),
            element_amplitude_error_std_db=0.0,
            element_phase_error_std_deg=0.0,
            channel_amplitude_error_std_db=0.0,
            channel_phase_error_std_deg=0.0,
        )
        hardware = SceneHardwareImpairments.sample(config, seed=0)
        pattern = PhysicalBeamPattern(config, PATTERN_PATH)
        phi = torch.from_numpy(golden["ideal_phi_deg"].reshape(-1))
        theta = torch.from_numpy(golden["ideal_theta_deg"].reshape(-1))
        actions = torch.from_numpy(
            golden["ideal_action_zero_based"].reshape(-1)
        ).to(torch.int64)
        stations = torch.zeros_like(actions)

        actual_tx = pattern.selected_transmit_field_response(
            phi,
            theta,
            stations,
            actions,
            hardware,
        )
        actual_rx = pattern.selected_receive_field_response(
            phi,
            theta,
            stations,
            actions,
            hardware,
        )

        torch.testing.assert_close(
            actual_tx,
            torch.from_numpy(
                golden["ideal_tx_response"].reshape(-1)
            ).to(actual_tx.dtype),
            atol=2e-5,
            rtol=2e-5,
        )
        torch.testing.assert_close(
            actual_rx,
            torch.from_numpy(
                golden["ideal_rx_response"].reshape(-1)
            ).to(actual_rx.dtype),
            atol=2e-5,
            rtol=2e-5,
        )

    def test_fixed_hardware_tx_rx_matches_matlab_golden_reference(self):
        golden = loadmat(GOLDEN_PATH)
        config = BlindSearchConfig()
        ones = torch.ones(
            (config.num_base_stations, 512),
            dtype=torch.complex64,
        )
        tx_element = ones.clone()
        tx_channel = ones.clone()
        rx_element = ones.clone()
        rx_channel = ones.clone()
        tx_element[0] = torch.from_numpy(
            golden["fixed_tx_element_eta"].reshape(-1)
        ).to(torch.complex64)
        tx_channel[0] = torch.from_numpy(
            golden["fixed_tx_channel_eta"].reshape(-1)
        ).to(torch.complex64)
        rx_element[0] = torch.from_numpy(
            golden["fixed_rx_element_eta"].reshape(-1)
        ).to(torch.complex64)
        rx_channel[0] = torch.from_numpy(
            golden["fixed_rx_channel_eta"].reshape(-1)
        ).to(torch.complex64)
        hardware = SceneHardwareImpairments(
            tx_element,
            tx_channel,
            rx_element,
            rx_channel,
        )
        pattern = PhysicalBeamPattern(config, PATTERN_PATH)
        phi = torch.from_numpy(golden["ideal_phi_deg"].reshape(-1))
        theta = torch.from_numpy(golden["ideal_theta_deg"].reshape(-1))
        actions = torch.from_numpy(
            golden["ideal_action_zero_based"].reshape(-1)
        ).to(torch.int64)
        stations = torch.zeros_like(actions)

        actual_tx = pattern.selected_transmit_field_response(
            phi,
            theta,
            stations,
            actions,
            hardware,
        )
        actual_rx = pattern.selected_receive_field_response(
            phi,
            theta,
            stations,
            actions,
            hardware,
        )

        torch.testing.assert_close(
            actual_tx,
            torch.from_numpy(
                golden["fixed_hardware_tx_response"].reshape(-1)
            ).to(actual_tx.dtype),
            atol=3e-5,
            rtol=3e-5,
        )
        torch.testing.assert_close(
            actual_rx,
            torch.from_numpy(
                golden["fixed_hardware_rx_response"].reshape(-1)
            ).to(actual_rx.dtype),
            atol=3e-5,
            rtol=3e-5,
        )

    def test_lfm_response_matches_matlab_golden_reference(self):
        golden = loadmat(GOLDEN_PATH)
        processor = LFMRangeDopplerProcessor(
            BlindSearchConfig(),
            RangeDopplerParameters(
                chirp_duration_s=float(
                    golden["rd_chirp_duration_s"].reshape(-1)[0]
                ),
                fast_time_samples=int(
                    golden["rd_fast_time_samples"].reshape(-1)[0]
                ),
            ),
        )

        actual = processor.clean_response(
            torch.from_numpy(golden["rd_delay_offset_s"].reshape(-1)),
            torch.from_numpy(golden["rd_doppler_offset_hz"].reshape(-1)),
        )

        torch.testing.assert_close(
            actual,
            torch.from_numpy(
                golden["rd_clean_response"].reshape(-1)
            ).to(actual.dtype),
            atol=2e-5,
            rtol=2e-5,
        )

    def test_wiener_kernel_matches_matlab_golden_reference(self):
        golden = loadmat(GOLDEN_PATH)
        slot = WienerSlotPhase(
            tx_phase_rad=torch.from_numpy(
                golden["wiener_tx_phase_grid"].reshape(
                    1,
                    *golden["wiener_tx_phase_grid"].shape,
                )
            ),
            rx_phase_rad=torch.from_numpy(
                golden["wiener_rx_phase_grid"].reshape(
                    1,
                    *golden["wiener_rx_phase_grid"].shape,
                )
            ),
        )

        actual = slot.kernel(torch.tensor([0]), torch.tensor([0]))

        torch.testing.assert_close(
            actual.coherent_gain,
            torch.from_numpy(
                golden["wiener_coherent_gain"].reshape(-1)
            ).to(actual.coherent_gain.dtype),
            atol=2e-6,
            rtol=2e-6,
        )
        torch.testing.assert_close(
            actual.residual[0],
            torch.from_numpy(golden["wiener_residual_kernel"]).to(
                actual.residual.dtype
            ),
            atol=2e-6,
            rtol=2e-6,
        )

    def test_full_power_decomposition_matches_matlab_golden_scene(self):
        golden = loadmat(GOLDEN_PATH)
        config = replace(
            BlindSearchConfig(),
            num_base_stations=2,
            wiener_tx_increment_variance=0.0,
            wiener_rx_increment_variance=0.0,
        )
        hardware = SceneHardwareImpairments(
            tx_element=torch.from_numpy(
                golden["scene_tx_element_eta"].T
            ).to(torch.complex64),
            tx_channel=torch.from_numpy(
                golden["scene_tx_channel_eta"].T
            ).to(torch.complex64),
            rx_element=torch.from_numpy(
                golden["scene_rx_element_eta"].T
            ).to(torch.complex64),
            rx_channel=torch.from_numpy(
                golden["scene_rx_channel_eta"].T
            ).to(torch.complex64),
        )
        rd_parameters = RangeDopplerParameters(
            chirp_duration_s=float(
                golden["scene_chirp_duration_s"].reshape(-1)[0]
            ),
            fast_time_samples=int(
                golden["scene_fast_time_samples"].reshape(-1)[0]
            ),
        )
        model = RangeDopplerInterferenceModel(
            config,
            PATTERN_PATH,
            RangeDopplerLinkParameters(
                transmit_power_w=float(
                    golden["scene_transmit_power_w"].reshape(-1)[0]
                ),
                radar_cross_section_m2=float(
                    golden["scene_radar_cross_section_m2"].reshape(-1)[0]
                ),
                noise_power_w=float(
                    golden["scene_noise_power_w"].reshape(-1)[0]
                ),
                range_doppler=rd_parameters,
                self_path_extra_loss=1.0,
                direct_path_extra_loss=1.0,
                bistatic_path_extra_loss=1.0,
                iot_floor_db=-200.0,
            ),
            hardware,
        )
        wiener_slot = WienerPhaseNoise(
            config,
            fast_time_samples=rd_parameters.fast_time_samples,
            seed=0,
        ).advance_slot()

        actual = model.evaluate(
            target_positions_m=torch.from_numpy(
                golden["scene_target_positions_m"].T
            ),
            target_velocities_mps=torch.from_numpy(
                golden["scene_target_velocities_mps"].T
            ),
            base_station_positions_m=torch.from_numpy(
                golden["scene_base_station_positions_m"].T
            ),
            responsible_base_stations=torch.from_numpy(
                golden["scene_responsible_zero_based"].reshape(-1)
            ).to(torch.int64),
            actions=torch.from_numpy(
                golden["scene_action_zero_based"].reshape(-1)
            ).to(torch.int64),
            wiener_slot=wiener_slot,
        )

        comparisons = {
            "signal_power_w": actual.signal_power_w,
            "self_interference_power_w": actual.self_interference_power_w,
            "direct_interference_power_w": actual.direct_interference_power_w,
            "bistatic_interference_power_w": (
                actual.bistatic_interference_power_w
            ),
            "thermal_noise_power_w": actual.thermal_noise_power_w,
            "sinr_linear": actual.sinr_linear,
            "iot_db": actual.iot_db,
        }
        tolerances = {
            "sinr_linear": (2e-5, 1e-5),
            "iot_db": (5e-4, 1e-5),
        }
        for field, actual_value in comparisons.items():
            expected = torch.from_numpy(
                golden[f"scene_{field}"].reshape(-1)
            ).to(actual_value.dtype)
            torch.testing.assert_close(
                actual_value,
                expected,
                atol=tolerances.get(field, (1e-30, 1e-3))[0],
                rtol=tolerances.get(field, (1e-30, 1e-3))[1],
                msg=field,
            )

    def test_scene_hardware_impairments_are_reproducible_and_fixed(self):
        config = BlindSearchConfig()

        first = SceneHardwareImpairments.sample(
            config=config,
            seed=20260730,
            device="cpu",
        )
        repeated = SceneHardwareImpairments.sample(
            config=config,
            seed=20260730,
            device="cpu",
        )
        next_scene = SceneHardwareImpairments.sample(
            config=config,
            seed=20260731,
            device="cpu",
        )

        self.assertEqual(first.tx_element.shape, (19, 512))
        torch.testing.assert_close(first.tx_element, repeated.tx_element)
        torch.testing.assert_close(first.tx_array, first.tx_element * first.tx_channel)
        torch.testing.assert_close(first.rx_array, first.rx_element * first.rx_channel)
        self.assertFalse(torch.equal(first.tx_element, next_scene.tx_element))
        self.assertFalse(torch.equal(first.tx_element, first.rx_element))

    def test_zero_hardware_errors_preserve_ideal_tx_rx_power_gain(self):
        config = replace(
            BlindSearchConfig(),
            element_amplitude_error_std_db=0.0,
            element_phase_error_std_deg=0.0,
            channel_amplitude_error_std_db=0.0,
            channel_phase_error_std_deg=0.0,
        )
        hardware = SceneHardwareImpairments.sample(config, seed=7)
        pattern = PhysicalBeamPattern(config, PATTERN_PATH)
        phi = torch.tensor([90.0, 100.0])
        theta = torch.tensor([90.0, 95.0])
        stations = torch.tensor([0, 1])

        ideal = pattern.field_response(phi, theta)
        transmit = pattern.transmit_field_response(
            phi,
            theta,
            station_indices=stations,
            hardware=hardware,
        )
        receive = pattern.receive_field_response(
            phi,
            theta,
            station_indices=stations,
            hardware=hardware,
        )

        torch.testing.assert_close(receive, ideal)
        torch.testing.assert_close(transmit, torch.conj(ideal))
        torch.testing.assert_close(
            torch.abs(transmit * receive) ** 2,
            torch.abs(ideal) ** 4,
        )

    def test_selected_beam_response_matches_gathering_full_codebook(self):
        config = BlindSearchConfig()
        hardware = SceneHardwareImpairments.sample(config, seed=23)
        pattern = PhysicalBeamPattern(config, PATTERN_PATH)
        phi = torch.tensor([90.0, 105.0, 120.0])
        theta = torch.tensor([90.0, 95.0, 100.0])
        stations = torch.tensor([0, 1, 2])
        actions = torch.tensor([0, 17, 148])
        rows = torch.arange(3)

        full_tx = pattern.transmit_field_response(
            phi,
            theta,
            stations,
            hardware,
        )
        full_rx = pattern.receive_field_response(
            phi,
            theta,
            stations,
            hardware,
        )

        torch.testing.assert_close(
            pattern.selected_transmit_field_response(
                phi,
                theta,
                stations,
                actions,
                hardware,
            ),
            full_tx[rows, actions],
        )
        torch.testing.assert_close(
            pattern.selected_receive_field_response(
                phi,
                theta,
                stations,
                actions,
                hardware,
            ),
            full_rx[rows, actions],
        )

    def test_zero_variance_wiener_noise_has_unit_coherent_gain_and_no_leakage(self):
        config = replace(
            BlindSearchConfig(),
            wiener_tx_increment_variance=0.0,
            wiener_rx_increment_variance=0.0,
        )
        process = WienerPhaseNoise(
            config=config,
            fast_time_samples=16,
            seed=11,
            device="cpu",
        )

        slot = process.advance_slot()
        kernel = slot.kernel(
            tx_station_indices=torch.tensor([0, 1]),
            rx_station_indices=torch.tensor([0, 0]),
        )

        torch.testing.assert_close(
            kernel.coherent_gain,
            torch.ones_like(kernel.coherent_gain),
        )
        torch.testing.assert_close(
            kernel.residual,
            torch.zeros_like(kernel.residual),
        )

    def test_wiener_kernel_conserves_unit_phasor_energy_across_slots(self):
        config = BlindSearchConfig()
        process = WienerPhaseNoise(
            config=config,
            fast_time_samples=32,
            seed=19,
            device="cpu",
        )

        first = process.advance_slot().kernel(
            torch.tensor([0]),
            torch.tensor([1]),
        )
        second = process.advance_slot().kernel(
            torch.tensor([0]),
            torch.tensor([1]),
        )
        first_energy = (
            torch.abs(first.coherent_gain) ** 2
            + torch.sum(torch.abs(first.residual) ** 2, dim=(-2, -1))
        )
        second_energy = (
            torch.abs(second.coherent_gain) ** 2
            + torch.sum(torch.abs(second.residual) ** 2, dim=(-2, -1))
        )

        torch.testing.assert_close(first_energy, torch.ones(1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(second_energy, torch.ones(1), atol=1e-5, rtol=1e-5)
        self.assertEqual(process.slot_index, 2)
        self.assertFalse(torch.equal(first.residual, second.residual))

    def test_lfm_range_doppler_response_peaks_at_origin_and_resolves_doppler_bin(self):
        config = BlindSearchConfig()
        processor = LFMRangeDopplerProcessor(
            config=config,
            parameters=RangeDopplerParameters(
                chirp_duration_s=2e-6,
                fast_time_samples=256,
            ),
            device="cpu",
        )
        one_doppler_bin_hz = 1.0 / (
            config.coherent_pulses
            * config.pulse_repetition_interval_s
        )

        response = processor.clean_response(
            delay_offset_s=torch.tensor([0.0, 0.0, 3e-6]),
            doppler_offset_hz=torch.tensor([0.0, one_doppler_bin_hz, 0.0]),
        )

        torch.testing.assert_close(
            response[0],
            torch.ones_like(response[0]),
        )
        self.assertLess(float(torch.abs(response[1])), 1e-6)
        self.assertEqual(float(torch.abs(response[2])), 0.0)

    def test_range_doppler_response_adds_wiener_leakage_at_nearest_bin(self):
        config = BlindSearchConfig()
        processor = LFMRangeDopplerProcessor(
            config,
            RangeDopplerParameters(2e-6, 16),
        )
        residual = torch.zeros(
            (1, config.coherent_pulses, 16),
            dtype=torch.complex64,
        )
        residual[0, config.coherent_pulses // 2, 16 // 2 - 1] = 0.25 + 0.5j
        kernel = WienerKernel(
            coherent_gain=torch.zeros(1, dtype=torch.complex64),
            residual=residual,
        )

        response = processor.response(
            delay_offset_s=torch.tensor([[1.0 / config.bandwidth_hz]]),
            doppler_offset_hz=torch.tensor([[0.0]]),
            wiener_kernel=kernel,
        )

        torch.testing.assert_close(
            response,
            torch.tensor([[0.25 + 0.5j]]),
        )

    def test_single_station_single_target_has_no_interference(self):
        config = replace(
            BlindSearchConfig(),
            num_base_stations=1,
            wiener_tx_increment_variance=0.0,
            wiener_rx_increment_variance=0.0,
            element_amplitude_error_std_db=0.0,
            element_phase_error_std_deg=0.0,
            channel_amplitude_error_std_db=0.0,
            channel_phase_error_std_deg=0.0,
        )
        hardware = SceneHardwareImpairments.sample(config, seed=29)
        wiener_slot = WienerPhaseNoise(
            config,
            fast_time_samples=16,
            seed=31,
        ).advance_slot()
        model = RangeDopplerInterferenceModel(
            config=config,
            pattern_path=PATTERN_PATH,
            parameters=RangeDopplerLinkParameters(
                transmit_power_w=1.0,
                radar_cross_section_m2=1.0,
                noise_power_w=1e-12,
                range_doppler=RangeDopplerParameters(2e-6, 16),
                self_path_extra_loss=1.0,
                direct_path_extra_loss=1.0,
                bistatic_path_extra_loss=1.0,
                iot_floor_db=-200.0,
            ),
            hardware=hardware,
        )

        result = model.evaluate(
            target_positions_m=torch.tensor([[100.0, 0.0, 25.0]]),
            target_velocities_mps=torch.zeros((1, 3)),
            base_station_positions_m=torch.tensor([[0.0, 0.0, 25.0]]),
            responsible_base_stations=torch.tensor([0]),
            actions=torch.tensor([0]),
            wiener_slot=wiener_slot,
        )

        self.assertGreater(float(result.signal_power_w[0]), 0.0)
        torch.testing.assert_close(
            result.self_interference_power_w,
            torch.zeros(1),
        )
        torch.testing.assert_close(
            result.direct_interference_power_w,
            torch.zeros(1),
        )
        torch.testing.assert_close(
            result.bistatic_interference_power_w,
            torch.zeros(1),
        )
        torch.testing.assert_close(
            result.phase_noise_interference_power_w,
            torch.zeros(1),
        )
        torch.testing.assert_close(
            result.sinr_linear,
            result.signal_power_w / result.thermal_noise_power_w,
        )

    def test_neighbor_station_contributes_direct_and_bistatic_interference(self):
        config = replace(
            BlindSearchConfig(),
            num_base_stations=2,
            wiener_tx_increment_variance=0.0,
            wiener_rx_increment_variance=0.0,
            element_amplitude_error_std_db=0.0,
            element_phase_error_std_deg=0.0,
            channel_amplitude_error_std_db=0.0,
            channel_phase_error_std_deg=0.0,
        )
        hardware = SceneHardwareImpairments.sample(config, seed=37)
        wiener_slot = WienerPhaseNoise(
            config,
            fast_time_samples=16,
            seed=41,
        ).advance_slot()
        model = RangeDopplerInterferenceModel(
            config,
            PATTERN_PATH,
            RangeDopplerLinkParameters(
                1.0,
                1.0,
                1e-12,
                RangeDopplerParameters(2e-6, 16),
                1.0,
                1.0,
                1.0,
                -200.0,
            ),
            hardware,
        )

        result = model.evaluate(
            target_positions_m=torch.tensor([[100.0, 0.0, 25.0]]),
            target_velocities_mps=torch.zeros((1, 3)),
            base_station_positions_m=torch.tensor(
                [[0.0, 0.0, 25.0], [200.0, 0.0, 25.0]]
            ),
            responsible_base_stations=torch.tensor([0]),
            actions=torch.tensor([0, 0]),
            wiener_slot=wiener_slot,
        )

        self.assertGreater(float(result.direct_interference_power_w[0]), 0.0)
        self.assertGreater(float(result.bistatic_interference_power_w[0]), 0.0)
        expected_denominator = (
            result.self_interference_power_w
            + result.direct_interference_power_w
            + result.bistatic_interference_power_w
            + result.phase_noise_interference_power_w
            + result.thermal_noise_power_w
        )
        torch.testing.assert_close(
            result.sinr_linear,
            result.signal_power_w / expected_denominator,
        )

    def test_other_target_and_wiener_leakage_enter_separate_power_terms(self):
        config = replace(
            BlindSearchConfig(),
            num_base_stations=1,
            element_amplitude_error_std_db=0.0,
            element_phase_error_std_deg=0.0,
            channel_amplitude_error_std_db=0.0,
            channel_phase_error_std_deg=0.0,
        )
        hardware = SceneHardwareImpairments.sample(config, seed=43)
        wiener_slot = WienerPhaseNoise(
            config,
            fast_time_samples=16,
            seed=47,
        ).advance_slot()
        model = RangeDopplerInterferenceModel(
            config,
            PATTERN_PATH,
            RangeDopplerLinkParameters(
                1.0,
                1.0,
                1e-12,
                RangeDopplerParameters(2e-6, 16),
                1.0,
                1.0,
                1.0,
                -200.0,
            ),
            hardware,
        )

        result = model.evaluate(
            target_positions_m=torch.tensor(
                [[100.0, 0.0, 25.0], [107.5, 0.0, 25.0]]
            ),
            target_velocities_mps=torch.zeros((2, 3)),
            base_station_positions_m=torch.tensor([[0.0, 0.0, 25.0]]),
            responsible_base_stations=torch.tensor([0, 0]),
            actions=torch.tensor([0]),
            wiener_slot=wiener_slot,
        )

        self.assertTrue(torch.all(result.self_interference_power_w > 0.0))
        self.assertTrue(
            torch.all(result.phase_noise_interference_power_w > 0.0)
        )
        self.assertTrue(torch.all(torch.isfinite(result.iot_db)))

    def test_environment_generates_actor_visible_feedback_from_physical_detection(self):
        config = replace(
            BlindSearchConfig(),
            initial_target_count=1,
            wiener_tx_increment_variance=0.0,
            wiener_rx_increment_variance=0.0,
            element_amplitude_error_std_db=0.0,
            element_phase_error_std_deg=0.0,
            channel_amplitude_error_std_db=0.0,
            channel_phase_error_std_deg=0.0,
        )
        feedback_model = BlindSearchPhysicalFeedback(
            config=config,
            pattern_path=PATTERN_PATH,
            parameters=RangeDopplerLinkParameters(
                transmit_power_w=1.0,
                radar_cross_section_m2=1.0,
                noise_power_w=1e-30,
                range_doppler=RangeDopplerParameters(2e-6, 16),
                self_path_extra_loss=1.0,
                direct_path_extra_loss=1e-30,
                bistatic_path_extra_loss=1e-30,
                iot_floor_db=-200.0,
            ),
            device="cpu",
        )
        environment = BlindSearchEnvironment(
            config,
            feedback_provider=feedback_model,
        )
        environment.reset(
            seed=53,
            options={
                "target_positions_m": np.array([[100.0, 0.0, 25.0]]),
                "target_velocities_mps": np.zeros((1, 3)),
            },
        )

        observation, _, _, _, info = environment.step(
            np.zeros(config.num_base_stations, dtype=np.int64)
        )
        layout = environment.observation_layout

        self.assertEqual(
            float(observation[0, layout["beam_new_detection_count"]][0]),
            1.0,
        )
        self.assertTrue(
            np.isfinite(
                observation[0, layout["beam_mean_measured_sinr_db"]][0]
            )
        )
        self.assertNotIn("target_positions_m", info)
        self.assertNotIn("responsible_base_stations", info)
        audit = environment.privileged_evaluation_record()
        np.testing.assert_array_equal(audit.target_ids, np.array([0]))
        np.testing.assert_array_equal(
            audit.responsible_base_stations,
            np.array([0]),
        )
        self.assertTrue(audit.detected[0])
        self.assertTrue(np.isfinite(audit.sinr_db[0]))

    def test_physical_feedback_counts_detection_once_per_scan_cycle(self):
        config = replace(
            BlindSearchConfig(),
            num_base_stations=1,
            initial_target_count=1,
            wiener_tx_increment_variance=0.0,
            wiener_rx_increment_variance=0.0,
            element_amplitude_error_std_db=0.0,
            element_phase_error_std_deg=0.0,
            channel_amplitude_error_std_db=0.0,
            channel_phase_error_std_deg=0.0,
        )
        feedback_model = BlindSearchPhysicalFeedback(
            config,
            PATTERN_PATH,
            RangeDopplerLinkParameters(
                1.0,
                1.0,
                1e-30,
                RangeDopplerParameters(2e-6, 16),
                1.0,
                1.0,
                1.0,
                -200.0,
            ),
        )
        feedback_model.reset_scene(seed=59)
        arguments = dict(
            target_ids=np.array([7]),
            target_positions_m=np.array([[100.0, 0.0, 25.0]]),
            target_velocities_mps=np.zeros((1, 3)),
            base_station_positions_m=np.array([[0.0, 0.0, 25.0]]),
            responsible_base_stations=np.array([0]),
            actions=np.array([0]),
        )

        first = feedback_model.measure(**arguments, cycle_index=0)
        repeated = feedback_model.measure(**arguments, cycle_index=0)
        next_cycle = feedback_model.measure(**arguments, cycle_index=1)

        self.assertEqual(float(first.new_detection_count[0]), 1.0)
        self.assertEqual(float(repeated.new_detection_count[0]), 0.0)
        self.assertEqual(float(repeated.detection_count[0]), 1.0)
        self.assertEqual(float(next_cycle.new_detection_count[0]), 1.0)

    def test_filtered_codebook_has_149_unit_norm_constant_modulus_beams(self):
        config = BlindSearchConfig()
        codebook = DFTBeamCodebook(config, device="cpu")

        self.assertEqual(codebook.weights.shape, (149, 512))
        self.assertEqual(codebook.dft_indices.shape, (149, 4))
        np.testing.assert_array_equal(
            codebook.original_indices.cpu().numpy(),
            config.filtered_dft_indices,
        )
        torch.testing.assert_close(
            torch.linalg.vector_norm(codebook.weights, dim=1),
            torch.ones(149),
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(
            torch.abs(codebook.weights),
            torch.full((149, 512), 1.0 / np.sqrt(512.0)),
            atol=1e-7,
            rtol=1e-6,
        )

    def test_measured_element_pattern_is_periodic_and_bilinear(self):
        pattern = MeasuredElementPattern(PATTERN_PATH, device="cpu")

        gain_db = pattern.gain_db(
            azimuth_deg=torch.tensor([227.0, 227.5, 360.0]),
            elevation_deg=torch.tensor([7.0, 7.5, 7.0]),
        )

        self.assertAlmostEqual(float(gain_db[0]), -41.0)
        self.assertAlmostEqual(float(gain_db[1]), -41.25)
        self.assertAlmostEqual(
            float(gain_db[2]),
            float(pattern.gain_db(torch.tensor([0.0]), torch.tensor([7.0]))[0]),
        )

    def test_composite_pattern_combines_absolute_element_and_array_gain(self):
        pattern = PhysicalBeamPattern(
            BlindSearchConfig(),
            pattern_path=PATTERN_PATH,
            device="cpu",
        )

        response = pattern.field_response(
            phi_deg=torch.tensor([90.0]),
            theta_deg=torch.tensor([90.0]),
        )
        element_field = pattern.element_pattern.field_gain(
            torch.tensor([90.0]),
            torch.tensor([90.0]),
        )

        self.assertEqual(response.shape, (1, 149))
        torch.testing.assert_close(
            torch.abs(response[0, 0]),
            element_field[0] * np.sqrt(512.0),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_monostatic_signal_power_has_inverse_fourth_power_range_loss(self):
        model = MonostaticRangeOnlyModel(
            config=BlindSearchConfig(),
            pattern_path=PATTERN_PATH,
            parameters=RangeOnlyParameters(
                transmit_power_w=1.0,
                radar_cross_section_m2=1.0,
                noise_power_w=1e-12,
            ),
            device="cpu",
        )
        base_station_positions = torch.tensor([[0.0, 0.0, 25.0]])
        target_positions = torch.tensor(
            [
                [100.0, 0.0, 25.0],
                [200.0, 0.0, 25.0],
            ]
        )

        result = model.evaluate(
            target_positions_m=target_positions,
            base_station_positions_m=base_station_positions,
            responsible_base_stations=torch.tensor([0, 0]),
            actions=torch.tensor([0]),
        )

        self.assertEqual(result.signal_power_w.shape, (2,))
        torch.testing.assert_close(
            result.signal_power_w[0] / result.signal_power_w[1],
            torch.tensor(16.0),
            atol=1e-4,
            rtol=1e-4,
        )
        torch.testing.assert_close(
            result.sinr_linear,
            result.signal_power_w / 1e-12,
        )

    def test_monostatic_model_applies_station_specific_tx_rx_hardware(self):
        config = BlindSearchConfig()
        ones = torch.ones(
            (config.num_base_stations, 512),
            dtype=torch.complex64,
        )
        doubled_tx = ones.clone()
        doubled_tx[0] = 2.0
        hardware = SceneHardwareImpairments(
            tx_element=doubled_tx,
            tx_channel=ones,
            rx_element=ones,
            rx_channel=ones,
        )
        parameters = RangeOnlyParameters(1.0, 1.0, 1e-12)
        ideal = MonostaticRangeOnlyModel(
            config,
            PATTERN_PATH,
            parameters,
        )
        impaired = MonostaticRangeOnlyModel(
            config,
            PATTERN_PATH,
            parameters,
            hardware=hardware,
        )
        arguments = dict(
            target_positions_m=torch.tensor([[100.0, 0.0, 25.0]]),
            base_station_positions_m=torch.tensor([[0.0, 0.0, 25.0]]),
            responsible_base_stations=torch.tensor([0]),
            actions=torch.tensor([0]),
        )

        ideal_result = ideal.evaluate(**arguments)
        impaired_result = impaired.evaluate(**arguments)

        torch.testing.assert_close(
            impaired_result.signal_power_w,
            4.0 * ideal_result.signal_power_w,
        )

    def test_probability_detector_matches_noncentral_chi_square_reference(self):
        false_alarm_probability = 1e-6
        detector = ProbabilityDetector(
            false_alarm_probability=false_alarm_probability,
            device="cpu",
        )
        sinr = torch.tensor([0.0, 0.1, 1.0, 10.0, 100.0])

        actual = detector.detection_probability(sinr)

        threshold = -2.0 * np.log(false_alarm_probability)
        expected = ncx2.sf(
            threshold,
            df=2,
            nc=2.0 * sinr.numpy(),
        )
        np.testing.assert_allclose(
            actual.numpy(),
            expected,
            atol=2e-6,
            rtol=2e-5,
        )
        self.assertTrue(torch.all(actual[1:] > actual[:-1]))

    def test_probability_detector_saturates_at_one_for_very_high_sinr(self):
        detector = ProbabilityDetector(
            false_alarm_probability=1e-6,
            device="cpu",
        )

        probability = detector.detection_probability(torch.tensor([1000.0]))

        torch.testing.assert_close(
            probability,
            torch.ones(1),
            atol=1e-6,
            rtol=0.0,
        )


if __name__ == "__main__":
    unittest.main()
