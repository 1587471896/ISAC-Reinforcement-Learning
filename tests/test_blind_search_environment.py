import sys
import unittest
from pathlib import Path

import numpy as np


RL_DIR = Path(__file__).resolve().parents[1] / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_environment import (  # noqa: E402
    BlindSearchConfig,
    BlindSearchEnvironment,
    ScanFeedback,
)


class BlindSearchEnvironmentTests(unittest.TestCase):
    def test_configuration_exposes_the_149_filtered_dft_actions(self):
        config = BlindSearchConfig()

        self.assertEqual(config.num_base_stations, 19)
        self.assertEqual(config.carrier_frequency_hz, 26e9)
        self.assertEqual(config.bandwidth_hz, 20e6)
        self.assertEqual(
            (config.array_horizontal, config.array_vertical),
            (32, 16),
        )
        self.assertEqual(config.raw_dft_beams, 512)
        self.assertEqual(config.action_count, 149)
        self.assertEqual(config.slots_per_window, 64)
        self.assertEqual(config.slots_per_scene, 512)
        self.assertAlmostEqual(config.slot_duration_s, 0.020)
        self.assertEqual(config.false_alarm_probability, 1e-6)
        self.assertEqual(config.filtered_dft_indices.shape, (149,))
        self.assertEqual(np.unique(config.filtered_dft_indices).size, 149)
        self.assertTrue(
            np.all(
                (0 <= config.filtered_dft_indices)
                & (config.filtered_dft_indices < 512)
            )
        )

    def test_rollout_window_truncates_without_ending_or_resetting_the_scene(self):
        env = BlindSearchEnvironment(BlindSearchConfig())
        observations, reset_info = env.reset(seed=123)
        scene_id = reset_info["scene_id"]
        hardware_profile_id = reset_info["hardware_profile_id"]

        for slot in range(64):
            observations, rewards, terminated, truncated, info = env.step(
                np.zeros(19, dtype=np.int64)
            )

        self.assertEqual(observations.shape[0], 19)
        self.assertEqual(rewards.shape, (19,))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["scene_slot"], 64)
        self.assertEqual(info["window_index"], 1)
        self.assertEqual(info["scene_id"], scene_id)
        self.assertEqual(info["hardware_profile_id"], hardware_profile_id)

    def test_targets_move_continuously_without_changing_identity(self):
        config = BlindSearchConfig(initial_target_count=32)
        env = BlindSearchEnvironment(config)
        env.reset(seed=456)
        before = env.privileged_state()

        env.step(np.zeros(19, dtype=np.int64))
        after = env.privileged_state()

        np.testing.assert_array_equal(after["target_ids"], before["target_ids"])
        np.testing.assert_allclose(
            after["target_positions_m"],
            before["target_positions_m"]
            + before["target_velocities_mps"] * config.slot_duration_s,
        )

    def test_spatial_position_determines_one_responsible_base_station(self):
        env = BlindSearchEnvironment(BlindSearchConfig(initial_target_count=1))
        env.reset(seed=789)
        positions = env.base_station_positions_m
        positions[:, 0] += 1.0
        positions[:, 2] = 125.0

        responsible = env.responsible_base_stations(positions)

        np.testing.assert_array_equal(responsible, np.arange(19))

    def test_moving_target_can_change_responsible_base_station(self):
        config = BlindSearchConfig(initial_target_count=1)
        env = BlindSearchEnvironment(config)
        sites = env.base_station_positions_m
        start = sites[0].copy()
        end = sites[1].copy()
        start[[0, 2]] += (1.0, 100.0)
        end[[0, 2]] += (1.0, 100.0)
        velocity = (end - start) / config.slot_duration_s
        env.reset(
            seed=1234,
            options={
                "target_positions_m": start[None, :],
                "target_velocities_mps": velocity[None, :],
            },
        )
        before = env.privileged_state()

        env.step(np.zeros(19, dtype=np.int64))
        after = env.privileged_state()

        self.assertEqual(before["responsible_base_stations"][0], 0)
        self.assertEqual(after["responsible_base_stations"][0], 1)
        self.assertEqual(after["target_ids"][0], before["target_ids"][0])

    def test_target_leaving_surveillance_is_replaced_by_an_incoming_target(self):
        config = BlindSearchConfig(
            initial_target_count=1,
            assumed_responsibility_range_m=200.0,
            assumed_spawn_range_min_m=20.0,
            assumed_spawn_range_max_m=50.0,
        )
        env = BlindSearchEnvironment(config)
        outer_site = env.base_station_positions_m[
            np.argmax(env.base_station_positions_m[:, 0])
        ]
        env.reset(
            seed=2468,
            options={
                "target_positions_m": np.asarray(
                    [[outer_site[0] + 199.0, outer_site[1], outer_site[2]]]
                ),
                "target_velocities_mps": np.asarray([[100.0, 0.0, 0.0]]),
            },
        )
        old_id = env.privileged_state()["target_ids"][0]

        env.step(np.zeros(19, dtype=np.int64))
        state = env.privileged_state()

        self.assertNotEqual(state["target_ids"][0], old_id)
        self.assertGreaterEqual(state["responsible_base_stations"][0], 0)
        direction_to_network = -state["target_positions_m"][0, :2]
        self.assertGreater(
            float(np.dot(direction_to_network, state["target_velocities_mps"][0, :2])),
            0.0,
        )

    def test_hidden_target_truth_does_not_change_actor_input_or_action_mask(self):
        config = BlindSearchConfig(initial_target_count=2)
        baseline = BlindSearchEnvironment(config)
        changed_truth = BlindSearchEnvironment(config)
        baseline_observations, baseline_info = baseline.reset(seed=1357)
        hidden = baseline.privileged_state()
        changed_positions = hidden["target_positions_m"].copy()
        changed_positions[:, 0] += np.asarray([50.0, -50.0])
        changed_observations, changed_info = changed_truth.reset(
            seed=1357,
            options={
                "target_positions_m": changed_positions,
                "target_velocities_mps": hidden["target_velocities_mps"],
            },
        )

        np.testing.assert_array_equal(changed_observations, baseline_observations)
        np.testing.assert_array_equal(
            changed_truth.action_masks(), baseline.action_masks()
        )
        self.assertNotIn("target_positions_m", baseline_info)
        self.assertNotIn("responsible_base_stations", changed_info)

    def test_beam_scan_memory_survives_a_rollout_window_boundary(self):
        env = BlindSearchEnvironment(BlindSearchConfig(initial_target_count=8))
        env.reset(seed=97531)
        actions = np.full(19, 7, dtype=np.int64)

        for _ in range(64):
            observations, _, _, truncated, _ = env.step(actions)

        freshness = observations[:, env.observation_layout["beam_freshness"]]
        previous_action = observations[
            :, env.observation_layout["previous_action"]
        ]
        self.assertTrue(truncated)
        np.testing.assert_allclose(freshness[:, 7], 1.0)
        np.testing.assert_allclose(
            previous_action[:, 0],
            7.0 / (env.config.action_count - 1),
        )

    def test_cycle_scanned_mask_clears_at_each_64_slot_boundary(self):
        env = BlindSearchEnvironment(BlindSearchConfig(initial_target_count=8))
        observations, _ = env.reset(seed=1122)
        scanned = observations[
            :,
            env.observation_layout["cycle_scanned_mask"],
        ]
        np.testing.assert_array_equal(scanned, 0.0)

        actions = np.full(19, 7, dtype=np.int64)
        observations, _, _, _, _ = env.step(actions)
        scanned = observations[
            :,
            env.observation_layout["cycle_scanned_mask"],
        ]
        np.testing.assert_array_equal(scanned[:, 7], 1.0)

        for _ in range(63):
            observations, _, _, truncated, _ = env.step(actions)
        scanned = observations[
            :,
            env.observation_layout["cycle_scanned_mask"],
        ]
        self.assertTrue(truncated)
        np.testing.assert_array_equal(scanned, 0.0)

    def test_immediate_repeat_block_is_optional_and_never_permanent(self):
        config = BlindSearchConfig(
            initial_target_count=8,
            block_immediate_repeat=True,
        )
        env = BlindSearchEnvironment(config)
        env.reset(seed=3344)
        first_actions = np.full(19, 7, dtype=np.int64)
        env.step(first_actions)

        masks = env.action_masks()

        self.assertTrue(np.all(~masks[:, 7]))
        self.assertTrue(np.all(masks[:, 8]))
        env.step(np.full(19, 8, dtype=np.int64))
        masks = env.action_masks()
        self.assertTrue(np.all(masks[:, 7]))
        self.assertTrue(np.all(~masks[:, 8]))

    def test_actor_receives_only_aggregated_feedback_for_the_scanned_beam(self):
        env = BlindSearchEnvironment(BlindSearchConfig(initial_target_count=8))
        env.reset(seed=8642)
        actions = np.arange(19, dtype=np.int64)
        feedback = ScanFeedback(
            detection_count=np.arange(19, dtype=np.float32) + 1.0,
            new_detection_count=np.arange(19, dtype=np.float32),
            mean_measured_sinr_db=np.linspace(-20.0, -2.0, 19, dtype=np.float32),
            max_measured_sinr_db=np.linspace(-10.0, 8.0, 19, dtype=np.float32),
            iot_db=np.linspace(0.0, 9.0, 19, dtype=np.float32),
        )

        observations, _, _, _, _ = env.step(actions, feedback=feedback)

        counts = observations[
            :, env.observation_layout["beam_new_detection_count"]
        ]
        detection_counts = observations[
            :, env.observation_layout["beam_detection_count"]
        ]
        means = observations[
            :, env.observation_layout["beam_mean_measured_sinr_db"]
        ]
        for agent, action in enumerate(actions):
            self.assertEqual(
                counts[agent, action],
                feedback.new_detection_count[agent],
            )
            self.assertEqual(
                detection_counts[agent, action],
                feedback.detection_count[agent],
            )
            self.assertEqual(
                means[agent, action],
                feedback.mean_measured_sinr_db[agent],
            )

    def test_608_targets_start_evenly_across_spatial_responsibility_regions(self):
        config = BlindSearchConfig(initial_target_count=608)
        environment = BlindSearchEnvironment(config)

        environment.reset(seed=20260731)

        responsible = environment.privileged_state()[
            "responsible_base_stations"
        ]
        counts = np.bincount(
            responsible,
            minlength=config.num_base_stations,
        )
        np.testing.assert_array_equal(counts, np.full(19, 32))

    def test_scene_terminates_at_512_slots_and_only_reset_resamples_it(self):
        env = BlindSearchEnvironment(BlindSearchConfig(initial_target_count=8))
        _, first_info = env.reset(seed=111)
        actions = np.zeros(19, dtype=np.int64)

        for _ in range(512):
            _, _, terminated, truncated, final_info = env.step(actions)

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(final_info["scene_slot"], 512)
        with self.assertRaises(RuntimeError):
            env.step(actions)

        _, second_info = env.reset(seed=222)
        self.assertNotEqual(second_info["scene_id"], first_info["scene_id"])
        self.assertNotEqual(
            second_info["hardware_profile_id"],
            first_info["hardware_profile_id"],
        )


if __name__ == "__main__":
    unittest.main()
