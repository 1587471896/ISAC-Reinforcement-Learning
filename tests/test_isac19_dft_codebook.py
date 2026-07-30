import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


RL_DIR = Path(__file__).resolve().parents[1] / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from ISAC19_mmWave_COMA_cooperative_scanning import (  # noqa: E402
    ISAC19Constants,
    ISAC19Environment,
    SeedManager,
    StateEncoder,
)
from ISAC19_mmWave_MAPPO_cooperative_scanning import MAPPOTrainer  # noqa: E402


class DFTCodebookTests(unittest.TestCase):
    def setUp(self):
        self.constants = ISAC19Constants()

    def test_codebook_contains_128_unit_norm_constant_modulus_vectors(self):
        weights = self.constants.codebook_weights
        self.assertEqual(weights.shape, (128, 128))
        np.testing.assert_allclose(np.linalg.norm(weights, axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(
            np.abs(weights),
            1.0 / np.sqrt(128.0),
            atol=1e-12,
        )

    def test_closed_form_gain_matches_complex_steering_vector_inner_product(self):
        action = 73
        beam_az, beam_el = self.constants.codebook[action]
        direction_az = np.radians(17.5)
        direction_el = np.radians(23.0)
        direction_vector = self.constants.steering_vector(direction_az, direction_el)
        direct_gain = 128.0 * np.abs(
            np.vdot(self.constants.codebook_weights[action], direction_vector)
        ) ** 2
        closed_form_gain = self.constants.dft_beam_gain(
            beam_az,
            beam_el,
            direction_az,
            direction_el,
        )
        self.assertAlmostEqual(float(closed_form_gain), float(direct_gain), places=10)

    def test_each_codeword_has_full_array_gain_at_its_scan_direction(self):
        for action in (0, 31, 73, 127):
            beam_az, beam_el = self.constants.codebook[action]
            gain = self.constants.dft_beam_gain(beam_az, beam_el, beam_az, beam_el)
            self.assertAlmostEqual(float(gain), 128.0, places=10)

    def test_element_pattern_model_suppresses_back_lobe_mirror(self):
        beam_az = 0.0
        beam_el = 0.0
        front_az = 0.0
        back_az = np.pi
        el = 0.0

        self.constants.antenna_model = "ideal_array"
        ideal_front = self.constants.antenna_gain(beam_az, beam_el, front_az, el)
        ideal_back = self.constants.antenna_gain(beam_az, beam_el, back_az, el)
        self.assertAlmostEqual(float(ideal_front), float(ideal_back), places=10)

        self.constants.antenna_model = "element_pattern"
        element_front = self.constants.antenna_gain(beam_az, beam_el, front_az, el)
        element_back = self.constants.antenna_gain(beam_az, beam_el, back_az, el)
        expected_ratio = 10 ** (self.constants.back_lobe_attenuation_db / 10.0)
        self.assertAlmostEqual(
            float(element_front / element_back),
            expected_ratio,
            places=8,
        )

    def test_mappo_checkpoint_restores_training_state(self):
        trainer = MAPPOTrainer(
            self.constants,
            use_fixed_seed=True,
            base_seed=1234,
            num_rounds=2,
            episodes_per_round=10,
        )
        loss = sum(parameter.sum() for parameter in trainer.actor.parameters())
        trainer.actor_optimizer.zero_grad()
        loss.backward()
        trainer.actor_optimizer.step()
        expected_parameter = next(trainer.actor.parameters()).detach().clone()
        trainer.best_actor_state, trainer.best_critic_state = trainer._snapshot()
        trainer.best_validation_score = 1.25
        trainer.best_validation_round = 0
        trainer.current_round = 1
        trainer.current_episode = 4
        trainer.current_round_rewards = [2.0, 3.0]
        trainer.current_round_min_sinr = [1e-5, 2e-5]
        trainer.initial_validation_done = True
        trainer.action_counter = 77
        trainer.env.episode_counter = 13
        trainer.training_stats["episode_rewards"] = [2.0, 3.0]

        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = str(Path(temporary_dir) / "latest_checkpoint.pt")
            trainer.save_checkpoint(checkpoint_path)
            restored = MAPPOTrainer(
                self.constants,
                use_fixed_seed=True,
                base_seed=1234,
                num_rounds=2,
                episodes_per_round=10,
            )
            restored.load_checkpoint(checkpoint_path)

        torch.testing.assert_close(next(restored.actor.parameters()), expected_parameter)
        self.assertTrue(restored.actor_optimizer.state_dict()["state"])
        self.assertEqual(restored.current_round, 1)
        self.assertEqual(restored.current_episode, 4)
        self.assertEqual(restored.current_round_rewards, [2.0, 3.0])
        self.assertEqual(restored.action_counter, 77)
        self.assertEqual(restored.env.episode_counter, 13)
        self.assertEqual(restored.training_stats["episode_rewards"], [2.0, 3.0])
        self.assertAlmostEqual(restored.best_validation_score, 1.25)

    def test_action_mask_uses_load_specific_top_k_dft_beams(self):
        encoder = StateEncoder(self.constants)
        expected = {"light": 12, "medium": 24, "heavy": 32}
        for load_mode, top_k in expected.items():
            env = ISAC19Environment(self.constants, SeedManager(1234))
            state = env.reset(load_mode=load_mode)
            mask = encoder.get_action_mask(0, state)
            self.assertEqual(int(mask.sum()), top_k)

    def test_every_target_is_above_its_serving_base_station(self):
        env = ISAC19Environment(self.constants, SeedManager(5678))
        state = env.reset(load_mode="heavy")
        serving_heights = self.constants.base_stations[state["serving_bs"], 2]
        self.assertTrue(np.all(state["targets"][:, 2] > serving_heights))

    def test_default_discovery_threshold_matches_reachable_medium_range(self):
        self.assertEqual(self.constants.sinr_discovery_threshold_db, -30.0)
        self.assertAlmostEqual(self.constants.sinr_discovery_threshold, 1e-3)

    def test_soft_detection_is_monotonic_and_half_at_threshold(self):
        env = ISAC19Environment(self.constants, SeedManager(2468))
        threshold = self.constants.sinr_discovery_threshold
        scores = env._soft_detection_scores(
            np.asarray([threshold / 100.0, threshold, threshold * 100.0])
        )
        self.assertLess(float(scores[0]), float(scores[1]))
        self.assertLess(float(scores[1]), float(scores[2]))
        self.assertAlmostEqual(float(scores[1]), 0.5, places=10)

    def test_detection_progress_rewards_only_first_discovery_as_new(self):
        env = ISAC19Environment(self.constants, SeedManager(1357))
        env.discovered_targets = np.asarray([False, True, False])
        env.best_target_sinr = np.zeros(3, dtype=np.float64)
        detected_now = np.asarray([True, True, False])
        sinr = np.asarray([
            self.constants.sinr_discovery_threshold,
            self.constants.sinr_discovery_threshold * 2.0,
            self.constants.sinr_discovery_threshold / 10.0,
        ])

        progress = env._update_detection_progress(sinr, detected_now)

        np.testing.assert_array_equal(
            progress["newly_discovered"],
            np.asarray([True, False, False]),
        )
        self.assertAlmostEqual(progress["new_discovery_rate"], 1.0 / 3.0)
        self.assertTrue(np.all(env.discovered_targets == np.asarray([True, True, False])))
        self.assertGreater(progress["soft_discovery_progress"], 0.0)

    def test_mappo_reward_increases_before_hard_detection_threshold(self):
        trainer = object.__new__(MAPPOTrainer)
        trainer.constants = self.constants
        trainer.reward_avg_weight = 0.35
        trainer.reward_p5_weight = 0.45
        trainer.reward_min_weight = 0.05
        trainer.discovery_bonus = 3.0
        trainer.soft_discovery_bonus = 3.0
        trainer.new_discovery_bonus = 8.0
        trainer.soft_progress_bonus = 4.0
        trainer.iot_penalty_weight = 0.5
        trainer.sinr_db_floor = -120.0
        trainer.sinr_db_ceiling = 30.0
        trainer.sinr_reward_scale = 1.0
        base = {
            "avg_sinr": 1e-4,
            "p5_sinr": 1e-5,
            "min_sinr": 1e-7,
            "discovery_rate": 0.0,
            "new_discovery_rate": 0.0,
            "system_iot": 1.0,
        }

        farther = trainer._compute_training_reward({
            **base,
            "soft_discovery_rate": 0.10,
            "soft_discovery_progress": 0.01,
        })
        closer = trainer._compute_training_reward({
            **base,
            "soft_discovery_rate": 0.25,
            "soft_discovery_progress": 0.04,
        })

        self.assertGreater(closer, farther)

    def test_interference_components_sum_to_reported_receiver_total(self):
        self.constants.antenna_model = "element_pattern"
        env = ISAC19Environment(self.constants, SeedManager(97531))
        env.reset(load_mode="light")
        metrics = env.evaluate_joint_actions({j: 7 for j in range(self.constants.J)})

        np.testing.assert_allclose(
            metrics["receiver_direct_interference"]
            + metrics["receiver_echo_interference"],
            metrics["receiver_total_interference"],
            rtol=1e-12,
            atol=0.0,
        )
        np.testing.assert_allclose(
            metrics["iot_by_agent"],
            (metrics["receiver_total_interference"] + self.constants.noise_power)
            / self.constants.noise_power,
            rtol=1e-12,
            atol=0.0,
        )


if __name__ == "__main__":
    unittest.main()
