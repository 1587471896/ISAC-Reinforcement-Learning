"""文档式分组搜索 MAPPO 的端到端行为测试。"""

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))

from blind_search_mappo import MAPPOConfig  # noqa: E402
from document_search_environment import (  # noqa: E402
    DocumentSearchConfig,
    DocumentSearchEnvironment,
)
from document_search_mappo import (  # noqa: E402
    CentralSubslotCritic,
    DirectPathIntentRiskModel,
    DocumentSearchMAPPOTrainer,
    add_centered_subslot_credit,
    build_subslot_actor_observations,
    scheduled_interference_penalty_weight,
    compute_subslot_actor_advantages,
)


class DocumentSearchMAPPOTests(unittest.TestCase):
    def test_checkpoint_rejects_changed_subslot_credit_weight(self):
        config = DocumentSearchConfig(initial_target_count=19)
        original = DocumentSearchMAPPOTrainer(
            environment_config=config,
            training_config=MAPPOConfig(
                actor_hidden_dim=16,
                critic_hidden_dim=16,
                subslot_context_enabled=True,
                subslot_critic_enabled=True,
                subslot_credit_weight=0.0,
            ),
        )
        changed = DocumentSearchMAPPOTrainer(
            environment_config=config,
            training_config=MAPPOConfig(
                actor_hidden_dim=16,
                critic_hidden_dim=16,
                subslot_context_enabled=True,
                subslot_critic_enabled=True,
                subslot_credit_weight=0.5,
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            original.save_checkpoint(checkpoint, completed_scenes=1)
            with self.assertRaisesRegex(ValueError, "subslot_credit_weight"):
                changed.load_checkpoint(checkpoint)

    def test_intent_risk_is_bounded_and_excludes_inactive_transmitters(self):
        environment = DocumentSearchEnvironment(
            DocumentSearchConfig(initial_target_count=19)
        )
        model = DirectPathIntentRiskModel.from_environment(environment)
        probabilities = np.full(
            (
                environment.config.num_base_stations,
                environment.config.action_count,
            ),
            1.0 / environment.config.action_count,
            dtype=np.float32,
        )

        all_active = model.expected_risk(probabilities)
        one_active = model.expected_risk(
            probabilities,
            np.arange(environment.config.num_base_stations) == 0,
        )

        self.assertEqual(probabilities.shape, all_active.shape)
        self.assertTrue(np.all(np.isfinite(all_active)))
        self.assertGreater(float(np.max(all_active)), 0.0)
        self.assertLessEqual(float(np.max(all_active)), 1.0)
        np.testing.assert_array_equal(one_active, np.zeros_like(one_active))

    def test_tensor_intent_risk_matches_numpy_and_is_differentiable(self):
        environment = DocumentSearchEnvironment(
            DocumentSearchConfig(initial_target_count=19)
        )
        model = DirectPathIntentRiskModel.from_environment(environment)
        logits = torch.zeros(
            (2, environment.config.num_base_stations, environment.config.action_count),
            dtype=torch.float32,
            requires_grad=True,
        )
        probabilities = torch.softmax(logits, dim=-1)
        tensor_risk = model.expected_risk_tensor(probabilities, log_gain=0.0)
        numpy_risk = model.expected_risk(
            probabilities[0].detach().numpy()
        )

        np.testing.assert_allclose(
            tensor_risk[0].detach().numpy(), numpy_risk, rtol=1e-5, atol=1e-7
        )
        tensor_risk.square().sum().backward()
        self.assertIsNotNone(logits.grad)
        self.assertGreater(float(torch.max(torch.abs(logits.grad))), 0.0)

    def test_v51_updates_independent_intent_actor(self):
        trainer = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig(initial_target_count=19),
            training_config=MAPPOConfig(
                actor_hidden_dim=16,
                critic_hidden_dim=16,
                ppo_epochs=1,
                minibatch_size=512,
                intent_sharing_enabled=True,
                intent_sharing_version=2,
                intent_consistency_coefficient=0.05,
                intent_risk_log_gain=1000.0,
                device="cpu",
            ),
            seed=20260902,
        )
        self.assertIsNotNone(trainer.intent_actor)
        before = [parameter.detach().clone() for parameter in trainer.intent_actor.parameters()]
        trainer.begin_scene(seed=20260902)
        rollout = trainer.collect_cycle()

        metrics = trainer.update(rollout)

        self.assertTrue(math.isfinite(metrics["actor_loss"]))
        self.assertTrue(math.isfinite(metrics["intent_consistency_loss"]))
        self.assertTrue(
            any(
                not torch.equal(old, new.detach())
                for old, new in zip(before, trainer.intent_actor.parameters())
            )
        )

    def test_two_stage_actor_appends_one_risk_value_per_beam(self):
        config = DocumentSearchConfig(initial_target_count=19)
        trainer = DocumentSearchMAPPOTrainer(
            environment_config=config,
            training_config=MAPPOConfig(
                actor_hidden_dim=16,
                critic_hidden_dim=16,
                ppo_epochs=1,
                minibatch_size=128,
                intent_sharing_enabled=True,
                device="cpu",
            ),
            seed=20260901,
        )
        observations, _ = trainer.begin_scene(seed=20260901)

        selection = trainer._select_group_actions(
            observations,
            deterministic=True,
        )
        actor_observations = selection[1]

        self.assertEqual(
            trainer.actor_observation_dim,
            trainer.observation_dim + config.action_count,
        )
        self.assertEqual(
            actor_observations.shape,
            (
                config.num_base_stations,
                config.beams_per_group,
                trainer.actor_observation_dim,
            ),
        )
        risk = actor_observations[:, :, -config.action_count :]
        self.assertGreater(float(np.max(risk)), 0.0)
        self.assertLessEqual(float(np.max(risk)), 1.0)

    def test_checkpoint_rejects_intent_sharing_architecture_change(self):
        config = DocumentSearchConfig(initial_target_count=19)
        baseline = DocumentSearchMAPPOTrainer(
            environment_config=config,
            training_config=MAPPOConfig(
                actor_hidden_dim=16,
                critic_hidden_dim=16,
                intent_sharing_enabled=False,
                device="cpu",
            ),
            seed=1,
        )
        intent_model = DocumentSearchMAPPOTrainer(
            environment_config=config,
            training_config=MAPPOConfig(
                actor_hidden_dim=16,
                critic_hidden_dim=16,
                intent_sharing_enabled=True,
                device="cpu",
            ),
            seed=1,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "latest.pt"
            baseline.save_checkpoint(checkpoint, completed_scenes=0)
            with self.assertRaisesRegex(
                ValueError, "intent_sharing_enabled"
            ):
                intent_model.load_checkpoint(checkpoint)

    def test_v51_checkpoint_saves_intent_and_risk_signature_atomically(self):
        config = DocumentSearchConfig(initial_target_count=19)
        training = MAPPOConfig(
            actor_hidden_dim=16,
            critic_hidden_dim=16,
            intent_sharing_enabled=True,
            intent_sharing_version=2,
            intent_risk_log_gain=1000.0,
            device="cpu",
        )
        trainer = DocumentSearchMAPPOTrainer(
            environment_config=config, training_config=training, seed=2
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "latest.pt"
            trainer.save_checkpoint(checkpoint, completed_scenes=0)
            payload = torch.load(
                checkpoint, map_location="cpu", weights_only=False
            )
            self.assertIsNotNone(payload["intent_actor_state"])
            self.assertEqual(
                payload["intent_risk_model_signature"]["version"],
                DirectPathIntentRiskModel.VERSION,
            )
            self.assertFalse(checkpoint.with_name("latest.pt.tmp").exists())

            restored = DocumentSearchMAPPOTrainer(
                environment_config=config, training_config=training, seed=3
            )
            restored.load_checkpoint(checkpoint)

            mismatched = DocumentSearchMAPPOTrainer(
                environment_config=config,
                training_config=MAPPOConfig(
                    actor_hidden_dim=16,
                    critic_hidden_dim=16,
                    intent_sharing_enabled=True,
                    intent_sharing_version=2,
                    intent_risk_log_gain=10.0,
                    device="cpu",
                ),
                seed=3,
            )
            with self.assertRaisesRegex(ValueError, "风险模型"):
                mismatched.load_checkpoint(checkpoint)

    def test_interference_penalty_schedule_warms_up_ramps_and_holds(self):
        actual = [
            scheduled_interference_penalty_weight(0.02, update, 2, 4)
            for update in range(8)
        ]
        np.testing.assert_allclose(
            actual,
            [0.0, 0.0, 0.005, 0.01, 0.015, 0.02, 0.02, 0.02],
            atol=1.0e-12,
        )

    def test_central_subslot_critic_reads_joint_context(self):
        critic = CentralSubslotCritic(
            num_agents=3,
            observation_dim=4,
            action_dim=5,
            hidden_dim=8,
        )
        observations = torch.zeros((2, 3, 4), dtype=torch.float32)
        progress = torch.tensor([[0.0], [0.5]], dtype=torch.float32)
        selected = torch.zeros((2, 3, 5), dtype=torch.bool)
        selected[1, :, 2] = True

        outputs = critic(observations, progress, selected)

        self.assertEqual(outputs.shape, (2, 4))
        self.assertEqual(critic.input_dim, 28)

    def test_centered_credit_preserves_subslot_critic_group_mean(self):
        advantages = np.full((1, 1, 4), 0.3, dtype=np.float32)
        rewards = np.asarray([[[0.4, 0.2, 0.0, 99.0]]], dtype=np.float32)
        valid = np.asarray([[[True, True, True, False]]])

        adjusted = add_centered_subslot_credit(
            advantages,
            rewards,
            valid,
            subslot_credit_weight=0.1,
        )

        self.assertAlmostEqual(float(np.mean(adjusted[valid])), 0.3, places=6)
        self.assertEqual(float(adjusted[0, 0, 3]), 0.0)

    def test_subslot_actor_observation_contains_progress_and_prior_actions(self):
        observations = np.zeros((2, 3), dtype=np.float32)
        selected = np.zeros((2, 5), dtype=bool)
        selected[0, 2] = True

        contextual = build_subslot_actor_observations(
            observations,
            selected,
            subslot=3,
            beams_per_group=8,
        )

        self.assertEqual(contextual.shape, (2, 9))
        np.testing.assert_allclose(contextual[:, 3], 3.0 / 7.0)
        np.testing.assert_array_equal(contextual[:, 4:], selected)

    def test_subslot_credit_centers_only_valid_actions_within_each_group(self):
        group_advantages = np.array([[0.4]], dtype=np.float32)
        subslot_rewards = np.array(
            [[[0.3, 0.1, 0.0, 0.0, 9.0, 9.0, 9.0, 9.0]]],
            dtype=np.float32,
        )
        valid = np.array(
            [[[True, True, True, True, False, False, False, False]]]
        )

        advantages = compute_subslot_actor_advantages(
            group_advantages,
            subslot_rewards,
            valid,
            subslot_credit_weight=0.5,
        )

        self.assertTrue(np.all(advantages[~valid] == 0.0))
        self.assertAlmostEqual(
            float(np.mean(advantages[valid])),
            0.4,
            places=6,
        )
        self.assertGreater(float(advantages[0, 0, 0]), 0.4)
        self.assertLess(float(advantages[0, 0, 2]), 0.4)

        legacy = compute_subslot_actor_advantages(
            group_advantages,
            subslot_rewards,
            valid,
            subslot_credit_weight=0.0,
        )
        np.testing.assert_allclose(legacy[valid], 0.4)

    def test_checkpoint_rejects_different_physical_profile(self):
        training = MAPPOConfig(
            actor_hidden_dim=16,
            critic_hidden_dim=16,
            ppo_epochs=1,
            minibatch_size=128,
            device="cpu",
        )
        trainer = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig.fixed_1095_debug(),
            training_config=training,
            seed=20260824,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "latest.pt"
            trainer.save_checkpoint(
                checkpoint,
                completed_scenes=1,
                physical_profile_id="old-10kw-profile",
            )
            with self.assertRaisesRegex(ValueError, "physical_profile_id"):
                trainer.load_checkpoint(
                    checkpoint,
                    expected_physical_profile_id="eirp70-profile",
                )

    def test_checkpoint_rejects_subslot_critic_architecture_change(self):
        common = dict(
            actor_hidden_dim=16,
            critic_hidden_dim=16,
            ppo_epochs=1,
            minibatch_size=128,
            subslot_context_enabled=True,
            device="cpu",
        )
        group_critic = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig(initial_target_count=19),
            training_config=MAPPOConfig(
                **common,
                subslot_critic_enabled=False,
            ),
            seed=20260831,
        )
        subslot_critic = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig(initial_target_count=19),
            training_config=MAPPOConfig(
                **common,
                subslot_critic_enabled=True,
            ),
            seed=20260831,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "latest.pt"
            group_critic.save_checkpoint(checkpoint, completed_scenes=0)
            with self.assertRaisesRegex(ValueError, "subslot_critic_enabled"):
                subslot_critic.load_checkpoint(checkpoint)

    def test_checkpoint_rejects_suspicious_measurement_v4_change(self):
        training = MAPPOConfig(
            actor_hidden_dim=16,
            critic_hidden_dim=16,
            ppo_epochs=1,
            minibatch_size=128,
            device="cpu",
        )
        v1 = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig(
                initial_target_count=19,
                suspicious_observation_enabled=True,
            ),
            training_config=training,
            seed=20260807,
        )
        v4 = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig(
                initial_target_count=19,
                suspicious_observation_enabled=True,
                suspicious_measurement_observation_enabled=True,
            ),
            training_config=training,
            seed=20260807,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "latest.pt"
            v1.save_checkpoint(checkpoint, completed_scenes=0)
            with self.assertRaisesRegex(
                ValueError, "suspicious_measurement_observation_enabled"
            ):
                v4.load_checkpoint(checkpoint)

    def test_one_rollout_is_an_autoregressive_non_repeating_search_cycle(self):
        trainer = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig(initial_target_count=19),
            training_config=MAPPOConfig(
                actor_hidden_dim=32,
                critic_hidden_dim=32,
                ppo_epochs=1,
                minibatch_size=128,
                subslot_credit_weight=0.5,
                device="cpu",
            ),
            seed=20260807,
        )
        trainer.begin_scene(seed=20260807)

        rollout = trainer.collect_cycle()

        self.assertEqual(rollout.actions.shape, (19, 19, 8))
        self.assertEqual(rollout.subslot_rewards_by_agent.shape, (19, 19, 8))
        np.testing.assert_allclose(
            rollout.subslot_rewards_by_agent.sum(axis=2),
            rollout.rewards_by_agent,
            rtol=1.0e-6,
            atol=1.0e-7,
        )
        for station in range(19):
            selected = rollout.actions[:, station, :].reshape(-1)
            selected = selected[selected >= 0]
            self.assertEqual(len(selected), 149)
            self.assertEqual(len(np.unique(selected)), 149)
        self.assertTrue(rollout.truncated)
        self.assertFalse(bool(rollout.terminated[-1]))
        self.assertTrue(math.isfinite(rollout.bootstrap_value))

        metrics = trainer.update(rollout)
        self.assertTrue(math.isfinite(metrics["actor_loss"]))
        self.assertTrue(math.isfinite(metrics["critic_loss"]))
        self.assertIn("subslot_credit_adjustment_std", metrics)

    def test_contextual_actor_rollout_records_each_subslot_decision_state(self):
        trainer = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig(initial_target_count=19),
            training_config=MAPPOConfig(
                actor_hidden_dim=16,
                critic_hidden_dim=16,
                ppo_epochs=1,
                minibatch_size=512,
                subslot_credit_weight=0.25,
                subslot_context_enabled=True,
                device="cpu",
            ),
            seed=20260831,
        )
        trainer.begin_scene(seed=20260831)

        rollout = trainer.collect_cycle(deterministic=True)

        self.assertEqual(trainer.observation_dim, 1050)
        self.assertEqual(trainer.actor_observation_dim, 1200)
        self.assertEqual(rollout.actor_observations.shape, (19, 19, 8, 1200))
        progress_index = trainer.observation_dim
        history_start = progress_index + 1
        np.testing.assert_allclose(
            rollout.actor_observations[0, 0, :, progress_index],
            np.arange(8, dtype=np.float32) / 7.0,
        )
        for subslot in range(8):
            history = rollout.actor_observations[
                0,
                0,
                subslot,
                history_start:,
            ]
            expected_actions = rollout.actions[0, 0, :subslot]
            self.assertEqual(int(history.sum()), subslot)
            if subslot:
                self.assertTrue(np.all(history[expected_actions] == 1.0))

        metrics = trainer.update(rollout)
        self.assertTrue(math.isfinite(metrics["actor_loss"]))
        self.assertTrue(math.isfinite(metrics["critic_loss"]))
        self.assertTrue(metrics["subslot_context_enabled"])

    def test_true_subslot_critic_uses_152_value_states_per_cycle(self):
        trainer = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig(initial_target_count=19),
            training_config=MAPPOConfig(
                actor_hidden_dim=16,
                critic_hidden_dim=16,
                ppo_epochs=1,
                minibatch_size=512,
                subslot_credit_weight=0.1,
                subslot_context_enabled=True,
                subslot_critic_enabled=True,
                device="cpu",
            ),
            seed=20260831,
        )
        trainer.begin_scene(seed=20260831)

        rollout = trainer.collect_cycle(deterministic=True)

        self.assertEqual(rollout.values.shape, (19, 8))
        self.assertEqual(rollout.local_values.shape, (19, 8, 19))
        self.assertEqual(
            rollout.selected_in_group_masks.shape,
            (19, 19, 8, 149),
        )
        self.assertEqual(trainer.critic.input_dim, 22782)
        self.assertEqual(
            int(rollout.selected_in_group_masks[0, 0, 7].sum()),
            7,
        )

        metrics = trainer.update(rollout)
        self.assertTrue(math.isfinite(metrics["actor_loss"]))
        self.assertTrue(math.isfinite(metrics["critic_loss"]))
        self.assertTrue(metrics["subslot_critic_enabled"])
        self.assertAlmostEqual(metrics["subslot_credit_weight"], 0.1)
        self.assertAlmostEqual(metrics["subslot_gamma"] ** 8, 0.99)

    def test_true_subslot_critic_and_v2_intent_sharing_work_together(self):
        trainer = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig(initial_target_count=19),
            training_config=MAPPOConfig(
                actor_hidden_dim=16,
                critic_hidden_dim=16,
                ppo_epochs=1,
                minibatch_size=512,
                subslot_credit_weight=0.0,
                subslot_context_enabled=True,
                subslot_critic_enabled=True,
                intent_sharing_enabled=True,
                intent_sharing_version=2,
                device="cpu",
            ),
            seed=20260903,
        )
        trainer.begin_scene(seed=20260903)

        rollout = trainer.collect_cycle(deterministic=True)

        self.assertEqual(trainer.observation_dim, 1050)
        self.assertEqual(trainer.base_actor_observation_dim, 1200)
        self.assertEqual(trainer.actor_observation_dim, 1349)
        self.assertEqual(rollout.actor_observations.shape, (19, 19, 8, 1349))
        self.assertIsNotNone(trainer.intent_actor)
        metrics = trainer.update(rollout)
        self.assertTrue(math.isfinite(metrics["actor_loss"]))
        self.assertTrue(math.isfinite(metrics["critic_loss"]))
        self.assertTrue(metrics["subslot_critic_enabled"])
        self.assertAlmostEqual(metrics["subslot_credit_weight"], 0.0)

    def test_checkpoint_rejects_different_static_scene_semantics(self):
        training = MAPPOConfig(
            actor_hidden_dim=16,
            critic_hidden_dim=16,
            ppo_epochs=1,
            minibatch_size=128,
            device="cpu",
        )
        fixed = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig.fixed_1095_debug(),
            training_config=training,
            seed=20260807,
        )
        moving = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig(
                initial_target_count=1095,
                bandwidth_hz=200e6,
                detection_mode="multi-station-fusion",
                oracle_count_normalization=1095 / 19,
            ),
            training_config=training,
            seed=20260807,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "latest.pt"
            fixed.save_checkpoint(checkpoint, completed_scenes=0)
            with self.assertRaisesRegex(ValueError, "static_target_positions"):
                moving.load_checkpoint(checkpoint)

    def test_checkpoint_rejects_different_interference_reward(self):
        training = MAPPOConfig(
            actor_hidden_dim=16,
            critic_hidden_dim=16,
            ppo_epochs=1,
            minibatch_size=128,
            device="cpu",
        )
        baseline = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig.fixed_1095_debug(),
            training_config=training,
            seed=20260807,
        )
        penalized = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig.fixed_1095_debug(
                interference_penalty_weight=0.03,
            ),
            training_config=training,
            seed=20260807,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "latest.pt"
            baseline.save_checkpoint(checkpoint, completed_scenes=0)
            with self.assertRaisesRegex(
                ValueError, "interference_penalty_weight"
            ):
                penalized.load_checkpoint(checkpoint)

    def test_checkpoint_rejects_different_inter_bs_stress_gain(self):
        training = MAPPOConfig(
            actor_hidden_dim=16,
            critic_hidden_dim=16,
            ppo_epochs=1,
            minibatch_size=128,
            device="cpu",
        )
        baseline = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig.fixed_1095_debug(),
            training_config=training,
            seed=20260807,
        )
        stressed = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig.fixed_1095_debug(
                inter_bs_interference_gain_db=6.0,
            ),
            training_config=training,
            seed=20260807,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "latest.pt"
            baseline.save_checkpoint(checkpoint, completed_scenes=0)
            with self.assertRaisesRegex(
                ValueError, "inter_bs_interference_gain_db"
            ):
                stressed.load_checkpoint(checkpoint)

    def test_checkpoint_rejects_suspicious_observation_dimension_change(self):
        training = MAPPOConfig(
            actor_hidden_dim=16,
            critic_hidden_dim=16,
            ppo_epochs=1,
            minibatch_size=128,
            device="cpu",
        )
        baseline = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig.fixed_1095_debug(),
            training_config=training,
            seed=20260807,
        )
        suspicious = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig.fixed_1095_debug(
                suspicious_observation_enabled=True,
            ),
            training_config=training,
            seed=20260807,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "latest.pt"
            baseline.save_checkpoint(checkpoint, completed_scenes=0)
            with self.assertRaisesRegex(
                ValueError, "suspicious_observation_enabled"
            ):
                suspicious.load_checkpoint(checkpoint)

    def test_checkpoint_rejects_suspicious_neighbor_observation_change(self):
        training = MAPPOConfig(
            actor_hidden_dim=16,
            critic_hidden_dim=16,
            ppo_epochs=1,
            minibatch_size=128,
            device="cpu",
        )
        raw_only = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig.fixed_1095_debug(
                suspicious_observation_enabled=True,
            ),
            training_config=training,
            seed=20260807,
        )
        with_neighbours = DocumentSearchMAPPOTrainer(
            environment_config=DocumentSearchConfig.fixed_1095_debug(
                suspicious_observation_enabled=True,
                suspicious_neighbor_observation_enabled=True,
            ),
            training_config=training,
            seed=20260807,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "latest.pt"
            raw_only.save_checkpoint(checkpoint, completed_scenes=0)
            with self.assertRaisesRegex(
                ValueError, "suspicious_neighbor_observation_enabled"
            ):
                with_neighbours.load_checkpoint(checkpoint)


if __name__ == "__main__":
    unittest.main()
