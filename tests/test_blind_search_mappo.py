import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


RL_DIR = Path(__file__).resolve().parents[1] / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_environment import (  # noqa: E402
    BlindSearchConfig,
    BlindSearchEnvironment,
    ScanFeedback,
)
from blind_search_mappo import (  # noqa: E402
    BlindSearchMAPPOTrainer,
    CentralCritic,
    CounterfactualCritic,
    MAPPOConfig,
    combine_credit_advantages,
    compute_counterfactual_advantages,
    compute_gae,
    compute_multi_agent_gae,
    scheduled_counterfactual_weight,
)
from blind_search_rewards import ObservableRewardConfig  # noqa: E402


class BlindSearchMAPPOTests(unittest.TestCase):
    def test_credit_assignment_requires_a_positive_weight(self):
        with self.assertRaisesRegex(ValueError, "advantage"):
            MAPPOConfig(
                local_advantage_weight=0.0,
                team_advantage_weight=0.0,
            )

    def test_counterfactual_credit_weight_must_be_a_probability(self):
        with self.assertRaisesRegex(ValueError, "counterfactual"):
            MAPPOConfig(counterfactual_advantage_weight=1.1)

    def test_counterfactual_weight_warms_up_then_ramps_linearly(self):
        effective_weights = [
            scheduled_counterfactual_weight(
                target_weight=0.5,
                completed_updates=completed_updates,
                warmup_updates=8,
                ramp_updates=16,
            )
            for completed_updates in (0, 7, 8, 11, 15, 23, 24)
        ]

        np.testing.assert_allclose(
            effective_weights,
            [0.0, 0.0, 0.03125, 0.125, 0.25, 0.5, 0.5],
        )

    def test_evaluation_policy_is_deterministic_and_obeys_action_masks(self):
        config = BlindSearchConfig(initial_target_count=1)
        trainer = BlindSearchMAPPOTrainer(
            environment_config=config,
            training_config=MAPPOConfig(
                actor_hidden_dim=8,
                critic_hidden_dim=8,
                device="cpu",
            ),
            seed=7,
        )
        observations, _ = trainer.environment.reset(seed=11)
        masks = trainer.environment.action_masks()
        masks[:, 0] = False
        policy = trainer.evaluation_policy()

        policy.reset(seed=123)
        probabilities = policy.action_probabilities(observations, masks)
        first = policy.act(observations, masks)
        second = policy.act(observations, masks)

        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all(masks[np.arange(config.num_base_stations), first]))
        np.testing.assert_allclose(
            np.sum(probabilities, axis=1),
            1.0,
            atol=1e-6,
        )
        self.assertTrue(np.all(probabilities[~masks] == 0.0))

    def test_seeded_sampling_policy_replays_the_same_action_sequence(self):
        config = BlindSearchConfig(initial_target_count=1)
        trainer = BlindSearchMAPPOTrainer(
            environment_config=config,
            training_config=MAPPOConfig(
                actor_hidden_dim=8,
                critic_hidden_dim=8,
                device="cpu",
            ),
            seed=7,
        )
        observations, _ = trainer.environment.reset(seed=11)
        masks = trainer.environment.action_masks()
        policy = trainer.evaluation_policy(deterministic=False)
        global_rng_state = torch.get_rng_state().clone()

        policy.reset(seed=123)
        first = [policy.act(observations, masks) for _ in range(4)]
        policy.reset(seed=123)
        replay = [policy.act(observations, masks) for _ in range(4)]

        np.testing.assert_array_equal(first, replay)
        self.assertTrue(torch.equal(torch.get_rng_state(), global_rng_state))

    def test_execution_policy_uses_reproducible_sampling_not_argmax(self):
        config = BlindSearchConfig(initial_target_count=1)
        trainer = BlindSearchMAPPOTrainer(
            environment_config=config,
            training_config=MAPPOConfig(
                actor_hidden_dim=8,
                critic_hidden_dim=8,
                device="cpu",
            ),
            seed=7,
        )
        for parameter in trainer.actor.parameters():
            parameter.data.zero_()
        observations, _ = trainer.environment.reset(seed=11)
        masks = trainer.environment.action_masks()
        policy = trainer.execution_policy()

        policy.reset(seed=123)
        first = [policy.act(observations, masks) for _ in range(4)]
        policy.reset(seed=123)
        replay = [policy.act(observations, masks) for _ in range(4)]

        np.testing.assert_array_equal(first, replay)
        self.assertGreater(np.unique(np.asarray(first)).size, 1)

    def test_fixed_window_overfit_replays_the_same_first_window(self):
        trainer = BlindSearchMAPPOTrainer(
            environment_config=BlindSearchConfig(initial_target_count=2),
            training_config=MAPPOConfig(
                actor_hidden_dim=8,
                critic_hidden_dim=8,
                ppo_epochs=1,
                minibatch_size=2048,
                device="cpu",
            ),
            seed=17,
        )

        metrics = trainer.overfit_fixed_window(
            scene_seed=29,
            iterations=3,
        )

        self.assertEqual(len(metrics), 3)
        self.assertEqual(trainer.update_count, 3)
        self.assertEqual(
            [item["start_scene_slot"] for item in metrics],
            [0, 0, 0],
        )
        self.assertEqual(
            [item["end_scene_slot"] for item in metrics],
            [64, 64, 64],
        )
        self.assertTrue(all(item["truncated"] for item in metrics))
        self.assertTrue(all(not item["terminated"] for item in metrics))

    def test_mixed_credit_gives_agents_different_actor_advantages(self):
        mixed = combine_credit_advantages(
            team_advantages=np.array([0.0, 0.0]),
            local_advantages=np.array(
                [
                    [2.0, 0.0],
                    [1.0, 0.0],
                ]
            ),
            local_weight=0.5,
            team_weight=0.5,
        )

        self.assertEqual(mixed.shape, (2, 2))
        self.assertTrue(np.all(mixed[:, 0] > mixed[:, 1]))

    def test_counterfactual_advantage_compares_selected_action_with_policy(self):
        q_values = torch.tensor(
            [[
                [1.0, 3.0, 2.0],
                [4.0, 0.0, 2.0],
            ]]
        )
        action_probabilities = torch.tensor(
            [[
                [0.25, 0.50, 0.25],
                [0.50, 0.25, 0.25],
            ]]
        )
        selected_actions = torch.tensor([[1, 2]])

        advantages = compute_counterfactual_advantages(
            q_values=q_values,
            action_probabilities=action_probabilities,
            selected_actions=selected_actions,
        )

        torch.testing.assert_close(
            advantages,
            torch.tensor([[0.75, -0.5]]),
        )

    def test_central_critic_outputs_team_and_per_agent_values(self):
        critic = CentralCritic(
            num_agents=19,
            observation_dim=3,
            hidden_dim=8,
        )

        values = critic(torch.zeros((19, 3)))

        self.assertEqual(values.shape, (20,))

    def test_counterfactual_critic_outputs_all_actions_without_own_action_leak(self):
        critic = CounterfactualCritic(
            num_agents=3,
            observation_dim=4,
            action_dim=5,
            hidden_dim=8,
            action_embedding_dim=3,
        )
        observations = torch.zeros((2, 3, 4))
        joint_actions = torch.tensor([[0, 1, 2], [3, 4, 0]])

        original = critic(observations, joint_actions)
        changed = joint_actions.clone()
        changed[:, 0] = torch.tensor([4, 1])
        after_own_action_change = critic(observations, changed)

        self.assertEqual(original.shape, (2, 3, 5))
        torch.testing.assert_close(
            original[:, 0],
            after_own_action_change[:, 0],
        )

    def test_new_counterfactual_critic_starts_with_neutral_credit(self):
        critic = CounterfactualCritic(
            num_agents=3,
            observation_dim=4,
            action_dim=5,
            hidden_dim=8,
            action_embedding_dim=3,
        )

        q_values = critic(
            torch.randn((2, 3, 4)),
            torch.tensor([[0, 1, 2], [3, 4, 0]]),
        )

        torch.testing.assert_close(q_values, torch.zeros_like(q_values))

    def test_multi_agent_gae_preserves_distinct_local_rewards_and_bootstrap(self):
        advantages, returns = compute_multi_agent_gae(
            rewards=np.array(
                [
                    [1.0, 0.0],
                    [0.0, 2.0],
                ]
            ),
            values=np.zeros((2, 2)),
            terminated=np.array([False, False]),
            bootstrap_values=np.array([10.0, 20.0]),
            gamma=1.0,
            gae_lambda=1.0,
        )

        np.testing.assert_allclose(
            advantages,
            np.array(
                [
                    [11.0, 22.0],
                    [10.0, 22.0],
                ]
            ),
        )
        np.testing.assert_allclose(returns, advantages)

    def test_observable_reward_is_computed_from_post_action_measurement(self):
        class ConstantFeedback:
            def reset_scene(self, seed):
                self.seed = seed

            def measure(self, **kwargs):
                station_count = len(kwargs["base_station_positions_m"])
                return ScanFeedback(
                    detection_count=np.full(station_count, 2.0),
                    new_detection_count=np.ones(station_count),
                    mean_measured_sinr_db=np.full(station_count, -5.0),
                    max_measured_sinr_db=np.full(station_count, -2.0),
                    iot_db=np.full(station_count, 5.0),
                )

        environment_config = BlindSearchConfig(initial_target_count=1)
        environment = BlindSearchEnvironment(
            environment_config,
            feedback_provider=ConstantFeedback(),
        )
        trainer = BlindSearchMAPPOTrainer(
            environment_config=environment_config,
            training_config=MAPPOConfig(
                actor_hidden_dim=16,
                critic_hidden_dim=16,
                device="cpu",
            ),
            environment=environment,
            observable_reward_config=ObservableRewardConfig(
                new_detection_weight=2.0,
                team_new_detection_weight=0.0,
                weak_measurement_weight=0.0,
                iot_penalty_weight=0.0,
                short_repeat_penalty_weight=0.0,
                immediate_repeat_penalty_weight=0.0,
            ),
        )
        trainer.begin_scene(seed=16)

        rollout = trainer.collect_window(deterministic=True)
        expected_new_reward = 2.0 * (1.0 - np.exp(-1.0))

        np.testing.assert_allclose(
            rollout.rewards_by_agent,
            expected_new_reward,
        )
        np.testing.assert_allclose(
            rollout.reward_components["local_new_detection"],
            expected_new_reward,
        )
        metrics = trainer.update(rollout)
        self.assertAlmostEqual(
            metrics["reward_local_new_detection_mean"],
            expected_new_reward,
            places=6,
        )

    def test_trainer_uses_measurements_from_injected_environment(self):
        class ConstantFeedback:
            def reset_scene(self, seed):
                self.seed = seed

            def measure(self, **kwargs):
                station_count = len(kwargs["base_station_positions_m"])
                return ScanFeedback(
                    new_detection_count=np.ones(station_count),
                    mean_measured_sinr_db=np.full(station_count, 3.0),
                    max_measured_sinr_db=np.full(station_count, 6.0),
                    iot_db=np.full(station_count, -2.0),
                )

        environment_config = BlindSearchConfig(initial_target_count=8)
        environment = BlindSearchEnvironment(
            environment_config,
            feedback_provider=ConstantFeedback(),
        )
        trainer = BlindSearchMAPPOTrainer(
            environment_config=environment_config,
            training_config=MAPPOConfig(
                actor_hidden_dim=32,
                critic_hidden_dim=32,
                ppo_epochs=1,
                minibatch_size=64,
                device="cpu",
            ),
            environment=environment,
            seed=2025,
        )
        trainer.begin_scene(seed=12)

        rollout = trainer.collect_window(deterministic=True)
        count_slice = environment.observation_layout[
            "beam_new_detection_count"
        ]

        self.assertTrue(
            np.any(rollout.next_observations[:, count_slice] == 1.0)
        )
        np.testing.assert_allclose(
            rollout.next_observations[
                :,
                environment.observation_layout["iot_db"],
            ],
            -2.0,
        )

    def test_rollout_window_truncation_bootstraps_from_next_state_value(self):
        advantages, returns = compute_gae(
            rewards=np.asarray([1.0, 1.0]),
            values=np.asarray([10.0, 20.0]),
            terminated=np.asarray([False, False]),
            bootstrap_value=30.0,
            gamma=1.0,
            gae_lambda=1.0,
        )

        np.testing.assert_allclose(advantages, np.asarray([22.0, 11.0]))
        np.testing.assert_allclose(returns, np.asarray([32.0, 31.0]))

    def test_scene_termination_does_not_bootstrap_from_next_scene(self):
        advantages, returns = compute_gae(
            rewards=np.asarray([1.0]),
            values=np.asarray([10.0]),
            terminated=np.asarray([True]),
            bootstrap_value=999.0,
            gamma=1.0,
            gae_lambda=1.0,
        )

        np.testing.assert_allclose(advantages, np.asarray([-9.0]))
        np.testing.assert_allclose(returns, np.asarray([1.0]))

    def test_rollout_collects_64_slots_without_resetting_the_scene(self):
        trainer = BlindSearchMAPPOTrainer(
            environment_config=BlindSearchConfig(initial_target_count=8),
            training_config=MAPPOConfig(
                actor_hidden_dim=32,
                critic_hidden_dim=32,
                ppo_epochs=1,
                minibatch_size=64,
                device="cpu",
            ),
            seed=2026,
        )
        trainer.begin_scene(seed=123)

        first = trainer.collect_window(deterministic=True)
        second = trainer.collect_window(deterministic=True)

        self.assertEqual(first.observations.shape[:2], (64, 19))
        self.assertEqual(first.actions.shape, (64, 19))
        self.assertEqual(first.local_rewards_by_agent.shape, (64, 19))
        self.assertEqual(first.local_values.shape, (64, 19))
        self.assertEqual(first.local_bootstrap_values.shape, (19,))
        self.assertFalse(first.terminated[-1])
        self.assertTrue(first.truncated)
        self.assertTrue(np.isfinite(first.bootstrap_value))
        self.assertTrue(np.all(np.isfinite(first.local_bootstrap_values)))
        self.assertEqual(first.start_scene_slot, 0)
        self.assertEqual(first.end_scene_slot, 64)
        self.assertEqual(second.start_scene_slot, 64)
        self.assertEqual(second.end_scene_slot, 128)
        self.assertEqual(second.scene_id, first.scene_id)

    def test_ppo_update_changes_the_shared_actor(self):
        trainer = BlindSearchMAPPOTrainer(
            environment_config=BlindSearchConfig(initial_target_count=8),
            training_config=MAPPOConfig(
                actor_hidden_dim=32,
                critic_hidden_dim=32,
                ppo_epochs=1,
                minibatch_size=64,
                device="cpu",
            ),
            seed=2027,
        )
        trainer.begin_scene(seed=456)
        rollout = trainer.collect_window()
        before = [
            parameter.detach().clone()
            for parameter in trainer.actor.parameters()
        ]

        metrics = trainer.update(rollout)

        changed = any(
            not np.array_equal(
                old.cpu().numpy(),
                new.detach().cpu().numpy(),
            )
            for old, new in zip(before, trainer.actor.parameters())
        )
        self.assertTrue(changed)
        self.assertEqual(trainer.update_count, 1)
        self.assertTrue(np.isfinite(metrics["actor_loss"]))
        self.assertTrue(np.isfinite(metrics["critic_loss"]))

    def test_counterfactual_credit_trains_action_critic_and_reports_metrics(self):
        trainer = BlindSearchMAPPOTrainer(
            environment_config=BlindSearchConfig(initial_target_count=4),
            training_config=MAPPOConfig(
                actor_hidden_dim=16,
                critic_hidden_dim=16,
                counterfactual_advantage_weight=0.5,
                counterfactual_action_embedding_dim=4,
                ppo_epochs=1,
                minibatch_size=128,
                device="cpu",
            ),
            seed=2029,
        )
        trainer.begin_scene(seed=790)
        rollout = trainer.collect_window()
        self.assertIsNotNone(trainer.counterfactual_critic)
        before = [
            parameter.detach().clone()
            for parameter in trainer.counterfactual_critic.parameters()
        ]

        metrics = trainer.update(rollout)

        changed = any(
            not torch.equal(old, new.detach())
            for old, new in zip(
                before,
                trainer.counterfactual_critic.parameters(),
            )
        )
        self.assertTrue(changed)
        self.assertTrue(np.isfinite(metrics["counterfactual_critic_loss"]))
        self.assertTrue(np.isfinite(metrics["counterfactual_advantage_std"]))
        self.assertEqual(metrics["counterfactual_advantage_weight"], 0.5)
        self.assertEqual(metrics["effective_counterfactual_weight"], 0.0)
        self.assertEqual(metrics["counterfactual_warmup_updates"], 8)
        self.assertEqual(metrics["counterfactual_ramp_updates"], 16)

    def test_counterfactual_credit_uses_first_ramp_weight_after_warmup(self):
        trainer = BlindSearchMAPPOTrainer(
            environment_config=BlindSearchConfig(initial_target_count=2),
            training_config=MAPPOConfig(
                actor_hidden_dim=8,
                critic_hidden_dim=8,
                counterfactual_advantage_weight=0.5,
                counterfactual_action_embedding_dim=4,
                ppo_epochs=1,
                minibatch_size=256,
                device="cpu",
            ),
            seed=2032,
        )
        trainer.update_count = 8
        trainer.begin_scene(seed=790)

        metrics = trainer.update(trainer.collect_window())

        self.assertEqual(metrics["effective_counterfactual_weight"], 0.03125)

    def test_zero_counterfactual_weight_keeps_the_existing_training_path(self):
        implicit = BlindSearchMAPPOTrainer(
            environment_config=BlindSearchConfig(initial_target_count=2),
            training_config=MAPPOConfig(
                actor_hidden_dim=8,
                critic_hidden_dim=8,
                device="cpu",
            ),
            seed=2030,
        )
        explicit = BlindSearchMAPPOTrainer(
            environment_config=BlindSearchConfig(initial_target_count=2),
            training_config=MAPPOConfig(
                actor_hidden_dim=8,
                critic_hidden_dim=8,
                counterfactual_advantage_weight=0.0,
                device="cpu",
            ),
            seed=2030,
        )

        self.assertIsNone(implicit.counterfactual_critic)
        self.assertIsNone(explicit.counterfactual_critic)
        for first, second in zip(
            implicit.actor.parameters(),
            explicit.actor.parameters(),
        ):
            torch.testing.assert_close(first, second)
        for first, second in zip(
            implicit.critic.parameters(),
            explicit.critic.parameters(),
        ):
            torch.testing.assert_close(first, second)

    def test_paired_seed_keeps_initial_actions_equal_with_counterfactual_credit(self):
        def collect_actions(counterfactual_weight):
            trainer = BlindSearchMAPPOTrainer(
                environment_config=BlindSearchConfig(initial_target_count=2),
                training_config=MAPPOConfig(
                    actor_hidden_dim=8,
                    critic_hidden_dim=8,
                    counterfactual_advantage_weight=counterfactual_weight,
                    counterfactual_action_embedding_dim=4,
                    device="cpu",
                ),
                seed=2031,
            )
            trainer.begin_scene(seed=9001)
            return trainer.collect_window().actions

        baseline_actions = collect_actions(0.0)
        counterfactual_actions = collect_actions(0.5)

        np.testing.assert_array_equal(
            baseline_actions,
            counterfactual_actions,
        )

    def test_smoke_reward_prefers_unscanned_beams_over_immediate_repeats(self):
        trainer = BlindSearchMAPPOTrainer(
            environment_config=BlindSearchConfig(initial_target_count=8),
            training_config=MAPPOConfig(
                actor_hidden_dim=16,
                critic_hidden_dim=16,
                device="cpu",
            ),
            seed=2028,
        )
        observations, _ = trainer.begin_scene(seed=789)
        actions = np.zeros(19, dtype=np.int64)
        first_rewards = trainer.compute_proxy_rewards(observations, actions)
        repeated_observations, _, _, _, _ = trainer.environment.step(actions)

        repeated_rewards = trainer.compute_proxy_rewards(
            repeated_observations,
            actions,
        )

        self.assertTrue(np.all(first_rewards > repeated_rewards))
        np.testing.assert_allclose(first_rewards, 1.0)
        np.testing.assert_allclose(repeated_rewards, -0.25)

    def test_one_scene_performs_eight_updates_before_reset(self):
        trainer = BlindSearchMAPPOTrainer(
            environment_config=BlindSearchConfig(initial_target_count=8),
            training_config=MAPPOConfig(
                actor_hidden_dim=16,
                critic_hidden_dim=16,
                ppo_epochs=1,
                minibatch_size=2048,
                device="cpu",
            ),
            seed=2029,
        )

        metrics = trainer.train_scene(scene_seed=321)

        self.assertEqual(len(metrics), 8)
        self.assertEqual(trainer.update_count, 8)
        self.assertEqual(
            [item["end_scene_slot"] for item in metrics],
            [64, 128, 192, 256, 320, 384, 448, 512],
        )
        self.assertTrue(all(item["truncated"] for item in metrics[:7]))
        self.assertTrue(metrics[-1]["terminated"])

    def test_scene_boundary_checkpoint_restores_training_state(self):
        environment_config = BlindSearchConfig(initial_target_count=8)
        training_config = MAPPOConfig(
            actor_hidden_dim=16,
            critic_hidden_dim=16,
            ppo_epochs=1,
            minibatch_size=2048,
            device="cpu",
        )
        trainer = BlindSearchMAPPOTrainer(
            environment_config=environment_config,
            training_config=training_config,
            seed=2030,
        )
        trainer.train_scene(scene_seed=654)
        expected_parameter = next(trainer.actor.parameters()).detach().clone()

        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = Path(temporary_dir) / "checkpoint.pt"
            trainer.save_checkpoint(checkpoint_path, completed_scenes=1)
            restored = BlindSearchMAPPOTrainer(
                environment_config=environment_config,
                training_config=training_config,
                seed=9999,
            )
            metadata = restored.load_checkpoint(checkpoint_path)

        np.testing.assert_allclose(
            next(restored.actor.parameters()).detach().cpu().numpy(),
            expected_parameter.cpu().numpy(),
        )
        self.assertEqual(restored.update_count, 8)
        self.assertEqual(metadata["completed_scenes"], 1)

    def test_counterfactual_checkpoint_restores_critic_and_optimizer(self):
        environment_config = BlindSearchConfig(initial_target_count=1)
        training_config = MAPPOConfig(
            actor_hidden_dim=8,
            critic_hidden_dim=8,
            counterfactual_advantage_weight=0.5,
            counterfactual_action_embedding_dim=4,
            device="cpu",
        )
        original = BlindSearchMAPPOTrainer(
            environment_config=environment_config,
            training_config=training_config,
            seed=31,
        )

        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = Path(temporary_dir) / "counterfactual.pt"
            original.save_checkpoint(checkpoint_path, completed_scenes=0)
            restored = BlindSearchMAPPOTrainer(
                environment_config=environment_config,
                training_config=training_config,
                seed=99,
            )
            restored.load_checkpoint(checkpoint_path)

        for first, second in zip(
            original.counterfactual_critic.parameters(),
            restored.counterfactual_critic.parameters(),
        ):
            torch.testing.assert_close(first, second)
        self.assertEqual(
            original.counterfactual_critic_optimizer.state_dict()[
                "param_groups"
            ],
            restored.counterfactual_critic_optimizer.state_dict()[
                "param_groups"
            ],
        )

    def test_zero_weight_restores_checkpoint_created_before_credit_schedule(self):
        environment_config = BlindSearchConfig(initial_target_count=1)
        training_config = MAPPOConfig(
            actor_hidden_dim=8,
            critic_hidden_dim=8,
            device="cpu",
        )
        original = BlindSearchMAPPOTrainer(
            environment_config=environment_config,
            training_config=training_config,
            seed=41,
        )

        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = Path(temporary_dir) / "legacy_baseline.pt"
            original.save_checkpoint(checkpoint_path, completed_scenes=0)
            payload = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=False,
            )
            payload["training_config"].pop(
                "counterfactual_warmup_updates",
                None,
            )
            payload["training_config"].pop(
                "counterfactual_ramp_updates",
                None,
            )
            torch.save(payload, checkpoint_path)
            restored = BlindSearchMAPPOTrainer(
                environment_config=environment_config,
                training_config=training_config,
                seed=42,
            )

            metadata = restored.load_checkpoint(checkpoint_path)

        self.assertEqual(metadata["completed_scenes"], 0)

    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
    def test_cuda_checkpoint_restores_random_states_on_expected_devices(self):
        environment_config = BlindSearchConfig(initial_target_count=1)
        training_config = MAPPOConfig(
            actor_hidden_dim=8,
            critic_hidden_dim=8,
            device="cuda",
        )
        original = BlindSearchMAPPOTrainer(
            environment_config=environment_config,
            training_config=training_config,
            seed=31,
        )

        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = Path(temporary_dir) / "checkpoint.pt"
            original.save_checkpoint(checkpoint_path, completed_scenes=0)
            restored = BlindSearchMAPPOTrainer(
                environment_config=environment_config,
                training_config=training_config,
                seed=99,
            )

            metadata = restored.load_checkpoint(checkpoint_path)

        self.assertEqual(metadata["completed_scenes"], 0)

    def test_checkpoint_rejects_a_different_feedback_mode(self):
        environment_config = BlindSearchConfig(initial_target_count=1)
        training_config = MAPPOConfig(
            actor_hidden_dim=8,
            critic_hidden_dim=8,
            device="cpu",
        )
        physical_trainer = BlindSearchMAPPOTrainer(
            environment_config=environment_config,
            training_config=training_config,
            feedback_mode="physical-reference",
        )

        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = Path(temporary_dir) / "checkpoint.pt"
            physical_trainer.save_checkpoint(
                checkpoint_path,
                completed_scenes=0,
            )
            smoke_trainer = BlindSearchMAPPOTrainer(
                environment_config=environment_config,
                training_config=training_config,
                feedback_mode="smoke",
            )

            with self.assertRaisesRegex(ValueError, "feedback_mode"):
                smoke_trainer.load_checkpoint(checkpoint_path)

    def test_checkpoint_rejects_different_observable_reward_weights(self):
        environment_config = BlindSearchConfig(initial_target_count=1)
        training_config = MAPPOConfig(
            actor_hidden_dim=8,
            critic_hidden_dim=8,
            device="cpu",
        )
        original = BlindSearchMAPPOTrainer(
            environment_config=environment_config,
            training_config=training_config,
            observable_reward_config=ObservableRewardConfig(
                new_detection_weight=1.0,
            ),
        )

        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = Path(temporary_dir) / "checkpoint.pt"
            original.save_checkpoint(checkpoint_path, completed_scenes=0)
            changed = BlindSearchMAPPOTrainer(
                environment_config=environment_config,
                training_config=training_config,
                observable_reward_config=ObservableRewardConfig(
                    new_detection_weight=2.0,
                ),
            )

            with self.assertRaisesRegex(ValueError, "reward_config"):
                changed.load_checkpoint(checkpoint_path)

    def test_checkpoint_rejects_different_credit_assignment_weights(self):
        environment_config = BlindSearchConfig(initial_target_count=1)
        original = BlindSearchMAPPOTrainer(
            environment_config=environment_config,
            training_config=MAPPOConfig(
                actor_hidden_dim=8,
                critic_hidden_dim=8,
                device="cpu",
                local_advantage_weight=0.5,
                team_advantage_weight=0.5,
            ),
        )

        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = Path(temporary_dir) / "checkpoint.pt"
            original.save_checkpoint(checkpoint_path, completed_scenes=0)
            changed = BlindSearchMAPPOTrainer(
                environment_config=environment_config,
                training_config=MAPPOConfig(
                    actor_hidden_dim=8,
                    critic_hidden_dim=8,
                    device="cpu",
                    local_advantage_weight=1.0,
                    team_advantage_weight=0.0,
                ),
            )

            with self.assertRaisesRegex(ValueError, "credit_assignment"):
                changed.load_checkpoint(checkpoint_path)

    def test_checkpoint_rejects_different_training_hyperparameters(self):
        environment_config = BlindSearchConfig(initial_target_count=1)
        original = BlindSearchMAPPOTrainer(
            environment_config=environment_config,
            training_config=MAPPOConfig(
                actor_hidden_dim=8,
                critic_hidden_dim=8,
                entropy_coefficient=0.01,
                device="cpu",
            ),
        )

        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = Path(temporary_dir) / "checkpoint.pt"
            original.save_checkpoint(checkpoint_path, completed_scenes=0)
            changed = BlindSearchMAPPOTrainer(
                environment_config=environment_config,
                training_config=MAPPOConfig(
                    actor_hidden_dim=8,
                    critic_hidden_dim=8,
                    entropy_coefficient=0.02,
                    device="cpu",
                ),
            )

            with self.assertRaisesRegex(ValueError, "training_config"):
                changed.load_checkpoint(checkpoint_path)


if __name__ == "__main__":
    unittest.main()
