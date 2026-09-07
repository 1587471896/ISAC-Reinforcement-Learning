"""无先验 MAPPO 多 seed 消融汇总测试。"""

from pathlib import Path
import sys
import unittest


RL_DIR = Path(__file__).resolve().parents[1] / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_ablation import (  # noqa: E402
    AblationTrial,
    run_ablation_trial,
    summarize_ablation_trials,
)
from blind_search_environment import (  # noqa: E402
    BlindSearchConfig,
    BlindSearchEnvironment,
)
from blind_search_mappo import (  # noqa: E402
    BlindSearchMAPPOTrainer,
    MAPPOConfig,
)


class BlindSearchAblationTests(unittest.TestCase):
    def test_summary_reports_paired_improvement_and_baseline_win_rates(self):
        trials = [
            AblationTrial(
                configuration="local=1,team=0",
                train_seed=1,
                test_seed=2,
                train_before=10,
                train_after=13,
                test_before=8,
                test_after=9,
                test_random_baseline=7,
            ),
            AblationTrial(
                configuration="local=1,team=0",
                train_seed=3,
                test_seed=4,
                train_before=11,
                train_after=10,
                test_before=9,
                test_after=9,
                test_random_baseline=10,
            ),
        ]

        summary = summarize_ablation_trials(trials)[0]

        self.assertEqual(summary.configuration, "local=1,team=0")
        self.assertEqual(summary.trial_count, 2)
        self.assertEqual(summary.mean_train_delta, 1.0)
        self.assertEqual(summary.mean_test_delta, 0.5)
        self.assertEqual(summary.mean_test_minus_random, 0.5)
        self.assertEqual(summary.test_improvement_win_rate, 0.5)
        self.assertEqual(summary.random_baseline_win_rate, 0.5)

    def test_trial_keeps_training_and_test_scenes_separate(self):
        config = BlindSearchConfig(initial_target_count=2)
        trainer = BlindSearchMAPPOTrainer(
            environment_config=config,
            training_config=MAPPOConfig(
                actor_hidden_dim=8,
                critic_hidden_dim=8,
                ppo_epochs=1,
                minibatch_size=2048,
                device="cpu",
            ),
            seed=1,
        )

        trial = run_ablation_trial(
            configuration="local=1,team=0",
            trainer=trainer,
            environment_factory=lambda: BlindSearchEnvironment(config),
            train_seed=11,
            test_seed=12,
            evaluation_slots=4,
            iterations=1,
        )

        self.assertEqual(trial.train_seed, 11)
        self.assertEqual(trial.test_seed, 12)
        self.assertEqual(trainer.update_count, 1)


if __name__ == "__main__":
    unittest.main()
