"""Recurrent DCG 的CPU级单元测试。"""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import json


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))
sys.path.insert(0, str(ROOT / "scripts"))

from document_search_dcg import (  # noqa: E402
    CoordinationEdge,
    DCGConfig,
    DocumentSearchDCGTrainer,
    DynamicInterferenceGraph,
    max_sum_actions,
)
from document_search_environment import (  # noqa: E402
    DocumentSearchConfig,
    DocumentSearchEnvironment,
)
from document_search_physics import DocumentSearchSmokeFeedback  # noqa: E402
from train_document_search_dcg import format_duration, jsonable  # noqa: E402


class DynamicGraphTests(unittest.TestCase):
    def test_pair_risk_is_symmetric_and_bounded(self) -> None:
        rng = np.random.default_rng(4)
        gain = rng.uniform(0.0, 1.0, size=(3, 3, 5)).astype(np.float32)
        path = np.ones((3, 3), dtype=np.float32)
        normalization = np.ones(3, dtype=np.float32)
        graph = DynamicInterferenceGraph(gain, path, normalization, max_neighbors=2)
        first = np.asarray([0, 2, 4])
        second = np.asarray([1, 3])
        forward = graph.pair_risk(0, 1, first, second)
        backward = graph.pair_risk(1, 0, second, first)
        np.testing.assert_allclose(forward, backward.T)
        self.assertGreaterEqual(float(forward.min()), 0.0)
        self.assertLessEqual(float(forward.max()), 1.0)

    def test_max_sum_avoids_known_pair_conflict(self) -> None:
        gain = np.zeros((2, 2, 2), dtype=np.float32)
        gain[0, 1, 0] = 1.0
        gain[1, 0, 0] = 1.0
        graph = DynamicInterferenceGraph(
            gain, np.ones((2, 2), dtype=np.float32), np.ones(2, dtype=np.float32), 1
        )
        utilities = torch.tensor([[1.0, 0.8], [1.0, 0.8]])
        factors = torch.zeros((2, 2, 1))
        actions = max_sum_actions(
            utilities,
            factors,
            factors,
            [np.asarray([0, 1]), np.asarray([0, 1])],
            (CoordinationEdge(0, 1, 1.0),),
            graph,
            lagrange_multiplier=2.0,
            pair_payoff_coefficient=1.0,
            physics_risk_coefficient=1.0,
            iterations=4,
        )
        self.assertNotEqual(actions.tolist(), [0, 0])

    def test_detected_shared_track_adds_target_reflection_risk(self) -> None:
        config = DocumentSearchConfig(initial_target_count=19)
        environment = DocumentSearchEnvironment(
            config, feedback_provider=DocumentSearchSmokeFeedback(config)
        )
        environment.reset(seed=12)
        graph = DynamicInterferenceGraph.from_environment(environment, max_neighbors=2)
        graph.update_shared_tracks(environment)
        empty = graph.pair_risk_components(0, 1, np.arange(149), np.arange(149))
        self.assertEqual(float(empty["target_reflection"].max()), 0.0)
        midpoint = 0.5 * (
            environment.base_station_positions_m[0]
            + environment.base_station_positions_m[1]
        )
        midpoint[2] = config.assumed_target_height_m
        environment._oracle_tracks[9001] = (
            midpoint,
            np.zeros(3, dtype=np.float64),
            environment._scene_slot,
        )
        graph.update_shared_tracks(environment)
        reflected = graph.pair_risk_components(
            0, 1, np.arange(149), np.arange(149)
        )["target_reflection"]
        self.assertEqual(graph.shared_track_count, 1)
        self.assertGreater(float(reflected.max()), 0.9)

    def test_unmodelled_interference_updates_pair_residual(self) -> None:
        gain = np.ones((2, 2, 3), dtype=np.float32)
        graph = DynamicInterferenceGraph(
            gain,
            np.ones((2, 2), dtype=np.float32),
            np.ones(2, dtype=np.float32),
            max_neighbors=1,
            diffuse_residual_ema=0.5,
        )
        graph._recent_edges.add((0, 1))
        actions = np.asarray([[1], [2]], dtype=np.int64)
        graph.observe_interference(actions, interference_cost_db=1.0, normalization_db=1.0)
        residual = graph.pair_risk_components(
            0, 1, np.asarray([1]), np.asarray([2])
        )["diffuse_residual"]
        self.assertAlmostEqual(float(residual[0, 0]), 0.25)

    def test_jsonable_converts_nested_numpy_configuration(self) -> None:
        value = {
            "array": np.asarray([[1, 2], [3, 4]], dtype=np.int64),
            "scalar": np.float32(0.5),
            "path": Path("configuration.json"),
            "tuple": (np.int32(7),),
        }
        encoded = json.dumps(jsonable(value))
        restored = json.loads(encoded)
        self.assertEqual(restored["array"], [[1, 2], [3, 4]])
        self.assertEqual(restored["scalar"], 0.5)
        self.assertEqual(restored["path"], "configuration.json")
        self.assertEqual(restored["tuple"], [7])

    def test_progress_duration_format(self) -> None:
        self.assertEqual(format_duration(0), "00:00:00")
        self.assertEqual(format_duration(3661), "01:01:01")


class TrainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.environment_config = DocumentSearchConfig(initial_target_count=19)

    def make_trainer(self) -> DocumentSearchDCGTrainer:
        environment = DocumentSearchEnvironment(
            self.environment_config,
            feedback_provider=DocumentSearchSmokeFeedback(self.environment_config),
        )
        return DocumentSearchDCGTrainer(
            self.environment_config,
            DCGConfig(
                hidden_dim=32,
                pair_rank=4,
                top_k_actions=6,
                max_neighbors=2,
                message_passing_iterations=2,
                batch_size=2,
                replay_warmup=2,
            ),
            environment=environment,
            seed=7,
        )

    def test_group_selection_respects_mask_and_no_replacement(self) -> None:
        trainer = self.make_trainer()
        masks = trainer.environment.action_masks()
        actions = trainer.select_group_actions(
            trainer.current_observations, masks=masks, deterministic=True
        )
        self.assertEqual(
            actions.shape,
            (self.environment_config.num_base_stations, self.environment_config.beams_per_group),
        )
        for station, row in enumerate(actions):
            self.assertEqual(len(set(row.tolist())), self.environment_config.beams_per_group)
            self.assertTrue(np.all(masks[station, row]))

    def test_final_group_uses_five_beams_then_three_silent_subslots(self) -> None:
        trainer = self.make_trainer()
        masks = np.zeros(
            (self.environment_config.num_base_stations, self.environment_config.action_count),
            dtype=bool,
        )
        masks[:, :5] = True
        actions = trainer.select_group_actions(
            trainer.current_observations, masks=masks, deterministic=True
        )
        for row in actions:
            active = row[row >= 0]
            silent = row[row == trainer.environment.SILENT_ACTION]
            self.assertEqual(len(active), 5)
            self.assertEqual(len(set(active.tolist())), 5)
            self.assertEqual(len(silent), 3)
        value = trainer._joint_q_group(
            trainer.network,
            trainer.current_observations,
            actions,
            np.zeros(
                (trainer.num_agents, trainer.config.hidden_dim), dtype=np.float32
            ),
        )
        self.assertTrue(torch.isfinite(value))

    def test_lagrange_and_checkpoint_round_trip(self) -> None:
        trainer = self.make_trainer()
        initial = trainer.lagrange_multiplier
        trainer.update_lagrange(trainer.config.interference_limit_db + 1.0)
        self.assertGreater(trainer.lagrange_multiplier, initial)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dcg.pt"
            trainer.save_checkpoint(path, completed_scenes=3, physical_profile_id="test")
            restored = self.make_trainer()
            payload = restored.load_checkpoint(path, expected_physical_profile_id="test")
            self.assertEqual(payload["completed_scenes"], 3)
            self.assertAlmostEqual(restored.lagrange_multiplier, trainer.lagrange_multiplier)

    def test_optimizer_refreshes_dynamic_graph_once_per_batch(self) -> None:
        trainer = self.make_trainer()
        trainer.collect_group(deterministic=True)
        trainer.collect_group(deterministic=True)
        refresh_count = 0
        original = trainer.graph.update_shared_tracks

        def counted(environment):
            nonlocal refresh_count
            refresh_count += 1
            return original(environment)

        trainer.graph.update_shared_tracks = counted
        loss = trainer.optimize()
        self.assertIsNotNone(loss)
        self.assertEqual(refresh_count, 1)

    def test_unchanged_track_context_reuses_reflection_features(self) -> None:
        trainer = self.make_trainer()
        graph = trainer.graph
        graph.update_shared_tracks(trainer.environment)
        original_features = graph._target_features
        graph.update_shared_tracks(trainer.environment)
        self.assertIs(graph._target_features, original_features)


if __name__ == "__main__":
    unittest.main()
