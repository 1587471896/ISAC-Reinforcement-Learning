"""用于文档式多基站搜索的循环深度协调图（Recurrent DCG）。

该实现与现有 MAPPO 路径并行存在，不改动物理环境。执行阶段允许相邻
基站交换 Max-Sum 消息；训练阶段使用共享节点效用、低秩成对收益和自适应
拉格朗日乘子，在保持发现收益的同时约束站间干扰损失。
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from document_search_environment import (
    DocumentSearchConfig,
    DocumentSearchEnvironment,
)
from document_search_mappo import DirectPathIntentRiskModel
from blind_search_physics import DFTBeamCodebook


@dataclass(frozen=True)
class DCGConfig:
    """协调图训练参数；不包含雷达物理参数。"""

    hidden_dim: int = 128
    pair_rank: int = 8
    top_k_actions: int = 12
    max_neighbors: int = 4
    message_passing_iterations: int = 4
    pair_payoff_coefficient: float = 1.0
    physics_risk_coefficient: float = 1.0
    direct_risk_weight: float = 1.0
    target_reflection_risk_weight: float = 1.0
    diffuse_residual_risk_weight: float = 0.5
    diffuse_residual_ema: float = 0.05
    gamma: float = 0.99
    learning_rate: float = 3.0e-4
    batch_size: int = 16
    replay_capacity: int = 512
    replay_warmup: int = 32
    gradient_steps_per_group: int = 1
    target_update_tau: float = 0.01
    max_gradient_norm: float = 10.0
    interference_limit_db: float = 0.72
    lagrange_learning_rate: float = 0.02
    lagrange_initial_value: float = 0.25
    lagrange_max_value: float = 20.0
    epsilon_start: float = 0.20
    epsilon_end: float = 0.02
    epsilon_decay_updates: int = 1200
    device: str = "cpu"

    def __post_init__(self) -> None:
        positive = {
            "hidden_dim": self.hidden_dim,
            "pair_rank": self.pair_rank,
            "top_k_actions": self.top_k_actions,
            "max_neighbors": self.max_neighbors,
            "message_passing_iterations": self.message_passing_iterations,
            "batch_size": self.batch_size,
            "replay_capacity": self.replay_capacity,
        }
        if any(value <= 0 for value in positive.values()):
            raise ValueError("DCG 的维度、候选数、邻居数和批量大小必须为正")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma 必须位于 [0, 1]")
        if not 0.0 < self.target_update_tau <= 1.0:
            raise ValueError("target_update_tau 必须位于 (0, 1]")
        if self.interference_limit_db < 0.0:
            raise ValueError("interference_limit_db 不能为负")
        risk_values = (
            self.direct_risk_weight,
            self.target_reflection_risk_weight,
            self.diffuse_residual_risk_weight,
        )
        if any(value < 0.0 for value in risk_values) or not any(
            value > 0.0 for value in risk_values
        ):
            raise ValueError("三类物理风险权重必须非负且至少一个为正")
        if not 0.0 < self.diffuse_residual_ema <= 1.0:
            raise ValueError("diffuse_residual_ema 必须位于 (0, 1]")
        if not 0.0 <= self.lagrange_initial_value <= self.lagrange_max_value:
            raise ValueError("拉格朗日乘子初值必须位于合法范围")
        if not 0.0 <= self.epsilon_end <= self.epsilon_start <= 1.0:
            raise ValueError("epsilon 必须满足 0 <= end <= start <= 1")


@dataclass(frozen=True)
class CoordinationEdge:
    first: int
    second: int
    weight: float


class DynamicInterferenceGraph:
    """根据站间几何和当前候选波束构造稀疏干扰图。"""

    def __init__(
        self,
        beam_gain: np.ndarray,
        path_weight: np.ndarray,
        normalization: np.ndarray,
        max_neighbors: int,
        direct_risk_weight: float = 1.0,
        target_reflection_risk_weight: float = 1.0,
        diffuse_residual_risk_weight: float = 0.5,
        diffuse_residual_ema: float = 0.05,
    ) -> None:
        self.beam_gain = np.asarray(beam_gain, dtype=np.float32)
        self.path_weight = np.asarray(path_weight, dtype=np.float32)
        self.normalization = np.asarray(normalization, dtype=np.float32)
        self.station_count = int(self.beam_gain.shape[0])
        self.action_count = int(self.beam_gain.shape[2])
        self.max_neighbors = int(max_neighbors)
        self.direct_risk_weight = float(direct_risk_weight)
        self.target_reflection_risk_weight = float(
            target_reflection_risk_weight
        )
        self.diffuse_residual_risk_weight = float(
            diffuse_residual_risk_weight
        )
        self.diffuse_residual_ema = float(diffuse_residual_ema)
        if self.beam_gain.shape != (
            self.station_count,
            self.station_count,
            self.action_count,
        ):
            raise ValueError("beam_gain 必须具有 [站, 站, 波束] 形状")
        if self.path_weight.shape != (self.station_count, self.station_count):
            raise ValueError("path_weight 形状不正确")
        if self.normalization.shape != (self.station_count,):
            raise ValueError("normalization 形状不正确")
        self._target_features = np.zeros(
            (0, self.station_count, self.action_count), dtype=np.float32
        )
        self._target_pair_normalization = np.ones(
            (self.station_count, self.station_count), dtype=np.float32
        )
        self._residual_pair_tables: dict[tuple[int, int], np.ndarray] = {}
        self._recent_edges: set[tuple[int, int]] = set()
        self._codebook: DFTBeamCodebook | None = None
        self._shared_track_count = 0
        self._last_track_context_signature: tuple | None = None
        self._base_edges = self._build_base_edges()

    @classmethod
    def from_environment(
        cls,
        environment: DocumentSearchEnvironment,
        max_neighbors: int = 4,
        direct_risk_weight: float = 1.0,
        target_reflection_risk_weight: float = 1.0,
        diffuse_residual_risk_weight: float = 0.5,
        diffuse_residual_ema: float = 0.05,
    ) -> "DynamicInterferenceGraph":
        risk = DirectPathIntentRiskModel.from_environment(environment)
        return cls(
            risk.beam_gain,
            risk.path_weight,
            risk.normalization,
            max_neighbors=max_neighbors,
            direct_risk_weight=direct_risk_weight,
            target_reflection_risk_weight=target_reflection_risk_weight,
            diffuse_residual_risk_weight=diffuse_residual_risk_weight,
            diffuse_residual_ema=diffuse_residual_ema,
        )

    @property
    def shared_track_count(self) -> int:
        return self._shared_track_count

    @staticmethod
    def _predicted_shared_track_positions(
        environment: DocumentSearchEnvironment,
    ) -> np.ndarray:
        """只读取检测门控后解锁的共享航迹，不读取未发现目标真值。"""
        tracks = getattr(environment, "_oracle_tracks", {})
        positions = []
        current_slot = int(getattr(environment, "_scene_slot", 0))
        for position, velocity, update_slot in tracks.values():
            elapsed = (
                environment.config.elapsed_time_for_slot_index(current_slot)
                - environment.config.elapsed_time_for_slot_index(int(update_slot))
            )
            positions.append(np.asarray(position) + np.asarray(velocity) * elapsed)
        if not positions:
            return np.zeros((0, 3), dtype=np.float64)
        return np.asarray(positions, dtype=np.float64)

    def update_shared_tracks(
        self,
        environment: DocumentSearchEnvironment,
    ) -> None:
        """用各站共享的已发现目标航迹更新双基地反射风险特征。"""
        tracks = getattr(environment, "_oracle_tracks", {})
        signature = (
            id(environment),
            int(getattr(environment, "_scene_slot", 0)),
            tuple(
                (int(target_id), int(track[2]))
                for target_id, track in sorted(tracks.items())
            ),
        )
        if signature == self._last_track_context_signature:
            return
        self._last_track_context_signature = signature
        positions = self._predicted_shared_track_positions(environment)
        self._shared_track_count = int(len(positions))
        if not len(positions):
            self._target_features = np.zeros(
                (0, self.station_count, self.action_count), dtype=np.float32
            )
            self._target_pair_normalization.fill(1.0)
            return
        if self._codebook is None:
            self._codebook = DFTBeamCodebook(environment.config, device="cpu")
        stations = np.asarray(environment.base_station_positions_m, dtype=np.float64)
        boresight = np.radians(environment.config.working_sector_boresight_deg)
        features = np.empty(
            (len(positions), self.station_count, self.action_count),
            dtype=np.float32,
        )
        with torch.no_grad():
            for station in range(self.station_count):
                displacement = positions - stations[station]
                distance = np.maximum(np.linalg.norm(displacement, axis=1), 1.0)
                horizontal = np.maximum(
                    np.linalg.norm(displacement[:, :2], axis=1), 1.0e-9
                )
                local_azimuth = (
                    np.arctan2(displacement[:, 1], displacement[:, 0])
                    - boresight
                    + np.pi
                ) % (2.0 * np.pi) - np.pi
                phi = torch.as_tensor(
                    np.mod(90.0 + np.degrees(local_azimuth), 360.0),
                    dtype=torch.float32,
                )
                theta = torch.as_tensor(
                    90.0 + np.degrees(np.arctan2(displacement[:, 2], horizontal)),
                    dtype=torch.float32,
                )
                gain = (
                    torch.abs(self._codebook.array_field_response(phi, theta))
                    .square()
                    .cpu()
                    .numpy()
                )
                # 每一侧包含单程距离衰减；两站特征乘积对应双基地路径。
                features[:, station] = gain / distance[:, None] ** 2
        self._target_features = features
        normalization = np.ones(
            (self.station_count, self.station_count), dtype=np.float32
        )
        maxima = np.max(features, axis=2)
        for first in range(self.station_count):
            for second in range(first + 1, self.station_count):
                scale = float(np.sum(maxima[:, first] * maxima[:, second]))
                normalization[first, second] = max(scale, 1.0e-20)
                normalization[second, first] = normalization[first, second]
        self._target_pair_normalization = normalization

    def _direct_pair_risk(
        self,
        first: int,
        second: int,
        first_actions: np.ndarray,
        second_actions: np.ndarray,
    ) -> np.ndarray:
        gain_first_to_second = self.beam_gain[first, second, first_actions]
        gain_second_to_first = self.beam_gain[second, first, second_actions]
        product = gain_first_to_second[:, None] * gain_second_to_first[None, :]
        first_is_victim = self.path_weight[second, first] / max(
            float(self.normalization[first]), 1.0e-12
        )
        second_is_victim = self.path_weight[first, second] / max(
            float(self.normalization[second]), 1.0e-12
        )
        return np.clip(
            0.5 * product * (first_is_victim + second_is_victim), 0.0, 1.0
        ).astype(np.float32)

    def _target_pair_risk(
        self,
        first: int,
        second: int,
        first_actions: np.ndarray,
        second_actions: np.ndarray,
    ) -> np.ndarray:
        if not self._shared_track_count:
            return np.zeros(
                (len(first_actions), len(second_actions)), dtype=np.float32
            )
        first_feature = self._target_features[:, first, first_actions]
        second_feature = self._target_features[:, second, second_actions]
        risk = first_feature.T @ second_feature
        return np.clip(
            risk / self._target_pair_normalization[first, second], 0.0, 1.0
        ).astype(np.float32)

    def _residual_pair_risk(
        self,
        first: int,
        second: int,
        first_actions: np.ndarray,
        second_actions: np.ndarray,
    ) -> np.ndarray:
        key = tuple(sorted((first, second)))
        table = self._residual_pair_tables.get(key)
        if table is None:
            return np.zeros(
                (len(first_actions), len(second_actions)), dtype=np.float32
            )
        if first < second:
            return table[np.ix_(first_actions, second_actions)]
        return table[np.ix_(second_actions, first_actions)].T

    def pair_risk(
        self,
        first: int,
        second: int,
        first_actions: np.ndarray,
        second_actions: np.ndarray,
    ) -> np.ndarray:
        """返回波束对造成的双向归一化站间风险。"""
        first_actions = np.asarray(first_actions, dtype=np.int64)
        second_actions = np.asarray(second_actions, dtype=np.int64)
        direct = self._direct_pair_risk(
            first, second, first_actions, second_actions
        )
        reflected = self._target_pair_risk(
            first, second, first_actions, second_actions
        )
        residual = self._residual_pair_risk(
            first, second, first_actions, second_actions
        )
        return np.clip(
            self.direct_risk_weight * direct
            + self.target_reflection_risk_weight * reflected
            + self.diffuse_residual_risk_weight * residual,
            0.0,
            1.0,
        ).astype(np.float32)

    def pair_risk_components(
        self,
        first: int,
        second: int,
        first_actions: np.ndarray,
        second_actions: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """返回三类风险，供测试和训练日志诊断。"""
        first_actions = np.asarray(first_actions, dtype=np.int64)
        second_actions = np.asarray(second_actions, dtype=np.int64)
        return {
            "direct": self._direct_pair_risk(
                first, second, first_actions, second_actions
            ),
            "target_reflection": self._target_pair_risk(
                first, second, first_actions, second_actions
            ),
            "diffuse_residual": self._residual_pair_risk(
                first, second, first_actions, second_actions
            ),
        }

    def _station_pair_score(self, first: int, second: int) -> float:
        all_actions = np.arange(self.action_count, dtype=np.int64)
        return float(np.max(self.pair_risk(first, second, all_actions, all_actions)))

    def _build_base_edges(self) -> tuple[CoordinationEdge, ...]:
        scores = np.zeros((self.station_count, self.station_count), dtype=np.float64)
        for first in range(self.station_count):
            for second in range(first + 1, self.station_count):
                score = self._station_pair_score(first, second)
                scores[first, second] = score
                scores[second, first] = score
        selected: set[tuple[int, int]] = set()
        for station in range(self.station_count):
            order = np.argsort(scores[station])[::-1]
            added = 0
            for neighbor in order:
                if neighbor == station or scores[station, neighbor] <= 0.0:
                    continue
                selected.add(tuple(sorted((station, int(neighbor)))))
                added += 1
                if added >= min(self.max_neighbors, self.station_count - 1):
                    break
        maximum = max(
            (scores[first, second] for first, second in selected),
            default=1.0,
        )
        return tuple(
            CoordinationEdge(first, second, float(scores[first, second] / maximum))
            for first, second in sorted(selected)
        )

    @property
    def base_edges(self) -> tuple[CoordinationEdge, ...]:
        return self._base_edges

    def select_edges(
        self,
        candidates: list[np.ndarray],
        active_agents: np.ndarray | None = None,
        record_edges: bool = True,
    ) -> tuple[CoordinationEdge, ...]:
        """从所有站对按当前候选综合风险重选稀疏动态拓扑。"""
        active = (
            np.ones(self.station_count, dtype=bool)
            if active_agents is None
            else np.asarray(active_agents, dtype=bool)
        )
        scores = np.zeros((self.station_count, self.station_count), dtype=np.float64)
        for first in range(self.station_count):
            if not active[first]:
                continue
            for second in range(first + 1, self.station_count):
                if not active[second]:
                    continue
                score = float(
                    np.max(
                        self.pair_risk(
                            first,
                            second,
                            candidates[first],
                            candidates[second],
                        )
                    )
                )
                scores[first, second] = score
                scores[second, first] = score
        selected: set[tuple[int, int]] = set()
        for station in range(self.station_count):
            if not active[station]:
                continue
            order = np.argsort(scores[station])[::-1]
            added = 0
            for neighbor in order:
                if neighbor != station and scores[station, neighbor] > 0.0:
                    selected.add(tuple(sorted((station, int(neighbor)))))
                    added += 1
                    if added >= min(self.max_neighbors, int(active.sum()) - 1):
                        break
        maximum = max(
            (scores[first, second] for first, second in selected), default=1.0
        )
        edges = tuple(
            CoordinationEdge(first, second, float(scores[first, second] / maximum))
            for first, second in sorted(selected)
        )
        if record_edges:
            self._recent_edges.update((edge.first, edge.second) for edge in edges)
        return edges

    def begin_group(self) -> None:
        self._recent_edges.clear()

    def observe_interference(
        self,
        actions: np.ndarray,
        interference_cost_db: float,
        normalization_db: float,
    ) -> None:
        """将实测而先验未解释的干扰记忆到本组实际波束对。"""
        actions = np.asarray(actions, dtype=np.int64)
        scale = max(float(normalization_db), 1.0e-6)
        signal = float(np.clip(interference_cost_db / (interference_cost_db + scale), 0.0, 1.0))
        alpha = self.diffuse_residual_ema
        for first, second in self._recent_edges:
            key = (first, second)
            table = self._residual_pair_tables.setdefault(
                key,
                np.zeros((self.action_count, self.action_count), dtype=np.float32),
            )
            for subslot in range(actions.shape[1]):
                first_action = int(actions[first, subslot])
                second_action = int(actions[second, subslot])
                if first_action < 0 or second_action < 0:
                    continue
                old = float(table[first_action, second_action])
                table[first_action, second_action] = (1.0 - alpha) * old + alpha * signal

    def state_dict(self) -> dict:
        return {
            "residual_pair_tables": {
                f"{first}:{second}": table
                for (first, second), table in self._residual_pair_tables.items()
            }
        }

    def load_state_dict(self, state: dict) -> None:
        tables = state.get("residual_pair_tables", {})
        restored = {}
        for key, value in tables.items():
            first, second = (int(item) for item in key.split(":"))
            array = np.asarray(value, dtype=np.float32)
            if array.shape != (self.action_count, self.action_count):
                raise ValueError("断点中的弥散残差表尺寸不正确")
            restored[(first, second)] = array.copy()
        self._residual_pair_tables = restored


class RecurrentDCGNetwork(nn.Module):
    """共享循环节点效用与低秩成对收益网络。"""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dim: int,
        pair_rank: int,
    ) -> None:
        super().__init__()
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.pair_rank = int(pair_rank)
        self.observation_encoder = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.recurrent = nn.GRUCell(hidden_dim, hidden_dim)
        self.utility_head = nn.Linear(hidden_dim, action_dim)
        self.left_factor_head = nn.Linear(hidden_dim, action_dim * pair_rank)
        self.right_factor_head = nn.Linear(hidden_dim, action_dim * pair_rank)

    def encode(
        self,
        observations: torch.Tensor,
        previous_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        encoded = self.observation_encoder(observations)
        if previous_hidden is None:
            previous_hidden = torch.zeros_like(encoded)
        return self.recurrent(encoded, previous_hidden)

    def heads(
        self, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        utilities = self.utility_head(hidden)
        leading = hidden.shape[:-1]
        left = self.left_factor_head(hidden).reshape(
            *leading, self.action_dim, self.pair_rank
        )
        right = self.right_factor_head(hidden).reshape(
            *leading, self.action_dim, self.pair_rank
        )
        return utilities, left, right


def _masked_top_k(
    utilities: torch.Tensor,
    masks: np.ndarray,
    top_k: int,
    active_agents: np.ndarray | None = None,
) -> list[np.ndarray]:
    masks = np.asarray(masks, dtype=bool)
    active = (
        np.ones(masks.shape[0], dtype=bool)
        if active_agents is None
        else np.asarray(active_agents, dtype=bool)
    )
    candidates = []
    detached = utilities.detach().cpu().numpy()
    for station in range(masks.shape[0]):
        if not active[station]:
            candidates.append(np.asarray([0], dtype=np.int64))
            continue
        allowed = np.flatnonzero(masks[station])
        if not len(allowed):
            raise ValueError(f"基站 {station} 没有可用动作")
        count = min(int(top_k), len(allowed))
        values = detached[station, allowed]
        chosen = allowed[np.argpartition(values, -count)[-count:]]
        chosen = chosen[np.argsort(detached[station, chosen])[::-1]]
        candidates.append(chosen.astype(np.int64))
    return candidates


def max_sum_actions(
    utilities: torch.Tensor,
    left_factors: torch.Tensor,
    right_factors: torch.Tensor,
    candidates: list[np.ndarray],
    edges: tuple[CoordinationEdge, ...],
    graph: DynamicInterferenceGraph,
    lagrange_multiplier: float,
    pair_payoff_coefficient: float,
    physics_risk_coefficient: float,
    iterations: int,
) -> np.ndarray:
    """在协调图上执行同步 Max-Sum 消息传递。"""
    device = utilities.device
    candidate_tensors = [
        torch.as_tensor(item, dtype=torch.long, device=device)
        for item in candidates
    ]
    neighbors: dict[int, list[int]] = {index: [] for index in range(len(candidates))}
    edge_map: dict[tuple[int, int], CoordinationEdge] = {}
    for edge in edges:
        neighbors[edge.first].append(edge.second)
        neighbors[edge.second].append(edge.first)
        edge_map[(edge.first, edge.second)] = edge
        edge_map[(edge.second, edge.first)] = edge

    messages: dict[tuple[int, int], torch.Tensor] = {}
    for source, adjacent in neighbors.items():
        for destination in adjacent:
            messages[(source, destination)] = torch.zeros(
                len(candidates[destination]), dtype=utilities.dtype, device=device
            )

    def pair_matrix(source: int, destination: int) -> torch.Tensor:
        source_actions = candidate_tensors[source]
        destination_actions = candidate_tensors[destination]
        first_left = left_factors[source, source_actions]
        first_right = right_factors[source, source_actions]
        second_left = left_factors[destination, destination_actions]
        second_right = right_factors[destination, destination_actions]
        learned = 0.5 * (
            first_left @ second_right.T + first_right @ second_left.T
        )
        edge = edge_map[(source, destination)]
        risk = graph.pair_risk(
            source,
            destination,
            candidates[source],
            candidates[destination],
        )
        risk_tensor = torch.as_tensor(risk, dtype=utilities.dtype, device=device)
        return edge.weight * (
            pair_payoff_coefficient * learned
            - lagrange_multiplier * physics_risk_coefficient * risk_tensor
        )

    for _ in range(iterations):
        updated: dict[tuple[int, int], torch.Tensor] = {}
        for source, adjacent in neighbors.items():
            source_actions = candidate_tensors[source]
            base = utilities[source, source_actions]
            for destination in adjacent:
                incoming = base.clone()
                for neighbor in adjacent:
                    if neighbor != destination:
                        incoming = incoming + messages[(neighbor, source)]
                values = incoming[:, None] + pair_matrix(source, destination)
                message = torch.max(values, dim=0).values
                updated[(source, destination)] = message - torch.mean(message)
        messages = updated

    selected_indices = np.empty(len(candidates), dtype=np.int64)
    for station, candidate_tensor in enumerate(candidate_tensors):
        belief = utilities[station, candidate_tensor].clone()
        for neighbor in neighbors[station]:
            belief = belief + messages[(neighbor, station)]
        selected_indices[station] = int(torch.argmax(belief).item())

    # 对称拓扑可能让多个联合最优动作拥有相同边际值，若各站独立按相同
    # 规则破平局，组合后反而不是联合最优。用两轮坐标上升将消息边际解码
    # 成一致的联合动作；这一步仍只交换相邻站的当前候选索引。
    for _ in range(2):
        for station, candidate_tensor in enumerate(candidate_tensors):
            score = utilities[station, candidate_tensor].clone()
            for neighbor in neighbors[station]:
                score = score + pair_matrix(station, neighbor)[
                    :, selected_indices[neighbor]
                ]
            selected_indices[station] = int(torch.argmax(score).item())

    actions = np.empty(len(candidates), dtype=np.int64)
    for station in range(len(candidates)):
        actions[station] = candidates[station][selected_indices[station]]
    return actions


@dataclass
class DCGTransition:
    observations: np.ndarray
    masks: np.ndarray
    actions: np.ndarray
    reward: float
    interference_cost_db: float
    next_observations: np.ndarray
    next_masks: np.ndarray
    terminated: bool
    hidden_in: np.ndarray
    hidden_out: np.ndarray


class DocumentSearchDCGTrainer:
    """文档式搜索的协调图采样、Q学习与约束更新器。"""

    def __init__(
        self,
        environment_config: DocumentSearchConfig,
        training_config: DCGConfig = DCGConfig(),
        environment: DocumentSearchEnvironment | None = None,
        seed: int = 0,
    ) -> None:
        self.environment_config = environment_config
        self.config = training_config
        self.environment = environment or DocumentSearchEnvironment(environment_config)
        self.device = self._resolve_device(training_config.device)
        self.num_agents = environment_config.num_base_stations
        self.action_dim = environment_config.action_count
        observations, _ = self.environment.reset(seed=seed)
        self.observation_dim = int(observations.shape[-1])
        self.network = RecurrentDCGNetwork(
            self.observation_dim,
            self.action_dim,
            training_config.hidden_dim,
            training_config.pair_rank,
        ).to(self.device)
        self.target_network = RecurrentDCGNetwork(
            self.observation_dim,
            self.action_dim,
            training_config.hidden_dim,
            training_config.pair_rank,
        ).to(self.device)
        self.target_network.load_state_dict(self.network.state_dict())
        self.target_network.eval()
        self.optimizer = torch.optim.Adam(
            self.network.parameters(), lr=training_config.learning_rate
        )
        self.graph = DynamicInterferenceGraph.from_environment(
            self.environment,
            max_neighbors=training_config.max_neighbors,
            direct_risk_weight=training_config.direct_risk_weight,
            target_reflection_risk_weight=(
                training_config.target_reflection_risk_weight
            ),
            diffuse_residual_risk_weight=(
                training_config.diffuse_residual_risk_weight
            ),
            diffuse_residual_ema=training_config.diffuse_residual_ema,
        )
        self.replay: deque[DCGTransition] = deque(
            maxlen=training_config.replay_capacity
        )
        self.random = random.Random(seed)
        self.lagrange_multiplier = float(training_config.lagrange_initial_value)
        self.update_count = 0
        self.group_count = 0
        self.current_observations = observations
        self.recurrent_state = torch.zeros(
            (self.num_agents, training_config.hidden_dim),
            dtype=torch.float32,
            device=self.device,
        )

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        if requested == "auto":
            requested = "cuda" if torch.cuda.is_available() else "cpu"
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("请求了CUDA训练，但当前PyTorch不可用CUDA")
        return torch.device(requested)

    @property
    def epsilon(self) -> float:
        progress = min(
            self.update_count / max(self.config.epsilon_decay_updates, 1), 1.0
        )
        return self.config.epsilon_start + progress * (
            self.config.epsilon_end - self.config.epsilon_start
        )

    def begin_scene(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        self.current_observations, info = self.environment.reset(seed=seed)
        self.recurrent_state.zero_()
        return self.current_observations, info

    def _network_group_actions(
        self,
        network: RecurrentDCGNetwork,
        observations: np.ndarray,
        masks: np.ndarray,
        hidden_in: torch.Tensor,
        explore: bool,
        refresh_graph: bool = True,
        record_edges: bool = True,
    ) -> tuple[np.ndarray, torch.Tensor]:
        if refresh_graph:
            self.graph.update_shared_tracks(self.environment)
        if record_edges:
            self.graph.begin_group()
        observation_tensor = torch.as_tensor(
            observations, dtype=torch.float32, device=self.device
        )
        hidden = network.encode(observation_tensor, hidden_in)
        utilities, left, right = network.heads(hidden)
        working_masks = np.asarray(masks, dtype=bool).copy()
        group_actions = np.full(
            (self.num_agents, self.environment_config.beams_per_group),
            self.environment.SILENT_ACTION,
            dtype=np.int64,
        )
        for subslot in range(self.environment_config.beams_per_group):
            active = np.any(working_masks, axis=1)
            if not np.any(active):
                break
            candidates = _masked_top_k(
                utilities,
                working_masks,
                self.config.top_k_actions,
                active_agents=active,
            )
            edges = self.graph.select_edges(
                candidates,
                active_agents=active,
                record_edges=record_edges,
            )
            selected = max_sum_actions(
                utilities,
                left,
                right,
                candidates,
                edges,
                self.graph,
                self.lagrange_multiplier,
                self.config.pair_payoff_coefficient,
                self.config.physics_risk_coefficient,
                self.config.message_passing_iterations,
            )
            if explore and self.random.random() < self.epsilon:
                active_stations = np.flatnonzero(active)
                station = int(self.random.choice(active_stations.tolist()))
                selected[station] = int(self.random.choice(candidates[station]))
            selected[~active] = self.environment.SILENT_ACTION
            group_actions[:, subslot] = selected
            active_stations = np.flatnonzero(active)
            working_masks[active_stations, selected[active_stations]] = False
        return group_actions, hidden

    def _selected_risk_means(self, actions: np.ndarray) -> dict[str, float]:
        values: dict[str, list[float]] = {
            "direct": [],
            "target_reflection": [],
            "diffuse_residual": [],
        }
        for first, second in self.graph._recent_edges:
            for subslot in range(actions.shape[1]):
                if actions[first, subslot] < 0 or actions[second, subslot] < 0:
                    continue
                components = self.graph.pair_risk_components(
                    first,
                    second,
                    np.asarray([actions[first, subslot]]),
                    np.asarray([actions[second, subslot]]),
                )
                for name in values:
                    values[name].append(float(components[name][0, 0]))
        return {
            name: float(np.mean(items)) if items else 0.0
            for name, items in values.items()
        }

    def select_group_actions(
        self,
        observations: np.ndarray,
        masks: np.ndarray | None = None,
        deterministic: bool = True,
    ) -> np.ndarray:
        masks = self.environment.action_masks() if masks is None else masks
        with torch.no_grad():
            actions, hidden = self._network_group_actions(
                self.network,
                observations,
                masks,
                self.recurrent_state,
                explore=not deterministic,
            )
        self.recurrent_state = hidden.detach()
        return actions

    def _joint_q_group(
        self,
        network: RecurrentDCGNetwork,
        observations: np.ndarray,
        actions: np.ndarray,
        hidden_in: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        observation_tensor = torch.as_tensor(
            observations, dtype=torch.float32, device=self.device
        )
        hidden_tensor = torch.as_tensor(
            hidden_in, dtype=torch.float32, device=self.device
        )
        hidden = network.encode(observation_tensor, hidden_tensor)
        utilities, left, right = network.heads(hidden)
        action_tensor = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        action_array = np.asarray(actions, dtype=np.int64)
        values = []
        for subslot in range(action_tensor.shape[1]):
            chosen = action_tensor[:, subslot]
            active = chosen >= 0
            if not torch.any(active):
                continue
            active_stations = torch.nonzero(active, as_tuple=False).squeeze(1)
            node_value = utilities[active_stations, chosen[active]].mean()
            pair_values = []
            for edge in self.graph.base_edges:
                first_action_index = int(action_array[edge.first, subslot])
                second_action_index = int(action_array[edge.second, subslot])
                if first_action_index < 0 or second_action_index < 0:
                    continue
                first_action = chosen[edge.first]
                second_action = chosen[edge.second]
                learned = 0.5 * (
                    torch.sum(left[edge.first, first_action] * right[edge.second, second_action])
                    + torch.sum(right[edge.first, first_action] * left[edge.second, second_action])
                )
                risk = float(
                    self.graph.pair_risk(
                        edge.first,
                        edge.second,
                        np.asarray([first_action_index]),
                        np.asarray([second_action_index]),
                    )[0, 0]
                )
                pair_values.append(
                    edge.weight
                    * (
                        self.config.pair_payoff_coefficient * learned
                        - self.lagrange_multiplier
                        * self.config.physics_risk_coefficient
                        * risk
                    )
                )
            pair_value = (
                torch.stack(pair_values).sum() / self.num_agents
                if pair_values
                else torch.zeros((), device=self.device)
            )
            values.append(node_value + pair_value)
        if not values:
            raise ValueError("联合动作组中没有任何有效波束")
        return torch.stack(values).mean()

    def collect_group(self, deterministic: bool = False) -> dict[str, float | bool]:
        observations = np.asarray(self.current_observations, dtype=np.float32)
        masks = self.environment.action_masks()
        hidden_in = self.recurrent_state.detach().cpu().numpy()
        selection_started = time.perf_counter()
        actions = self.select_group_actions(
            observations, masks=masks, deterministic=deterministic
        )
        selection_elapsed_s = time.perf_counter() - selection_started
        selected_risks = self._selected_risk_means(actions)
        hidden_out = self.recurrent_state.detach().cpu().numpy()
        environment_started = time.perf_counter()
        next_observations, _, terminated, truncated, info = self.environment.step(actions)
        environment_elapsed_s = time.perf_counter() - environment_started
        discovery_reward = float(info.get("group_fused_new_detection_count", 0.0)) / max(
            self.environment_config.initial_target_count, 1
        )
        interference_cost = float(
            info.get("group_mean_inter_bs_sinr_loss_tail_db", 0.0)
        )
        constrained_reward = discovery_reward - self.lagrange_multiplier * (
            interference_cost - self.config.interference_limit_db
        )
        transition = DCGTransition(
            observations=observations,
            masks=np.asarray(masks, dtype=bool),
            actions=actions,
            reward=constrained_reward,
            interference_cost_db=interference_cost,
            next_observations=np.asarray(next_observations, dtype=np.float32),
            next_masks=np.asarray(self.environment.action_masks(), dtype=bool),
            terminated=bool(terminated),
            hidden_in=hidden_in,
            hidden_out=hidden_out,
        )
        self.replay.append(transition)
        self.current_observations = next_observations
        self.group_count += 1
        self.graph.observe_interference(
            actions,
            interference_cost,
            self.config.interference_limit_db,
        )
        self.update_lagrange(interference_cost)
        losses = []
        optimization_started = time.perf_counter()
        if not deterministic:
            for _ in range(self.config.gradient_steps_per_group):
                loss = self.optimize()
                if loss is not None:
                    losses.append(loss)
        optimization_elapsed_s = time.perf_counter() - optimization_started
        return {
            "discovery_reward": discovery_reward,
            "interference_cost_db": interference_cost,
            "constrained_reward": constrained_reward,
            "lagrange_multiplier": self.lagrange_multiplier,
            "epsilon": self.epsilon,
            "dcg_loss": float(np.mean(losses)) if losses else 0.0,
            "shared_track_count": self.graph.shared_track_count,
            "direct_risk_mean": selected_risks["direct"],
            "target_reflection_risk_mean": selected_risks["target_reflection"],
            "diffuse_residual_risk_mean": selected_risks["diffuse_residual"],
            "selection_elapsed_s": selection_elapsed_s,
            "environment_elapsed_s": environment_elapsed_s,
            "optimization_elapsed_s": optimization_elapsed_s,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }

    def update_lagrange(self, interference_cost_db: float) -> float:
        """按实测干扰损失更新约束乘子，并返回新值。"""
        self.lagrange_multiplier = float(
            np.clip(
                self.lagrange_multiplier
                + self.config.lagrange_learning_rate
                * (float(interference_cost_db) - self.config.interference_limit_db),
                0.0,
                self.config.lagrange_max_value,
            )
        )
        return self.lagrange_multiplier

    def optimize(self) -> float | None:
        minimum = max(self.config.replay_warmup, self.config.batch_size)
        if len(self.replay) < minimum:
            return None
        # All replay items use the same current execution-time graph context.
        # Refresh it once per optimizer step instead of once per sampled item.
        self.graph.update_shared_tracks(self.environment)
        batch = self.random.sample(list(self.replay), self.config.batch_size)
        predictions = []
        targets = []
        for transition in batch:
            predictions.append(
                self._joint_q_group(
                    self.network,
                    transition.observations,
                    transition.actions,
                    transition.hidden_in,
                )
            )
            with torch.no_grad():
                hidden_out = torch.as_tensor(
                    transition.hidden_out,
                    dtype=torch.float32,
                    device=self.device,
                )
                next_actions, _ = self._network_group_actions(
                    self.target_network,
                    transition.next_observations,
                    transition.next_masks,
                    hidden_out,
                    explore=False,
                    refresh_graph=False,
                    record_edges=False,
                )
                next_q = self._joint_q_group(
                    self.target_network,
                    transition.next_observations,
                    next_actions,
                    transition.hidden_out,
                )
                target = torch.as_tensor(
                    transition.reward, dtype=torch.float32, device=self.device
                )
                if not transition.terminated:
                    target = target + self.config.gamma * next_q
                targets.append(target)
        prediction_tensor = torch.stack(predictions)
        target_tensor = torch.stack(targets)
        loss = F.smooth_l1_loss(prediction_tensor, target_tensor)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.network.parameters(), self.config.max_gradient_norm
        )
        self.optimizer.step()
        self.update_count += 1
        with torch.no_grad():
            for target_parameter, parameter in zip(
                self.target_network.parameters(), self.network.parameters()
            ):
                target_parameter.lerp_(parameter, self.config.target_update_tau)
        return float(loss.detach().cpu().item())

    def save_checkpoint(
        self,
        path: str | Path,
        completed_scenes: int,
        physical_profile_id: str | None = None,
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algorithm": "recurrent-dcg-reflection-residual-v2",
                "environment_config": asdict(self.environment_config),
                "training_config": asdict(self.config),
                "network": self.network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "dynamic_graph": self.graph.state_dict(),
                "lagrange_multiplier": self.lagrange_multiplier,
                "update_count": self.update_count,
                "group_count": self.group_count,
                "completed_scenes": int(completed_scenes),
                "physical_profile_id": physical_profile_id,
            },
            path,
        )

    def load_checkpoint(
        self,
        path: str | Path,
        expected_physical_profile_id: str | None = None,
    ) -> dict:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        if payload.get("algorithm") != "recurrent-dcg-reflection-residual-v2":
            raise ValueError("检查点不是兼容的 Recurrent DCG 模型")
        if payload.get("training_config") != asdict(self.config):
            raise ValueError("DCG 训练参数与检查点不一致")
        if (
            expected_physical_profile_id is not None
            and payload.get("physical_profile_id") != expected_physical_profile_id
        ):
            raise ValueError("物理配置与 DCG 检查点不一致")
        self.network.load_state_dict(payload["network"])
        self.target_network.load_state_dict(payload["target_network"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.graph.load_state_dict(payload.get("dynamic_graph", {}))
        self.lagrange_multiplier = float(payload["lagrange_multiplier"])
        self.update_count = int(payload["update_count"])
        self.group_count = int(payload["group_count"])
        return payload
