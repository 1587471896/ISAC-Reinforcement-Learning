"""文档式 8 波束分组搜索使用的自回归 MAPPO。"""

from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from blind_search_mappo import (
    CentralCritic,
    MAPPOConfig,
    SharedActor,
    combine_credit_advantages,
    compute_gae,
    compute_multi_agent_gae,
)
from document_search_environment import (
    DocumentSearchConfig,
    DocumentSearchEnvironment,
)
from blind_search_physics import DFTBeamCodebook


@dataclass(frozen=True)
class DirectPathIntentRiskModel:
    """用站间几何与DFT波束响应估计联合动作的相对直达干扰风险。"""

    beam_gain: np.ndarray
    path_weight: np.ndarray
    normalization: np.ndarray

    VERSION = "direct-path-dft-v2"

    @classmethod
    def from_environment(
        cls,
        environment: DocumentSearchEnvironment,
    ) -> "DirectPathIntentRiskModel":
        positions = environment.base_station_positions_m
        station_count = len(positions)
        action_count = environment.config.action_count
        beam_gain = np.zeros(
            (station_count, station_count, action_count),
            dtype=np.float32,
        )
        path_weight = np.zeros(
            (station_count, station_count),
            dtype=np.float32,
        )
        codebook = DFTBeamCodebook(environment.config, device="cpu")
        boresight = np.radians(
            environment.config.working_sector_boresight_deg
        )
        with torch.no_grad():
            for source in range(station_count):
                for destination in range(station_count):
                    if source == destination:
                        continue
                    displacement = positions[destination] - positions[source]
                    distance = max(float(np.linalg.norm(displacement)), 1.0)
                    local_azimuth = (
                        np.arctan2(displacement[1], displacement[0])
                        - boresight
                        + np.pi
                    ) % (2.0 * np.pi) - np.pi
                    horizontal_range = max(
                        float(np.linalg.norm(displacement[:2])), 1.0e-9
                    )
                    elevation = np.arctan2(
                        displacement[2], horizontal_range
                    )
                    phi = torch.tensor(
                        [np.mod(90.0 + np.degrees(local_azimuth), 360.0)],
                        dtype=torch.float32,
                    )
                    theta = torch.tensor(
                        [90.0 + np.degrees(elevation)],
                        dtype=torch.float32,
                    )
                    response = codebook.array_field_response(phi, theta)[0]
                    beam_gain[source, destination] = (
                        torch.abs(response).square().cpu().numpy()
                    ).astype(np.float32)
                    path_weight[source, destination] = 1.0 / distance**2
        normalization = np.ones(station_count, dtype=np.float32)
        for victim in range(station_count):
            worst = np.zeros(action_count, dtype=np.float64)
            for interferer in range(station_count):
                if interferer == victim:
                    continue
                worst += (
                    path_weight[interferer, victim]
                    * beam_gain[victim, interferer]
                    * float(np.max(beam_gain[interferer, victim]))
                )
            normalization[victim] = max(float(np.max(worst)), 1.0e-12)
        return cls(beam_gain, path_weight, normalization)

    def expected_risk(
        self,
        intent_probabilities: np.ndarray,
        active_agents: np.ndarray | None = None,
    ) -> np.ndarray:
        """把其他站的波束概率意图转换为本站149维候选风险图。"""
        probabilities = np.asarray(intent_probabilities, dtype=np.float64)
        station_count, action_count = probabilities.shape
        if self.beam_gain.shape != (
            station_count,
            station_count,
            action_count,
        ):
            raise ValueError("意图概率尺寸与站间风险模型不匹配")
        if active_agents is None:
            active = np.ones(station_count, dtype=bool)
        else:
            active = np.asarray(active_agents, dtype=bool)
            if active.shape != (station_count,):
                raise ValueError("active_agents尺寸必须为[基站]")
        risk = np.zeros((station_count, action_count), dtype=np.float64)
        for victim in range(station_count):
            if not active[victim]:
                continue
            for interferer in range(station_count):
                if interferer == victim or not active[interferer]:
                    continue
                transmitted_gain = float(
                    np.dot(
                        probabilities[interferer],
                        self.beam_gain[interferer, victim],
                    )
                )
                risk[victim] += (
                    self.path_weight[interferer, victim]
                    * transmitted_gain
                    * self.beam_gain[victim, interferer]
                )
        risk /= self.normalization[:, None]
        return np.clip(risk, 0.0, 1.0).astype(np.float32)

    def expected_risk_tensor(
        self,
        intent_probabilities: torch.Tensor,
        active_agents: torch.Tensor | None = None,
        log_gain: float = 0.0,
    ) -> torch.Tensor:
        """可微地把批量意图转换为风险；最后两维必须是[基站, 波束]。"""
        if intent_probabilities.shape[-2:] != self.beam_gain.shape[::2]:
            expected = (self.beam_gain.shape[0], self.beam_gain.shape[2])
            raise ValueError(
                f"意图概率最后两维必须是{expected}，"
                f"实际为{tuple(intent_probabilities.shape[-2:])}"
            )
        dtype = intent_probabilities.dtype
        device = intent_probabilities.device
        beam_gain = torch.as_tensor(self.beam_gain, dtype=dtype, device=device)
        path_weight = torch.as_tensor(
            self.path_weight, dtype=dtype, device=device
        )
        normalization = torch.as_tensor(
            self.normalization, dtype=dtype, device=device
        )
        if active_agents is None:
            active = torch.ones(
                intent_probabilities.shape[:-1], dtype=dtype, device=device
            )
        else:
            active = active_agents.to(device=device, dtype=dtype)
            if active.shape != intent_probabilities.shape[:-1]:
                raise ValueError("active_agents尺寸必须与意图概率的基站维一致")
        transmitted_gain = torch.einsum(
            "...ia,iva->...iv", intent_probabilities, beam_gain
        )
        weighted_transmission = (
            transmitted_gain
            * path_weight
            * active.unsqueeze(-1)
        )
        risk = torch.einsum(
            "...iv,vib->...vb", weighted_transmission, beam_gain
        )
        risk = risk * active.unsqueeze(-1) / normalization.view(
            *((1,) * (risk.ndim - 2)), -1, 1
        )
        risk = torch.clamp(risk, 0.0, 1.0)
        if log_gain > 0.0:
            gain = torch.as_tensor(log_gain, dtype=dtype, device=device)
            risk = torch.log1p(gain * risk) / torch.log1p(gain)
        return risk

    def signature(self, log_gain: float = 0.0) -> dict[str, str | float]:
        """返回可写入断点的风险模型版本与矩阵哈希。"""
        digest = hashlib.sha256()
        for array in (self.beam_gain, self.path_weight, self.normalization):
            digest.update(np.ascontiguousarray(array).tobytes())
        return {
            "version": self.VERSION,
            "matrix_sha256": digest.hexdigest(),
            "log_gain": float(log_gain),
        }


def scheduled_interference_penalty_weight(
    target_weight: float,
    completed_updates: int,
    warmup_updates: int,
    ramp_updates: int,
) -> float:
    """预热后按更新次数线性升至目标站间干扰惩罚权重。"""
    if not np.isfinite(target_weight) or target_weight < 0.0:
        raise ValueError("目标站间干扰惩罚权重必须是非负有限数")
    if completed_updates < 0:
        raise ValueError("已完成更新次数不能为负")
    if warmup_updates < 0 or ramp_updates < 0:
        raise ValueError("预热和升权更新次数不能为负")
    if target_weight == 0.0 or completed_updates < warmup_updates:
        return 0.0
    if ramp_updates == 0:
        return float(target_weight)
    ramp_step = completed_updates - warmup_updates + 1
    return float(target_weight) * min(ramp_step / ramp_updates, 1.0)


@dataclass(frozen=True)
class DocumentSearchRollout:
    """一个 380 ms 搜索周期产生的 on-policy 数据。"""

    observations: np.ndarray
    actor_observations: np.ndarray
    selected_in_group_masks: np.ndarray
    action_masks: np.ndarray
    actions: np.ndarray
    valid_actions: np.ndarray
    old_log_probabilities: np.ndarray
    rewards_by_agent: np.ndarray
    subslot_rewards_by_agent: np.ndarray
    reward_component_means: dict[str, np.ndarray]
    values: np.ndarray
    local_values: np.ndarray
    terminated: np.ndarray
    next_observations: np.ndarray
    bootstrap_value: float
    local_bootstrap_values: np.ndarray
    truncated: bool


class CentralSubslotCritic(nn.Module):
    """按子槽读取19站联合观测和组内联合选择历史的集中式Critic。"""

    def __init__(
        self,
        num_agents: int,
        observation_dim: int,
        action_dim: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.input_dim = (
            self.num_agents * self.observation_dim
            + 1
            + self.num_agents * self.action_dim
        )
        self.network = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, self.num_agents + 1),
        )

    def forward(
        self,
        joint_observations: torch.Tensor,
        subslot_progress: torch.Tensor,
        selected_in_group: torch.Tensor,
    ) -> torch.Tensor:
        single_state = joint_observations.ndim == 2
        observations = joint_observations.reshape(
            -1,
            self.num_agents * self.observation_dim,
        )
        progress = subslot_progress.reshape(-1, 1)
        selected = selected_in_group.reshape(
            -1,
            self.num_agents * self.action_dim,
        ).to(dtype=observations.dtype)
        if not (
            observations.shape[0] == progress.shape[0] == selected.shape[0]
        ):
            raise ValueError("子槽Critic各输入的批量维不一致")
        outputs = self.network(
            torch.cat((observations, progress, selected), dim=1)
        )
        return outputs[0] if single_state else outputs


def compute_subslot_actor_advantages(
    group_advantages: np.ndarray,
    subslot_rewards: np.ndarray,
    valid_actions: np.ndarray,
    subslot_credit_weight: float,
) -> np.ndarray:
    """在组优势上叠加组内零和的逐子槽奖励差异信用。"""
    group = np.asarray(group_advantages, dtype=np.float64)
    rewards = np.asarray(subslot_rewards, dtype=np.float64)
    valid = np.asarray(valid_actions, dtype=bool)
    if group.ndim != 2:
        raise ValueError("group_advantages 必须为[时间, 基站]二维数组")
    if rewards.ndim != 3 or rewards.shape[:2] != group.shape:
        raise ValueError("subslot_rewards 尺寸必须为[时间, 基站, 子槽]")
    if valid.shape != rewards.shape:
        raise ValueError("valid_actions 尺寸必须与subslot_rewards一致")
    if subslot_credit_weight < 0.0:
        raise ValueError("subslot_credit_weight 必须非负")

    expanded_group = np.broadcast_to(group[:, :, None], rewards.shape).copy()
    valid_count = valid.sum(axis=-1, keepdims=True)
    valid_sum = np.where(valid, rewards, 0.0).sum(axis=-1, keepdims=True)
    valid_mean = np.divide(
        valid_sum,
        valid_count,
        out=np.zeros_like(valid_sum),
        where=valid_count > 0,
    )
    centered = np.where(valid, rewards - valid_mean, 0.0)
    valid_centered = centered[valid]
    centered_std = (
        float(np.std(valid_centered)) if valid_centered.size else 0.0
    )
    if centered_std > 1.0e-8 and subslot_credit_weight > 0.0:
        expanded_group += (
            subslot_credit_weight * centered / (centered_std + 1.0e-8)
        )
    return np.where(valid, expanded_group, 0.0).astype(np.float32)


def add_centered_subslot_credit(
    subslot_advantages: np.ndarray,
    subslot_rewards: np.ndarray,
    valid_actions: np.ndarray,
    subslot_credit_weight: float,
) -> np.ndarray:
    """在子槽Critic优势上追加组内零均值即时奖励差异。"""
    advantages = np.asarray(subslot_advantages, dtype=np.float64)
    rewards = np.asarray(subslot_rewards, dtype=np.float64)
    valid = np.asarray(valid_actions, dtype=bool)
    if advantages.shape != rewards.shape or valid.shape != rewards.shape:
        raise ValueError("子槽优势、奖励和有效动作掩码必须具有相同形状")
    if subslot_credit_weight < 0.0:
        raise ValueError("subslot_credit_weight 必须非负")
    valid_count = valid.sum(axis=-1, keepdims=True)
    valid_sum = np.where(valid, rewards, 0.0).sum(axis=-1, keepdims=True)
    valid_mean = np.divide(
        valid_sum,
        valid_count,
        out=np.zeros_like(valid_sum),
        where=valid_count > 0,
    )
    centered = np.where(valid, rewards - valid_mean, 0.0)
    valid_centered = centered[valid]
    centered_std = (
        float(np.std(valid_centered)) if valid_centered.size else 0.0
    )
    adjusted = advantages.copy()
    if centered_std > 1.0e-8 and subslot_credit_weight > 0.0:
        adjusted += (
            subslot_credit_weight * centered / (centered_std + 1.0e-8)
        )
    return np.where(valid, adjusted, 0.0).astype(np.float32)


def build_subslot_actor_observations(
    observations: np.ndarray,
    selected_in_group: np.ndarray,
    subslot: int,
    beams_per_group: int,
) -> np.ndarray:
    """追加子槽进度和当前组内已选波束，供自回归Actor使用。"""
    base = np.asarray(observations, dtype=np.float32)
    selected = np.asarray(selected_in_group, dtype=bool)
    if base.ndim != 2:
        raise ValueError("observations 必须为[基站, 观测]二维数组")
    if selected.ndim != 2 or selected.shape[0] != base.shape[0]:
        raise ValueError("selected_in_group 必须为[基站, 波束]二维数组")
    if beams_per_group <= 0:
        raise ValueError("beams_per_group 必须大于零")
    if not 0 <= subslot < beams_per_group:
        raise ValueError("subslot 超出当前组的有效范围")
    progress = np.full(
        (base.shape[0], 1),
        subslot / max(beams_per_group - 1, 1),
        dtype=np.float32,
    )
    return np.concatenate(
        (base, progress, selected.astype(np.float32, copy=False)),
        axis=1,
    )


class DocumentSearchMAPPOTrainer:
    """每站自回归生成 8 个不重复波束的共享 Actor MAPPO。"""

    def __init__(
        self,
        environment_config: DocumentSearchConfig | None = None,
        training_config: MAPPOConfig | None = None,
        seed: int = 42,
        environment: DocumentSearchEnvironment | None = None,
    ) -> None:
        self.environment_config = environment_config or DocumentSearchConfig()
        self.training_config = training_config or MAPPOConfig()
        self.environment = environment or DocumentSearchEnvironment(
            self.environment_config
        )
        self.device = self._resolve_device(self.training_config.device)
        self.seed = int(seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        self.num_agents = self.environment_config.num_base_stations
        self.action_dim = self.environment_config.action_count
        self.observation_dim = max(
            part.stop for part in self.environment.observation_layout.values()
        )
        self.base_actor_observation_dim = self.observation_dim
        if self.training_config.subslot_context_enabled:
            self.base_actor_observation_dim += 1 + self.action_dim
        self.actor_observation_dim = self.base_actor_observation_dim
        self.intent_risk_model = (
            DirectPathIntentRiskModel.from_environment(self.environment)
            if self.training_config.intent_sharing_enabled
            else None
        )
        if self.training_config.intent_sharing_enabled:
            self.actor_observation_dim += self.action_dim
        self.actor = SharedActor(
            self.actor_observation_dim,
            self.action_dim,
            self.training_config.actor_hidden_dim,
        ).to(self.device)
        self.intent_actor = None
        if (
            self.training_config.intent_sharing_enabled
            and self.training_config.intent_sharing_version == 2
        ):
            self.intent_actor = SharedActor(
                self.base_actor_observation_dim,
                self.action_dim,
                self.training_config.actor_hidden_dim,
            ).to(self.device)
        if self.training_config.subslot_critic_enabled:
            if not self.training_config.subslot_context_enabled:
                raise ValueError("启用子槽Critic时必须同时启用动态子槽Actor上下文")
            self.critic = CentralSubslotCritic(
                self.num_agents,
                self.observation_dim,
                self.action_dim,
                self.training_config.critic_hidden_dim,
            ).to(self.device)
        else:
            self.critic = CentralCritic(
                self.num_agents,
                self.observation_dim,
                self.training_config.critic_hidden_dim,
            ).to(self.device)
        actor_parameters = list(self.actor.parameters())
        if self.intent_actor is not None:
            actor_parameters.extend(self.intent_actor.parameters())
        self.actor_optimizer = torch.optim.Adam(
            actor_parameters,
            lr=self.training_config.actor_learning_rate,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=self.training_config.critic_learning_rate,
        )
        self._current_observations: np.ndarray | None = None
        self._current_info: dict | None = None
        self.update_count = 0

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("当前 PyTorch 未启用 CUDA，不能使用 GPU")
        return device

    def begin_scene(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        observations, info = self.environment.reset(seed=seed)
        self._current_observations = observations
        self._current_info = info
        return observations.copy(), info.copy()

    def estimate_values(
        self,
        observations: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        if self.training_config.subslot_critic_enabled:
            return self.estimate_subslot_values(
                observations,
                np.zeros((self.num_agents, self.action_dim), dtype=bool),
                subslot=0,
            )
        tensor = torch.as_tensor(
            observations,
            dtype=torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            values = self.critic(tensor)
        return (
            float(values[0].item()),
            values[1:].cpu().numpy().astype(np.float32),
        )

    def estimate_subslot_values(
        self,
        observations: np.ndarray,
        selected_in_group: np.ndarray,
        subslot: int,
    ) -> tuple[float, np.ndarray]:
        if not self.training_config.subslot_critic_enabled:
            return self.estimate_values(observations)
        progress = np.asarray(
            [
                subslot
                / max(self.environment_config.beams_per_group - 1, 1)
            ],
            dtype=np.float32,
        )
        with torch.no_grad():
            values = self.critic(
                torch.as_tensor(
                    observations,
                    dtype=torch.float32,
                    device=self.device,
                ),
                torch.as_tensor(
                    progress,
                    dtype=torch.float32,
                    device=self.device,
                ),
                torch.as_tensor(
                    selected_in_group,
                    dtype=torch.bool,
                    device=self.device,
                ),
            )
        return (
            float(values[0].item()),
            values[1:].cpu().numpy().astype(np.float32),
        )

    def collect_cycle(self, deterministic: bool = False) -> DocumentSearchRollout:
        """采集一个19组搜索周期，并在非终止边界计算价值自举。"""
        if self._current_observations is None:
            raise RuntimeError("必须先调用 begin_scene()")

        observations = []
        actor_observations = []
        selected_in_group_masks = []
        masks = []
        actions = []
        valid_actions = []
        log_probabilities = []
        rewards = []
        subslot_rewards = []
        reward_component_means = {
            "effective_interference_penalty_weight": [],
            "discovery_reward": [],
            "interference_penalty": [],
            "inter_bs_interference_penalty": [],
            "other_target_interference_penalty": [],
            "inter_bs_pd_loss_tail": [],
            "inter_bs_sinr_loss_tail_db": [],
            "other_target_sinr_loss_tail_db": [],
            "combined_interference_sinr_loss_tail_db": [],
            "interference_avoidance_score": [],
            "suspicious_signal_score": [],
            "suspicious_neighbor_score": [],
            "suspicious_neighbor_max": [],
            "suspicious_coverage_score": [],
            "suspicious_coverage_max": [],
            "suspicious_measurement_count": [],
            "suspicious_measurement_posterior": [],
            "suspicious_measurement_posterior_max": [],
        }
        values = []
        local_values = []
        terminated_flags = []
        final_truncated = False

        for _ in range(self.environment_config.slots_per_window):
            current = self._current_observations
            (
                group_actions,
                group_actor_observations,
                group_selected_in_group,
                group_masks,
                group_valid,
                group_log_probs,
                group_values,
                group_local_values,
            ) = (
                self._select_group_actions(current, deterministic)
            )
            if not self.training_config.subslot_critic_enabled:
                team_value, agent_values = self.estimate_values(current)
                group_values = team_value
                group_local_values = agent_values
            next_observations, step_rewards, terminated, truncated, info = (
                self.environment.step(group_actions)
            )
            observations.append(current.copy())
            actor_observations.append(group_actor_observations)
            selected_in_group_masks.append(group_selected_in_group)
            masks.append(group_masks)
            actions.append(group_actions)
            valid_actions.append(group_valid)
            log_probabilities.append(group_log_probs)
            rewards.append(step_rewards)
            subslot_rewards.append(
                np.asarray(
                    info["subslot_rewards_by_agent"],
                    dtype=np.float32,
                ).T
            )
            reward_component_means[
                "effective_interference_penalty_weight"
            ].append(
                float(info.get("effective_interference_penalty_weight", 0.0))
            )
            reward_component_means["discovery_reward"].append(
                float(info.get("group_mean_discovery_reward", 0.0))
            )
            reward_component_means["interference_penalty"].append(
                float(info.get("group_mean_interference_penalty", 0.0))
            )
            reward_component_means["inter_bs_interference_penalty"].append(
                float(
                    info.get("group_mean_inter_bs_interference_penalty", 0.0)
                )
            )
            reward_component_means[
                "other_target_interference_penalty"
            ].append(
                float(
                    info.get(
                        "group_mean_other_target_interference_penalty", 0.0
                    )
                )
            )
            reward_component_means["inter_bs_pd_loss_tail"].append(
                float(info.get("group_mean_inter_bs_pd_loss_tail", 0.0))
            )
            reward_component_means["inter_bs_sinr_loss_tail_db"].append(
                float(info.get("group_mean_inter_bs_sinr_loss_tail_db", 0.0))
            )
            reward_component_means["other_target_sinr_loss_tail_db"].append(
                float(
                    info.get("group_mean_other_target_sinr_loss_tail_db", 0.0)
                )
            )
            reward_component_means[
                "combined_interference_sinr_loss_tail_db"
            ].append(
                float(
                    info.get(
                        "group_mean_combined_interference_sinr_loss_tail_db",
                        0.0,
                    )
                )
            )
            reward_component_means["interference_avoidance_score"].append(
                float(info.get("group_interference_avoidance_score", 100.0))
            )
            reward_component_means["suspicious_signal_score"].append(
                float(info.get("group_mean_suspicious_signal_score", 0.0))
            )
            reward_component_means["suspicious_neighbor_score"].append(
                float(info.get("group_mean_suspicious_neighbor_score", 0.0))
            )
            reward_component_means["suspicious_neighbor_max"].append(
                float(info.get("group_max_suspicious_neighbor_score", 0.0))
            )
            reward_component_means["suspicious_coverage_score"].append(
                float(info.get("group_mean_suspicious_coverage_score", 0.0))
            )
            reward_component_means["suspicious_coverage_max"].append(
                float(info.get("group_max_suspicious_coverage_score", 0.0))
            )
            reward_component_means["suspicious_measurement_count"].append(
                float(info.get("group_valid_suspicious_measurement_count", 0.0))
            )
            reward_component_means["suspicious_measurement_posterior"].append(
                float(
                    info.get("group_mean_suspicious_measurement_posterior", 0.0)
                )
            )
            reward_component_means[
                "suspicious_measurement_posterior_max"
            ].append(
                float(
                    info.get("group_max_suspicious_measurement_posterior", 0.0)
                )
            )
            values.append(group_values)
            local_values.append(group_local_values)
            terminated_flags.append(terminated)
            self._current_observations = next_observations
            self._current_info = info
            final_truncated = truncated
            if terminated:
                break

        final_terminated = bool(terminated_flags[-1])
        if final_terminated:
            bootstrap_value = 0.0
            local_bootstrap = np.zeros(self.num_agents, dtype=np.float32)
        else:
            if self.training_config.subslot_critic_enabled:
                bootstrap_value, local_bootstrap = self.estimate_subslot_values(
                    self._current_observations,
                    np.zeros(
                        (self.num_agents, self.action_dim),
                        dtype=bool,
                    ),
                    subslot=0,
                )
            else:
                bootstrap_value, local_bootstrap = self.estimate_values(
                    self._current_observations
                )
        return DocumentSearchRollout(
            observations=np.asarray(observations, dtype=np.float32),
            actor_observations=np.asarray(
                actor_observations,
                dtype=np.float32,
            ),
            selected_in_group_masks=np.asarray(
                selected_in_group_masks,
                dtype=bool,
            ),
            action_masks=np.asarray(masks, dtype=bool),
            actions=np.asarray(actions, dtype=np.int64),
            valid_actions=np.asarray(valid_actions, dtype=bool),
            old_log_probabilities=np.asarray(log_probabilities, dtype=np.float32),
            rewards_by_agent=np.asarray(rewards, dtype=np.float32),
            subslot_rewards_by_agent=np.asarray(
                subslot_rewards,
                dtype=np.float32,
            ),
            reward_component_means={
                name: np.asarray(values, dtype=np.float32)
                for name, values in reward_component_means.items()
            },
            values=np.asarray(values, dtype=np.float32),
            local_values=np.asarray(local_values, dtype=np.float32),
            terminated=np.asarray(terminated_flags, dtype=bool),
            next_observations=self._current_observations.copy(),
            bootstrap_value=float(bootstrap_value),
            local_bootstrap_values=np.asarray(local_bootstrap, dtype=np.float32),
            truncated=bool(final_truncated),
        )

    def _select_group_actions(
        self,
        observations: np.ndarray,
        deterministic: bool,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        working_masks = self.environment.action_masks()
        selected = np.full(
            (self.num_agents, self.environment_config.beams_per_group),
            self.environment.SILENT_ACTION,
            dtype=np.int64,
        )
        saved_masks = np.zeros(
            (
                self.num_agents,
                self.environment_config.beams_per_group,
                self.action_dim,
            ),
            dtype=bool,
        )
        saved_actor_observations = np.zeros(
            (
                self.num_agents,
                self.environment_config.beams_per_group,
                self.actor_observation_dim,
            ),
            dtype=np.float32,
        )
        selected_in_group = np.zeros(
            (self.num_agents, self.action_dim),
            dtype=bool,
        )
        saved_selected_in_group = np.zeros(
            (
                self.num_agents,
                self.environment_config.beams_per_group,
                self.action_dim,
            ),
            dtype=bool,
        )
        saved_values = np.zeros(
            self.environment_config.beams_per_group,
            dtype=np.float32,
        )
        saved_local_values = np.zeros(
            (
                self.environment_config.beams_per_group,
                self.num_agents,
            ),
            dtype=np.float32,
        )
        valid = np.zeros(selected.shape, dtype=bool)
        log_probabilities = np.zeros(selected.shape, dtype=np.float32)
        for subslot in range(self.environment_config.beams_per_group):
            active = np.any(working_masks, axis=1)
            saved_selected_in_group[:, subslot] = selected_in_group
            base_actor_observations = np.asarray(
                observations, dtype=np.float32
            )
            if self.training_config.subslot_context_enabled:
                base_actor_observations = build_subslot_actor_observations(
                    observations,
                    selected_in_group,
                    subslot,
                    self.environment_config.beams_per_group,
                )
            if self.training_config.subslot_critic_enabled:
                team_value, agent_values = self.estimate_subslot_values(
                    observations,
                    selected_in_group,
                    subslot,
                )
                saved_values[subslot] = team_value
                saved_local_values[subslot] = agent_values
            if not np.any(active):
                continue
            safe_masks = working_masks.copy()
            safe_masks[~active, 0] = True
            mask_tensor = torch.as_tensor(
                safe_masks,
                dtype=torch.bool,
                device=self.device,
            )
            actor_observations = base_actor_observations
            if self.training_config.intent_sharing_enabled:
                with torch.no_grad():
                    base_tensor = torch.as_tensor(
                        base_actor_observations,
                        dtype=torch.float32,
                        device=self.device,
                    )
                    if self.intent_actor is not None:
                        preliminary_logits = self.intent_actor(
                            base_tensor,
                            mask_tensor,
                        )
                    else:
                        preliminary_observations = np.concatenate(
                            (
                                base_actor_observations,
                                np.zeros(
                                    (self.num_agents, self.action_dim),
                                    dtype=np.float32,
                                ),
                            ),
                            axis=1,
                        )
                        preliminary_logits = self.actor(
                            torch.as_tensor(
                            preliminary_observations,
                            dtype=torch.float32,
                            device=self.device,
                            ),
                            mask_tensor,
                        )
                    intent_probabilities = torch.softmax(
                        preliminary_logits, dim=-1
                    )
                    if self.intent_actor is not None:
                        risk = self.intent_risk_model.expected_risk_tensor(
                            intent_probabilities,
                            torch.as_tensor(active, device=self.device),
                            self.training_config.intent_risk_log_gain,
                        ).cpu().numpy()
                    else:
                        risk = self.intent_risk_model.expected_risk(
                            intent_probabilities.cpu().numpy(),
                            active,
                        )
                actor_observations = np.concatenate(
                    (base_actor_observations, risk), axis=1
                )
            saved_actor_observations[:, subslot] = actor_observations
            observation_tensor = torch.as_tensor(
                actor_observations,
                dtype=torch.float32,
                device=self.device,
            )
            with torch.no_grad():
                logits = self.actor(observation_tensor, mask_tensor)
                distribution = torch.distributions.Categorical(logits=logits)
                sampled = (
                    torch.argmax(logits, dim=-1)
                    if deterministic
                    else distribution.sample()
                )
                sampled_log_probs = distribution.log_prob(sampled)
            sampled_np = sampled.cpu().numpy().astype(np.int64)
            active_agents = np.flatnonzero(active)
            active_actions = sampled_np[active]
            selected[active, subslot] = active_actions
            saved_masks[:, subslot] = working_masks
            valid[active, subslot] = True
            log_probabilities[active, subslot] = (
                sampled_log_probs[active].cpu().numpy().astype(np.float32)
            )
            selected_in_group[active_agents, active_actions] = True
            working_masks[active_agents, active_actions] = False
        return (
            selected,
            saved_actor_observations,
            saved_selected_in_group,
            saved_masks,
            valid,
            log_probabilities,
            saved_values,
            saved_local_values,
        )

    def update(self, rollout: DocumentSearchRollout) -> dict[str, float]:
        """用一个完整搜索周期执行PPO更新。"""
        config = self.training_config
        time_steps = len(rollout.observations)
        subslot_count = self.environment_config.beams_per_group
        reported_team_rewards = rollout.rewards_by_agent.mean(axis=1)
        if config.subslot_critic_enabled:
            subslot_gamma = config.gamma ** (1.0 / subslot_count)
            subslot_gae_lambda = config.gae_lambda ** (1.0 / subslot_count)
            team_subslot_rewards = (
                rollout.subslot_rewards_by_agent.mean(axis=1)
            )
            subslot_terminated = np.zeros(
                (time_steps, subslot_count),
                dtype=bool,
            )
            subslot_terminated[:, -1] = rollout.terminated
            team_advantages, returns = compute_gae(
                rewards=team_subslot_rewards.reshape(-1),
                values=rollout.values.reshape(-1),
                terminated=subslot_terminated.reshape(-1),
                bootstrap_value=rollout.bootstrap_value,
                gamma=subslot_gamma,
                gae_lambda=subslot_gae_lambda,
            )
            local_subslot_rewards = np.transpose(
                rollout.subslot_rewards_by_agent,
                (0, 2, 1),
            ).reshape(-1, self.num_agents)
            local_advantages, local_returns = compute_multi_agent_gae(
                rewards=local_subslot_rewards,
                values=rollout.local_values.reshape(-1, self.num_agents),
                terminated=subslot_terminated.reshape(-1),
                bootstrap_values=rollout.local_bootstrap_values,
                gamma=subslot_gamma,
                gae_lambda=subslot_gae_lambda,
            )
            mixed_subslot_advantages = combine_credit_advantages(
                team_advantages,
                local_advantages,
                config.local_advantage_weight,
                config.team_advantage_weight,
            ).reshape(time_steps, subslot_count, self.num_agents)
            base_actor_advantage_grid = np.transpose(
                mixed_subslot_advantages,
                (0, 2, 1),
            )
            expanded_advantages = add_centered_subslot_credit(
                subslot_advantages=base_actor_advantage_grid,
                subslot_rewards=rollout.subslot_rewards_by_agent,
                valid_actions=rollout.valid_actions,
                subslot_credit_weight=config.subslot_credit_weight,
            )
            joint_observation_array = np.broadcast_to(
                rollout.observations[:, None, :, :],
                (
                    time_steps,
                    subslot_count,
                    self.num_agents,
                    self.observation_dim,
                ),
            ).reshape(
                time_steps * subslot_count,
                self.num_agents,
                self.observation_dim,
            )
            selected_context_array = np.transpose(
                rollout.selected_in_group_masks,
                (0, 2, 1, 3),
            ).reshape(
                time_steps * subslot_count,
                self.num_agents,
                self.action_dim,
            )
            progress_array = np.broadcast_to(
                np.arange(subslot_count, dtype=np.float32)[None, :]
                / max(subslot_count - 1, 1),
                (time_steps, subslot_count),
            ).reshape(-1, 1)
        else:
            subslot_gamma = config.gamma
            subslot_gae_lambda = config.gae_lambda
            team_advantages, returns = compute_gae(
                rewards=reported_team_rewards,
                values=rollout.values,
                terminated=rollout.terminated,
                bootstrap_value=rollout.bootstrap_value,
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
            )
            local_advantages, local_returns = compute_multi_agent_gae(
                rewards=rollout.rewards_by_agent,
                values=rollout.local_values,
                terminated=rollout.terminated,
                bootstrap_values=rollout.local_bootstrap_values,
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
            )
            mixed_advantages = combine_credit_advantages(
                team_advantages,
                local_advantages,
                config.local_advantage_weight,
                config.team_advantage_weight,
            )
            base_actor_advantage_grid = np.broadcast_to(
                mixed_advantages[:, :, None],
                rollout.actions.shape,
            )
            expanded_advantages = compute_subslot_actor_advantages(
                group_advantages=mixed_advantages,
                subslot_rewards=rollout.subslot_rewards_by_agent,
                valid_actions=rollout.valid_actions,
                subslot_credit_weight=config.subslot_credit_weight,
            )
            joint_observation_array = rollout.observations
            selected_context_array = None
            progress_array = None
        valid = rollout.valid_actions
        actor_observations = torch.as_tensor(
            rollout.actor_observations[valid],
            dtype=torch.float32,
            device=self.device,
        )
        actor_masks = torch.as_tensor(
            rollout.action_masks[valid],
            dtype=torch.bool,
            device=self.device,
        )
        actor_actions = torch.as_tensor(
            rollout.actions[valid],
            dtype=torch.int64,
            device=self.device,
        )
        old_log_probs = torch.as_tensor(
            rollout.old_log_probabilities[valid],
            dtype=torch.float32,
            device=self.device,
        )
        raw_actor_advantages = expanded_advantages[valid]
        normalized_advantage_grid = np.zeros_like(
            expanded_advantages, dtype=np.float32
        )
        normalized_advantage_grid[valid] = (
            raw_actor_advantages - raw_actor_advantages.mean()
        ) / (raw_actor_advantages.std() + 1e-8)
        actor_advantages = torch.as_tensor(
            normalized_advantage_grid[valid],
            dtype=torch.float32,
            device=self.device,
        )
        valid_subslot_rewards = rollout.subslot_rewards_by_agent[valid]
        base_actor_advantages = base_actor_advantage_grid[valid]
        subslot_adjustments = expanded_advantages[valid] - base_actor_advantages

        joint_observations = torch.as_tensor(
            joint_observation_array,
            dtype=torch.float32,
            device=self.device,
        )
        returns_tensor = torch.as_tensor(
            returns,
            dtype=torch.float32,
            device=self.device,
        )
        local_returns_tensor = torch.as_tensor(
            local_returns,
            dtype=torch.float32,
            device=self.device,
        )
        if config.subslot_critic_enabled:
            critic_selected_context = torch.as_tensor(
                selected_context_array,
                dtype=torch.bool,
                device=self.device,
            )
            critic_subslot_progress = torch.as_tensor(
                progress_array,
                dtype=torch.float32,
                device=self.device,
            )
        else:
            critic_selected_context = None
            critic_subslot_progress = None
        actor_losses = []
        intent_consistency_losses = []
        critic_losses = []
        actor_count = len(actor_actions)
        actor_batch = min(config.minibatch_size, actor_count)
        critic_count = len(joint_observations)
        critic_batch = min(config.minibatch_size, critic_count)

        use_intent_v2 = self.intent_actor is not None
        if use_intent_v2:
            unit_count = time_steps * subslot_count
            base_grid = torch.as_tensor(
                rollout.actor_observations[
                    ..., : self.base_actor_observation_dim
                ],
                dtype=torch.float32,
                device=self.device,
            ).permute(0, 2, 1, 3).reshape(
                unit_count, self.num_agents, self.base_actor_observation_dim
            )
            mask_grid = torch.as_tensor(
                rollout.action_masks,
                dtype=torch.bool,
                device=self.device,
            ).permute(0, 2, 1, 3).reshape(
                unit_count, self.num_agents, self.action_dim
            )
            action_grid = torch.as_tensor(
                rollout.actions, dtype=torch.int64, device=self.device
            ).permute(0, 2, 1).reshape(unit_count, self.num_agents)
            old_log_grid = torch.as_tensor(
                rollout.old_log_probabilities,
                dtype=torch.float32,
                device=self.device,
            ).permute(0, 2, 1).reshape(unit_count, self.num_agents)
            advantage_grid = torch.as_tensor(
                normalized_advantage_grid,
                dtype=torch.float32,
                device=self.device,
            ).permute(0, 2, 1).reshape(unit_count, self.num_agents)
            valid_grid = torch.as_tensor(
                rollout.valid_actions, dtype=torch.bool, device=self.device
            ).permute(0, 2, 1).reshape(unit_count, self.num_agents)
            actor_unit_batch = max(
                1,
                min(unit_count, config.minibatch_size // self.num_agents),
            )

        for _ in range(config.ppo_epochs):
            if use_intent_v2:
                order = torch.randperm(unit_count, device=self.device)
                actor_ranges = range(0, unit_count, actor_unit_batch)
            else:
                order = torch.randperm(actor_count, device=self.device)
                actor_ranges = range(0, actor_count, actor_batch)
            for start in actor_ranges:
                if use_intent_v2:
                    unit_indices = order[start:start + actor_unit_batch]
                    batch_base = base_grid[unit_indices]
                    batch_masks = mask_grid[unit_indices]
                    batch_valid = valid_grid[unit_indices]
                    safe_masks = batch_masks.clone()
                    safe_masks[..., 0] |= ~batch_valid
                    flat_base = batch_base.reshape(
                        -1, self.base_actor_observation_dim
                    )
                    flat_masks = safe_masks.reshape(-1, self.action_dim)
                    intent_logits = self.intent_actor(flat_base, flat_masks)
                    intent_probabilities = torch.softmax(
                        intent_logits, dim=-1
                    ).reshape(-1, self.num_agents, self.action_dim)
                    risk = self.intent_risk_model.expected_risk_tensor(
                        intent_probabilities,
                        batch_valid,
                        config.intent_risk_log_gain,
                    )
                    final_observations = torch.cat(
                        (batch_base, risk), dim=-1
                    ).reshape(-1, self.actor_observation_dim)
                    final_logits = self.actor(final_observations, flat_masks)
                    distribution = torch.distributions.Categorical(
                        logits=final_logits
                    )
                    flat_valid = batch_valid.reshape(-1)
                    all_batch_actions = action_grid[unit_indices].reshape(-1)
                    safe_batch_actions = torch.where(
                        flat_valid,
                        all_batch_actions,
                        torch.zeros_like(all_batch_actions),
                    )
                    new_log_probs = distribution.log_prob(
                        safe_batch_actions
                    )[flat_valid]
                    batch_old_log_probs = old_log_grid[unit_indices].reshape(-1)[
                        flat_valid
                    ]
                    batch_advantages = advantage_grid[unit_indices].reshape(-1)[
                        flat_valid
                    ]
                    final_probabilities = torch.softmax(
                        final_logits.detach(), dim=-1
                    )
                    intent_log_probabilities = torch.log_softmax(
                        intent_logits, dim=-1
                    )
                    consistency_by_actor = torch.sum(
                        final_probabilities
                        * (
                            torch.log(torch.clamp(final_probabilities, min=1e-12))
                            - intent_log_probabilities
                        ),
                        dim=-1,
                    )
                    consistency_loss = consistency_by_actor[flat_valid].mean()
                    entropy = distribution.entropy()[flat_valid].mean()
                else:
                    indices = order[start:start + actor_batch]
                    logits = self.actor(
                        actor_observations[indices],
                        actor_masks[indices],
                    )
                    distribution = torch.distributions.Categorical(logits=logits)
                    new_log_probs = distribution.log_prob(actor_actions[indices])
                    batch_old_log_probs = old_log_probs[indices]
                    batch_advantages = actor_advantages[indices]
                    consistency_loss = torch.zeros((), device=self.device)
                    entropy = distribution.entropy().mean()
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                unclipped = ratio * batch_advantages
                clipped = torch.clamp(
                    ratio,
                    1.0 - config.clip_epsilon,
                    1.0 + config.clip_epsilon,
                ) * batch_advantages
                actor_loss = (
                    -torch.minimum(unclipped, clipped).mean()
                    - config.entropy_coefficient * entropy
                    + config.intent_consistency_coefficient * consistency_loss
                )
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                parameters = list(self.actor.parameters())
                if self.intent_actor is not None:
                    parameters.extend(self.intent_actor.parameters())
                nn.utils.clip_grad_norm_(parameters, config.max_gradient_norm)
                self.actor_optimizer.step()
                actor_losses.append(float(actor_loss.detach().cpu()))
                intent_consistency_losses.append(
                    float(consistency_loss.detach().cpu())
                )

            critic_order = torch.randperm(critic_count, device=self.device)
            for start in range(0, critic_count, critic_batch):
                indices = critic_order[start:start + critic_batch]
                if config.subslot_critic_enabled:
                    predictions = self.critic(
                        joint_observations[indices],
                        critic_subslot_progress[indices],
                        critic_selected_context[indices],
                    )
                else:
                    predictions = self.critic(joint_observations[indices])
                team_loss = torch.mean(
                    (predictions[:, 0] - returns_tensor[indices]) ** 2
                )
                local_loss = torch.mean(
                    (predictions[:, 1:] - local_returns_tensor[indices]) ** 2
                )
                critic_loss = 0.5 * (team_loss + local_loss)
                self.critic_optimizer.zero_grad()
                (config.value_coefficient * critic_loss).backward()
                nn.utils.clip_grad_norm_(
                    self.critic.parameters(), config.max_gradient_norm
                )
                self.critic_optimizer.step()
                critic_losses.append(float(critic_loss.detach().cpu()))

        self.update_count += 1
        return {
            "actor_loss": float(np.mean(actor_losses)),
            "intent_consistency_loss": float(
                np.mean(intent_consistency_losses)
            ),
            "critic_loss": float(np.mean(critic_losses)),
            "mean_team_reward": float(np.mean(reported_team_rewards)),
            "subslot_credit_weight": float(config.subslot_credit_weight),
            "subslot_context_enabled": bool(config.subslot_context_enabled),
            "subslot_critic_enabled": bool(config.subslot_critic_enabled),
            "subslot_gamma": float(subslot_gamma),
            "subslot_gae_lambda": float(subslot_gae_lambda),
            "subslot_reward_std": float(np.std(valid_subslot_rewards)),
            "subslot_credit_adjustment_std": float(
                np.std(subslot_adjustments)
            ),
            "effective_interference_penalty_weight": float(
                np.mean(
                    rollout.reward_component_means[
                        "effective_interference_penalty_weight"
                    ]
                )
            ),
            "mean_discovery_reward": float(
                np.mean(rollout.reward_component_means["discovery_reward"])
            ),
            "mean_interference_penalty": float(
                np.mean(
                    rollout.reward_component_means["interference_penalty"]
                )
            ),
            "mean_inter_bs_interference_penalty": float(
                np.mean(
                    rollout.reward_component_means[
                        "inter_bs_interference_penalty"
                    ]
                )
            ),
            "mean_other_target_interference_penalty": float(
                np.mean(
                    rollout.reward_component_means[
                        "other_target_interference_penalty"
                    ]
                )
            ),
            "mean_inter_bs_pd_loss_tail": float(
                np.mean(
                    rollout.reward_component_means["inter_bs_pd_loss_tail"]
                )
            ),
            "mean_inter_bs_sinr_loss_tail_db": float(
                np.mean(
                    rollout.reward_component_means[
                        "inter_bs_sinr_loss_tail_db"
                    ]
                )
            ),
            "mean_other_target_sinr_loss_tail_db": float(
                np.mean(
                    rollout.reward_component_means[
                        "other_target_sinr_loss_tail_db"
                    ]
                )
            ),
            "mean_combined_interference_sinr_loss_tail_db": float(
                np.mean(
                    rollout.reward_component_means[
                        "combined_interference_sinr_loss_tail_db"
                    ]
                )
            ),
            "mean_interference_avoidance_score": float(
                np.mean(
                    rollout.reward_component_means[
                        "interference_avoidance_score"
                    ]
                )
            ),
            "mean_suspicious_signal_score": float(
                np.mean(
                    rollout.reward_component_means["suspicious_signal_score"]
                )
            ),
            "mean_suspicious_neighbor_score": float(
                np.mean(
                    rollout.reward_component_means["suspicious_neighbor_score"]
                )
            ),
            "max_suspicious_neighbor_score": float(
                np.max(
                    rollout.reward_component_means["suspicious_neighbor_max"]
                )
            ),
            "mean_suspicious_coverage_score": float(
                np.mean(
                    rollout.reward_component_means["suspicious_coverage_score"]
                )
            ),
            "max_suspicious_coverage_score": float(
                np.max(
                    rollout.reward_component_means["suspicious_coverage_max"]
                )
            ),
            "mean_suspicious_measurement_count": float(
                np.mean(
                    rollout.reward_component_means["suspicious_measurement_count"]
                )
            ),
            "mean_suspicious_measurement_posterior": float(
                np.mean(
                    rollout.reward_component_means[
                        "suspicious_measurement_posterior"
                    ]
                )
            ),
            "max_suspicious_measurement_posterior": float(
                np.max(
                    rollout.reward_component_means[
                        "suspicious_measurement_posterior_max"
                    ]
                )
            ),
        }

    def save_checkpoint(
        self,
        checkpoint_path: str | Path,
        completed_scenes: int,
        physical_profile_id: str | None = None,
        scenario_profile: str | None = None,
    ) -> Path:
        """只在场景边界保存可继续训练的断点。"""
        path = Path(checkpoint_path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name(path.name + ".tmp")
        risk_signature = (
            self.intent_risk_model.signature(
                self.training_config.intent_risk_log_gain
                if self.intent_actor is not None
                else 0.0
            )
            if self.intent_risk_model is not None
            else None
        )
        torch.save(
            {
                "format": "document-search-mappo-v1",
                "completed_scenes": int(completed_scenes),
                "update_count": int(self.update_count),
                "physical_profile_id": physical_profile_id,
                "scenario_profile": scenario_profile,
                "environment_config": asdict(self.environment_config),
                "training_config": asdict(self.training_config),
                "intent_risk_model_signature": risk_signature,
                "actor_state": self.actor.state_dict(),
                "intent_actor_state": (
                    self.intent_actor.state_dict()
                    if self.intent_actor is not None
                    else None
                ),
                "critic_state": self.critic.state_dict(),
                "actor_optimizer_state": self.actor_optimizer.state_dict(),
                "critic_optimizer_state": self.critic_optimizer.state_dict(),
            },
            temporary_path,
        )
        os.replace(temporary_path, path)
        return path

    def load_checkpoint(
        self,
        checkpoint_path: str | Path,
        expected_physical_profile_id: str | None = None,
    ) -> dict:
        """恢复网络、优化器和累计更新计数。"""
        path = Path(checkpoint_path).resolve()
        payload = torch.load(path, map_location=self.device, weights_only=False)
        if payload.get("format") != "document-search-mappo-v1":
            raise ValueError("断点不是文档式搜索MAPPO v1格式")
        if (
            expected_physical_profile_id is not None
            and payload.get("physical_profile_id")
            != expected_physical_profile_id
        ):
            raise ValueError(
                "断点physical_profile_id不一致："
                f"断点={payload.get('physical_profile_id')!r}，"
                f"当前={expected_physical_profile_id!r}"
            )
        saved_environment = payload["environment_config"]
        saved_training = payload.get("training_config", {})
        saved_subslot_context = bool(
            saved_training.get("subslot_context_enabled", False)
        )
        if saved_subslot_context != self.training_config.subslot_context_enabled:
            raise ValueError("断点subslot_context_enabled与当前训练配置不匹配")
        saved_subslot_critic = bool(
            saved_training.get("subslot_critic_enabled", False)
        )
        if saved_subslot_critic != self.training_config.subslot_critic_enabled:
            raise ValueError("断点subslot_critic_enabled与当前训练配置不匹配")
        saved_subslot_credit_weight = float(
            saved_training.get("subslot_credit_weight", 0.5)
        )
        if not np.isclose(
            saved_subslot_credit_weight,
            self.training_config.subslot_credit_weight,
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise ValueError("断点subslot_credit_weight与当前训练配置不匹配")
        saved_intent_sharing = bool(
            saved_training.get("intent_sharing_enabled", False)
        )
        if (
            saved_intent_sharing
            != self.training_config.intent_sharing_enabled
        ):
            raise ValueError("断点intent_sharing_enabled与当前训练配置不匹配")
        saved_intent_version = int(
            saved_training.get("intent_sharing_version", 1)
        )
        if saved_intent_version != self.training_config.intent_sharing_version:
            raise ValueError("断点intent_sharing_version与当前训练配置不匹配")
        if self.intent_actor is not None:
            expected_risk_signature = self.intent_risk_model.signature(
                self.training_config.intent_risk_log_gain
            )
            if payload.get("intent_risk_model_signature") != expected_risk_signature:
                raise ValueError("断点意图风险模型版本、矩阵或压缩参数不匹配")
            if payload.get("intent_actor_state") is None:
                raise ValueError("V5.1断点缺少intent_actor_state")
        checks = {
            "num_base_stations": self.environment_config.num_base_stations,
            "action_count": self.environment_config.action_count,
            "bandwidth_hz": self.environment_config.bandwidth_hz,
            "beams_per_group": self.environment_config.beams_per_group,
            "initial_target_count": self.environment_config.initial_target_count,
            "detection_mode": self.environment_config.detection_mode,
            "target_distribution": self.environment_config.target_distribution,
            "target_disk_radius_m": self.environment_config.target_disk_radius_m,
            "target_velocity_component_std_mps": (
                self.environment_config.target_velocity_component_std_mps
            ),
            "static_target_positions": (
                self.environment_config.static_target_positions
            ),
            "preserve_moving_targets_outside_surveillance": (
                self.environment_config.preserve_moving_targets_outside_surveillance
            ),
            "inter_cycle_tracking_interval_s": (
                self.environment_config.inter_cycle_tracking_interval_s
            ),
            "detection_range_min_m": (
                self.environment_config.detection_range_min_m
            ),
            "detection_range_max_m": (
                self.environment_config.detection_range_max_m
            ),
            "clear_oracle_tracks_each_cycle": (
                self.environment_config.clear_oracle_tracks_each_cycle
            ),
            "oracle_count_normalization": (
                self.environment_config.oracle_count_normalization
            ),
            "interference_penalty_weight": (
                self.environment_config.interference_penalty_weight
            ),
            "other_target_interference_penalty_weight": (
                self.environment_config.other_target_interference_penalty_weight
            ),
            "interference_tail_fraction": (
                self.environment_config.interference_tail_fraction
            ),
            "inter_bs_interference_loss_scale_db": (
                self.environment_config.inter_bs_interference_loss_scale_db
            ),
            "smooth_interference_penalty_enabled": (
                self.environment_config.smooth_interference_penalty_enabled
            ),
            "shared_subslot_interference_penalty_enabled": (
                self.environment_config.shared_subslot_interference_penalty_enabled
            ),
            "shared_subslot_team_weight": (
                self.environment_config.shared_subslot_team_weight
            ),
            "inter_bs_smooth_penalty_scale_db": (
                self.environment_config.inter_bs_smooth_penalty_scale_db
            ),
            "other_target_interference_loss_scale_db": (
                self.environment_config.other_target_interference_loss_scale_db
            ),
            "inter_bs_interference_gain_db": (
                self.environment_config.inter_bs_interference_gain_db
            ),
            "suspicious_observation_enabled": (
                self.environment_config.suspicious_observation_enabled
            ),
            "suspicious_false_alarm_probability": (
                self.environment_config.suspicious_false_alarm_probability
            ),
            "suspicious_background_cell_count": (
                self.environment_config.suspicious_background_cell_count
            ),
            "suspicious_neighbor_observation_enabled": (
                self.environment_config.suspicious_neighbor_observation_enabled
            ),
            "suspicious_neighbor_radius": (
                self.environment_config.suspicious_neighbor_radius
            ),
            "suspicious_neighbor_decay": (
                self.environment_config.suspicious_neighbor_decay
            ),
            "suspicious_coverage_observation_enabled": (
                self.environment_config.suspicious_coverage_observation_enabled
            ),
            "suspicious_coverage_samples_per_axis": (
                self.environment_config.suspicious_coverage_samples_per_axis
            ),
            "suspicious_measurement_observation_enabled": (
                self.environment_config.suspicious_measurement_observation_enabled
            ),
            "suspicious_measurement_top_k": (
                self.environment_config.suspicious_measurement_top_k
            ),
            "suspicious_measurement_range_noise_std_bins": (
                self.environment_config.suspicious_measurement_range_noise_std_bins
            ),
            "suspicious_measurement_doppler_noise_std_bins": (
                self.environment_config.suspicious_measurement_doppler_noise_std_bins
            ),
            "suspicious_measurement_range_association_bins": (
                self.environment_config.suspicious_measurement_range_association_bins
            ),
            "suspicious_measurement_doppler_association_bins": (
                self.environment_config.suspicious_measurement_doppler_association_bins
            ),
            "suspicious_measurement_likelihood_temperature": (
                self.environment_config.suspicious_measurement_likelihood_temperature
            ),
        }
        legacy_defaults = {
            "target_distribution": "balanced-responsibility",
            "target_disk_radius_m": 2400.0,
            "target_velocity_component_std_mps": 8.0,
            "static_target_positions": False,
            "preserve_moving_targets_outside_surveillance": False,
            "inter_cycle_tracking_interval_s": 0.0,
            "detection_range_min_m": 0.0,
            "detection_range_max_m": 2400.0,
            "clear_oracle_tracks_each_cycle": False,
            "oracle_count_normalization": 32.0,
            "interference_penalty_weight": 0.0,
            "other_target_interference_penalty_weight": 0.0,
            "interference_tail_fraction": 0.05,
            "inter_bs_interference_loss_scale_db": 1.0,
            "smooth_interference_penalty_enabled": False,
            "shared_subslot_interference_penalty_enabled": False,
            "shared_subslot_team_weight": 1.0,
            "inter_bs_smooth_penalty_scale_db": 0.35,
            "other_target_interference_loss_scale_db": 0.02,
            "inter_bs_interference_gain_db": 0.0,
            "suspicious_observation_enabled": False,
            "suspicious_false_alarm_probability": 1.0e-3,
            "suspicious_background_cell_count": 64,
            "suspicious_neighbor_observation_enabled": False,
            "suspicious_neighbor_radius": 1,
            "suspicious_neighbor_decay": 0.5,
            "suspicious_coverage_observation_enabled": False,
            "suspicious_coverage_samples_per_axis": 5,
            "suspicious_measurement_observation_enabled": False,
            "suspicious_measurement_top_k": 8,
            "suspicious_measurement_range_noise_std_bins": 0.5,
            "suspicious_measurement_doppler_noise_std_bins": 0.5,
            "suspicious_measurement_range_association_bins": 1,
            "suspicious_measurement_doppler_association_bins": 1,
            "suspicious_measurement_likelihood_temperature": 0.1,
        }
        mismatches = []
        for name, current in checks.items():
            if name == "action_count":
                saved = len(saved_environment["filtered_dft_indices"])
            else:
                saved = saved_environment.get(name, legacy_defaults.get(name))
            if saved != current:
                mismatches.append(name)
        if mismatches:
            raise ValueError(f"断点环境参数不匹配: {mismatches}")
        self.actor.load_state_dict(payload["actor_state"])
        if self.intent_actor is not None:
            self.intent_actor.load_state_dict(payload["intent_actor_state"])
        self.critic.load_state_dict(payload["critic_state"])
        self.actor_optimizer.load_state_dict(payload["actor_optimizer_state"])
        self.critic_optimizer.load_state_dict(payload["critic_optimizer_state"])
        self.update_count = int(payload["update_count"])
        return payload
