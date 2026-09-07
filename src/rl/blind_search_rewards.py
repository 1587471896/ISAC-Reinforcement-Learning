"""仅使用执行阶段可见测量的无先验盲扫奖励。"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ObservableRewardConfig:
    """奖励分量权重；当前数值属于实验超参数，不是物理常数。"""

    new_detection_weight: float = 1.0
    team_new_detection_weight: float = 0.0
    weak_measurement_weight: float = 0.02
    iot_penalty_weight: float = 0.05
    short_repeat_penalty_weight: float = 0.03
    immediate_repeat_penalty_weight: float = 0.20
    weak_sinr_floor_db: float = 5.0
    weak_sinr_saturation_db: float = 15.0
    iot_free_db: float = 0.0
    iot_saturation_db: float = 10.0
    short_repeat_horizon_slots: float = 8.0
    beam_freshness_decay_slots: float = 64.0


@dataclass(frozen=True)
class ObservableRewardProfile:
    """带实验状态和假设说明的奖励配置。"""

    profile_id: str
    status: str
    config: ObservableRewardConfig
    assumptions: dict[str, str]


def load_observable_reward_profile(
    profile_path: str | Path,
) -> ObservableRewardProfile:
    """严格加载显式奖励配置，拒绝缺少或多出的权重字段。"""
    path = Path(profile_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        weights = data["weights"]
        assumptions = data["assumptions"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"无法加载奖励配置 {path}: {error}") from error
    expected_names = set(ObservableRewardConfig.__dataclass_fields__)
    actual_names = set(weights)
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        raise ValueError(
            f"奖励权重字段不匹配：缺少={missing}，多出={extra}"
        )
    config = ObservableRewardConfig(
        **{name: float(weights[name]) for name in expected_names}
    )
    return ObservableRewardProfile(
        profile_id=str(data["profile_id"]),
        status=str(data["status"]),
        config=config,
        assumptions={
            str(name): str(description)
            for name, description in assumptions.items()
        },
    )


@dataclass(frozen=True)
class ObservableRewardBreakdown:
    """逐站奖励总值和可独立记录的分量。"""

    total_by_agent: np.ndarray
    local_new_detection: np.ndarray
    local_weak_measurement: np.ndarray
    local_iot_penalty: np.ndarray
    local_short_repeat_penalty: np.ndarray
    local_immediate_repeat_penalty: np.ndarray
    team_new_detection: np.ndarray

    def component_arrays(self) -> dict[str, np.ndarray]:
        """返回不含总奖励的具名分量，供 rollout 和日志记录。"""
        return {
            "local_new_detection": self.local_new_detection,
            "local_weak_measurement": self.local_weak_measurement,
            "local_iot_penalty": self.local_iot_penalty,
            "local_short_repeat_penalty": (
                self.local_short_repeat_penalty
            ),
            "local_immediate_repeat_penalty": (
                self.local_immediate_repeat_penalty
            ),
            "team_new_detection": self.team_new_detection,
        }


class ObservableRewardModel:
    """从动作前后 Actor 观测计算逐站奖励。"""

    def __init__(
        self,
        observation_layout: dict[str, slice],
        action_count: int,
        config: ObservableRewardConfig | None = None,
    ):
        self.layout = observation_layout.copy()
        self.action_count = int(action_count)
        self.config = config or ObservableRewardConfig()

    def evaluate(
        self,
        observations_before: np.ndarray,
        actions: np.ndarray,
        observations_after: np.ndarray,
    ) -> ObservableRewardBreakdown:
        """计算所选波束刚产生的可观测奖励。"""
        before = np.asarray(observations_before)
        after = np.asarray(observations_after)
        actions = np.asarray(actions, dtype=np.int64)
        if before.shape != after.shape or actions.shape != (before.shape[0],):
            raise ValueError("动作前后观测和逐站动作的形状不一致")
        agents = np.arange(before.shape[0])
        new_counts = after[
            :,
            self.layout["beam_new_detection_count"],
        ][agents, actions]
        new_detection_utility = 1.0 - np.exp(-new_counts)
        local_new_detection = (
            self.config.new_detection_weight * new_detection_utility
        ).astype(np.float32)
        detection_counts = after[
            :,
            self.layout["beam_detection_count"],
        ][agents, actions]
        mean_sinr_db = after[
            :,
            self.layout["beam_mean_measured_sinr_db"],
        ][agents, actions]
        sinr_span = (
            self.config.weak_sinr_saturation_db
            - self.config.weak_sinr_floor_db
        )
        if sinr_span <= 0.0:
            raise ValueError("弱测量 SINR 饱和值必须高于下限")
        weak_utility = np.clip(
            (mean_sinr_db - self.config.weak_sinr_floor_db) / sinr_span,
            0.0,
            1.0,
        )
        local_weak_measurement = (
            self.config.weak_measurement_weight
            * weak_utility
            * (detection_counts > 0.0)
        ).astype(np.float32)
        iot_span = self.config.iot_saturation_db - self.config.iot_free_db
        if iot_span <= 0.0:
            raise ValueError("IoT 饱和值必须高于免罚值")
        iot_db = after[:, self.layout["iot_db"]][:, 0]
        iot_excess = np.clip(
            (iot_db - self.config.iot_free_db) / iot_span,
            0.0,
            1.0,
        )
        local_iot_penalty = (
            -self.config.iot_penalty_weight * iot_excess
        ).astype(np.float32)
        selected_freshness = before[
            :,
            self.layout["beam_freshness"],
        ][agents, actions]
        scan_age_slots = (
            -self.config.beam_freshness_decay_slots
            * np.log(np.clip(selected_freshness, 1e-12, 1.0))
        )
        recent_repeat = (
            (selected_freshness > 0.0)
            & (scan_age_slots <= self.config.short_repeat_horizon_slots)
        )
        local_short_repeat_penalty = (
            -self.config.short_repeat_penalty_weight
            * selected_freshness
            * recent_repeat.astype(np.float32)
        ).astype(np.float32)
        previous_normalized = before[
            :,
            self.layout["previous_action"],
        ][:, 0]
        previous_actions = np.rint(
            previous_normalized * max(self.action_count - 1, 1)
        ).astype(np.int64)
        immediate_repeat = previous_actions == actions
        local_immediate_repeat_penalty = (
            -self.config.immediate_repeat_penalty_weight
            * immediate_repeat.astype(np.float32)
        ).astype(np.float32)
        team_new_detection = np.full(
            before.shape[0],
            self.config.team_new_detection_weight
            * float(np.mean(new_detection_utility)),
            dtype=np.float32,
        )
        return ObservableRewardBreakdown(
            total_by_agent=(
                local_new_detection
                + local_weak_measurement
                + local_iot_penalty
                + local_short_repeat_penalty
                + local_immediate_repeat_penalty
                + team_new_detection
            ).astype(np.float32),
            local_new_detection=local_new_detection,
            local_weak_measurement=local_weak_measurement,
            local_iot_penalty=local_iot_penalty,
            local_short_repeat_penalty=local_short_repeat_penalty,
            local_immediate_repeat_penalty=(
                local_immediate_repeat_penalty
            ),
            team_new_detection=team_new_detection,
        )
