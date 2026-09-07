"""按照场景梳理文档实现的 19 站分组搜索环境。

该模块与现有无先验盲扫环境分离。一个环境步长代表 20 ms 搜索组，
每个基站在组内按顺序分时扫描 8 个波束；19 组完成 149 个有效波束。
"""

from dataclasses import dataclass

import numpy as np
import torch

from blind_search_environment import (
    BlindSearchConfig,
    BlindSearchEnvironment,
    ScanFeedback,
)
from blind_search_physics import DFTBeamCodebook


def smooth_subslot_interference_penalties(
    loss_db: np.ndarray,
    active_subslots: np.ndarray,
    penalty_weight: float,
    scale_db: float,
) -> np.ndarray:
    """把每个子槽的站间干扰损失平滑映射为守恒的逐子槽惩罚。"""
    losses = np.maximum(np.asarray(loss_db, dtype=np.float32), 0.0).copy()
    active = np.asarray(active_subslots, dtype=bool)
    if losses.ndim != 2:
        raise ValueError("逐子槽站间干扰损失必须是二维数组")
    if active.shape != (losses.shape[0],):
        raise ValueError("逐子槽有效掩码尺寸不正确")
    if not np.isfinite(penalty_weight) or penalty_weight < 0.0:
        raise ValueError("站间干扰惩罚权重必须是非负有限数")
    if not np.isfinite(scale_db) or scale_db <= 0.0:
        raise ValueError("平滑站间干扰损失尺度必须是正有限数")
    losses[~active] = 0.0
    active_count = int(np.count_nonzero(active))
    if active_count == 0 or penalty_weight == 0.0:
        return np.zeros_like(losses, dtype=np.float32)
    smooth_cost = losses / (losses + np.float32(scale_db))
    return (
        np.float32(penalty_weight / active_count) * smooth_cost
    ).astype(np.float32)


def shared_subslot_interference_penalties(
    loss_db: np.ndarray,
    active_subslots: np.ndarray,
    penalty_weight: float,
    scale_db: float,
    team_weight: float = 1.0,
) -> np.ndarray:
    """混合每站受扰代价与全网平均代价，兼顾局部和团队信用。"""
    if not 0.0 <= team_weight <= 1.0:
        raise ValueError("共享子槽团队权重必须位于[0, 1]")
    victim_penalties = smooth_subslot_interference_penalties(
        loss_db,
        active_subslots,
        penalty_weight,
        scale_db,
    )
    shared_by_subslot = victim_penalties.mean(axis=1, keepdims=True)
    shared = np.broadcast_to(shared_by_subslot, victim_penalties.shape)
    return (
        team_weight * shared + (1.0 - team_weight) * victim_penalties
    ).astype(np.float32)


@dataclass(frozen=True)
class DocumentSearchConfig(BlindSearchConfig):
    """文档搜索版已经确认的协议和场景参数。"""

    bandwidth_hz: float = 400e6
    slots_per_window: int = 19
    windows_per_scene: int = 8
    beams_per_group: int = 8
    subslot_duration_s: float = 78.125e-6
    pulse_width_s: float = 2e-6
    oracle_count_normalization: float = 32.0
    detection_mode: str = "unique-responsibility"
    target_distribution: str = "balanced-responsibility"
    target_disk_radius_m: float = 2400.0
    target_velocity_component_std_mps: float = 8.0
    static_target_positions: bool = False
    preserve_moving_targets_outside_surveillance: bool = False
    inter_cycle_tracking_interval_s: float = 0.0
    detection_range_min_m: float = 0.0
    detection_range_max_m: float = 2400.0
    clear_oracle_tracks_each_cycle: bool = False
    interference_penalty_weight: float = 0.0
    other_target_interference_penalty_weight: float = 0.0
    interference_tail_fraction: float = 0.05
    inter_bs_interference_loss_scale_db: float = 1.0
    smooth_interference_penalty_enabled: bool = False
    shared_subslot_interference_penalty_enabled: bool = False
    shared_subslot_team_weight: float = 1.0
    inter_bs_smooth_penalty_scale_db: float = 0.35
    other_target_interference_loss_scale_db: float = 0.02
    inter_bs_interference_gain_db: float = 0.0
    suspicious_observation_enabled: bool = False
    suspicious_false_alarm_probability: float = 1.0e-3
    suspicious_background_cell_count: int = 64
    suspicious_neighbor_observation_enabled: bool = False
    suspicious_neighbor_radius: int = 1
    suspicious_neighbor_decay: float = 0.5
    suspicious_coverage_observation_enabled: bool = False
    suspicious_coverage_samples_per_axis: int = 5
    suspicious_measurement_observation_enabled: bool = False
    suspicious_measurement_top_k: int = 8
    suspicious_measurement_range_noise_std_bins: float = 0.5
    suspicious_measurement_doppler_noise_std_bins: float = 0.5
    suspicious_measurement_range_association_bins: int = 1
    suspicious_measurement_doppler_association_bins: int = 1
    suspicious_measurement_likelihood_temperature: float = 0.1

    def __post_init__(self) -> None:
        if self.detection_mode not in {
            "unique-responsibility",
            "multi-station-fusion",
        }:
            raise ValueError(
                "detection_mode 必须是 unique-responsibility "
                "或 multi-station-fusion"
            )
        if self.target_distribution not in {
            "balanced-responsibility",
            "global-disk",
        }:
            raise ValueError(
                "target_distribution 必须是 balanced-responsibility 或 global-disk"
            )
        if not 0.0 <= self.detection_range_min_m < self.detection_range_max_m:
            raise ValueError("检测距离必须满足 0 <= 最小距离 < 最大距离")
        if (
            not np.isfinite(self.inter_cycle_tracking_interval_s)
            or self.inter_cycle_tracking_interval_s < 0.0
        ):
            raise ValueError("周期间跟踪空闲时间必须是非负有限数")
        if not np.isclose(
            self.beams_per_group * self.subslot_duration_s,
            self.pulse_repetition_interval_s,
        ):
            raise ValueError("8个资源子时隙的总时长必须等于一个PRT")
        if not 0.0 < self.pulse_width_s <= self.subslot_duration_s:
            raise ValueError("实际脉宽必须为正且不能超过资源子时隙")
        if self.interference_penalty_weight < 0.0:
            raise ValueError("站间干扰惩罚权重不能为负")
        if self.other_target_interference_penalty_weight < 0.0:
            raise ValueError("本站其他目标反射干扰惩罚权重不能为负")
        if not 0.0 < self.interference_tail_fraction <= 1.0:
            raise ValueError("站间干扰尾部比例必须位于 (0, 1]")
        if self.inter_bs_interference_loss_scale_db <= 0.0:
            raise ValueError("站间干扰损失归一化尺度必须为正数")
        if self.inter_bs_smooth_penalty_scale_db <= 0.0:
            raise ValueError("平滑站间干扰损失尺度必须为正数")
        if (
            self.shared_subslot_interference_penalty_enabled
            and not self.smooth_interference_penalty_enabled
        ):
            raise ValueError("全网共享逐子槽惩罚必须同时启用平滑干扰惩罚")
        if not 0.0 <= self.shared_subslot_team_weight <= 1.0:
            raise ValueError("shared_subslot_team_weight必须位于[0, 1]")
        if self.other_target_interference_loss_scale_db <= 0.0:
            raise ValueError("本站其他目标反射损失归一化尺度必须为正数")
        if not 0.0 <= self.inter_bs_interference_gain_db <= 30.0:
            raise ValueError("站间干扰增强量必须位于 [0, 30] dB")
        if not (
            self.false_alarm_probability
            < self.suspicious_false_alarm_probability
            < 1.0
        ):
            raise ValueError("可疑信号虚警率必须大于正式检测虚警率且小于1")
        if self.suspicious_background_cell_count <= 0:
            raise ValueError("可疑信号背景单元数必须为正整数")
        if (
            self.suspicious_neighbor_observation_enabled
            and not self.suspicious_observation_enabled
        ):
            raise ValueError("邻近波束候选观测必须同时启用可疑信号观测")
        if self.suspicious_neighbor_radius <= 0:
            raise ValueError("可疑信号邻近波束半径必须为正整数")
        if not 0.0 < self.suspicious_neighbor_decay <= 1.0:
            raise ValueError("可疑信号邻近波束衰减必须位于 (0, 1]")
        if (
            self.suspicious_coverage_observation_enabled
            and not self.suspicious_observation_enabled
        ):
            raise ValueError("主覆盖波束候选观测必须同时启用可疑信号观测")
        if self.suspicious_coverage_samples_per_axis < 3:
            raise ValueError("主覆盖区域每轴采样数不能小于3")
        if (
            self.suspicious_measurement_observation_enabled
            and not self.suspicious_observation_enabled
        ):
            raise ValueError("距离—多普勒可疑测量必须同时启用可疑信号观测")
        if self.suspicious_measurement_top_k <= 0:
            raise ValueError("距离—多普勒可疑测量Top-K必须为正整数")
        if self.suspicious_measurement_range_noise_std_bins < 0.0:
            raise ValueError("可疑测量距离噪声标准差不能为负")
        if self.suspicious_measurement_doppler_noise_std_bins < 0.0:
            raise ValueError("可疑测量多普勒噪声标准差不能为负")
        if self.suspicious_measurement_range_association_bins < 0:
            raise ValueError("可疑测量距离关联门限不能为负")
        if self.suspicious_measurement_doppler_association_bins < 0:
            raise ValueError("可疑测量多普勒关联门限不能为负")
        if self.suspicious_measurement_likelihood_temperature <= 0.0:
            raise ValueError("可疑测量方向匹配温度必须为正")

    @property
    def search_cycle_duration_s(self) -> float:
        """不含跟踪阶段的完整搜索周期时长。"""
        return self.slots_per_window * self.slot_duration_s

    @property
    def cycle_duration_s(self) -> float:
        """包含空闲跟踪阶段的完整周期物理时长。"""
        return self.search_cycle_duration_s + self.inter_cycle_tracking_interval_s

    def elapsed_time_for_slot_index(self, slot_index: int) -> float:
        """给出完成指定数量搜索组后（含周期空闲段）的物理时间。"""
        completed_cycles = int(slot_index) // self.slots_per_window
        return (
            int(slot_index) * self.slot_duration_s
            + completed_cycles * self.inter_cycle_tracking_interval_s
        )

    @classmethod
    def fixed_1095_debug(
        cls,
        detection_mode: str = "multi-station-fusion",
        interference_penalty_weight: float = 0.0,
        other_target_interference_penalty_weight: float = 0.0,
        interference_tail_fraction: float = 0.05,
        inter_bs_interference_loss_scale_db: float = 1.0,
        other_target_interference_loss_scale_db: float = 0.02,
        inter_bs_interference_gain_db: float = 0.0,
        suspicious_observation_enabled: bool = False,
        suspicious_false_alarm_probability: float = 1.0e-3,
        suspicious_background_cell_count: int = 64,
        suspicious_neighbor_observation_enabled: bool = False,
        suspicious_neighbor_radius: int = 1,
        suspicious_neighbor_decay: float = 0.5,
        suspicious_coverage_observation_enabled: bool = False,
        suspicious_coverage_samples_per_axis: int = 5,
        suspicious_measurement_observation_enabled: bool = False,
        suspicious_measurement_top_k: int = 8,
        suspicious_measurement_range_noise_std_bins: float = 0.5,
        suspicious_measurement_doppler_noise_std_bins: float = 0.5,
        suspicious_measurement_range_association_bins: int = 1,
        suspicious_measurement_doppler_association_bins: int = 1,
        suspicious_measurement_likelihood_temperature: float = 0.1,
        bandwidth_hz: float = 200e6,
        inter_cycle_tracking_interval_s: float = 0.0,
    ) -> "DocumentSearchConfig":
        """构造V17场景部分采纳后的1095目标固定调试配置。"""
        target_count = 1095
        return cls(
            initial_target_count=target_count,
            bandwidth_hz=bandwidth_hz,
            detection_mode=detection_mode,
            target_distribution="global-disk",
            target_disk_radius_m=2400.0,
            target_velocity_component_std_mps=8.0,
            assumed_target_speed_max_mps=20.0,
            static_target_positions=True,
            inter_cycle_tracking_interval_s=inter_cycle_tracking_interval_s,
            detection_range_min_m=300.0,
            detection_range_max_m=1000.0,
            assumed_responsibility_range_m=1000.0,
            clear_oracle_tracks_each_cycle=True,
            oracle_count_normalization=target_count / 19.0,
            interference_penalty_weight=interference_penalty_weight,
            other_target_interference_penalty_weight=(
                other_target_interference_penalty_weight
            ),
            interference_tail_fraction=interference_tail_fraction,
            inter_bs_interference_loss_scale_db=(
                inter_bs_interference_loss_scale_db
            ),
            other_target_interference_loss_scale_db=(
                other_target_interference_loss_scale_db
            ),
            inter_bs_interference_gain_db=inter_bs_interference_gain_db,
            suspicious_observation_enabled=suspicious_observation_enabled,
            suspicious_false_alarm_probability=(
                suspicious_false_alarm_probability
            ),
            suspicious_background_cell_count=suspicious_background_cell_count,
            suspicious_neighbor_observation_enabled=(
                suspicious_neighbor_observation_enabled
            ),
            suspicious_neighbor_radius=suspicious_neighbor_radius,
            suspicious_neighbor_decay=suspicious_neighbor_decay,
            suspicious_coverage_observation_enabled=(
                suspicious_coverage_observation_enabled
            ),
            suspicious_coverage_samples_per_axis=(
                suspicious_coverage_samples_per_axis
            ),
            suspicious_measurement_observation_enabled=(
                suspicious_measurement_observation_enabled
            ),
            suspicious_measurement_top_k=suspicious_measurement_top_k,
            suspicious_measurement_range_noise_std_bins=(
                suspicious_measurement_range_noise_std_bins
            ),
            suspicious_measurement_doppler_noise_std_bins=(
                suspicious_measurement_doppler_noise_std_bins
            ),
            suspicious_measurement_range_association_bins=(
                suspicious_measurement_range_association_bins
            ),
            suspicious_measurement_doppler_association_bins=(
                suspicious_measurement_doppler_association_bins
            ),
            suspicious_measurement_likelihood_temperature=(
                suspicious_measurement_likelihood_temperature
            ),
        )

    @classmethod
    def random_1095_training(
        cls,
        detection_mode: str = "multi-station-fusion",
        interference_penalty_weight: float = 0.0,
        other_target_interference_penalty_weight: float = 0.0,
        interference_tail_fraction: float = 0.05,
        inter_bs_interference_loss_scale_db: float = 1.0,
        other_target_interference_loss_scale_db: float = 0.02,
        inter_bs_interference_gain_db: float = 0.0,
        suspicious_observation_enabled: bool = False,
        suspicious_false_alarm_probability: float = 1.0e-3,
        suspicious_background_cell_count: int = 64,
        suspicious_neighbor_observation_enabled: bool = False,
        suspicious_neighbor_radius: int = 1,
        suspicious_neighbor_decay: float = 0.5,
        suspicious_coverage_observation_enabled: bool = False,
        suspicious_coverage_samples_per_axis: int = 5,
        suspicious_measurement_observation_enabled: bool = False,
        suspicious_measurement_top_k: int = 8,
        suspicious_measurement_range_noise_std_bins: float = 0.5,
        suspicious_measurement_doppler_noise_std_bins: float = 0.5,
        suspicious_measurement_range_association_bins: int = 1,
        suspicious_measurement_doppler_association_bins: int = 1,
        suspicious_measurement_likelihood_temperature: float = 0.1,
        bandwidth_hz: float = 200e6,
        inter_cycle_tracking_interval_s: float = 0.0,
    ) -> "DocumentSearchConfig":
        """构造正式训练用1095目标配置；随机化由场景seed控制。"""
        return cls.fixed_1095_debug(
            detection_mode=detection_mode,
            interference_penalty_weight=interference_penalty_weight,
            other_target_interference_penalty_weight=(
                other_target_interference_penalty_weight
            ),
            interference_tail_fraction=interference_tail_fraction,
            inter_bs_interference_loss_scale_db=(
                inter_bs_interference_loss_scale_db
            ),
            other_target_interference_loss_scale_db=(
                other_target_interference_loss_scale_db
            ),
            inter_bs_interference_gain_db=inter_bs_interference_gain_db,
            suspicious_observation_enabled=suspicious_observation_enabled,
            suspicious_false_alarm_probability=(
                suspicious_false_alarm_probability
            ),
            suspicious_background_cell_count=suspicious_background_cell_count,
            suspicious_neighbor_observation_enabled=(
                suspicious_neighbor_observation_enabled
            ),
            suspicious_neighbor_radius=suspicious_neighbor_radius,
            suspicious_neighbor_decay=suspicious_neighbor_decay,
            suspicious_coverage_observation_enabled=(
                suspicious_coverage_observation_enabled
            ),
            suspicious_coverage_samples_per_axis=(
                suspicious_coverage_samples_per_axis
            ),
            suspicious_measurement_observation_enabled=(
                suspicious_measurement_observation_enabled
            ),
            suspicious_measurement_top_k=suspicious_measurement_top_k,
            suspicious_measurement_range_noise_std_bins=(
                suspicious_measurement_range_noise_std_bins
            ),
            suspicious_measurement_doppler_noise_std_bins=(
                suspicious_measurement_doppler_noise_std_bins
            ),
            suspicious_measurement_range_association_bins=(
                suspicious_measurement_range_association_bins
            ),
            suspicious_measurement_doppler_association_bins=(
                suspicious_measurement_doppler_association_bins
            ),
            suspicious_measurement_likelihood_temperature=(
                suspicious_measurement_likelihood_temperature
            ),
            bandwidth_hz=bandwidth_hz,
            inter_cycle_tracking_interval_s=inter_cycle_tracking_interval_s,
        )


@dataclass(frozen=True)
class SuspiciousMeasurementBatch:
    """不含目标身份的固定Top-K距离—多普勒可疑测量。"""

    range_bin: np.ndarray
    doppler_bin: np.ndarray
    score: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class DocumentGroupFeedback:
    """一个搜索组内 8 个子时隙的可观测物理反馈。"""

    new_detection_count: np.ndarray
    detection_count: np.ndarray
    mean_measured_sinr_db: np.ndarray
    max_measured_sinr_db: np.ndarray
    iot_db: np.ndarray
    detected_target_ids: np.ndarray
    inter_bs_pd_loss_tail: np.ndarray | None = None
    inter_bs_sinr_loss_tail_db: np.ndarray | None = None
    other_target_sinr_loss_tail_db: np.ndarray | None = None
    combined_interference_sinr_loss_tail_db: np.ndarray | None = None
    suspicious_signal_score: np.ndarray | None = None
    suspicious_measurements: SuspiciousMeasurementBatch | None = None


class DocumentSearchEnvironment(BlindSearchEnvironment):
    """每步接收每站 8 个不重复波束的文档式搜索环境。"""

    SILENT_ACTION = -1

    def __init__(
        self,
        config: DocumentSearchConfig | None = None,
        feedback_provider=None,
    ) -> None:
        super().__init__(config or DocumentSearchConfig(), feedback_provider)
        self._effective_interference_penalty_weight = float(
            self.config.interference_penalty_weight
        )
        previous_stop = max(
            part.stop for part in self._observation_layout.values()
        )
        self._observation_layout["oracle_predicted_beam_count"] = slice(
            previous_stop,
            previous_stop + self.config.action_count,
        )
        if self.config.suspicious_observation_enabled:
            previous_stop += self.config.action_count
            self._observation_layout["beam_suspicious_signal_score"] = slice(
                previous_stop,
                previous_stop + self.config.action_count,
            )
            if self.config.suspicious_neighbor_observation_enabled:
                previous_stop += self.config.action_count
                self._observation_layout["beam_suspicious_neighbor_score"] = slice(
                    previous_stop,
                    previous_stop + self.config.action_count,
                )
            if self.config.suspicious_coverage_observation_enabled:
                previous_stop += self.config.action_count
                self._observation_layout["beam_suspicious_coverage_score"] = slice(
                    previous_stop,
                    previous_stop + self.config.action_count,
                )
            if self.config.suspicious_measurement_observation_enabled:
                previous_stop += self.config.action_count
                self._observation_layout[
                    "beam_suspicious_measurement_posterior"
                ] = slice(previous_stop, previous_stop + self.config.action_count)
        self._oracle_tracks: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
        self._beam_suspicious_signal_score = np.zeros(
            (self.config.num_base_stations, self.config.action_count),
            dtype=np.float32,
        )
        self._beam_suspicious_measurement_posterior = np.zeros_like(
            self._beam_suspicious_signal_score
        )
        self._suspicious_measurement_tokens: list[
            list[tuple[int, int, int, float, int]]
        ] = [[] for _ in range(self.config.num_base_stations)]
        self._oracle_codebook = DFTBeamCodebook(self.config, device="cpu")
        self._suspicious_neighbor_weights = (
            self._build_suspicious_neighbor_weights()
        )
        self._suspicious_coverage_weights = (
            self._build_suspicious_coverage_weights()
        )

    @property
    def effective_interference_penalty_weight(self) -> float:
        return self._effective_interference_penalty_weight

    def set_interference_penalty_weight(self, weight: float) -> None:
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError("运行时站间干扰惩罚权重必须是非负有限数")
        self._effective_interference_penalty_weight = float(weight)

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        """开始新场景时清空所有检测后才能建立的理想航迹。"""
        self._oracle_tracks.clear()
        self._beam_suspicious_signal_score.fill(0.0)
        self._beam_suspicious_measurement_posterior.fill(0.0)
        for tokens in self._suspicious_measurement_tokens:
            tokens.clear()
        return super().reset(seed=seed, options=options)

    def _generate_targets(self) -> tuple[np.ndarray, np.ndarray]:
        """按所选场景生成目标；1095调试版采用中心站全局圆盘撒点。"""
        if self.config.target_distribution != "global-disk":
            return super()._generate_targets()

        count = self.config.initial_target_count
        radius = self.config.target_disk_radius_m * np.sqrt(
            self._rng.uniform(0.0, 1.0, size=count)
        )
        azimuth = self._rng.uniform(-np.pi, np.pi, size=count)
        center_xy = self._base_station_positions_m[0, :2]
        positions = np.column_stack(
            (
                center_xy[0] + radius * np.cos(azimuth),
                center_xy[1] + radius * np.sin(azimuth),
                np.full(count, self.config.assumed_target_height_m),
            )
        )

        horizontal_velocity = self._rng.normal(
            0.0,
            self.config.target_velocity_component_std_mps,
            size=(count, 2),
        )
        speed = np.linalg.norm(horizontal_velocity, axis=1)
        speed_limit = np.nextafter(
            self.config.assumed_target_speed_max_mps,
            0.0,
        )
        clipped = speed > speed_limit
        horizontal_velocity[clipped] *= (
            speed_limit
            / speed[clipped, None]
        )
        velocities = np.column_stack(
            (horizontal_velocity, np.zeros(count, dtype=np.float64))
        )
        return positions, velocities

    @property
    def unlocked_oracle_track_count(self) -> int:
        """返回已通过检测门控解锁的理想航迹数量。"""
        return len(self._oracle_tracks)

    def actor_observations(self) -> np.ndarray:
        """在原扫描反馈后追加检测门控的预测波束目标计数。"""
        base = super().actor_observations()
        oracle_counts = self._predicted_oracle_beam_counts()
        parts = [base, oracle_counts]
        if self.config.suspicious_observation_enabled:
            parts.append(self._beam_suspicious_signal_score)
            if self.config.suspicious_neighbor_observation_enabled:
                parts.append(self._suspicious_neighbor_scores())
            if self.config.suspicious_coverage_observation_enabled:
                parts.append(self._suspicious_coverage_scores())
            if self.config.suspicious_measurement_observation_enabled:
                parts.append(self._beam_suspicious_measurement_posterior)
        return np.concatenate(parts, axis=1)

    def _build_suspicious_neighbor_weights(self) -> np.ndarray:
        """按二维DFT网格构造静态邻接权重，不使用任何目标真值。"""
        count = self.config.action_count
        weights = np.zeros((count, count), dtype=np.float32)
        if not self.config.suspicious_neighbor_observation_enabled:
            return weights
        decoded = self._oracle_codebook.dft_indices.cpu().numpy()
        horizontal = 2 * decoded[:, 0] + decoded[:, 2]
        vertical = 2 * decoded[:, 1] + decoded[:, 3]
        horizontal_delta = np.abs(horizontal[:, None] - horizontal[None, :])
        horizontal_delta = np.minimum(horizontal_delta, 32 - horizontal_delta)
        vertical_delta = np.abs(vertical[:, None] - vertical[None, :])
        grid_distance = np.maximum(horizontal_delta, vertical_delta)
        neighbours = (grid_distance > 0) & (
            grid_distance <= self.config.suspicious_neighbor_radius
        )
        weights[neighbours] = np.power(
            self.config.suspicious_neighbor_decay,
            grid_distance[neighbours],
        ).astype(np.float32)
        return weights

    def _suspicious_neighbor_scores(self) -> np.ndarray:
        """把已扫描弱峰传播到当前仍可选择的相邻DFT波束。"""
        propagated = np.max(
            self._beam_suspicious_signal_score[:, :, None]
            * self._suspicious_neighbor_weights[None, :, :],
            axis=1,
        )
        propagated[self._cycle_scanned_mask] = 0.0
        return propagated.astype(np.float32, copy=False)

    def _build_suspicious_coverage_weights(self) -> np.ndarray:
        """由标称码本方向图估计“已扫弱响应→未扫主覆盖波束”的耦合。"""
        count = self.config.action_count
        coupling = np.zeros((count, count), dtype=np.float32)
        if not (
            self.config.suspicious_coverage_observation_enabled
            or self.config.suspicious_measurement_observation_enabled
        ):
            return coupling

        codebook_weights = self._oracle_codebook.weights.to(torch.complex64)
        horizontal = torch.arange(
            self.config.array_horizontal, dtype=torch.float32
        ).repeat_interleave(self.config.array_vertical)
        vertical = torch.arange(
            self.config.array_vertical, dtype=torch.float32
        ).repeat(self.config.array_horizontal)
        sample_count = self.config.suspicious_coverage_samples_per_axis
        # 在每个候选波束的主覆盖单元内部取样；避开相邻DFT峰值中心。
        horizontal_offset = torch.linspace(
            -0.45 / self.config.array_horizontal,
            0.45 / self.config.array_horizontal,
            sample_count,
        )
        vertical_offset = torch.linspace(
            -0.45 / self.config.array_vertical,
            0.45 / self.config.array_vertical,
            sample_count,
        )
        offset_h, offset_v = torch.meshgrid(
            horizontal_offset, vertical_offset, indexing="ij"
        )
        phase = torch.exp(
            1j
            * 2.0
            * np.pi
            * (
                offset_h.reshape(-1, 1) * horizontal.reshape(1, -1)
                + offset_v.reshape(-1, 1) * vertical.reshape(1, -1)
            )
        )
        steering = (
            codebook_weights[:, None, :]
            * np.sqrt(self.config.array_horizontal * self.config.array_vertical)
            * phase[None, :, :]
        )
        response = torch.einsum(
            "wsn,bn->wsb", steering, torch.conj(codebook_weights)
        )
        power = torch.abs(response).square()
        relative_power = power / torch.clamp(
            power.amax(dim=2, keepdim=True), min=1.0e-12
        )
        # 第二维是候选主覆盖波束，第三维是产生弱响应的已扫波束。
        coupling = relative_power.mean(dim=1).transpose(0, 1)
        coupling.fill_diagonal_(0.0)
        row_max = coupling.amax(dim=1, keepdim=True)
        coupling = torch.where(
            row_max > 0.0, coupling / row_max.clamp_min(1.0e-12), coupling
        )
        return coupling.cpu().numpy().astype(np.float32, copy=False)

    def _suspicious_coverage_scores(self) -> np.ndarray:
        """累计多次弱响应证据，并只向Actor提供尚未扫描波束的候选分数。"""
        evidence = (
            self._beam_suspicious_signal_score[:, :, None]
            * self._suspicious_coverage_weights[None, :, :]
        )
        # 概率并集使多个已扫波束对同一候选方向的支持能够累积，同时保持[0,1]。
        projected = 1.0 - np.prod(1.0 - evidence, axis=1)
        projected[self._cycle_scanned_mask] = 0.0
        return projected.astype(np.float32, copy=False)

    @staticmethod
    def _measurement_clusters(
        tokens: list[tuple[int, int, int, float, int]],
        range_tolerance: int,
        doppler_tolerance: int,
        doppler_bin_count: int,
    ) -> list[list[tuple[int, int, int, float, int]]]:
        """按距离和循环多普勒邻接关系构造连通测量簇。"""
        count = len(tokens)
        parents = list(range(count))

        def find(index: int) -> int:
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        def union(left: int, right: int) -> None:
            left_root, right_root = find(left), find(right)
            if left_root != right_root:
                parents[right_root] = left_root

        for left in range(count):
            for right in range(left + 1, count):
                range_delta = abs(tokens[left][1] - tokens[right][1])
                raw_doppler_delta = abs(tokens[left][2] - tokens[right][2])
                doppler_delta = min(
                    raw_doppler_delta,
                    doppler_bin_count - raw_doppler_delta,
                )
                if (
                    range_delta <= range_tolerance
                    and doppler_delta <= doppler_tolerance
                ):
                    union(left, right)

        grouped: dict[int, list[tuple[int, int, int, float, int]]] = {}
        for index, token in enumerate(tokens):
            grouped.setdefault(find(index), []).append(token)
        return list(grouped.values())

    def _update_suspicious_measurement_posterior(self) -> None:
        """关联测量单元并用标称多波束响应比例生成149维软后验。"""
        posterior = self._beam_suspicious_measurement_posterior
        posterior.fill(0.0)
        for station, tokens in enumerate(self._suspicious_measurement_tokens):
            if not tokens:
                continue
            combined = np.zeros(self.config.action_count, dtype=np.float64)
            clusters = self._measurement_clusters(
                tokens,
                self.config.suspicious_measurement_range_association_bins,
                self.config.suspicious_measurement_doppler_association_bins,
                self.config.coherent_pulses,
            )
            for cluster in clusters:
                by_beam: dict[int, tuple[float, int]] = {}
                for beam, _, _, score, observed_slot in cluster:
                    previous = by_beam.get(beam)
                    if previous is None or score > previous[0]:
                        by_beam[beam] = (score, observed_slot)
                source_beams = np.asarray(sorted(by_beam), dtype=np.int64)
                measured = np.asarray(
                    [by_beam[int(beam)][0] for beam in source_beams],
                    dtype=np.float64,
                )
                freshness = np.asarray(
                    [
                        np.exp(
                            -max(0, self._scene_slot - by_beam[int(beam)][1])
                            / max(1, self.config.slots_per_window)
                        )
                        for beam in source_beams
                    ],
                    dtype=np.float64,
                )
                measured *= freshness
                expected = self._suspicious_coverage_weights[source_beams].astype(
                    np.float64
                )
                if len(source_beams) == 1:
                    likelihood = expected[0].copy()
                else:
                    normalized = measured / max(float(np.max(measured)), 1.0e-12)
                    denominator = np.sum(expected * expected, axis=0) + 1.0e-12
                    scale = np.sum(normalized[:, None] * expected, axis=0) / denominator
                    residual = np.mean(
                        (normalized[:, None] - scale[None, :] * expected) ** 2,
                        axis=0,
                    )
                    likelihood = np.exp(
                        -residual
                        / self.config.suspicious_measurement_likelihood_temperature
                    ) * np.max(expected, axis=0)
                likelihood[self._cycle_scanned_mask[station]] = 0.0
                total = float(np.sum(likelihood))
                if total > 0.0:
                    combined += float(np.max(measured)) * likelihood / total
            combined[self._cycle_scanned_mask[station]] = 0.0
            total = float(np.sum(combined))
            if total > 0.0:
                posterior[station] = (combined / total).astype(np.float32)

    def _record_suspicious_measurements(
        self,
        actions: np.ndarray,
        measurements: SuspiciousMeasurementBatch,
    ) -> None:
        """保存每站周期内最高置信测量；记录源波束而不记录目标身份。"""
        for subslot in range(self.config.beams_per_group):
            for station in range(self.config.num_base_stations):
                source_beam = int(actions[station, subslot])
                if source_beam == self.SILENT_ACTION:
                    continue
                for index in np.flatnonzero(measurements.valid[subslot, station]):
                    self._suspicious_measurement_tokens[station].append(
                        (
                            source_beam,
                            int(measurements.range_bin[subslot, station, index]),
                            int(measurements.doppler_bin[subslot, station, index]),
                            float(measurements.score[subslot, station, index]),
                            self._scene_slot + 1,
                        )
                    )
        for station, tokens in enumerate(self._suspicious_measurement_tokens):
            tokens.sort(key=lambda token: token[3], reverse=True)
            del tokens[self.config.suspicious_measurement_top_k :]

    def action_masks(self) -> np.ndarray:
        """在当前搜索周期内永久屏蔽已经扫描过的波束。"""
        return ~self._cycle_scanned_mask.copy()

    def detection_candidate_mask(
        self,
        target_positions_m: np.ndarray,
    ) -> np.ndarray:
        """返回每个目标在距离和工作扇区内的全部物理候选站。"""
        positions = np.asarray(target_positions_m, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("target_positions_m 必须具有形状 (目标数, 3)")
        displacement = (
            positions[:, None, :] - self._base_station_positions_m[None, :, :]
        )
        distances = np.linalg.norm(displacement, axis=2)
        azimuth = np.arctan2(displacement[:, :, 1], displacement[:, :, 0])
        boresight = np.radians(self.config.working_sector_boresight_deg)
        relative_azimuth = (azimuth - boresight + np.pi) % (2 * np.pi) - np.pi
        return (
            np.abs(relative_azimuth)
            <= np.radians(self.config.working_sector_width_deg / 2.0)
        ) & (distances >= self.config.detection_range_min_m) & (
            distances <= self.config.detection_range_max_m
        )

    def privileged_undiscovered_primary_beam_labels(self) -> np.ndarray:
        """仅供离线诊断返回未发现目标的标称主覆盖波束标签。"""
        labels = np.zeros(
            (self.config.num_base_stations, self.config.action_count),
            dtype=bool,
        )
        undiscovered = np.asarray(
            [
                int(target_id) not in self._oracle_tracks
                for target_id in self._target_ids
            ],
            dtype=bool,
        )
        if not np.any(undiscovered):
            return labels
        positions = self._target_positions_m[undiscovered]
        candidates = self.detection_candidate_mask(positions)
        target_rows, stations = np.nonzero(candidates)
        if len(target_rows) == 0:
            return labels

        displacement = positions[target_rows] - self._base_station_positions_m[
            stations
        ]
        horizontal_range = np.linalg.norm(displacement[:, :2], axis=1)
        absolute_azimuth = np.arctan2(displacement[:, 1], displacement[:, 0])
        boresight = np.radians(self.config.working_sector_boresight_deg)
        local_azimuth = (absolute_azimuth - boresight + np.pi) % (2 * np.pi) - np.pi
        elevation = np.arctan2(
            displacement[:, 2], np.maximum(horizontal_range, 1.0e-9)
        )
        phi_deg = np.mod(90.0 + np.degrees(local_azimuth), 360.0)
        theta_deg = 90.0 + np.degrees(elevation)
        with torch.no_grad():
            response = self._oracle_codebook.array_field_response(
                torch.as_tensor(phi_deg, dtype=torch.float32),
                torch.as_tensor(theta_deg, dtype=torch.float32),
            )
            beams = torch.argmax(torch.abs(response).square(), dim=1).cpu().numpy()
        labels[stations, beams] = True
        return labels

    def responsible_base_stations(
        self,
        target_positions_m: np.ndarray,
    ) -> np.ndarray:
        """在相同检测距离和扇区约束内选择最近的融合责任站。"""
        positions = np.asarray(target_positions_m, dtype=np.float64)
        candidates = self.detection_candidate_mask(positions)
        displacement = (
            positions[:, None, :] - self._base_station_positions_m[None, :, :]
        )
        distances = np.linalg.norm(displacement, axis=2)
        candidate_distances = np.where(candidates, distances, np.inf)
        responsible = np.argmin(candidate_distances, axis=1).astype(np.int64)
        responsible[~np.any(candidates, axis=1)] = -1
        return responsible

    def step(
        self,
        actions: np.ndarray,
        feedback=None,
    ) -> tuple[np.ndarray, np.ndarray, bool, bool, dict]:
        """执行一个 20 ms 搜索组，目标只在组末运动一次。"""
        if not self._is_active:
            raise RuntimeError("必须先调用 reset()，场景结束后也必须重新 reset()")
        actions = np.asarray(actions, dtype=np.int64)
        expected_shape = (
            self.config.num_base_stations,
            self.config.beams_per_group,
        )
        if actions.shape != expected_shape:
            raise ValueError(f"actions 必须具有形状 {expected_shape}")
        self._validate_group_actions(actions)

        if feedback is None and self._feedback_provider is not None:
            if not hasattr(self._feedback_provider, "measure_group"):
                raise TypeError("文档搜索反馈提供器必须实现 measure_group()")
            feedback = self._feedback_provider.measure_group(
                target_ids=self._target_ids,
                target_positions_m=self._target_positions_m,
                target_velocities_mps=self._target_velocities_mps,
                base_station_positions_m=self._base_station_positions_m,
                responsible_base_stations=self.responsible_base_stations(
                    self._target_positions_m
                ),
                detection_candidate_mask=self.detection_candidate_mask(
                    self._target_positions_m
                ),
                detection_mode=self.config.detection_mode,
                actions=actions,
                cycle_index=self._scene_slot // self.config.slots_per_window,
            )
        group_new_detected_target_ids = np.empty(0, dtype=np.int64)
        if feedback is not None:
            self._validate_group_feedback(feedback)
            detected_ids = np.unique(
                np.asarray(feedback.detected_target_ids, dtype=np.int64)
            )
            group_new_detected_target_ids = np.asarray(
                [
                    target_id
                    for target_id in detected_ids
                    if int(target_id) not in self._oracle_tracks
                ],
                dtype=np.int64,
            )
            self._unlock_detected_oracle_tracks(feedback.detected_target_ids)

        agents = np.arange(self.config.num_base_stations)
        next_slot = self._scene_slot + 1
        for subslot in range(self.config.beams_per_group):
            subslot_actions = actions[:, subslot]
            active = subslot_actions != self.SILENT_ACTION
            active_agents = agents[active]
            active_actions = subslot_actions[active]
            self._last_scan_slots[active_agents, active_actions] = next_slot
            self._cycle_scanned_mask[active_agents, active_actions] = True
            if feedback is not None and np.any(active):
                subslot_feedback = ScanFeedback(
                    new_detection_count=feedback.new_detection_count[subslot],
                    detection_count=feedback.detection_count[subslot],
                    mean_measured_sinr_db=(
                        feedback.mean_measured_sinr_db[subslot]
                    ),
                    max_measured_sinr_db=(
                        feedback.max_measured_sinr_db[subslot]
                    ),
                    iot_db=feedback.iot_db[subslot],
                )
                self._record_scan_feedback(
                    active_agents,
                    active_actions,
                    ScanFeedback(
                        new_detection_count=(
                            subslot_feedback.new_detection_count[active]
                        ),
                        detection_count=subslot_feedback.detection_count[active],
                        mean_measured_sinr_db=(
                            subslot_feedback.mean_measured_sinr_db[active]
                        ),
                        max_measured_sinr_db=(
                            subslot_feedback.max_measured_sinr_db[active]
                        ),
                        iot_db=subslot_feedback.iot_db[active],
                    ),
                )
                if (
                    self.config.suspicious_observation_enabled
                    and feedback.suspicious_signal_score is not None
                ):
                    self._beam_suspicious_signal_score[
                        active_agents,
                        active_actions,
                    ] = feedback.suspicious_signal_score[subslot, active]
        if (
            feedback is not None
            and self.config.suspicious_measurement_observation_enabled
            and feedback.suspicious_measurements is not None
        ):
            self._record_suspicious_measurements(
                actions, feedback.suspicious_measurements
            )
        self._previous_actions = np.asarray(
            [row[row != self.SILENT_ACTION][-1] for row in actions],
            dtype=np.int64,
        )

        next_scene_slot = self._scene_slot + 1
        completed_cycle_after_step = (
            next_scene_slot % self.config.slots_per_window == 0
        )
        if not self.config.static_target_positions:
            movement_duration_s = self.config.slot_duration_s
            if completed_cycle_after_step:
                # The tracking subsystem is outside this project.  Reserve its
                # wall-clock interval without actions/rewards, while targets
                # continue their physical motion.
                movement_duration_s += (
                    self.config.inter_cycle_tracking_interval_s
                )
            self._target_positions_m = (
                self._target_positions_m
                + self._target_velocities_mps * movement_duration_s
            )
            if not self.config.preserve_moving_targets_outside_surveillance:
                self._replace_targets_outside_surveillance()
        self._scene_slot += 1

        terminated = self._scene_slot == self.config.slots_per_scene
        truncated = (
            not terminated
            and self._scene_slot % self.config.slots_per_window == 0
        )
        completed_cycle = self._scene_slot % self.config.slots_per_window == 0
        if completed_cycle:
            self._cycle_scanned_mask.fill(False)
            if self.config.clear_oracle_tracks_each_cycle:
                self._oracle_tracks.clear()
        self._is_active = not terminated
        if self.config.suspicious_measurement_observation_enabled:
            self._update_suspicious_measurement_posterior()

        active_subslots = np.any(actions != self.SILENT_ACTION, axis=0)
        if feedback is None or feedback.inter_bs_pd_loss_tail is None:
            interference_penalty_by_agent = np.zeros(
                self.config.num_base_stations, dtype=np.float32
            )
        else:
            interference_penalty_by_agent = np.asarray(
                feedback.inter_bs_pd_loss_tail,
                dtype=np.float32,
            )[active_subslots].mean(axis=0)
        if feedback is None or feedback.inter_bs_sinr_loss_tail_db is None:
            inter_bs_loss_db_by_agent = np.zeros(
                self.config.num_base_stations, dtype=np.float32
            )
            normalized_inter_bs_penalty = interference_penalty_by_agent
        else:
            inter_bs_loss_db_by_agent = np.asarray(
                feedback.inter_bs_sinr_loss_tail_db,
                dtype=np.float32,
            )[active_subslots].mean(axis=0)
            normalized_inter_bs_penalty = np.clip(
                inter_bs_loss_db_by_agent
                / self.config.inter_bs_interference_loss_scale_db,
                0.0,
                1.0,
            )
        if (
            feedback is None
            or feedback.other_target_sinr_loss_tail_db is None
        ):
            other_target_loss_db_by_agent = np.zeros(
                self.config.num_base_stations, dtype=np.float32
            )
        else:
            other_target_loss_db_by_agent = np.asarray(
                feedback.other_target_sinr_loss_tail_db,
                dtype=np.float32,
            )[active_subslots].mean(axis=0)
        normalized_other_target_penalty = np.clip(
            other_target_loss_db_by_agent
            / self.config.other_target_interference_loss_scale_db,
            0.0,
            1.0,
        )
        if (
            feedback is None
            or feedback.combined_interference_sinr_loss_tail_db is None
        ):
            combined_loss_db_by_agent = (
                inter_bs_loss_db_by_agent + other_target_loss_db_by_agent
            )
        else:
            combined_loss_db_by_agent = np.asarray(
                feedback.combined_interference_sinr_loss_tail_db,
                dtype=np.float32,
            )[active_subslots].mean(axis=0)
        subslot_discovery_rewards = (
            np.zeros(
                (
                    self.config.beams_per_group,
                    self.config.num_base_stations,
                ),
                dtype=np.float32,
            )
            if feedback is None
            else np.asarray(
                feedback.new_detection_count,
                dtype=np.float32,
            ) / self.config.oracle_count_normalization
        )
        discovery_rewards = subslot_discovery_rewards.sum(axis=0)
        if (
            self.config.smooth_interference_penalty_enabled
            and feedback is not None
            and feedback.inter_bs_sinr_loss_tail_db is not None
        ):
            penalty_function = (
                shared_subslot_interference_penalties
                if self.config.shared_subslot_interference_penalty_enabled
                else smooth_subslot_interference_penalties
            )
            subslot_inter_bs_penalties = penalty_function(
                feedback.inter_bs_sinr_loss_tail_db,
                active_subslots,
                self._effective_interference_penalty_weight,
                self.config.inter_bs_smooth_penalty_scale_db,
                **(
                    {"team_weight": self.config.shared_subslot_team_weight}
                    if self.config.shared_subslot_interference_penalty_enabled
                    else {}
                ),
            )
            inter_bs_penalty_by_agent = subslot_inter_bs_penalties.sum(axis=0)
        else:
            inter_bs_penalty_by_agent = (
                self._effective_interference_penalty_weight
                * normalized_inter_bs_penalty
            )
        other_target_penalty_by_agent = (
            self.config.other_target_interference_penalty_weight
            * normalized_other_target_penalty
        )
        inter_bs_allocation_signal = np.zeros_like(
            subslot_discovery_rewards,
            dtype=np.float32,
        )
        if feedback is not None:
            if feedback.inter_bs_sinr_loss_tail_db is not None:
                inter_bs_allocation_signal = np.asarray(
                    feedback.inter_bs_sinr_loss_tail_db,
                    dtype=np.float32,
                )
            elif feedback.inter_bs_pd_loss_tail is not None:
                inter_bs_allocation_signal = np.asarray(
                    feedback.inter_bs_pd_loss_tail,
                    dtype=np.float32,
                )
        other_target_allocation_signal = (
            np.zeros_like(subslot_discovery_rewards, dtype=np.float32)
            if feedback is None
            or feedback.other_target_sinr_loss_tail_db is None
            else np.asarray(
                feedback.other_target_sinr_loss_tail_db,
                dtype=np.float32,
            )
        )
        if not (
            self.config.smooth_interference_penalty_enabled
            and feedback is not None
            and feedback.inter_bs_sinr_loss_tail_db is not None
        ):
            subslot_inter_bs_penalties = self._allocate_group_penalty_to_subslots(
                inter_bs_penalty_by_agent,
                inter_bs_allocation_signal,
                active_subslots,
            )
        subslot_other_target_penalties = (
            self._allocate_group_penalty_to_subslots(
                other_target_penalty_by_agent,
                other_target_allocation_signal,
                active_subslots,
            )
        )
        subslot_rewards_by_agent = (
            subslot_discovery_rewards
            - subslot_inter_bs_penalties
            - subslot_other_target_penalties
        ).astype(np.float32)
        rewards = (
            discovery_rewards
            - inter_bs_penalty_by_agent
            - other_target_penalty_by_agent
        )
        if not np.allclose(
            subslot_rewards_by_agent.sum(axis=0),
            rewards,
            rtol=1.0e-6,
            atol=1.0e-7,
        ):
            raise RuntimeError("逐子槽奖励之和与原组奖励不一致")
        mean_suspicious_signal_score = (
            0.0
            if feedback is None or feedback.suspicious_signal_score is None
            else float(
                np.mean(
                    np.asarray(feedback.suspicious_signal_score)[active_subslots]
                )
            )
        )
        suspicious_neighbor_scores = (
            self._suspicious_neighbor_scores()
            if self.config.suspicious_neighbor_observation_enabled
            else np.zeros_like(self._beam_suspicious_signal_score)
        )
        suspicious_coverage_scores = (
            self._suspicious_coverage_scores()
            if self.config.suspicious_coverage_observation_enabled
            else np.zeros_like(self._beam_suspicious_signal_score)
        )
        valid_suspicious_measurement_count = (
            0
            if feedback is None or feedback.suspicious_measurements is None
            else int(np.count_nonzero(feedback.suspicious_measurements.valid))
        )

        info = self._public_info()
        info.update(
            {
                "search_cycle": self._scene_slot // self.config.slots_per_window,
                "group_in_cycle": self._scene_slot % self.config.slots_per_window,
                "elapsed_time_s": self.config.elapsed_time_for_slot_index(
                    self._scene_slot
                ),
                "decision_elapsed_time_s": (
                    self._scene_slot * self.config.slot_duration_s
                    + max(
                        (self._scene_slot - 1)
                        // self.config.slots_per_window,
                        0,
                    )
                    * self.config.inter_cycle_tracking_interval_s
                ),
                "inter_cycle_tracking_interval_s": (
                    self.config.inter_cycle_tracking_interval_s
                ),
                "detection_mode": self.config.detection_mode,
                "effective_interference_penalty_weight": (
                    self._effective_interference_penalty_weight
                ),
                "smooth_interference_penalty_enabled": (
                    self.config.smooth_interference_penalty_enabled
                ),
                "shared_subslot_interference_penalty_enabled": (
                    self.config.shared_subslot_interference_penalty_enabled
                ),
                "shared_subslot_team_weight": (
                    self.config.shared_subslot_team_weight
                ),
                "inter_bs_smooth_penalty_scale_db": (
                    self.config.inter_bs_smooth_penalty_scale_db
                ),
                "group_raw_detection_count": (
                    0.0
                    if feedback is None
                    else float(np.sum(feedback.detection_count))
                ),
                "group_unique_detected_target_count": (
                    0
                    if feedback is None
                    else int(len(np.unique(feedback.detected_target_ids)))
                ),
                "group_duplicate_detection_count": (
                    0.0
                    if feedback is None
                    else max(
                        0.0,
                        float(np.sum(feedback.detection_count))
                        - len(np.unique(feedback.detected_target_ids)),
                    )
                ),
                "group_fused_new_detection_count": (
                    0.0
                    if feedback is None
                    else float(np.sum(feedback.new_detection_count))
                ),
                # 只供离线特权评价按距离分段；Actor观测和奖励均不读取目标编号。
                "group_new_detected_target_ids": (
                    group_new_detected_target_ids.copy()
                ),
                "group_mean_inter_bs_pd_loss_tail": float(
                    np.mean(interference_penalty_by_agent)
                ),
                "group_max_inter_bs_pd_loss_tail": float(
                    np.max(interference_penalty_by_agent)
                ),
                "group_mean_inter_bs_sinr_loss_tail_db": float(
                    np.mean(inter_bs_loss_db_by_agent)
                ),
                "group_mean_other_target_sinr_loss_tail_db": float(
                    np.mean(other_target_loss_db_by_agent)
                ),
                "group_mean_combined_interference_sinr_loss_tail_db": float(
                    np.mean(combined_loss_db_by_agent)
                ),
                "group_interference_avoidance_score": float(
                    100.0 / (1.0 + np.mean(combined_loss_db_by_agent))
                ),
                "group_mean_discovery_reward": float(
                    np.mean(discovery_rewards)
                ),
                "group_mean_interference_penalty": float(
                    np.mean(
                        inter_bs_penalty_by_agent
                        + other_target_penalty_by_agent
                    )
                ),
                "group_mean_inter_bs_interference_penalty": float(
                    np.mean(inter_bs_penalty_by_agent)
                ),
                "group_mean_other_target_interference_penalty": float(
                    np.mean(other_target_penalty_by_agent)
                ),
                "subslot_rewards_by_agent": (
                    subslot_rewards_by_agent.copy()
                ),
                "subslot_discovery_rewards_by_agent": (
                    subslot_discovery_rewards.copy()
                ),
                "subslot_inter_bs_penalties_by_agent": (
                    subslot_inter_bs_penalties.copy()
                ),
                "subslot_other_target_penalties_by_agent": (
                    subslot_other_target_penalties.copy()
                ),
                "subslot_active_mask": active_subslots.copy(),
                "group_mean_suspicious_signal_score": (
                    mean_suspicious_signal_score
                ),
                "group_mean_suspicious_neighbor_score": float(
                    np.mean(suspicious_neighbor_scores)
                ),
                "group_max_suspicious_neighbor_score": float(
                    np.max(suspicious_neighbor_scores)
                ),
                "group_mean_suspicious_coverage_score": float(
                    np.mean(suspicious_coverage_scores)
                ),
                "group_max_suspicious_coverage_score": float(
                    np.max(suspicious_coverage_scores)
                ),
                "group_valid_suspicious_measurement_count": (
                    valid_suspicious_measurement_count
                ),
                "group_mean_suspicious_measurement_posterior": float(
                    np.mean(self._beam_suspicious_measurement_posterior)
                ),
                "group_max_suspicious_measurement_posterior": float(
                    np.max(self._beam_suspicious_measurement_posterior)
                ),
            }
        )
        return self.actor_observations(), rewards, terminated, truncated, info

    @staticmethod
    def _allocate_group_penalty_to_subslots(
        group_penalty_by_agent: np.ndarray,
        allocation_signal: np.ndarray,
        active_subslots: np.ndarray,
    ) -> np.ndarray:
        """按逐子槽物理损失占比回分组惩罚，并严格守恒总惩罚。"""
        group_penalty = np.asarray(group_penalty_by_agent, dtype=np.float32)
        signal = np.maximum(
            np.asarray(allocation_signal, dtype=np.float32),
            0.0,
        ).copy()
        active = np.asarray(active_subslots, dtype=bool)
        if signal.ndim != 2 or signal.shape[1] != group_penalty.size:
            raise ValueError("逐子槽惩罚分配信号尺寸不正确")
        if active.shape != (signal.shape[0],):
            raise ValueError("逐子槽有效掩码尺寸不正确")
        signal[~active] = 0.0
        weights = np.zeros_like(signal, dtype=np.float32)
        totals = signal.sum(axis=0)
        positive = totals > 1.0e-12
        if np.any(positive):
            weights[:, positive] = (
                signal[:, positive] / totals[positive][None, :]
            )
        active_count = int(np.count_nonzero(active))
        if active_count > 0 and np.any(~positive):
            weights[np.ix_(active, ~positive)] = 1.0 / active_count
        return (weights * group_penalty[None, :]).astype(np.float32)

    def _validate_group_feedback(self, feedback: DocumentGroupFeedback) -> None:
        expected = (
            self.config.beams_per_group,
            self.config.num_base_stations,
        )
        fields = (
            "new_detection_count",
            "detection_count",
            "mean_measured_sinr_db",
            "max_measured_sinr_db",
            "iot_db",
        )
        if feedback.inter_bs_pd_loss_tail is not None:
            fields += ("inter_bs_pd_loss_tail",)
        if feedback.suspicious_signal_score is not None:
            fields += ("suspicious_signal_score",)
        invalid = [
            name
            for name in fields
            if np.asarray(getattr(feedback, name)).shape != expected
        ]
        if invalid:
            raise ValueError(f"组反馈字段必须具有形状 {expected}: {invalid}")
        if feedback.suspicious_signal_score is not None:
            suspicious_score = np.asarray(
                feedback.suspicious_signal_score,
                dtype=np.float32,
            )
            if not np.all(np.isfinite(suspicious_score)) or np.any(
                (suspicious_score < 0.0) | (suspicious_score > 1.0)
            ):
                raise ValueError("可疑信号分数必须是位于[0, 1]的有限值")
        if feedback.suspicious_measurements is not None:
            measurements = feedback.suspicious_measurements
            measurement_expected = expected + (
                self.config.suspicious_measurement_top_k,
            )
            measurement_fields = (
                measurements.range_bin,
                measurements.doppler_bin,
                measurements.score,
                measurements.valid,
            )
            if any(np.asarray(value).shape != measurement_expected for value in measurement_fields):
                raise ValueError(
                    f"可疑测量字段必须具有形状 {measurement_expected}"
                )
            score = np.asarray(measurements.score, dtype=np.float32)
            valid = np.asarray(measurements.valid, dtype=bool)
            if not np.all(np.isfinite(score)) or np.any(
                (score[valid] <= 0.0) | (score[valid] > 1.0)
            ):
                raise ValueError("有效可疑测量分数必须是位于(0, 1]的有限值")
        detected_ids = np.asarray(feedback.detected_target_ids, dtype=np.int64)
        if detected_ids.ndim != 1:
            raise ValueError("detected_target_ids 必须是一维数组")
        if not np.all(np.isin(detected_ids, self._target_ids)):
            raise ValueError("检测反馈包含当前场景中不存在的目标编号")

    def _unlock_detected_oracle_tracks(self, detected_target_ids: np.ndarray) -> None:
        for target_id in np.unique(np.asarray(detected_target_ids, dtype=np.int64)):
            matches = np.flatnonzero(self._target_ids == target_id)
            if len(matches) != 1:
                continue
            index = int(matches[0])
            oracle_velocity = (
                np.zeros(3, dtype=np.float64)
                if self.config.static_target_positions
                else self._target_velocities_mps[index].copy()
            )
            self._oracle_tracks[int(target_id)] = (
                self._target_positions_m[index].copy(),
                oracle_velocity,
                self._scene_slot,
            )

    def _predicted_oracle_beam_counts(self) -> np.ndarray:
        counts = np.zeros(
            (self.config.num_base_stations, self.config.action_count),
            dtype=np.float32,
        )
        if not self._oracle_tracks:
            return counts

        active_ids = set(int(target_id) for target_id in self._target_ids)
        stale_ids = [
            target_id for target_id in self._oracle_tracks
            if target_id not in active_ids
        ]
        for target_id in stale_ids:
            del self._oracle_tracks[target_id]
        if not self._oracle_tracks:
            return counts

        predicted_positions = []
        for position, velocity, update_slot in self._oracle_tracks.values():
            elapsed = (
                self.config.elapsed_time_for_slot_index(self._scene_slot)
                - self.config.elapsed_time_for_slot_index(update_slot)
            )
            predicted_positions.append(position + velocity * elapsed)
        positions = np.asarray(predicted_positions, dtype=np.float64)
        responsible = self.responsible_base_stations(positions)
        valid = responsible >= 0
        if not np.any(valid):
            return counts

        positions = positions[valid]
        responsible = responsible[valid]
        displacement = positions - self._base_station_positions_m[responsible]
        horizontal_range = np.linalg.norm(displacement[:, :2], axis=1)
        absolute_azimuth = np.arctan2(displacement[:, 1], displacement[:, 0])
        boresight = np.radians(self.config.working_sector_boresight_deg)
        local_azimuth = (absolute_azimuth - boresight + np.pi) % (2 * np.pi) - np.pi
        elevation = np.arctan2(displacement[:, 2], np.maximum(horizontal_range, 1e-9))
        phi_deg = np.mod(90.0 + np.degrees(local_azimuth), 360.0)
        theta_deg = 90.0 + np.degrees(elevation)
        with torch.no_grad():
            response = self._oracle_codebook.array_field_response(
                torch.as_tensor(phi_deg, dtype=torch.float32),
                torch.as_tensor(theta_deg, dtype=torch.float32),
            )
            beams = torch.argmax(torch.abs(response) ** 2, dim=1).cpu().numpy()
        np.add.at(counts, (responsible, beams), 1.0)
        counts /= self.config.oracle_count_normalization
        return counts

    def _validate_group_actions(self, actions: np.ndarray) -> None:
        masks = self.action_masks()
        remaining = masks.sum(axis=1)
        for station, row in enumerate(actions):
            active = row[row != self.SILENT_ACTION]
            required = min(self.config.beams_per_group, int(remaining[station]))
            if len(active) != required:
                raise ValueError(
                    f"基站 {station} 当前必须选择 {required} 个有效波束"
                )
            if np.any((active < 0) | (active >= self.config.action_count)):
                raise ValueError("动作包含无效波束索引")
            if len(np.unique(active)) != len(active):
                raise ValueError("同一搜索组内不能重复选择波束")
            if len(active) and not np.all(masks[station, active]):
                raise ValueError("完整搜索周期内不能重复选择已经扫描的波束")
            if len(active) < self.config.beams_per_group:
                expected_padding = np.full(
                    self.config.beams_per_group - len(active),
                    self.SILENT_ACTION,
                    dtype=np.int64,
                )
                if not np.array_equal(row[len(active):], expected_padding):
                    raise ValueError("静默动作只能连续放在最后一组的末尾")
