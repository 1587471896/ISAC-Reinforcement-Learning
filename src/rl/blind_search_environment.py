"""19 站无位置先验 ISAC 盲搜索的阶段 A1 环境骨架。

本模块与有位置先验的 COMA/MAPPO 实现相互独立。物理回波、干扰和概率检测
模型将在后续阶段接入。
"""

from dataclasses import dataclass, field

import numpy as np


# MATLAB 在 ``beam_codebook_filtered.mat`` 中使用从 1 开始的索引；
# 这里统一转换为 Python 使用的从 0 开始索引。
_FILTERED_DFT_INDICES_ZERO_BASED = np.asarray(
    [
        0, 2, 4, 5, 6, 7, 8, 9, 10, 11,
        32, 34, 36, 37, 38, 39, 40, 41, 42, 43,
        64, 66, 68, 69, 70, 71, 72, 73, 74, 75,
        96, 98, 100, 101, 102, 103, 104, 105, 106, 107,
        128, 130, 132, 133, 134, 135, 136, 137, 138, 139, 141, 147,
        160, 162, 164, 165, 166, 167, 168, 169, 170, 171, 177,
        192, 194, 196, 197, 198, 199, 200, 201, 202, 203,
        224, 226, 227, 230, 231, 290, 294, 295,
        320, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335,
        352, 354, 356, 357, 358, 359, 360, 361, 362, 363, 365, 367,
        384, 386, 388, 389, 390, 391, 392, 393, 394, 395, 397,
        416, 418, 420, 421, 422, 423, 424, 425, 426, 427, 429,
        448, 450, 452, 453, 454, 455, 456, 457, 458, 459,
        480, 482, 484, 485, 486, 487, 488, 489, 490, 491, 493,
    ],
    dtype=np.int64,
)


@dataclass(frozen=True)
class BlindSearchConfig:
    """已确认的物理配置，以及明确命名的阶段 A1 暂定假设。"""

    num_base_stations: int = 19
    inter_site_distance_m: float = 1200.0
    speed_of_light_mps: float = 3e8
    carrier_frequency_hz: float = 26e9
    bandwidth_hz: float = 20e6
    array_horizontal: int = 32
    array_vertical: int = 16
    element_spacing_wavelength: float = 0.5
    raw_dft_beams: int = 512
    coherent_pulses: int = 32
    pulse_repetition_interval_s: float = 625e-6
    slots_per_window: int = 64
    windows_per_scene: int = 8
    initial_target_count: int = 608
    false_alarm_probability: float = 1e-6
    element_amplitude_error_std_db: float = 2.0
    element_phase_error_std_deg: float = 20.0
    channel_amplitude_error_std_db: float = 3.0
    channel_phase_error_std_deg: float = 30.0
    wiener_tx_increment_variance: float = 1e-4
    wiener_rx_increment_variance: float = 1e-6

    # 阶段 A1 暂定假设：在目标运动和监视区边界分布最终确认前，
    # 所有参数均保持可配置，不能视为正式实验参数。
    assumed_target_height_m: float = 125.0
    assumed_target_speed_min_mps: float = 2.0
    assumed_target_speed_max_mps: float = 20.0
    assumed_spawn_range_min_m: float = 150.0
    assumed_spawn_range_max_m: float = 1000.0
    assumed_responsibility_range_m: float = 2400.0
    beam_freshness_decay_slots: float = 64.0
    working_sector_boresight_deg: float = 0.0
    working_sector_width_deg: float = 120.0
    block_immediate_repeat: bool = False
    filtered_dft_indices: np.ndarray = field(
        default_factory=lambda: _FILTERED_DFT_INDICES_ZERO_BASED.copy()
    )

    @property
    def action_count(self) -> int:
        return int(self.filtered_dft_indices.size)

    @property
    def slots_per_scene(self) -> int:
        return self.slots_per_window * self.windows_per_scene

    @property
    def slot_duration_s(self) -> float:
        return self.coherent_pulses * self.pulse_repetition_interval_s


@dataclass(frozen=True)
class ScanFeedback:
    """扫描测量模型生成的、执行阶段可用的有限反馈摘要。"""

    new_detection_count: np.ndarray
    mean_measured_sinr_db: np.ndarray
    max_measured_sinr_db: np.ndarray
    iot_db: np.ndarray
    detection_count: np.ndarray | None = None


@dataclass(frozen=True)
class PrivilegedScanEvaluation:
    """仅供离线评价使用的目标级物理审计记录。"""

    target_ids: np.ndarray
    responsible_base_stations: np.ndarray
    sinr_db: np.ndarray
    detected: np.ndarray
    iot_db: np.ndarray

    def copy(self) -> "PrivilegedScanEvaluation":
        """复制所有数组，避免评价代码修改环境内部记录。"""
        return PrivilegedScanEvaluation(
            target_ids=self.target_ids.copy(),
            responsible_base_stations=(
                self.responsible_base_stations.copy()
            ),
            sinr_db=self.sinr_db.copy(),
            detected=self.detected.copy(),
            iot_db=self.iot_db.copy(),
        )


class BlindSearchEnvironment:
    """面向分散式盲搜索 Actor 的连续场景环境接口。"""

    def __init__(
        self,
        config: BlindSearchConfig | None = None,
        feedback_provider=None,
    ):
        self.config = config or BlindSearchConfig()
        self._feedback_provider = feedback_provider
        self._base_station_positions_m = self._build_base_stations()
        action_count = self.config.action_count
        self._observation_layout = {
            "window_progress": slice(0, 1),
            "base_station_xy": slice(1, 3),
            "sector_heading": slice(3, 5),
            "previous_action": slice(5, 6),
            "iot_db": slice(6, 7),
            "cycle_scanned_mask": slice(7, 7 + action_count),
            "beam_freshness": slice(
                7 + action_count,
                7 + 2 * action_count,
            ),
            "beam_detection_count": slice(
                7 + 2 * action_count,
                7 + 3 * action_count,
            ),
            "beam_new_detection_count": slice(
                7 + 3 * action_count,
                7 + 4 * action_count,
            ),
            "beam_mean_measured_sinr_db": slice(
                7 + 4 * action_count,
                7 + 5 * action_count,
            ),
            "beam_max_measured_sinr_db": slice(
                7 + 5 * action_count,
                7 + 6 * action_count,
            ),
        }
        self._scene_counter = 0
        self._is_active = False

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        self._rng = np.random.default_rng(seed)
        self._scene_counter += 1
        self._scene_slot = 0
        self._previous_actions = np.full(
            self.config.num_base_stations, -1, dtype=np.int64
        )
        memory_shape = (
            self.config.num_base_stations,
            self.config.action_count,
        )
        self._last_scan_slots = np.full(memory_shape, -1, dtype=np.int64)
        self._cycle_scanned_mask = np.zeros(memory_shape, dtype=bool)
        self._beam_detection_count = np.zeros(memory_shape, dtype=np.float32)
        self._beam_new_detection_count = np.zeros(memory_shape, dtype=np.float32)
        self._beam_mean_measured_sinr_db = np.zeros(memory_shape, dtype=np.float32)
        self._beam_max_measured_sinr_db = np.zeros(memory_shape, dtype=np.float32)
        self._iot_db = np.zeros(self.config.num_base_stations, dtype=np.float32)
        self._hardware_profile_id = int(
            self._rng.integers(0, np.iinfo(np.int64).max, dtype=np.int64)
        )
        self._target_ids = np.arange(
            self.config.initial_target_count, dtype=np.int64
        )
        self._next_target_id = self.config.initial_target_count
        self._target_positions_m, self._target_velocities_mps = (
            self._generate_targets()
        )
        if options is not None:
            self._apply_reset_options(options)
        if self._feedback_provider is not None:
            self._feedback_provider.reset_scene(self._hardware_profile_id)
        self._is_active = True
        return self.actor_observations(), self._public_info()

    def step(
        self,
        actions: np.ndarray,
        feedback: ScanFeedback | None = None,
    ) -> tuple[np.ndarray, np.ndarray, bool, bool, dict]:
        if not self._is_active:
            raise RuntimeError(
                "reset() must be called before step(), and after scene termination"
            )
        actions = np.asarray(actions)
        if actions.shape != (self.config.num_base_stations,):
            raise ValueError(
                f"actions must have shape ({self.config.num_base_stations},)"
            )
        if np.any((actions < 0) | (actions >= self.config.action_count)):
            raise ValueError("each action must be a valid filtered DFT beam index")

        if feedback is None and self._feedback_provider is not None:
            feedback = self._feedback_provider.measure(
                target_ids=self._target_ids,
                target_positions_m=self._target_positions_m,
                target_velocities_mps=self._target_velocities_mps,
                base_station_positions_m=self._base_station_positions_m,
                responsible_base_stations=self.responsible_base_stations(
                    self._target_positions_m
                ),
                actions=actions,
                cycle_index=self._scene_slot // self.config.slots_per_window,
            )
        next_slot = self._scene_slot + 1
        agents = np.arange(self.config.num_base_stations)
        self._previous_actions = actions.astype(np.int64, copy=True)
        self._last_scan_slots[agents, self._previous_actions] = next_slot
        self._cycle_scanned_mask[agents, self._previous_actions] = True
        self._record_scan_feedback(agents, self._previous_actions, feedback)
        self._target_positions_m = (
            self._target_positions_m
            + self._target_velocities_mps * self.config.slot_duration_s
        )
        self._replace_targets_outside_surveillance()
        self._scene_slot += 1
        if self._scene_slot % self.config.slots_per_window == 0:
            self._cycle_scanned_mask.fill(False)
        terminated = self._scene_slot == self.config.slots_per_scene
        truncated = (
            not terminated
            and self._scene_slot % self.config.slots_per_window == 0
        )
        self._is_active = not terminated
        rewards = np.zeros(self.config.num_base_stations, dtype=np.float32)
        return (
            self.actor_observations(),
            rewards,
            terminated,
            truncated,
            self._public_info(),
        )

    def actor_observations(self) -> np.ndarray:
        """仅返回系统先验、扫描历史和实际测量摘要。"""
        progress = (
            self._scene_slot % self.config.slots_per_window
        ) / self.config.slots_per_window
        observation_dim = self._observation_layout[
            "beam_max_measured_sinr_db"
        ].stop
        observations = np.zeros(
            (self.config.num_base_stations, observation_dim), dtype=np.float32
        )
        observations[:, self._observation_layout["window_progress"]] = progress
        observations[:, self._observation_layout["base_station_xy"]] = (
            self._base_station_positions_m[:, :2]
            / (2.0 * self.config.inter_site_distance_m)
        )
        boresight = np.radians(self.config.working_sector_boresight_deg)
        observations[:, self._observation_layout["sector_heading"]] = (
            np.cos(boresight),
            np.sin(boresight),
        )
        observations[:, self._observation_layout["previous_action"]] = (
            self._previous_actions[:, None] / max(self.config.action_count - 1, 1)
        )
        observations[:, self._observation_layout["iot_db"]] = self._iot_db[:, None]
        observations[
            :,
            self._observation_layout["cycle_scanned_mask"],
        ] = self._cycle_scanned_mask

        scanned = self._last_scan_slots >= 0
        freshness = np.zeros_like(self._last_scan_slots, dtype=np.float32)
        freshness[scanned] = np.exp(
            -(self._scene_slot - self._last_scan_slots[scanned])
            / self.config.beam_freshness_decay_slots
        )
        observations[:, self._observation_layout["beam_freshness"]] = freshness
        observations[
            :, self._observation_layout["beam_detection_count"]
        ] = self._beam_detection_count
        observations[
            :, self._observation_layout["beam_new_detection_count"]
        ] = self._beam_new_detection_count
        observations[
            :, self._observation_layout["beam_mean_measured_sinr_db"]
        ] = self._beam_mean_measured_sinr_db
        observations[
            :, self._observation_layout["beam_max_measured_sinr_db"]
        ] = self._beam_max_measured_sinr_db
        return observations

    @property
    def observation_layout(self) -> dict[str, slice]:
        return self._observation_layout.copy()

    def action_masks(self) -> np.ndarray:
        """动作掩码只允许反映协议规则和物理可行性。"""
        masks = np.ones(
            (self.config.num_base_stations, self.config.action_count),
            dtype=bool,
        )
        if self.config.block_immediate_repeat:
            agents = np.flatnonzero(self._previous_actions >= 0)
            masks[agents, self._previous_actions[agents]] = False
        return masks

    def _record_scan_feedback(
        self,
        agents: np.ndarray,
        actions: np.ndarray,
        feedback: ScanFeedback | None,
    ) -> None:
        expected_shape = (self.config.num_base_stations,)
        if feedback is None:
            detection_count = count = mean_sinr = max_sinr = iot = np.zeros(
                expected_shape, dtype=np.float32
            )
        else:
            raw_detection_count = feedback.detection_count
            arrays = {
                "new_detection_count": np.asarray(feedback.new_detection_count),
                "detection_count": np.asarray(
                    feedback.new_detection_count
                    if raw_detection_count is None
                    else raw_detection_count
                ),
                "mean_measured_sinr_db": np.asarray(
                    feedback.mean_measured_sinr_db
                ),
                "max_measured_sinr_db": np.asarray(
                    feedback.max_measured_sinr_db
                ),
                "iot_db": np.asarray(feedback.iot_db),
            }
            invalid = [
                name for name, values in arrays.items()
                if values.shape != expected_shape
            ]
            if invalid:
                raise ValueError(
                    f"feedback fields must have shape {expected_shape}: {invalid}"
                )
            count = arrays["new_detection_count"]
            detection_count = arrays["detection_count"]
            mean_sinr = arrays["mean_measured_sinr_db"]
            max_sinr = arrays["max_measured_sinr_db"]
            iot = arrays["iot_db"]
        self._beam_detection_count[agents, actions] = detection_count
        self._beam_new_detection_count[agents, actions] = count
        self._beam_mean_measured_sinr_db[agents, actions] = mean_sinr
        self._beam_max_measured_sinr_db[agents, actions] = max_sinr
        self._iot_db = iot.astype(np.float32, copy=True)

    def privileged_state(self) -> dict:
        """集中训练特权状态；禁止把该结果传给 Actor。"""
        return {
            "target_ids": self._target_ids.copy(),
            "target_positions_m": self._target_positions_m.copy(),
            "target_velocities_mps": self._target_velocities_mps.copy(),
            "responsible_base_stations": self.responsible_base_stations(
                self._target_positions_m
            ),
        }

    def privileged_evaluation_record(self) -> PrivilegedScanEvaluation:
        """返回最近一次目标级物理记录；禁止传入 Actor。"""
        provider = self._feedback_provider
        if (
            provider is None
            or not hasattr(provider, "privileged_evaluation_record")
        ):
            raise RuntimeError("当前反馈提供器没有目标级评价记录")
        return provider.privileged_evaluation_record()

    @property
    def base_station_positions_m(self) -> np.ndarray:
        return self._base_station_positions_m.copy()

    def responsible_base_stations(
        self,
        target_positions_m: np.ndarray,
    ) -> np.ndarray:
        """为每个位置选择工作扇区候选中距离最近的唯一负责基站。"""
        positions = np.asarray(target_positions_m, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("target_positions_m must have shape (targets, 3)")

        displacement = (
            positions[None, :, :] - self._base_station_positions_m[:, None, :]
        )
        distances = np.linalg.norm(displacement, axis=2)
        azimuth = np.arctan2(displacement[:, :, 1], displacement[:, :, 0])
        boresight = np.radians(self.config.working_sector_boresight_deg)
        relative_azimuth = (azimuth - boresight + np.pi) % (2.0 * np.pi) - np.pi
        candidates = (
            np.abs(relative_azimuth)
            <= np.radians(self.config.working_sector_width_deg / 2.0)
        ) & (distances <= self.config.assumed_responsibility_range_m)
        candidate_distances = np.where(candidates, distances, np.inf)
        responsible = np.argmin(candidate_distances, axis=0).astype(np.int64)
        responsible[~np.any(candidates, axis=0)] = -1
        return responsible

    def _generate_targets(self) -> tuple[np.ndarray, np.ndarray]:
        count = self.config.initial_target_count
        base_quota, remainder = divmod(
            count,
            self.config.num_base_stations,
        )
        quotas = np.full(
            self.config.num_base_stations,
            base_quota,
            dtype=np.int64,
        )
        if remainder:
            remainder_sites = self._rng.permutation(
                self.config.num_base_stations
            )[:remainder]
            quotas[remainder_sites] += 1
        accepted_positions = []
        for site, quota in enumerate(quotas):
            if quota == 0:
                continue
            site_positions = []
            while sum(len(batch) for batch in site_positions) < quota:
                missing = quota - sum(len(batch) for batch in site_positions)
                candidate_count = max(16, missing * 2)
                ranges = self._rng.uniform(
                    self.config.assumed_spawn_range_min_m,
                    self.config.assumed_spawn_range_max_m,
                    size=candidate_count,
                )
                azimuths = self._rng.uniform(
                    -np.pi / 4.0,
                    np.pi / 4.0,
                    size=candidate_count,
                )
                xy = (
                    self._base_station_positions_m[site, :2]
                    + ranges[:, None]
                    * np.column_stack(
                        (np.cos(azimuths), np.sin(azimuths))
                    )
                )
                candidates = np.column_stack(
                    (
                        xy,
                        np.full(
                            candidate_count,
                            self.config.assumed_target_height_m,
                        ),
                    )
                )
                belongs_to_site = (
                    self.responsible_base_stations(candidates) == site
                )
                if np.any(belongs_to_site):
                    site_positions.append(candidates[belongs_to_site][:missing])
            accepted_positions.append(np.concatenate(site_positions, axis=0))
        positions = np.concatenate(accepted_positions, axis=0)

        speeds = self._rng.uniform(
            self.config.assumed_target_speed_min_mps,
            self.config.assumed_target_speed_max_mps,
            size=count,
        )
        headings = self._rng.uniform(-np.pi, np.pi, size=count)
        velocities = np.column_stack(
            (
                speeds * np.cos(headings),
                speeds * np.sin(headings),
                np.zeros(count),
            )
        )
        order = self._rng.permutation(count)
        positions = positions[order]
        velocities = velocities[order]
        return positions, velocities

    def _apply_reset_options(self, options: dict) -> None:
        allowed = {"target_positions_m", "target_velocities_mps"}
        unknown = set(options) - allowed
        if unknown:
            raise ValueError(f"unsupported reset options: {sorted(unknown)}")
        if set(options) != allowed:
            raise ValueError(
                "target_positions_m and target_velocities_mps must be supplied together"
            )
        positions = np.asarray(options["target_positions_m"], dtype=np.float64)
        velocities = np.asarray(options["target_velocities_mps"], dtype=np.float64)
        expected_shape = (self.config.initial_target_count, 3)
        if positions.shape != expected_shape or velocities.shape != expected_shape:
            raise ValueError(f"reset target arrays must have shape {expected_shape}")
        self._target_positions_m = positions.copy()
        self._target_velocities_mps = velocities.copy()

    def _replace_targets_outside_surveillance(self) -> None:
        outside = self.responsible_base_stations(self._target_positions_m) < 0
        replacement_count = int(np.count_nonzero(outside))
        if replacement_count == 0:
            return

        positions, velocities = self._generate_entry_targets(replacement_count)
        self._target_positions_m[outside] = positions
        self._target_velocities_mps[outside] = velocities
        new_ids = np.arange(
            self._next_target_id,
            self._next_target_id + replacement_count,
            dtype=np.int64,
        )
        self._target_ids[outside] = new_ids
        self._next_target_id += replacement_count

    def _generate_entry_targets(
        self,
        count: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        perimeter = np.flatnonzero(
            self._base_station_positions_m[:, 0]
            == np.max(self._base_station_positions_m[:, 0])
        )
        sites = self._rng.choice(perimeter, size=count, replace=True)
        entry_range = min(
            self.config.assumed_spawn_range_max_m,
            self.config.assumed_responsibility_range_m * 0.25,
        )
        positions = self._base_station_positions_m[sites].copy()
        positions[:, 0] += entry_range
        positions[:, 2] = self.config.assumed_target_height_m

        inward = -positions[:, :2]
        norms = np.linalg.norm(inward, axis=1, keepdims=True)
        inward = inward / np.maximum(norms, 1e-12)
        speeds = self._rng.uniform(
            self.config.assumed_target_speed_min_mps,
            self.config.assumed_target_speed_max_mps,
            size=(count, 1),
        )
        velocities = np.column_stack((inward * speeds, np.zeros(count)))
        return positions, velocities

    def _build_base_stations(self) -> np.ndarray:
        coordinates = []
        for q in range(-2, 3):
            for r in range(-2, 3):
                s = -q - r
                if max(abs(q), abs(r), abs(s)) <= 2:
                    x = self.config.inter_site_distance_m * (q + r / 2.0)
                    y = (
                        self.config.inter_site_distance_m
                        * (np.sqrt(3.0) / 2.0)
                        * r
                    )
                    ring = max(abs(q), abs(r), abs(s))
                    coordinates.append((ring, np.arctan2(y, x), x, y))
        coordinates.sort(key=lambda item: (item[0], item[1]))
        return np.asarray(
            [[x, y, 25.0] for _, _, x, y in coordinates],
            dtype=np.float64,
        )

    def _public_info(self) -> dict:
        return {
            "scene_id": self._scene_counter,
            "scene_slot": self._scene_slot,
            "window_index": self._scene_slot // self.config.slots_per_window,
            "hardware_profile_id": self._hardware_profile_id,
        }
