"""文档式 8 波束分时搜索对现有 Python 物理模型的适配。"""

from dataclasses import dataclass, replace

from pathlib import Path

import numpy as np
import torch

from blind_search_environment import PrivilegedScanEvaluation
from blind_search_physics import (
    BlindSearchPhysicalFeedback,
    DFTBeamCodebook,
    ProbabilityDetector,
    RangeDopplerLinkParameters,
    WienerSlotPhase,
)
from document_search_environment import (
    DocumentGroupFeedback,
    DocumentSearchConfig,
    SuspiciousMeasurementBatch,
)


def normalized_weak_cell_score(
    cell_energy: torch.Tensor,
    suspicious_threshold: float,
    detection_threshold: float,
) -> torch.Tensor:
    """把候选门限与正式门限之间的接收单元能量归一化到[0,1)。"""
    if not suspicious_threshold < detection_threshold:
        raise ValueError("候选检测门限必须低于正式检测门限")
    energy = torch.as_tensor(cell_energy)
    weak = (energy > suspicious_threshold) & (energy < detection_threshold)
    return torch.where(
        weak,
        (energy - suspicious_threshold)
        / (detection_threshold - suspicious_threshold),
        torch.zeros_like(energy),
    ).clamp(0.0, 1.0)


def interference_sinr_loss_db(
    self_interference_power_w: torch.Tensor,
    direct_interference_power_w: torch.Tensor,
    bistatic_interference_power_w: torch.Tensor,
    phase_noise_interference_power_w: torch.Tensor,
    thermal_noise_power_w: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """分别计算两类可规避干扰及其合计造成的SINR损失。"""
    other_target = torch.as_tensor(self_interference_power_w)
    inter_bs = (
        torch.as_tensor(direct_interference_power_w)
        + torch.as_tensor(bistatic_interference_power_w)
    )
    fixed = (
        torch.as_tensor(phase_noise_interference_power_w)
        + torch.as_tensor(thermal_noise_power_w)
    )
    full = fixed + other_target + inter_bs
    floor = torch.finfo(full.dtype).tiny

    def loss_without(remaining: torch.Tensor) -> torch.Tensor:
        return 10.0 * torch.log10(
            torch.clamp(full, min=floor)
            / torch.clamp(remaining, min=floor)
        )

    return {
        "inter_bs": loss_without(fixed + other_target),
        "other_target": loss_without(fixed + inter_bs),
        "combined": loss_without(fixed),
    }


@dataclass(frozen=True)
class DocumentSearchPairDiagnostics:
    """一个资源子时隙内逐站—目标检测对的特权物理诊断。"""

    target_ids: np.ndarray
    station_ids: np.ndarray
    selected_beam: np.ndarray
    strongest_beam: np.ndarray
    selected_gain_db: np.ndarray
    strongest_gain_db: np.ndarray
    signal_power_w: np.ndarray
    self_interference_power_w: np.ndarray
    direct_interference_power_w: np.ndarray
    bistatic_interference_power_w: np.ndarray
    phase_noise_interference_power_w: np.ndarray
    thermal_noise_power_w: np.ndarray
    sinr_db: np.ndarray
    detection_probability: np.ndarray
    detected: np.ndarray


def _diagnostic_quantiles(values: np.ndarray) -> dict[str, float | None]:
    """用固定分位点生成可直接写入 JSON 的诊断摘要。"""
    array = np.asarray(values, dtype=np.float64)
    labels = ("min", "p05", "p25", "p50", "p75", "p95", "max")
    if array.size == 0:
        return {label: None for label in labels}
    quantiles = np.quantile(array, (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0))
    return {
        label: float(value) for label, value in zip(labels, quantiles)
    }


def summarize_inter_bs_loss(
    diagnostics: tuple[DocumentSearchPairDiagnostics, ...]
    | list[DocumentSearchPairDiagnostics],
) -> dict[str, object]:
    """汇总全部合格站—目标观测的站间干扰SINR损失。"""
    if not diagnostics:
        raise ValueError("站间干扰诊断不能为空")

    def concatenate(name: str) -> np.ndarray:
        return np.concatenate(
            [np.asarray(getattr(item, name), dtype=np.float64) for item in diagnostics]
        )

    self_interference = concatenate("self_interference_power_w")
    direct = concatenate("direct_interference_power_w")
    bistatic = concatenate("bistatic_interference_power_w")
    phase_noise = concatenate("phase_noise_interference_power_w")
    noise = concatenate("thermal_noise_power_w")
    floor = np.finfo(np.float64).tiny
    denominator_without_inter_bs = np.maximum(
        self_interference + phase_noise + noise,
        floor,
    )
    denominator_full = denominator_without_inter_bs + direct + bistatic
    loss_db = 10.0 * np.log10(
        np.maximum(denominator_full, floor) / denominator_without_inter_bs
    )

    def selected_quantiles(values: np.ndarray) -> dict[str, float | None]:
        if values.size == 0:
            return {name: None for name in ("p50", "p95", "p99", "max")}
        result = np.quantile(values, (0.50, 0.95, 0.99, 1.0))
        return {
            name: float(value)
            for name, value in zip(("p50", "p95", "p99", "max"), result)
        }

    direct_to_noise_db = 10.0 * np.log10(
        np.maximum(direct, floor) / np.maximum(noise, floor)
    )
    bistatic_to_noise_db = 10.0 * np.log10(
        np.maximum(bistatic, floor) / np.maximum(noise, floor)
    )
    return {
        "eligible_pair_observation_count": int(loss_db.size),
        "inter_bs_loss_db": selected_quantiles(loss_db),
        "fraction_above_db": {
            str(threshold): float(np.mean(loss_db > threshold))
            for threshold in (1, 3, 6, 10)
        },
        "direct_to_noise_db": selected_quantiles(direct_to_noise_db),
        "bistatic_to_noise_db": selected_quantiles(bistatic_to_noise_db),
    }


def summarize_group_diagnostics(
    diagnostics: tuple[DocumentSearchPairDiagnostics, ...]
    | list[DocumentSearchPairDiagnostics],
) -> dict[str, object]:
    """汇总一组波束的增益、SINR、Pd和目标级累计发现概率。"""
    if not diagnostics:
        raise ValueError("分组诊断不能为空")
    target_ids = np.concatenate([item.target_ids for item in diagnostics])
    station_ids = np.concatenate([item.station_ids for item in diagnostics])
    selected_beams = np.concatenate(
        [item.selected_beam for item in diagnostics]
    )
    strongest_beams = np.concatenate(
        [item.strongest_beam for item in diagnostics]
    )
    selected_gain_db = np.concatenate(
        [item.selected_gain_db for item in diagnostics]
    )
    strongest_gain_db = np.concatenate(
        [item.strongest_gain_db for item in diagnostics]
    )
    sinr_db = np.concatenate([item.sinr_db for item in diagnostics])
    probability = np.concatenate(
        [item.detection_probability for item in diagnostics]
    )
    detected = np.concatenate([item.detected for item in diagnostics])
    signal_power = np.concatenate(
        [item.signal_power_w for item in diagnostics]
    )
    thermal_noise = np.concatenate(
        [item.thermal_noise_power_w for item in diagnostics]
    )
    interference_power = sum(
        np.concatenate([getattr(item, name) for item in diagnostics])
        for name in (
            "self_interference_power_w",
            "direct_interference_power_w",
            "bistatic_interference_power_w",
            "phase_noise_interference_power_w",
        )
    )

    station_scanned_beams = {
        int(station): set(int(value) for value in selected_beams[station_ids == station])
        for station in np.unique(station_ids)
    }
    strongest_in_group = np.fromiter(
        (
            int(strongest) in station_scanned_beams[int(station)]
            for station, strongest in zip(station_ids, strongest_beams)
        ),
        dtype=bool,
        count=len(target_ids),
    )

    def observation_summary(mask: np.ndarray) -> dict[str, object]:
        return {
            "observation_count": int(np.count_nonzero(mask)),
            "selected_gain_db_quantiles": _diagnostic_quantiles(
                selected_gain_db[mask]
            ),
            "relative_to_strongest_gain_db_quantiles": _diagnostic_quantiles(
                selected_gain_db[mask] - strongest_gain_db[mask]
            ),
            "signal_power_w_quantiles": _diagnostic_quantiles(
                signal_power[mask]
            ),
            "interference_power_w_quantiles": _diagnostic_quantiles(
                interference_power[mask]
            ),
            "thermal_noise_power_w_quantiles": _diagnostic_quantiles(
                thermal_noise[mask]
            ),
            "sinr_db_quantiles": _diagnostic_quantiles(sinr_db[mask]),
            "detection_probability_quantiles": _diagnostic_quantiles(
                probability[mask]
            ),
            "sampled_detection_count": int(np.count_nonzero(detected[mask])),
        }

    unique_targets = np.unique(target_ids)
    targets_in_group = {
        int(target_id)
        for target_id in unique_targets
        if np.any(strongest_in_group[target_ids == target_id])
    }

    def target_summary(in_group: bool) -> dict[str, object]:
        selected_targets = [
            int(target_id)
            for target_id in unique_targets
            if (int(target_id) in targets_in_group) == in_group
        ]
        cumulative_probability = np.asarray(
            [
                1.0
                - float(
                    np.prod(1.0 - probability[target_ids == target_id])
                )
                for target_id in selected_targets
            ],
            dtype=np.float64,
        )
        maximum_single_probability = np.asarray(
            [
                float(np.max(probability[target_ids == target_id]))
                for target_id in selected_targets
            ],
            dtype=np.float64,
        )
        best_scanned_relative_gain_db = np.asarray(
            [
                float(
                    np.max(
                        selected_gain_db[target_ids == target_id]
                        - strongest_gain_db[target_ids == target_id]
                    )
                )
                for target_id in selected_targets
            ],
            dtype=np.float64,
        )
        maximum_sinr_db = np.asarray(
            [
                float(np.max(sinr_db[target_ids == target_id]))
                for target_id in selected_targets
            ],
            dtype=np.float64,
        )
        actual_count = sum(
            bool(np.any(detected[target_ids == target_id]))
            for target_id in selected_targets
        )
        return {
            "target_count": len(selected_targets),
            "expected_detected_target_count": float(
                cumulative_probability.sum()
            ),
            "sampled_detected_target_count": int(actual_count),
            "cumulative_detection_probability_quantiles": (
                _diagnostic_quantiles(cumulative_probability)
            ),
            "max_single_observation_detection_probability_quantiles": (
                _diagnostic_quantiles(maximum_single_probability)
            ),
            "accumulation_probability_lift_quantiles": _diagnostic_quantiles(
                cumulative_probability - maximum_single_probability
            ),
            "best_scanned_relative_gain_db_quantiles": _diagnostic_quantiles(
                best_scanned_relative_gain_db
            ),
            "maximum_sinr_db_quantiles": _diagnostic_quantiles(
                maximum_sinr_db
            ),
        }

    return {
        "evaluated_pair_count": int(len(target_ids)),
        "evaluated_station_target_pair_count": int(
            len(np.unique(np.stack((target_ids, station_ids), axis=1), axis=0))
        ),
        "evaluated_target_count": int(len(unique_targets)),
        "strongest_beam_in_group_target_count": len(targets_in_group),
        "strongest_beam_outside_group_target_count": int(
            len(unique_targets) - len(targets_in_group)
        ),
        "selected_beam_is_strongest": observation_summary(
            selected_beams == strongest_beams
        ),
        "selected_beam_is_not_strongest": observation_summary(
            selected_beams != strongest_beams
        ),
        "strongest_beam_in_group": observation_summary(strongest_in_group),
        "strongest_beam_outside_group": observation_summary(
            ~strongest_in_group
        ),
        "strongest_beam_in_group_targets": target_summary(True),
        "strongest_beam_outside_group_targets": target_summary(False),
    }


def allocate_fused_new_detection_credit(
    detected_target_ids: np.ndarray,
    detecting_stations: np.ndarray,
    previously_detected: set[int],
    station_count: int,
) -> tuple[np.ndarray, set[int]]:
    """把每个全网新目标的一份信用均分给同时检测到它的站。"""
    target_ids = np.asarray(detected_target_ids, dtype=np.int64).reshape(-1)
    stations = np.asarray(detecting_stations, dtype=np.int64).reshape(-1)
    if target_ids.shape != stations.shape:
        raise ValueError("目标编号和检测站编号必须一一对应")
    if np.any((stations < 0) | (stations >= station_count)):
        raise ValueError("检测站编号越界")
    credits = np.zeros(station_count, dtype=np.float32)
    new_ids = {
        int(target_id)
        for target_id in np.unique(target_ids)
        if int(target_id) not in previously_detected
    }
    for target_id in new_ids:
        participants = np.unique(stations[target_ids == target_id])
        credits[participants] += 1.0 / len(participants)
    return credits, new_ids


class DocumentSearchPhysicalFeedback(BlindSearchPhysicalFeedback):
    """在同一个20 ms相参区间内依次评价8行联合波束。"""

    def __init__(
        self,
        config: DocumentSearchConfig,
        pattern_path: str | Path,
        parameters: RangeDopplerLinkParameters,
        device: str | torch.device = "cpu",
        collect_diagnostics: bool = False,
        collect_beam_gain_diagnostics: bool = True,
        cache_static_geometry: bool = True,
        defer_result_transfer: bool = True,
        batch_candidate_stations: bool = True,
    ) -> None:
        if not np.isclose(
            config.beams_per_group * config.subslot_duration_s,
            config.pulse_repetition_interval_s,
        ):
            raise ValueError("8个资源子时隙的总时长必须等于一个PRT")
        if not np.isclose(
            parameters.range_doppler.chirp_duration_s,
            config.pulse_width_s,
        ):
            raise ValueError("距离—多普勒LFM脉宽必须等于实际发射脉宽")
        # 压力测试只放大邻站直达波与双基地反射功率，不改变目标回波、
        # 自干扰、相位噪声、热噪声和当前概率检测器。
        inter_bs_scale = 10.0 ** (
            config.inter_bs_interference_gain_db / 10.0
        )
        parameters = replace(
            parameters,
            direct_path_extra_loss=(
                parameters.direct_path_extra_loss * inter_bs_scale
            ),
            bistatic_path_extra_loss=(
                parameters.bistatic_path_extra_loss * inter_bs_scale
            ),
        )
        super().__init__(config, pattern_path, parameters, device)
        self.suspicious_detector = (
            ProbabilityDetector(
                config.suspicious_false_alarm_probability,
                device=self.device,
            )
            if config.suspicious_observation_enabled
            else None
        )
        self._suspicious_generator: torch.Generator | None = None
        self._measurement_generator: torch.Generator | None = None
        self.collect_diagnostics = bool(collect_diagnostics)
        self.collect_beam_gain_diagnostics = bool(
            collect_beam_gain_diagnostics
        )
        self.cache_static_geometry = bool(cache_static_geometry)
        self.defer_result_transfer = bool(defer_result_transfer)
        self.batch_candidate_stations = bool(batch_candidate_stations)
        self.completed_group_count = 0
        self._last_group_diagnostics: list[
            DocumentSearchPairDiagnostics
        ] = []
        self._candidate_geometry_cache: dict[str, tuple[np.ndarray, ...]] = {}
        self._geometry_build_count = 0
        self._geometry_hit_count = 0

    def reset_scene(self, seed: int) -> None:
        super().reset_scene(seed)
        self._suspicious_generator = torch.Generator(
            device=self.device
        ).manual_seed(int(seed) ^ 0x5A5C)
        # v4测量噪声与v1背景弱峰分离，保证旧观测随机序列逐项不变。
        self._measurement_generator = torch.Generator(
            device=self.device
        ).manual_seed(int(seed) ^ 0x4D34)
        self.completed_group_count = 0
        self._last_group_diagnostics.clear()
        self._candidate_geometry_cache.clear()
        self._geometry_build_count = 0
        self._geometry_hit_count = 0

    def static_geometry_cache_stats(self) -> dict[str, int]:
        """返回场景内候选站几何缓存统计，供性能核验使用。"""
        return {
            "build_count": self._geometry_build_count,
            "hit_count": self._geometry_hit_count,
        }

    def last_group_diagnostics(
        self,
    ) -> tuple[DocumentSearchPairDiagnostics, ...]:
        """返回最近一组的特权诊断；该信息不得进入 Actor 观测。"""
        if not self.collect_diagnostics:
            raise RuntimeError("构造物理反馈时必须显式开启 collect_diagnostics")
        return tuple(self._last_group_diagnostics)

    def measure_group(
        self,
        target_ids: np.ndarray,
        target_positions_m: np.ndarray,
        target_velocities_mps: np.ndarray,
        base_station_positions_m: np.ndarray,
        responsible_base_stations: np.ndarray,
        detection_candidate_mask: np.ndarray,
        detection_mode: str,
        actions: np.ndarray,
        cycle_index: int,
    ) -> DocumentGroupFeedback:
        """分别计算8个子时隙，同时只推进一次场景相位状态。"""
        if (
            self._model is None
            or self._wiener_process is None
            or self._detection_generator is None
        ):
            raise RuntimeError("物理反馈模型必须先调用 reset_scene()")
        expected = (
            self.config.num_base_stations,
            self.config.beams_per_group,
        )
        action_array = np.asarray(actions, dtype=np.int64)
        if action_array.shape != expected:
            raise ValueError(f"分组动作必须具有形状 {expected}")
        if cycle_index != self._cycle_index:
            self._cycle_index = int(cycle_index)
            self._detected_target_ids.clear()

        output_shape = (
            self.config.beams_per_group,
            self.config.num_base_stations,
        )
        new_detection_count = np.zeros(output_shape, dtype=np.float32)
        detection_count = np.zeros(output_shape, dtype=np.float32)
        mean_sinr_db = np.zeros(output_shape, dtype=np.float32)
        max_sinr_db = np.zeros(output_shape, dtype=np.float32)
        iot_db = np.zeros(output_shape, dtype=np.float32)
        inter_bs_pd_loss_tail = np.zeros(output_shape, dtype=np.float32)
        inter_bs_sinr_loss_tail_db = np.zeros(output_shape, dtype=np.float32)
        other_target_sinr_loss_tail_db = np.zeros(
            output_shape, dtype=np.float32
        )
        combined_interference_sinr_loss_tail_db = np.zeros(
            output_shape, dtype=np.float32
        )
        suspicious_signal_score = np.zeros(output_shape, dtype=np.float32)
        measurement_shape = output_shape + (
            self.config.suspicious_measurement_top_k,
        )
        measurement_range_bin = np.zeros(measurement_shape, dtype=np.int32)
        measurement_doppler_bin = np.zeros(measurement_shape, dtype=np.int32)
        measurement_score = np.zeros(measurement_shape, dtype=np.float32)
        measurement_valid = np.zeros(measurement_shape, dtype=bool)
        detected_in_group: set[int] = set()
        self._last_group_diagnostics.clear()

        # 8个波束在每个625 us PRT内分时发射，并共同跨越32个PRT。
        # 因此它们共享同一个20 ms维纳相位区间，而不是推进8个环境时隙。
        wiener_slot = self._wiener_process.advance_slot()
        for subslot in range(self.config.beams_per_group):
            row_actions = action_array[:, subslot]
            active = row_actions >= 0
            if not np.any(active):
                continue
            if not np.all(active):
                raise ValueError("同一子时隙必须19站同时发射或全部静默")
            summary, detected_ids, diagnostics = self._measure_subslot(
                target_ids=target_ids,
                target_positions_m=target_positions_m,
                target_velocities_mps=target_velocities_mps,
                base_station_positions_m=base_station_positions_m,
                responsible_base_stations=responsible_base_stations,
                detection_candidate_mask=detection_candidate_mask,
                detection_mode=detection_mode,
                actions=row_actions,
                wiener_slot=wiener_slot,
            )
            new_detection_count[subslot] = summary["new"]
            detection_count[subslot] = summary["detected"]
            mean_sinr_db[subslot] = summary["mean_sinr_db"]
            max_sinr_db[subslot] = summary["max_sinr_db"]
            iot_db[subslot] = summary["iot_db"]
            inter_bs_pd_loss_tail[subslot] = summary[
                "inter_bs_pd_loss_tail"
            ]
            inter_bs_sinr_loss_tail_db[subslot] = summary[
                "inter_bs_sinr_loss_tail_db"
            ]
            other_target_sinr_loss_tail_db[subslot] = summary[
                "other_target_sinr_loss_tail_db"
            ]
            combined_interference_sinr_loss_tail_db[subslot] = summary[
                "combined_interference_sinr_loss_tail_db"
            ]
            suspicious_signal_score[subslot] = summary[
                "suspicious_signal_score"
            ]
            if self.config.suspicious_measurement_observation_enabled:
                measurements = summary["suspicious_measurements"]
                measurement_range_bin[subslot] = measurements.range_bin
                measurement_doppler_bin[subslot] = measurements.doppler_bin
                measurement_score[subslot] = measurements.score
                measurement_valid[subslot] = measurements.valid
            detected_in_group.update(detected_ids)
            if diagnostics is not None:
                self._last_group_diagnostics.append(diagnostics)

        self.completed_group_count += 1
        return DocumentGroupFeedback(
            new_detection_count=new_detection_count,
            detection_count=detection_count,
            mean_measured_sinr_db=mean_sinr_db,
            max_measured_sinr_db=max_sinr_db,
            iot_db=iot_db,
            detected_target_ids=np.asarray(
                sorted(detected_in_group), dtype=np.int64
            ),
            inter_bs_pd_loss_tail=inter_bs_pd_loss_tail,
            inter_bs_sinr_loss_tail_db=inter_bs_sinr_loss_tail_db,
            other_target_sinr_loss_tail_db=(
                other_target_sinr_loss_tail_db
            ),
            combined_interference_sinr_loss_tail_db=(
                combined_interference_sinr_loss_tail_db
            ),
            suspicious_signal_score=(
                suspicious_signal_score
                if self.config.suspicious_observation_enabled
                else None
            ),
            suspicious_measurements=(
                SuspiciousMeasurementBatch(
                    range_bin=measurement_range_bin,
                    doppler_bin=measurement_doppler_bin,
                    score=measurement_score,
                    valid=measurement_valid,
                )
                if self.config.suspicious_measurement_observation_enabled
                else None
            ),
        )

    def _background_suspicious_measurements(
        self,
        station_count: int,
    ) -> SuspiciousMeasurementBatch:
        """用独立随机流生成量化噪声假峰，并按站保留Top-K。"""
        if self._measurement_generator is None:
            raise RuntimeError("距离—多普勒可疑测量随机流尚未初始化")
        cell_count = self.config.suspicious_background_cell_count
        noise_i = torch.randn(
            (station_count, cell_count),
            dtype=torch.float32,
            device=self.device,
            generator=self._measurement_generator,
        )
        noise_q = torch.randn(
            (station_count, cell_count),
            dtype=torch.float32,
            device=self.device,
            generator=self._measurement_generator,
        )
        scores = normalized_weak_cell_score(
            noise_i.square() + noise_q.square(),
            suspicious_threshold=float(self.suspicious_detector.threshold),
            detection_threshold=float(self.detector.threshold),
        )
        range_resolution_m = (
            self.config.speed_of_light_mps / (2.0 * self.config.bandwidth_hz)
        )
        minimum_range_bin = max(
            0, int(np.floor(self.config.detection_range_min_m / range_resolution_m))
        )
        maximum_range_bin = max(
            minimum_range_bin + 1,
            int(np.ceil(self.config.detection_range_max_m / range_resolution_m)) + 1,
        )
        range_bins = torch.randint(
            minimum_range_bin,
            maximum_range_bin,
            (station_count, cell_count),
            dtype=torch.int64,
            device=self.device,
            generator=self._measurement_generator,
        )
        doppler_bins = torch.randint(
            0,
            self.config.coherent_pulses,
            (station_count, cell_count),
            dtype=torch.int64,
            device=self.device,
            generator=self._measurement_generator,
        )
        keep = min(self.config.suspicious_measurement_top_k, cell_count)
        top_scores, top_indices = torch.topk(scores, k=keep, dim=1)
        selected_range = torch.gather(range_bins, 1, top_indices)
        selected_doppler = torch.gather(doppler_bins, 1, top_indices)
        output_shape = (station_count, self.config.suspicious_measurement_top_k)
        output_range = np.zeros(output_shape, dtype=np.int32)
        output_doppler = np.zeros(output_shape, dtype=np.int32)
        output_score = np.zeros(output_shape, dtype=np.float32)
        output_valid = np.zeros(output_shape, dtype=bool)
        output_range[:, :keep] = selected_range.detach().cpu().numpy()
        output_doppler[:, :keep] = selected_doppler.detach().cpu().numpy()
        output_score[:, :keep] = top_scores.detach().cpu().numpy()
        output_valid[:, :keep] = output_score[:, :keep] > 0.0
        return SuspiciousMeasurementBatch(
            range_bin=output_range,
            doppler_bin=output_doppler,
            score=output_score,
            valid=output_valid,
        )

    def _quantized_target_measurement_bins(
        self,
        target_positions_m: np.ndarray,
        target_velocities_mps: np.ndarray,
        base_station_positions_m: np.ndarray,
        station_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """把理论单基地单元加入独立测量噪声后量化，禁止返回连续真值。"""
        if self._measurement_generator is None:
            raise RuntimeError("距离—多普勒可疑测量随机流尚未初始化")
        stations = np.asarray(station_ids, dtype=np.int64)
        displacement = np.asarray(target_positions_m) - np.asarray(
            base_station_positions_m
        )[stations]
        ranges = np.linalg.norm(displacement, axis=1)
        unit_direction = displacement / np.maximum(ranges[:, None], 1.0e-12)
        radial_velocity = np.sum(
            np.asarray(target_velocities_mps) * unit_direction,
            axis=1,
        )
        wavelength = (
            self.config.speed_of_light_mps / self.config.carrier_frequency_hz
        )
        doppler_hz = 2.0 * radial_velocity / wavelength
        range_resolution_m = (
            self.config.speed_of_light_mps / (2.0 * self.config.bandwidth_hz)
        )
        doppler_resolution_hz = 1.0 / (
            self.config.coherent_pulses
            * self.config.pulse_repetition_interval_s
        )
        count = len(stations)
        range_noise = torch.randn(
            count,
            dtype=torch.float32,
            device=self.device,
            generator=self._measurement_generator,
        ).detach().cpu().numpy()
        doppler_noise = torch.randn(
            count,
            dtype=torch.float32,
            device=self.device,
            generator=self._measurement_generator,
        ).detach().cpu().numpy()
        range_bins = np.rint(
            ranges / range_resolution_m
            + self.config.suspicious_measurement_range_noise_std_bins
            * range_noise
        ).astype(np.int32)
        doppler_bins = np.rint(
            doppler_hz / doppler_resolution_hz
            + self.config.coherent_pulses / 2.0
            + self.config.suspicious_measurement_doppler_noise_std_bins
            * doppler_noise
        ).astype(np.int64)
        doppler_bins %= self.config.coherent_pulses
        return np.maximum(range_bins, 0), doppler_bins.astype(np.int32)

    def _merge_suspicious_measurements(
        self,
        background: SuspiciousMeasurementBatch,
        station_ids: np.ndarray,
        range_bins: np.ndarray,
        doppler_bins: np.ndarray,
        scores: np.ndarray,
    ) -> SuspiciousMeasurementBatch:
        """按站合并目标弱峰与假峰，只保留分数最高的固定Top-K。"""
        output_range = background.range_bin.copy()
        output_doppler = background.doppler_bin.copy()
        output_score = background.score.copy()
        output_valid = background.valid.copy()
        top_k = self.config.suspicious_measurement_top_k
        for station in range(len(output_range)):
            target_mask = (station_ids == station) & (scores > 0.0)
            candidate_range = np.concatenate(
                (output_range[station][output_valid[station]], range_bins[target_mask])
            )
            candidate_doppler = np.concatenate(
                (
                    output_doppler[station][output_valid[station]],
                    doppler_bins[target_mask],
                )
            )
            candidate_score = np.concatenate(
                (output_score[station][output_valid[station]], scores[target_mask])
            )
            order = np.argsort(-candidate_score, kind="stable")[:top_k]
            keep = len(order)
            output_range[station].fill(0)
            output_doppler[station].fill(0)
            output_score[station].fill(0.0)
            output_valid[station].fill(False)
            output_range[station, :keep] = candidate_range[order]
            output_doppler[station, :keep] = candidate_doppler[order]
            output_score[station, :keep] = candidate_score[order]
            output_valid[station, :keep] = True
        return SuspiciousMeasurementBatch(
            range_bin=output_range,
            doppler_bin=output_doppler,
            score=output_score,
            valid=output_valid,
        )

    def _background_suspicious_scores(self, station_count: int) -> np.ndarray:
        """采样噪声背景弱峰；使用独立随机流，绝不改变正式检测序列。"""
        if not self.config.suspicious_observation_enabled:
            return np.zeros(station_count, dtype=np.float32)
        if self._suspicious_generator is None:
            raise RuntimeError("可疑信号观测随机流尚未初始化")
        draws = torch.rand(
            (station_count, self.config.suspicious_background_cell_count),
            dtype=torch.float32,
            device=self.device,
            generator=self._suspicious_generator,
        )
        lower = float(self.config.false_alarm_probability)
        upper = float(self.config.suspicious_false_alarm_probability)
        scores = torch.where(
            (draws >= lower) & (draws < upper),
            (upper - draws) / (upper - lower),
            torch.zeros_like(draws),
        )
        return scores.max(dim=1).values.detach().cpu().numpy()

    def _candidate_geometry(
        self,
        target_positions_m: np.ndarray,
        base_station_positions_m: np.ndarray,
        responsible_base_stations: np.ndarray,
        detection_candidate_mask: np.ndarray,
        detection_mode: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """生成候选站距离排序；静态目标在场景内复用该几何。"""
        station_count = len(base_station_positions_m)
        responsible = np.asarray(responsible_base_stations, dtype=np.int64)
        cache_enabled = (
            self.cache_static_geometry and self.config.static_target_positions
        )
        if cache_enabled and detection_mode in self._candidate_geometry_cache:
            self._geometry_hit_count += 1
            return self._candidate_geometry_cache[detection_mode]

        if detection_mode == "unique-responsibility":
            candidates = np.zeros(
                (len(responsible), station_count), dtype=bool
            )
            valid_responsibility = responsible >= 0
            candidates[
                np.flatnonzero(valid_responsibility),
                responsible[valid_responsibility],
            ] = True
        elif detection_mode == "multi-station-fusion":
            candidates = np.asarray(detection_candidate_mask, dtype=bool)
            if candidates.shape != (len(responsible), station_count):
                raise ValueError("候选站掩码尺寸与目标数、基站数不一致")
        else:
            raise ValueError(f"不支持的检测模式: {detection_mode}")

        valid = np.any(candidates, axis=1)
        valid_candidates = candidates[valid]
        if np.any(valid):
            valid_positions = np.asarray(target_positions_m)[valid]
            displacement = (
                valid_positions[:, None, :]
                - np.asarray(base_station_positions_m)[None, :, :]
            )
            distances = np.linalg.norm(displacement, axis=2)
            ranked_stations = np.argsort(
                np.where(valid_candidates, distances, np.inf), axis=1
            )
        else:
            ranked_stations = np.empty((0, station_count), dtype=np.int64)
        candidate_counts = valid_candidates.sum(axis=1)
        geometry = (
            valid,
            valid_candidates,
            ranked_stations,
            candidate_counts,
        )
        self._geometry_build_count += 1
        if cache_enabled:
            self._candidate_geometry_cache[detection_mode] = geometry
        return geometry

    def _measure_subslot(
        self,
        target_ids: np.ndarray,
        target_positions_m: np.ndarray,
        target_velocities_mps: np.ndarray,
        base_station_positions_m: np.ndarray,
        responsible_base_stations: np.ndarray,
        detection_candidate_mask: np.ndarray,
        detection_mode: str,
        actions: np.ndarray,
        wiener_slot: WienerSlotPhase,
    ) -> tuple[
        dict[str, np.ndarray],
        set[int],
        DocumentSearchPairDiagnostics | None,
    ]:
        station_count = len(base_station_positions_m)
        summary = {
            "new": np.zeros(station_count, dtype=np.float32),
            "detected": np.zeros(station_count, dtype=np.float32),
            "mean_sinr_db": np.zeros(station_count, dtype=np.float32),
            "max_sinr_db": np.zeros(station_count, dtype=np.float32),
            "iot_db": np.zeros(station_count, dtype=np.float32),
            "inter_bs_pd_loss_tail": np.zeros(
                station_count, dtype=np.float32
            ),
            "inter_bs_sinr_loss_tail_db": np.zeros(
                station_count, dtype=np.float32
            ),
            "other_target_sinr_loss_tail_db": np.zeros(
                station_count, dtype=np.float32
            ),
            "combined_interference_sinr_loss_tail_db": np.zeros(
                station_count, dtype=np.float32
            ),
            "suspicious_signal_score": self._background_suspicious_scores(
                station_count
            ),
            "suspicious_measurements": (
                self._background_suspicious_measurements(station_count)
                if self.config.suspicious_measurement_observation_enabled
                else None
            ),
        }
        (
            valid,
            valid_candidates,
            ranked_stations,
            candidate_counts,
        ) = self._candidate_geometry(
            target_positions_m=target_positions_m,
            base_station_positions_m=base_station_positions_m,
            responsible_base_stations=responsible_base_stations,
            detection_candidate_mask=detection_candidate_mask,
            detection_mode=detection_mode,
        )
        if not np.any(valid):
            self._last_evaluation_record = PrivilegedScanEvaluation(
                target_ids=np.empty(0, dtype=np.int64),
                responsible_base_stations=np.empty(0, dtype=np.int64),
                sinr_db=np.empty(0, dtype=np.float32),
                detected=np.empty(0, dtype=bool),
                iot_db=np.empty(0, dtype=np.float32),
            )
            return summary, set(), None

        valid_ids = np.asarray(target_ids, dtype=np.int64)[valid]
        valid_positions = np.asarray(target_positions_m)[valid]
        valid_velocities = np.asarray(target_velocities_mps)[valid]
        max_candidate_count = int(candidate_counts.max())

        pair_ids = []
        pair_stations = []
        pair_sinr_db = []
        pair_iot_db = []
        pair_detections = []
        pair_pd_losses = []
        pair_inter_bs_loss_db = []
        pair_other_target_loss_db = []
        pair_combined_interference_loss_db = []
        pair_suspicious_scores = []
        pair_measurement_scores = []
        pair_gpu_results = []
        pair_probabilities = []
        pair_selected_beams = []
        pair_strongest_beams = []
        pair_selected_gain_db = []
        pair_strongest_gain_db = []
        pair_power_components = {
            "signal_power_w": [],
            "self_interference_power_w": [],
            "direct_interference_power_w": [],
            "bistatic_interference_power_w": [],
            "phase_noise_interference_power_w": [],
            "thermal_noise_power_w": [],
        }
        candidate_result = None
        if self.batch_candidate_stations:
            candidate_result = self._model.evaluate_candidate_matrix(
                target_positions_m=valid_positions,
                target_velocities_mps=valid_velocities,
                base_station_positions_m=base_station_positions_m,
                candidate_mask=valid_candidates,
                actions=actions,
                wiener_slot=wiener_slot,
            )
        for rank in range(max_candidate_count):
            has_rank = candidate_counts > rank
            assigned = ranked_stations[:, rank].copy()
            assigned[~has_rank] = ranked_stations[~has_rank, 0]
            if candidate_result is not None:
                pair_rows = torch.as_tensor(
                    np.flatnonzero(has_rank),
                    dtype=torch.int64,
                    device=candidate_result.sinr_linear.device,
                )
                pair_receivers = torch.as_tensor(
                    assigned[has_rank],
                    dtype=torch.int64,
                    device=candidate_result.sinr_linear.device,
                )
                rank_sinr = candidate_result.sinr_linear[
                    pair_rows, pair_receivers
                ]
                rank_iot_db_tensor = candidate_result.iot_db[
                    pair_rows, pair_receivers
                ]
            else:
                result = self._model.evaluate(
                    target_positions_m=valid_positions,
                    target_velocities_mps=valid_velocities,
                    base_station_positions_m=base_station_positions_m,
                    responsible_base_stations=assigned,
                    actions=actions,
                    wiener_slot=wiener_slot,
                )
                rank_mask = torch.as_tensor(
                    has_rank,
                    dtype=torch.bool,
                    device=result.sinr_linear.device,
                )
                rank_sinr = result.sinr_linear[rank_mask]
                rank_iot_db_tensor = result.iot_db[rank_mask]
            rank_probability = self.detector.detection_probability(rank_sinr)

            def selected_component(name: str) -> torch.Tensor:
                component = getattr(
                    candidate_result if candidate_result is not None else result,
                    name,
                )
                return (
                    component[pair_rows, pair_receivers]
                    if candidate_result is not None
                    else component[rank_mask]
                )

            rank_interference_losses = interference_sinr_loss_db(
                self_interference_power_w=selected_component(
                    "self_interference_power_w"
                ),
                direct_interference_power_w=selected_component(
                    "direct_interference_power_w"
                ),
                bistatic_interference_power_w=selected_component(
                    "bistatic_interference_power_w"
                ),
                phase_noise_interference_power_w=selected_component(
                    "phase_noise_interference_power_w"
                ),
                thermal_noise_power_w=selected_component(
                    "thermal_noise_power_w"
                ),
            )
            if self.config.interference_penalty_weight > 0.0:
                denominator_without_inter_bs = (
                    selected_component("self_interference_power_w")
                    + selected_component("phase_noise_interference_power_w")
                    + selected_component("thermal_noise_power_w")
                )
                no_inter_bs_sinr = selected_component("signal_power_w") / (
                    torch.clamp(denominator_without_inter_bs, min=1e-30)
                )
                no_inter_bs_probability = self.detector.detection_probability(
                    no_inter_bs_sinr
                )
                rank_pd_loss = torch.clamp(
                    no_inter_bs_probability - rank_probability,
                    min=0.0,
                    max=1.0,
                )
            random_draw = torch.rand(
                rank_probability.shape,
                dtype=rank_probability.dtype,
                device=rank_probability.device,
                generator=self._detection_generator,
            )
            rank_detected_tensor = random_draw < rank_probability
            if self.config.suspicious_observation_enabled:
                candidate_probability = (
                    self.suspicious_detector.detection_probability(rank_sinr)
                )
                probability_span = torch.clamp(
                    candidate_probability - rank_probability,
                    min=1e-12,
                )
                rank_suspicious_score = torch.where(
                    (~rank_detected_tensor) & (random_draw < candidate_probability),
                    (candidate_probability - random_draw) / probability_span,
                    torch.zeros_like(rank_probability),
                ).clamp(0.0, 1.0)
            if self.config.suspicious_measurement_observation_enabled:
                measurement_i = torch.randn(
                    rank_sinr.shape,
                    dtype=rank_sinr.dtype,
                    device=rank_sinr.device,
                    generator=self._measurement_generator,
                )
                measurement_q = torch.randn(
                    rank_sinr.shape,
                    dtype=rank_sinr.dtype,
                    device=rank_sinr.device,
                    generator=self._measurement_generator,
                )
                cell_energy = (
                    torch.sqrt(2.0 * torch.clamp(rank_sinr, min=0.0))
                    + measurement_i
                ).square() + measurement_q.square()
                rank_measurement_score = normalized_weak_cell_score(
                    cell_energy,
                    suspicious_threshold=float(self.suspicious_detector.threshold),
                    detection_threshold=float(self.detector.threshold),
                )
                rank_measurement_score = torch.where(
                    rank_detected_tensor,
                    torch.zeros_like(rank_measurement_score),
                    rank_measurement_score,
                )
            rank_sinr_db_tensor = (
                10.0
                * torch.log10(torch.clamp(rank_sinr, min=1e-20))
            )
            pair_ids.append(valid_ids[has_rank])
            pair_stations.append(assigned[has_rank])
            if self.defer_result_transfer:
                # 训练路径把一个子时隙的结果合并后一次传回，避免每层候选站同步。
                packed_columns = [
                    rank_sinr_db_tensor,
                    rank_iot_db_tensor,
                    rank_detected_tensor.to(rank_sinr_db_tensor.dtype),
                    rank_interference_losses["inter_bs"],
                    rank_interference_losses["other_target"],
                    rank_interference_losses["combined"],
                ]
                if self.config.interference_penalty_weight > 0.0:
                    packed_columns.append(rank_pd_loss)
                if self.config.suspicious_observation_enabled:
                    packed_columns.append(rank_suspicious_score)
                if self.config.suspicious_measurement_observation_enabled:
                    packed_columns.append(rank_measurement_score)
                pair_gpu_results.append(
                    torch.stack(packed_columns, dim=1)
                )
            else:
                pair_sinr_db.append(
                    rank_sinr_db_tensor.detach().cpu().numpy()
                )
                pair_iot_db.append(
                    rank_iot_db_tensor.detach().cpu().numpy()
                )
                pair_detections.append(
                    rank_detected_tensor.detach().cpu().numpy()
                )
                pair_inter_bs_loss_db.append(
                    rank_interference_losses["inter_bs"].detach().cpu().numpy()
                )
                pair_other_target_loss_db.append(
                    rank_interference_losses["other_target"]
                    .detach()
                    .cpu()
                    .numpy()
                )
                pair_combined_interference_loss_db.append(
                    rank_interference_losses["combined"]
                    .detach()
                    .cpu()
                    .numpy()
                )
                if self.config.interference_penalty_weight > 0.0:
                    pair_pd_losses.append(
                        rank_pd_loss.detach().cpu().numpy()
                    )
                if self.config.suspicious_observation_enabled:
                    pair_suspicious_scores.append(
                        rank_suspicious_score.detach().cpu().numpy()
                    )
                if self.config.suspicious_measurement_observation_enabled:
                    pair_measurement_scores.append(
                        rank_measurement_score.detach().cpu().numpy()
                    )
            if self.collect_diagnostics:
                if self.collect_beam_gain_diagnostics:
                    selected, strongest, gain_db, strongest_gain_db = (
                        self._beam_gain_diagnostics(
                            target_positions_m=valid_positions[has_rank],
                            base_station_positions_m=base_station_positions_m,
                            station_ids=assigned[has_rank],
                            actions=actions,
                        )
                    )
                else:
                    selected = np.asarray(actions, dtype=np.int64)[
                        assigned[has_rank]
                    ]
                    strongest = np.full(len(selected), -1, dtype=np.int64)
                    gain_db = np.full(len(selected), np.nan, dtype=np.float32)
                    strongest_gain_db = np.full(
                        len(selected), np.nan, dtype=np.float32
                    )
                pair_probabilities.append(
                    rank_probability.detach().cpu().numpy()
                )
                pair_selected_beams.append(selected)
                pair_strongest_beams.append(strongest)
                pair_selected_gain_db.append(gain_db)
                pair_strongest_gain_db.append(strongest_gain_db)
                for name in pair_power_components:
                    if candidate_result is not None:
                        component = getattr(candidate_result, name)[
                            pair_rows, pair_receivers
                        ]
                    else:
                        component = getattr(result, name)[rank_mask]
                    pair_power_components[name].append(
                        component.detach().cpu().numpy()
                    )

        evaluated_ids = np.concatenate(pair_ids)
        evaluated_stations = np.concatenate(pair_stations)
        if self.defer_result_transfer:
            packed_results = (
                torch.cat(pair_gpu_results, dim=0).detach().cpu().numpy()
            )
            sinr_db = packed_results[:, 0]
            result_iot_db = packed_results[:, 1]
            detections = packed_results[:, 2].astype(bool)
            next_column = 3
            inter_bs_loss_db = packed_results[:, next_column]
            other_target_loss_db = packed_results[:, next_column + 1]
            combined_interference_loss_db = packed_results[:, next_column + 2]
            next_column += 3
            if self.config.interference_penalty_weight > 0.0:
                pd_losses = packed_results[:, next_column]
                next_column += 1
            if self.config.suspicious_observation_enabled:
                suspicious_scores = packed_results[:, next_column]
                next_column += 1
            if self.config.suspicious_measurement_observation_enabled:
                measurement_scores = packed_results[:, next_column]
        else:
            sinr_db = np.concatenate(pair_sinr_db)
            result_iot_db = np.concatenate(pair_iot_db)
            detections = np.concatenate(pair_detections).astype(bool)
            inter_bs_loss_db = np.concatenate(pair_inter_bs_loss_db)
            other_target_loss_db = np.concatenate(pair_other_target_loss_db)
            combined_interference_loss_db = np.concatenate(
                pair_combined_interference_loss_db
            )
            if self.config.interference_penalty_weight > 0.0:
                pd_losses = np.concatenate(pair_pd_losses)
            if self.config.suspicious_observation_enabled:
                suspicious_scores = np.concatenate(pair_suspicious_scores)
            if self.config.suspicious_measurement_observation_enabled:
                measurement_scores = np.concatenate(pair_measurement_scores)
        self._last_evaluation_record = PrivilegedScanEvaluation(
            target_ids=evaluated_ids.copy(),
            responsible_base_stations=evaluated_stations.copy(),
            sinr_db=sinr_db.astype(np.float32, copy=True),
            detected=detections.astype(bool, copy=True),
            iot_db=result_iot_db.astype(np.float32, copy=True),
        )

        if self.config.suspicious_measurement_observation_enabled:
            id_to_index = {
                int(target_id): index
                for index, target_id in enumerate(np.asarray(target_ids))
            }
            evaluated_indices = np.asarray(
                [id_to_index[int(target_id)] for target_id in evaluated_ids],
                dtype=np.int64,
            )
            range_bins, doppler_bins = self._quantized_target_measurement_bins(
                target_positions_m=np.asarray(target_positions_m)[evaluated_indices],
                target_velocities_mps=np.asarray(target_velocities_mps)[
                    evaluated_indices
                ],
                base_station_positions_m=base_station_positions_m,
                station_ids=evaluated_stations,
            )
            summary["suspicious_measurements"] = self._merge_suspicious_measurements(
                background=summary["suspicious_measurements"],
                station_ids=evaluated_stations,
                range_bins=range_bins,
                doppler_bins=doppler_bins,
                scores=np.asarray(measurement_scores, dtype=np.float32),
            )

        detected_ids = evaluated_ids[detections]
        detecting_stations = evaluated_stations[detections]
        credits, _ = allocate_fused_new_detection_credit(
            detected_target_ids=detected_ids,
            detecting_stations=detecting_stations,
            previously_detected=self._detected_target_ids,
            station_count=station_count,
        )
        summary["new"] = credits
        for station in range(station_count):
            evaluated_here = evaluated_stations == station
            if np.any(evaluated_here):
                summary["iot_db"][station] = float(
                    np.mean(result_iot_db[evaluated_here])
                )

                def tail_mean(values: np.ndarray) -> float:
                    station_values = values[evaluated_here]
                    tail_count = max(
                        1,
                        int(
                            np.ceil(
                                self.config.interference_tail_fraction
                                * len(station_values)
                            )
                        ),
                    )
                    tail_start = len(station_values) - tail_count
                    return float(
                        np.mean(
                            np.partition(station_values, tail_start)[
                                tail_start:
                            ]
                        )
                    )

                summary["inter_bs_sinr_loss_tail_db"][station] = tail_mean(
                    inter_bs_loss_db
                )
                summary["other_target_sinr_loss_tail_db"][station] = tail_mean(
                    other_target_loss_db
                )
                summary[
                    "combined_interference_sinr_loss_tail_db"
                ][station] = tail_mean(combined_interference_loss_db)
                if self.config.interference_penalty_weight > 0.0:
                    summary["inter_bs_pd_loss_tail"][station] = float(
                        tail_mean(pd_losses)
                    )
                if self.config.suspicious_observation_enabled:
                    summary["suspicious_signal_score"][station] = max(
                        float(summary["suspicious_signal_score"][station]),
                        float(np.max(suspicious_scores[evaluated_here])),
                    )
            detected_here = evaluated_here & detections
            summary["detected"][station] = float(
                np.count_nonzero(detected_here)
            )
            if not np.any(detected_here):
                continue
            summary["mean_sinr_db"][station] = float(
                np.mean(sinr_db[detected_here])
            )
            summary["max_sinr_db"][station] = float(
                np.max(sinr_db[detected_here])
            )
        detected_ids_in_subslot = {int(value) for value in detected_ids}
        self._detected_target_ids.update(detected_ids_in_subslot)
        diagnostics = None
        if self.collect_diagnostics:
            diagnostics = DocumentSearchPairDiagnostics(
                target_ids=evaluated_ids.copy(),
                station_ids=evaluated_stations.copy(),
                selected_beam=np.concatenate(pair_selected_beams),
                strongest_beam=np.concatenate(pair_strongest_beams),
                selected_gain_db=np.concatenate(pair_selected_gain_db),
                strongest_gain_db=np.concatenate(pair_strongest_gain_db),
                signal_power_w=np.concatenate(
                    pair_power_components["signal_power_w"]
                ),
                self_interference_power_w=np.concatenate(
                    pair_power_components["self_interference_power_w"]
                ),
                direct_interference_power_w=np.concatenate(
                    pair_power_components["direct_interference_power_w"]
                ),
                bistatic_interference_power_w=np.concatenate(
                    pair_power_components["bistatic_interference_power_w"]
                ),
                phase_noise_interference_power_w=np.concatenate(
                    pair_power_components["phase_noise_interference_power_w"]
                ),
                thermal_noise_power_w=np.concatenate(
                    pair_power_components["thermal_noise_power_w"]
                ),
                sinr_db=sinr_db.astype(np.float32, copy=True),
                detection_probability=np.concatenate(pair_probabilities),
                detected=detections.copy(),
            )
        return summary, detected_ids_in_subslot, diagnostics

    def _beam_gain_diagnostics(
        self,
        target_positions_m: np.ndarray,
        base_station_positions_m: np.ndarray,
        station_ids: np.ndarray,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """计算实际硬件样本下的所选波束增益和最强波束。"""
        if self._model is None:
            raise RuntimeError("物理反馈模型尚未初始化")
        stations = torch.as_tensor(
            station_ids,
            dtype=torch.int64,
            device=self.device,
        )
        positions = torch.as_tensor(
            target_positions_m,
            dtype=torch.float32,
            device=self.device,
        )
        base_stations = torch.as_tensor(
            base_station_positions_m,
            dtype=torch.float32,
            device=self.device,
        )
        displacement = positions - base_stations[stations]
        phi, theta = self._model._local_angles(displacement)
        tx_response = self._model.pattern.transmit_field_response(
            phi,
            theta,
            stations,
            self._model.hardware,
        )
        rx_response = self._model.pattern.receive_field_response(
            phi,
            theta,
            stations,
            self._model.hardware,
        )
        monostatic_power_gain = torch.abs(tx_response * rx_response) ** 2
        selected = torch.as_tensor(
            np.asarray(actions, dtype=np.int64)[station_ids],
            dtype=torch.int64,
            device=self.device,
        )
        row = torch.arange(len(stations), device=self.device)
        selected_gain = monostatic_power_gain[row, selected]
        strongest_gain = torch.max(monostatic_power_gain, dim=1).values
        return (
            selected.detach().cpu().numpy(),
            torch.argmax(monostatic_power_gain, dim=1).detach().cpu().numpy(),
            (
                10.0
                * torch.log10(torch.clamp(selected_gain, min=1e-30))
            ).detach().cpu().numpy(),
            (
                10.0
                * torch.log10(torch.clamp(strongest_gain, min=1e-30))
            ).detach().cpu().numpy(),
        )


class DocumentSearchSmokeFeedback:
    """用于快速验证训练链路的确定性波束命中反馈，不代表物理结果。"""

    def __init__(self, config: DocumentSearchConfig) -> None:
        self.config = config
        self._codebook = DFTBeamCodebook(config, device="cpu")
        self._cycle_index = -1
        self._detected_target_ids: set[int] = set()
        self.completed_group_count = 0

    def reset_scene(self, seed: int) -> None:
        del seed
        self._cycle_index = -1
        self._detected_target_ids.clear()
        self.completed_group_count = 0

    def measure_group(
        self,
        target_ids: np.ndarray,
        target_positions_m: np.ndarray,
        target_velocities_mps: np.ndarray,
        base_station_positions_m: np.ndarray,
        responsible_base_stations: np.ndarray,
        detection_candidate_mask: np.ndarray,
        detection_mode: str,
        actions: np.ndarray,
        cycle_index: int,
    ) -> DocumentGroupFeedback:
        del target_velocities_mps
        if cycle_index != self._cycle_index:
            self._cycle_index = int(cycle_index)
            self._detected_target_ids.clear()
        shape = (
            self.config.beams_per_group,
            self.config.num_base_stations,
        )
        new_count = np.zeros(shape, dtype=np.float32)
        detection_count = np.zeros(shape, dtype=np.float32)
        mean_sinr = np.zeros(shape, dtype=np.float32)
        max_sinr = np.zeros(shape, dtype=np.float32)
        iot = np.zeros(shape, dtype=np.float32)
        detected_in_group: set[int] = set()
        responsible = np.asarray(responsible_base_stations, dtype=np.int64)
        if detection_mode == "unique-responsibility":
            candidates = np.zeros(
                (len(responsible), self.config.num_base_stations),
                dtype=bool,
            )
            valid = responsible >= 0
            candidates[np.flatnonzero(valid), responsible[valid]] = True
        elif detection_mode == "multi-station-fusion":
            candidates = np.asarray(detection_candidate_mask, dtype=bool)
            expected_candidates = (
                len(responsible),
                self.config.num_base_stations,
            )
            if candidates.shape != expected_candidates:
                raise ValueError(
                    f"候选站掩码必须具有形状 {expected_candidates}"
                )
        else:
            raise ValueError(f"不支持的检测模式: {detection_mode}")
        pair_targets, pair_stations = np.nonzero(candidates)
        if len(pair_targets):
            all_ids = np.asarray(target_ids, dtype=np.int64)
            beams = self._strongest_beams(
                np.asarray(target_positions_m)[pair_targets],
                np.asarray(base_station_positions_m),
                pair_stations,
            )
            for subslot in range(self.config.beams_per_group):
                row = np.asarray(actions)[:, subslot]
                detected = row[pair_stations] == beams
                detected_ids = all_ids[pair_targets[detected]]
                detected_stations = pair_stations[detected]
                credits, _ = allocate_fused_new_detection_credit(
                    detected_target_ids=detected_ids,
                    detecting_stations=detected_stations,
                    previously_detected=self._detected_target_ids,
                    station_count=self.config.num_base_stations,
                )
                new_count[subslot] = credits
                for station in range(self.config.num_base_stations):
                    station_detected = detected & (pair_stations == station)
                    ids = all_ids[pair_targets[station_detected]]
                    detection_count[subslot, station] = len(ids)
                    if len(ids):
                        mean_sinr[subslot, station] = 10.0
                        max_sinr[subslot, station] = 10.0
                    detected_in_group.update(int(value) for value in ids)
                    self._detected_target_ids.update(int(value) for value in ids)
        self.completed_group_count += 1
        return DocumentGroupFeedback(
            new_detection_count=new_count,
            detection_count=detection_count,
            mean_measured_sinr_db=mean_sinr,
            max_measured_sinr_db=max_sinr,
            iot_db=iot,
            detected_target_ids=np.asarray(
                sorted(detected_in_group), dtype=np.int64
            ),
        )

    def _strongest_beams(
        self,
        positions: np.ndarray,
        base_stations: np.ndarray,
        responsible: np.ndarray,
    ) -> np.ndarray:
        displacement = positions - base_stations[responsible]
        horizontal_range = np.linalg.norm(displacement[:, :2], axis=1)
        absolute_azimuth = np.arctan2(displacement[:, 1], displacement[:, 0])
        boresight = np.radians(self.config.working_sector_boresight_deg)
        local_azimuth = (absolute_azimuth - boresight + np.pi) % (2 * np.pi) - np.pi
        elevation = np.arctan2(
            displacement[:, 2], np.maximum(horizontal_range, 1e-9)
        )
        phi = np.mod(90.0 + np.degrees(local_azimuth), 360.0)
        theta = 90.0 + np.degrees(elevation)
        with torch.no_grad():
            response = self._codebook.array_field_response(
                torch.as_tensor(phi, dtype=torch.float32),
                torch.as_tensor(theta, dtype=torch.float32),
            )
        return torch.argmax(torch.abs(response) ** 2, dim=1).cpu().numpy()
