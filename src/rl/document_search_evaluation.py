"""文档式 MAPPO 与顺序扫描的同场景配对评价。"""

from dataclasses import dataclass, replace

import numpy as np
import torch

from document_search_baselines import (
    RandomWithoutReplacementDocumentSearchPolicy,
    SequentialDocumentSearchPolicy,
)
from document_search_environment import (
    DocumentSearchConfig,
    DocumentSearchEnvironment,
)
from document_search_mappo import (
    DirectPathIntentRiskModel,
    build_subslot_actor_observations,
)


@dataclass(frozen=True)
class DocumentSearchEvaluation:
    """一个380 ms搜索周期的发现速度指标。"""

    detection_rate: float
    discovery_auc: float
    cumulative_detections: np.ndarray
    raw_detection_count: float
    duplicate_detection_count: float
    full_cycle_redundant_detection_count: float
    inter_bs_pd_loss_tail_mean: float
    inter_bs_pd_loss_tail_max: float
    inter_bs_sinr_loss_tail_db_mean: float
    other_target_sinr_loss_tail_db_mean: float
    combined_interference_sinr_loss_tail_db_mean: float
    inter_bs_interference_avoidance_score: float
    interference_avoidance_score: float
    coverable_target_count: int
    conditional_detection_rate: float
    conditional_discovery_auc: float
    evaluation_cycle_count: int
    cycle_end_cumulative_detections: np.ndarray
    cycle_new_detection_counts: np.ndarray
    cycle_conditional_discovery_auc: np.ndarray


def restore_checkpoint_environment_config(
    saved_environment: dict,
) -> DocumentSearchConfig:
    """从断点完整恢复文档搜索环境，供所有离线评价入口共用。"""
    config = DocumentSearchConfig.fixed_1095_debug(
        bandwidth_hz=saved_environment.get("bandwidth_hz", 200e6),
        inter_cycle_tracking_interval_s=saved_environment.get(
            "inter_cycle_tracking_interval_s", 0.0
        ),
        detection_mode=saved_environment.get(
            "detection_mode", "multi-station-fusion"
        ),
        interference_penalty_weight=saved_environment.get(
            "interference_penalty_weight", 0.0
        ),
        other_target_interference_penalty_weight=saved_environment.get(
            "other_target_interference_penalty_weight", 0.0
        ),
        interference_tail_fraction=saved_environment.get(
            "interference_tail_fraction", 0.05
        ),
        inter_bs_interference_loss_scale_db=saved_environment.get(
            "inter_bs_interference_loss_scale_db", 1.0
        ),
        other_target_interference_loss_scale_db=saved_environment.get(
            "other_target_interference_loss_scale_db", 0.02
        ),
        inter_bs_interference_gain_db=saved_environment.get(
            "inter_bs_interference_gain_db", 0.0
        ),
        suspicious_observation_enabled=saved_environment.get(
            "suspicious_observation_enabled", False
        ),
        suspicious_false_alarm_probability=saved_environment.get(
            "suspicious_false_alarm_probability", 1.0e-3
        ),
        suspicious_background_cell_count=saved_environment.get(
            "suspicious_background_cell_count", 64
        ),
        suspicious_neighbor_observation_enabled=saved_environment.get(
            "suspicious_neighbor_observation_enabled", False
        ),
        suspicious_neighbor_radius=saved_environment.get(
            "suspicious_neighbor_radius", 1
        ),
        suspicious_neighbor_decay=saved_environment.get(
            "suspicious_neighbor_decay", 0.5
        ),
        suspicious_coverage_observation_enabled=saved_environment.get(
            "suspicious_coverage_observation_enabled", False
        ),
        suspicious_coverage_samples_per_axis=saved_environment.get(
            "suspicious_coverage_samples_per_axis", 5
        ),
        suspicious_measurement_observation_enabled=saved_environment.get(
            "suspicious_measurement_observation_enabled", False
        ),
        suspicious_measurement_top_k=saved_environment.get(
            "suspicious_measurement_top_k", 8
        ),
        suspicious_measurement_range_noise_std_bins=saved_environment.get(
            "suspicious_measurement_range_noise_std_bins", 0.5
        ),
        suspicious_measurement_doppler_noise_std_bins=saved_environment.get(
            "suspicious_measurement_doppler_noise_std_bins", 0.5
        ),
        suspicious_measurement_range_association_bins=saved_environment.get(
            "suspicious_measurement_range_association_bins", 1
        ),
        suspicious_measurement_doppler_association_bins=saved_environment.get(
            "suspicious_measurement_doppler_association_bins", 1
        ),
        suspicious_measurement_likelihood_temperature=saved_environment.get(
            "suspicious_measurement_likelihood_temperature", 0.1
        ),
    )
    return replace(
        config,
        static_target_positions=saved_environment.get(
            "static_target_positions", True
        ),
        preserve_moving_targets_outside_surveillance=saved_environment.get(
            "preserve_moving_targets_outside_surveillance", False
        ),
        clear_oracle_tracks_each_cycle=saved_environment.get(
            "clear_oracle_tracks_each_cycle",
            saved_environment.get("static_target_positions", True),
        ),
        smooth_interference_penalty_enabled=saved_environment.get(
            "smooth_interference_penalty_enabled", False
        ),
        shared_subslot_interference_penalty_enabled=saved_environment.get(
            "shared_subslot_interference_penalty_enabled", False
        ),
        shared_subslot_team_weight=saved_environment.get(
            "shared_subslot_team_weight", 1.0
        ),
        inter_bs_smooth_penalty_scale_db=saved_environment.get(
            "inter_bs_smooth_penalty_scale_db", 0.35
        ),
    )


def _coverable_target_ids(
    environment: DocumentSearchEnvironment,
) -> set[int]:
    """返回当前时刻至少被一个站覆盖的原始目标ID。"""
    state = environment.privileged_state()
    target_ids = np.asarray(state["target_ids"], dtype=np.int64)
    coverable = np.any(
        environment.detection_candidate_mask(state["target_positions_m"]),
        axis=1,
    )
    return {int(value) for value in target_ids[coverable]}


def prepare_actor_observations(
    observations: np.ndarray,
    environment: DocumentSearchEnvironment,
    suspicious_observation_mode: str = "measured",
) -> np.ndarray:
    """构造Actor可见观测；置零消融不修改环境保存的真实测量反馈。"""
    if suspicious_observation_mode == "measured":
        return observations
    if suspicious_observation_mode != "zero":
        raise ValueError("可疑信号观测模式必须是 measured 或 zero")
    layout = environment.observation_layout
    if "beam_suspicious_signal_score" not in layout:
        raise ValueError("当前断点没有启用可疑信号观测，不能执行置零消融")
    actor_observations = np.asarray(observations, dtype=np.float32).copy()
    actor_observations[:, layout["beam_suspicious_signal_score"]] = 0.0
    if "beam_suspicious_neighbor_score" in layout:
        actor_observations[:, layout["beam_suspicious_neighbor_score"]] = 0.0
    if "beam_suspicious_coverage_score" in layout:
        actor_observations[:, layout["beam_suspicious_coverage_score"]] = 0.0
    if "beam_suspicious_measurement_posterior" in layout:
        actor_observations[
            :, layout["beam_suspicious_measurement_posterior"]
        ] = 0.0
    return actor_observations


def evaluate_actor_cycle(
    actor,
    environment: DocumentSearchEnvironment,
    device: torch.device,
    seed: int,
    deterministic: bool = True,
    suspicious_observation_mode: str = "measured",
    intent_actor=None,
    intent_risk_log_gain: float = 0.0,
    evaluation_cycles: int = 1,
) -> DocumentSearchEvaluation:
    if not 1 <= evaluation_cycles <= environment.config.windows_per_scene:
        raise ValueError("评价周期数必须位于1和场景周期数之间")
    observations, _ = environment.reset(seed=seed)
    cumulative = []
    discovered = 0.0
    raw_detections = 0.0
    duplicate_detections = 0.0
    inter_bs_pd_loss_tail_means = []
    inter_bs_pd_loss_tail_maxima = []
    inter_bs_loss_db_means = []
    other_target_loss_db_means = []
    combined_loss_db_means = []
    ever_coverable_ids: set[int] = set()
    generator = torch.Generator(device=device).manual_seed(seed ^ 0xA271)
    risk_model = (
        DirectPathIntentRiskModel.from_environment(environment)
        if intent_actor is not None
        else None
    )
    for _ in range(environment.config.slots_per_window * evaluation_cycles):
        ever_coverable_ids.update(_coverable_target_ids(environment))
        masks = environment.action_masks()
        actions = _actor_group_actions(
            actor,
            prepare_actor_observations(
                observations,
                environment,
                suspicious_observation_mode,
            ),
            masks,
            environment,
            environment.config.beams_per_group,
            device,
            deterministic,
            generator,
            intent_actor=intent_actor,
            risk_model=risk_model,
            intent_risk_log_gain=intent_risk_log_gain,
        )
        observations, _, _, _, info = environment.step(actions)
        # 独立评价只统计融合后的唯一发现，不能把训练奖励塑形项混入AUC。
        discovered += float(info["group_fused_new_detection_count"])
        raw_detections += float(info["group_raw_detection_count"])
        duplicate_detections += float(info["group_duplicate_detection_count"])
        inter_bs_pd_loss_tail_means.append(
            float(info["group_mean_inter_bs_pd_loss_tail"])
        )
        inter_bs_pd_loss_tail_maxima.append(
            float(info["group_max_inter_bs_pd_loss_tail"])
        )
        inter_bs_loss_db_means.append(
            float(info["group_mean_inter_bs_sinr_loss_tail_db"])
        )
        other_target_loss_db_means.append(
            float(info["group_mean_other_target_sinr_loss_tail_db"])
        )
        combined_loss_db_means.append(
            float(info["group_mean_combined_interference_sinr_loss_tail_db"])
        )
        cumulative.append(discovered)
    return _summarize(
        cumulative,
        environment.config.initial_target_count,
        raw_detections,
        duplicate_detections,
        inter_bs_pd_loss_tail_means,
        inter_bs_pd_loss_tail_maxima,
        inter_bs_loss_db_means,
        other_target_loss_db_means,
        combined_loss_db_means,
        len(ever_coverable_ids),
        environment.config.slots_per_window,
    )


def _evaluate_baseline_cycle(
    environment: DocumentSearchEnvironment,
    seed: int,
    policy,
    evaluation_cycles: int = 1,
) -> DocumentSearchEvaluation:
    """在同一单周期口径下评价一个仅依赖动作掩码的基线策略。"""
    environment.reset(seed=seed)
    cumulative = []
    discovered = 0.0
    raw_detections = 0.0
    duplicate_detections = 0.0
    inter_bs_pd_loss_tail_means = []
    inter_bs_pd_loss_tail_maxima = []
    inter_bs_loss_db_means = []
    other_target_loss_db_means = []
    combined_loss_db_means = []
    ever_coverable_ids: set[int] = set()
    if not 1 <= evaluation_cycles <= environment.config.windows_per_scene:
        raise ValueError("评价周期数必须位于1和场景周期数之间")
    for _ in range(environment.config.slots_per_window * evaluation_cycles):
        ever_coverable_ids.update(_coverable_target_ids(environment))
        actions = policy.act_group(environment.action_masks())
        _, _, _, _, info = environment.step(actions)
        discovered += float(info["group_fused_new_detection_count"])
        raw_detections += float(info["group_raw_detection_count"])
        duplicate_detections += float(info["group_duplicate_detection_count"])
        inter_bs_pd_loss_tail_means.append(
            float(info["group_mean_inter_bs_pd_loss_tail"])
        )
        inter_bs_pd_loss_tail_maxima.append(
            float(info["group_max_inter_bs_pd_loss_tail"])
        )
        inter_bs_loss_db_means.append(
            float(info["group_mean_inter_bs_sinr_loss_tail_db"])
        )
        other_target_loss_db_means.append(
            float(info["group_mean_other_target_sinr_loss_tail_db"])
        )
        combined_loss_db_means.append(
            float(info["group_mean_combined_interference_sinr_loss_tail_db"])
        )
        cumulative.append(discovered)
    return _summarize(
        cumulative,
        environment.config.initial_target_count,
        raw_detections,
        duplicate_detections,
        inter_bs_pd_loss_tail_means,
        inter_bs_pd_loss_tail_maxima,
        inter_bs_loss_db_means,
        other_target_loss_db_means,
        combined_loss_db_means,
        len(ever_coverable_ids),
        environment.config.slots_per_window,
    )


def evaluate_sequential_cycle(
    environment: DocumentSearchEnvironment,
    seed: int,
    evaluation_cycles: int = 1,
) -> DocumentSearchEvaluation:
    return _evaluate_baseline_cycle(
        environment,
        seed,
        SequentialDocumentSearchPolicy(environment.config.beams_per_group),
        evaluation_cycles,
    )


def evaluate_random_without_replacement_cycle(
    environment: DocumentSearchEnvironment,
    seed: int,
    evaluation_cycles: int = 1,
) -> DocumentSearchEvaluation:
    """各站独立随机排列本周期149波束，并保证周期内不重复。"""
    return _evaluate_baseline_cycle(
        environment,
        seed,
        RandomWithoutReplacementDocumentSearchPolicy(
            seed=seed ^ 0x51A7,
            beams_per_group=environment.config.beams_per_group,
        ),
        evaluation_cycles,
    )


def _actor_group_actions(
    actor,
    observations: np.ndarray,
    initial_masks: np.ndarray,
    environment: DocumentSearchEnvironment,
    beams_per_group: int,
    device: torch.device,
    deterministic: bool,
    generator: torch.Generator,
    intent_actor=None,
    risk_model: DirectPathIntentRiskModel | None = None,
    intent_risk_log_gain: float = 0.0,
) -> np.ndarray:
    masks = initial_masks.copy()
    station_count = len(masks)
    actions = np.full((station_count, beams_per_group), -1, dtype=np.int64)
    selected_in_group = np.zeros_like(masks, dtype=bool)
    actor_input_dim = int(actor.network[0].in_features)
    base_observation_dim = int(observations.shape[1])
    contextual_input_dim = base_observation_dim + 1 + masks.shape[1]
    intent_input_dim = base_observation_dim + masks.shape[1]
    contextual_intent_input_dim = contextual_input_dim + masks.shape[1]
    valid_input_dims = {
        base_observation_dim,
        contextual_input_dim,
        intent_input_dim,
        contextual_intent_input_dim,
    }
    if actor_input_dim not in valid_input_dims:
        raise ValueError(
            "Actor输入维数与基础、子槽上下文或意图风险观测不匹配："
            f"actor={actor_input_dim}, base={base_observation_dim}, "
            f"contextual={contextual_input_dim}, intent={intent_input_dim}, "
            f"contextual_intent={contextual_intent_input_dim}"
        )
    context_enabled = actor_input_dim in {
        contextual_input_dim,
        contextual_intent_input_dim,
    }
    intent_enabled = actor_input_dim in {
        intent_input_dim,
        contextual_intent_input_dim,
    }
    if intent_enabled and risk_model is None:
        risk_model = DirectPathIntentRiskModel.from_environment(environment)
    for subslot in range(beams_per_group):
        active = np.any(masks, axis=1)
        if not np.any(active):
            break
        safe_masks = masks.copy()
        safe_masks[~active, 0] = True
        base_actor_observations = observations
        if context_enabled:
            base_actor_observations = build_subslot_actor_observations(
                observations,
                selected_in_group,
                subslot,
                beams_per_group,
            )
        mask_tensor = torch.as_tensor(
            safe_masks, dtype=torch.bool, device=device
        )
        actor_observations = base_actor_observations
        if intent_enabled:
            with torch.no_grad():
                base_tensor = torch.as_tensor(
                    base_actor_observations,
                    dtype=torch.float32,
                    device=device,
                )
                if intent_actor is not None:
                    preliminary_logits = intent_actor(base_tensor, mask_tensor)
                else:
                    preliminary_observations = np.concatenate(
                        (
                            base_actor_observations,
                            np.zeros_like(masks, dtype=np.float32),
                        ),
                        axis=1,
                    )
                    preliminary_logits = actor(
                        torch.as_tensor(
                            preliminary_observations,
                            dtype=torch.float32,
                            device=device,
                        ),
                        mask_tensor,
                    )
                intent_probabilities = torch.softmax(
                    preliminary_logits, dim=-1
                )
                if intent_actor is not None:
                    risk = risk_model.expected_risk_tensor(
                        intent_probabilities,
                        torch.as_tensor(active, device=device),
                        intent_risk_log_gain,
                    ).cpu().numpy()
                else:
                    risk = risk_model.expected_risk(
                        intent_probabilities.cpu().numpy(), active
                    )
            actor_observations = np.concatenate(
                (
                    base_actor_observations,
                    risk,
                ),
                axis=1,
            )
        observation_tensor = torch.as_tensor(
            actor_observations,
            dtype=torch.float32,
            device=device,
        )
        with torch.no_grad():
            logits = actor(
                observation_tensor,
                mask_tensor,
            )
            probabilities = torch.softmax(logits, dim=-1)
            selected = (
                torch.argmax(probabilities, dim=-1)
                if deterministic
                else torch.multinomial(
                    probabilities, 1, generator=generator
                )[:, 0]
            ).cpu().numpy()
        stations = np.flatnonzero(active)
        station_actions = selected[active]
        actions[active, subslot] = station_actions
        selected_in_group[stations, station_actions] = True
        masks[stations, station_actions] = False
    return actions


def _summarize(
    cumulative: list[float],
    target_count: int,
    raw_detection_count: float,
    duplicate_detection_count: float,
    inter_bs_pd_loss_tail_means: list[float],
    inter_bs_pd_loss_tail_maxima: list[float],
    inter_bs_loss_db_means: list[float],
    other_target_loss_db_means: list[float],
    combined_loss_db_means: list[float],
    coverable_target_count: int,
    slots_per_window: int | None = None,
) -> DocumentSearchEvaluation:
    curve = np.asarray(cumulative, dtype=np.float64)
    denominator = max(int(target_count), 1)
    conditional_denominator = max(int(coverable_target_count), 1)
    slots_per_window = len(curve) if slots_per_window is None else slots_per_window
    cycle_count = len(curve) // slots_per_window
    cycle_end = curve[slots_per_window - 1 :: slots_per_window]
    cycle_new = np.diff(np.concatenate(([0.0], cycle_end)))
    cycle_auc = np.asarray(
        [
            np.mean(curve[index * slots_per_window : (index + 1) * slots_per_window])
            / conditional_denominator
            for index in range(cycle_count)
        ],
        dtype=np.float64,
    )
    return DocumentSearchEvaluation(
        detection_rate=float(curve[-1] / denominator),
        discovery_auc=float(np.mean(curve / denominator)),
        cumulative_detections=curve,
        raw_detection_count=float(raw_detection_count),
        duplicate_detection_count=float(duplicate_detection_count),
        full_cycle_redundant_detection_count=float(
            max(raw_detection_count - curve[-1], 0.0)
        ),
        inter_bs_pd_loss_tail_mean=float(
            np.mean(inter_bs_pd_loss_tail_means)
        ),
        inter_bs_pd_loss_tail_max=float(
            np.max(inter_bs_pd_loss_tail_maxima)
        ),
        inter_bs_sinr_loss_tail_db_mean=float(
            np.mean(inter_bs_loss_db_means)
        ),
        other_target_sinr_loss_tail_db_mean=float(
            np.mean(other_target_loss_db_means)
        ),
        combined_interference_sinr_loss_tail_db_mean=float(
            np.mean(combined_loss_db_means)
        ),
        inter_bs_interference_avoidance_score=float(
            100.0 / (1.0 + np.mean(inter_bs_loss_db_means))
        ),
        interference_avoidance_score=float(
            100.0 / (1.0 + np.mean(combined_loss_db_means))
        ),
        coverable_target_count=int(coverable_target_count),
        conditional_detection_rate=float(
            curve[-1] / conditional_denominator
        ),
        conditional_discovery_auc=float(
            np.mean(curve / conditional_denominator)
        ),
        evaluation_cycle_count=cycle_count,
        cycle_end_cumulative_detections=cycle_end,
        cycle_new_detection_counts=cycle_new,
        cycle_conditional_discovery_auc=cycle_auc,
    )
