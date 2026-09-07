"""评价固定1095文档搜索断点在未见场景上的发现速度泛化。"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_mappo import MAPPOConfig  # noqa: E402
from blind_search_physical_profiles import load_physical_profile  # noqa: E402
from document_search_baselines import (  # noqa: E402
    RandomWithoutReplacementDocumentSearchPolicy,
    SequentialDocumentSearchPolicy,
    StaggeredRoundRobinDocumentSearchPolicy,
)
from document_search_environment import (  # noqa: E402
    DocumentSearchConfig,
    DocumentSearchEnvironment,
)
from document_search_evaluation import (  # noqa: E402
    _actor_group_actions,
    prepare_actor_observations,
    restore_checkpoint_environment_config,
)
from document_search_mappo import DocumentSearchMAPPOTrainer  # noqa: E402
from document_search_multiseed_evaluation import (  # noqa: E402
    summarize_multiseed_results,
)
from document_search_physics import DocumentSearchPhysicalFeedback  # noqa: E402


PROFILE = (
    ROOT
    / "configs"
    / "document_search"
    / "reference_200mhz_v17_static_1095_v1.json"
)
PATTERN = (
    ROOT
    / "Main_20260727_range_only_20MHz_reference_package"
    / "codebook_generation"
    / "单天线方向图原始数据.xlsx"
)
POLICY_NAMES = (
    "mappo",
    "mappo_suspicious_measured",
    "mappo_suspicious_zero",
    "random_without_replacement",
    "sequential",
    "staggered_round_robin",
)
RANGE_BINS_M = ((300.0, 600.0), (600.0, 800.0), (800.0, 1000.0))


def summarize_range_binned_discovery(
    target_ids,
    target_ranges_m,
    cumulative_discovered_ids,
) -> dict[str, float | int | None]:
    """按有效责任站三维距离统计发现速度；仅用于离线特权评价。"""
    ids = np.asarray(target_ids, dtype=np.int64)
    ranges = np.asarray(target_ranges_m, dtype=np.float64)
    if ids.shape != ranges.shape:
        raise ValueError("目标编号和目标距离必须具有相同形状")
    metrics: dict[str, float | int] = {}
    for index, (lower, upper) in enumerate(RANGE_BINS_M):
        upper_mask = (
            ranges <= upper
            if index == len(RANGE_BINS_M) - 1
            else ranges < upper
        )
        mask = np.isfinite(ranges) & (ranges >= lower) & upper_mask
        bin_ids = set(int(value) for value in ids[mask])
        count = len(bin_ids)
        curve = np.asarray(
            [
                len(bin_ids.intersection(discovered_ids)) / max(count, 1)
                for discovered_ids in cumulative_discovered_ids
            ],
            dtype=np.float64,
        )
        label = f"range_{int(lower)}_{int(upper)}"
        metrics[f"{label}_target_count"] = count
        metrics[f"{label}_discovery_auc"] = (
            float(np.mean(curve)) if len(curve) else 0.0
        )
        metrics[f"{label}_final_detection_rate"] = (
            float(curve[-1]) if len(curve) else 0.0
        )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="多seed比较固定1095目标MAPPO与三种无真值基线"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--physical-profile",
        type=Path,
        default=PROFILE,
        help="物理配置JSON；完整多径断点必须传入训练时使用的同一文件",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="20360808,20360809,20360810",
        help="逗号分隔的未见场景seed",
    )
    parser.add_argument(
        "--policies",
        type=str,
        default="mappo,sequential,random_without_replacement",
        help="逗号分隔的策略；默认评价MAPPO、顺序和随机不放回扫描",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--physics-device", choices=("cpu", "cuda"), default="cuda"
    )
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--evaluation-cycles", type=int, default=1)
    parser.add_argument("--require-true-subslot-v9", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def parse_seeds(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds:
        raise ValueError("至少需要一个评价seed")
    if len(set(seeds)) != len(seeds):
        raise ValueError("评价seed不能重复")
    return seeds


def parse_policies(value: str) -> list[str]:
    policies = [item.strip() for item in value.split(",") if item.strip()]
    if not policies:
        raise ValueError("至少需要一个评价策略")
    unknown = sorted(set(policies) - set(POLICY_NAMES))
    if unknown:
        raise ValueError(f"未知评价策略：{', '.join(unknown)}")
    if len(set(policies)) != len(policies):
        raise ValueError("评价策略不能重复")
    return policies


def validate_true_subslot_v9_config(training: MAPPOConfig) -> None:
    """V9专用入口拒绝旧网络或会造成双重信用的断点。"""
    required = {
        "subslot_context_enabled": training.subslot_context_enabled,
        "subslot_critic_enabled": training.subslot_critic_enabled,
        "subslot_credit_weight_is_zero": abs(training.subslot_credit_weight)
        <= 1.0e-12,
        "intent_sharing_enabled": training.intent_sharing_enabled,
        "intent_sharing_version_is_2": training.intent_sharing_version == 2,
    }
    failed = [name for name, passed in required.items() if not passed]
    if failed:
        raise ValueError(f"断点不符合V9算法配置: {failed}")


def restore_checkpoint_interference_config(
    config: DocumentSearchConfig,
    saved_environment: dict,
) -> DocumentSearchConfig:
    """恢复工厂方法尚未暴露的运行时环境字段。"""
    restored = restore_checkpoint_environment_config(saved_environment)
    return replace(
        restored,
        # 保留调用方可能显式构造的非断点字段；断点相关字段统一由共享函数恢复。
        initial_target_count=config.initial_target_count,
    )


def build_physical_environment(
    config: DocumentSearchConfig,
    physics_device: str,
    profile_path: Path = PROFILE,
) -> tuple[DocumentSearchEnvironment, str]:
    profile = load_physical_profile(profile_path, config)
    feedback = DocumentSearchPhysicalFeedback(
        config=config,
        pattern_path=PATTERN,
        parameters=profile.link_parameters,
        device=physics_device,
        collect_diagnostics=False,
        collect_beam_gain_diagnostics=False,
    )
    return DocumentSearchEnvironment(config, feedback), profile.profile_id


def evaluate_cycle(
    environment: DocumentSearchEnvironment,
    seed: int,
    action_provider,
    evaluation_cycles: int = 1,
) -> dict[str, float | int]:
    if not 1 <= evaluation_cycles <= environment.config.windows_per_scene:
        raise ValueError("评价周期数必须位于1和场景周期数之间")
    observations, _ = environment.reset(seed=seed)
    state = environment.privileged_state()
    target_ids = np.asarray(state["target_ids"], dtype=np.int64)
    target_index_by_id = {
        int(target_id): index for index, target_id in enumerate(target_ids)
    }
    # Static targets may be binned by their initial range, but moving targets can
    # cross station responsibility and surveillance boundaries.  Record the
    # range at the first slot in which each original target is geometrically
    # detectable; this keeps the bin definition tied to a real detection
    # opportunity instead of a stale initial position.
    target_ranges_m = np.full(len(target_ids), np.nan, dtype=np.float64)
    first_coverable_time_s = np.full(
        len(target_ids), np.nan, dtype=np.float64
    )
    first_discovery_time_s = np.full(
        len(target_ids), np.nan, dtype=np.float64
    )
    ever_coverable_ids: set[int] = set()
    cumulative = []
    discovered = 0.0
    raw_detections = 0.0
    duplicate_detections = 0.0
    discovered_ids: set[int] = set()
    cumulative_discovered_ids: list[set[int]] = []
    inter_bs_pd_loss_tail_means = []
    inter_bs_pd_loss_tail_maxima = []
    inter_bs_loss_db_means = []
    other_target_loss_db_means = []
    combined_loss_db_means = []
    decision_times_s = []
    elapsed_durations_s = []
    total_groups = environment.config.slots_per_window * evaluation_cycles
    for group_index in range(total_groups):
        current_state = environment.privileged_state()
        current_ids = np.asarray(current_state["target_ids"], dtype=np.int64)
        current_coverable = np.any(
            environment.detection_candidate_mask(
                current_state["target_positions_m"]
            ),
            axis=1,
        )
        first_coverable = current_coverable & ~np.isfinite(target_ranges_m)
        if np.any(first_coverable):
            current_positions = np.asarray(
                current_state["target_positions_m"], dtype=np.float64
            )
            current_responsible = environment.responsible_base_stations(
                current_positions
            )
            valid_first = first_coverable & (current_responsible >= 0)
            target_ranges_m[valid_first] = np.linalg.norm(
                current_positions[valid_first]
                - environment.base_station_positions_m[
                    current_responsible[valid_first]
                ],
                axis=1,
            )
            first_coverable_time_s[valid_first] = (
                environment.config.elapsed_time_for_slot_index(group_index)
            )
        ever_coverable_ids.update(
            int(value) for value in current_ids[current_coverable]
        )
        actions = action_provider(observations, environment.action_masks())
        observations, _, _, _, info = environment.step(actions)
        decision_time_s = float(info["decision_elapsed_time_s"])
        elapsed_time_s = float(info["elapsed_time_s"])
        previous_elapsed_time_s = (
            environment.config.elapsed_time_for_slot_index(group_index)
        )
        decision_times_s.append(decision_time_s)
        elapsed_durations_s.append(elapsed_time_s - previous_elapsed_time_s)
        # AUC只衡量唯一目标发现速度，不受训练时的干扰惩罚权重影响。
        discovered += float(info["group_fused_new_detection_count"])
        raw_detections += float(info["group_raw_detection_count"])
        duplicate_detections += float(
            info["group_duplicate_detection_count"]
        )
        new_detected_ids = {
            int(value) for value in info["group_new_detected_target_ids"]
        }
        for target_id in new_detected_ids:
            index = target_index_by_id.get(target_id)
            if index is not None and not np.isfinite(
                first_discovery_time_s[index]
            ):
                first_discovery_time_s[index] = decision_time_s
        discovered_ids.update(new_detected_ids)
        cumulative_discovered_ids.append(discovered_ids.copy())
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

    curve = np.asarray(cumulative, dtype=np.float64)
    total = environment.config.initial_target_count
    coverable = len(ever_coverable_ids)
    elapsed_durations = np.asarray(elapsed_durations_s, dtype=np.float64)
    physical_duration_s = float(np.sum(elapsed_durations))
    slots_per_window = environment.config.slots_per_window
    cycle_end = curve[slots_per_window - 1 :: slots_per_window]
    cycle_new = np.diff(np.concatenate(([0.0], cycle_end)))
    cycle_auc = [
        float(
            np.mean(
                curve[index * slots_per_window : (index + 1) * slots_per_window]
            )
            / max(coverable, 1)
        )
        for index in range(evaluation_cycles)
    ]
    conditional_time_auc = float(
        np.sum(curve * elapsed_durations)
        / (max(coverable, 1) * max(physical_duration_s, 1e-12))
    )
    valid_latency = (
        np.isfinite(first_coverable_time_s)
        & np.isfinite(first_discovery_time_s)
    )
    discovery_latency_s = (
        first_discovery_time_s[valid_latency]
        - first_coverable_time_s[valid_latency]
    )
    coverable_latency_mask = np.isfinite(first_coverable_time_s)
    capped_discovery_latency_s = np.maximum(
        np.where(
            np.isfinite(first_discovery_time_s[coverable_latency_mask]),
            first_discovery_time_s[coverable_latency_mask],
            physical_duration_s,
        )
        - first_coverable_time_s[coverable_latency_mask],
        0.0,
    )

    def time_to_fraction(fraction: float) -> float | None:
        if coverable <= 0:
            return None
        required = int(np.ceil(fraction * coverable))
        reached = np.flatnonzero(curve >= required)
        return (
            None
            if len(reached) == 0
            else float(decision_times_s[int(reached[0])])
        )

    metrics = {
        "coverable_target_count": coverable,
        "geometric_coverage_rate": float(coverable / total),
        "all_target_discovery_auc": float(np.mean(curve / total)),
        "conditional_discovery_auc": float(
            np.mean(curve / max(coverable, 1))
        ),
        "conditional_discovery_physical_time_auc": conditional_time_auc,
        "evaluation_physical_duration_s": physical_duration_s,
        "evaluation_cycle_count": evaluation_cycles,
        "cycle_end_cumulative_detections": cycle_end.tolist(),
        "cycle_new_detection_counts": cycle_new.tolist(),
        "cycle_conditional_discovery_auc": cycle_auc,
        "mean_discovery_delay_after_first_coverable_s": (
            None
            if len(discovery_latency_s) == 0
            else float(np.mean(discovery_latency_s))
        ),
        "median_discovery_delay_after_first_coverable_s": (
            None
            if len(discovery_latency_s) == 0
            else float(np.median(discovery_latency_s))
        ),
        "mean_capped_discovery_delay_after_first_coverable_s": (
            None
            if len(capped_discovery_latency_s) == 0
            else float(np.mean(capped_discovery_latency_s))
        ),
        "time_to_50pct_coverable_s": time_to_fraction(0.50),
        "time_to_80pct_coverable_s": time_to_fraction(0.80),
        "time_to_90pct_coverable_s": time_to_fraction(0.90),
        "all_target_final_detection_rate": float(curve[-1] / total),
        "conditional_final_detection_rate": float(
            curve[-1] / max(coverable, 1)
        ),
        "raw_detection_count": raw_detections,
        "duplicate_detection_count": duplicate_detections,
        "full_cycle_redundant_detection_count": float(
            max(raw_detections - discovered, 0.0)
        ),
        "inter_bs_pd_loss_tail_mean": float(
            np.mean(inter_bs_pd_loss_tail_means)
        ),
        "inter_bs_pd_loss_tail_max": float(
            np.max(inter_bs_pd_loss_tail_maxima)
        ),
        "inter_bs_sinr_loss_tail_db_mean": float(
            np.mean(inter_bs_loss_db_means)
        ),
        "other_target_sinr_loss_tail_db_mean": float(
            np.mean(other_target_loss_db_means)
        ),
        "combined_interference_sinr_loss_tail_db_mean": float(
            np.mean(combined_loss_db_means)
        ),
        "inter_bs_interference_avoidance_score": float(
            100.0 / (1.0 + np.mean(inter_bs_loss_db_means))
        ),
        "interference_avoidance_score": float(
            100.0 / (1.0 + np.mean(combined_loss_db_means))
        ),
    }
    metrics.update(
        summarize_range_binned_discovery(
            target_ids,
            target_ranges_m,
            cumulative_discovered_ids,
        )
    )
    return metrics


def main() -> None:
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    selected_policies = parse_policies(args.policies)
    checkpoint = args.checkpoint.resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") != "document-search-mappo-v1":
        raise ValueError("断点不是文档式搜索MAPPO v1格式")

    saved_environment = payload["environment_config"]
    config = restore_checkpoint_environment_config(saved_environment)
    if not 1 <= args.evaluation_cycles <= config.windows_per_scene:
        raise ValueError("evaluation-cycles超出断点场景周期范围")
    suspicious_policy_names = {
        "mappo_suspicious_measured",
        "mappo_suspicious_zero",
    }
    if (
        suspicious_policy_names.intersection(selected_policies)
        and not config.suspicious_observation_enabled
    ):
        raise ValueError("所选断点没有启用可疑信号观测，不能执行屏蔽消融")
    saved_training = MAPPOConfig(**payload["training_config"])
    if args.require_true_subslot_v9:
        validate_true_subslot_v9_config(saved_training)
    training = replace(saved_training, device=args.device)
    environment, physical_profile_id = build_physical_environment(
        config,
        args.physics_device,
        args.physical_profile,
    )
    trainer = DocumentSearchMAPPOTrainer(
        environment_config=config,
        environment=environment,
        training_config=training,
        seed=int(payload.get("update_count", 0)) + seeds[0],
    )
    trainer.load_checkpoint(
        checkpoint,
        expected_physical_profile_id=physical_profile_id,
    )

    records = []
    for seed in seeds:
        policies = {}

        def actor_action_provider(suspicious_mode: str):
            generator = torch.Generator(device=trainer.device).manual_seed(
                seed ^ 0xA271
            )

            def actor_actions(
                observations: np.ndarray, masks: np.ndarray
            ) -> np.ndarray:
                return _actor_group_actions(
                    trainer.actor,
                    prepare_actor_observations(
                        observations,
                        environment,
                        suspicious_observation_mode=suspicious_mode,
                    ),
                    masks,
                    environment,
                    config.beams_per_group,
                    trainer.device,
                    args.deterministic,
                    generator,
                    intent_actor=trainer.intent_actor,
                    intent_risk_log_gain=training.intent_risk_log_gain,
                )

            return actor_actions

        policy_providers = (
            ("mappo", actor_action_provider("measured")),
            (
                "mappo_suspicious_measured",
                actor_action_provider("measured"),
            ),
            ("mappo_suspicious_zero", actor_action_provider("zero")),
            (
                "random_without_replacement",
                lambda _observations, masks, policy=(
                    RandomWithoutReplacementDocumentSearchPolicy(
                        seed=seed ^ 0x51A7,
                        beams_per_group=config.beams_per_group,
                    )
                ): policy.act_group(masks),
            ),
            (
                "sequential",
                lambda _observations, masks, policy=(
                    SequentialDocumentSearchPolicy(config.beams_per_group)
                ): policy.act_group(masks),
            ),
            (
                "staggered_round_robin",
                lambda _observations, masks, policy=(
                    StaggeredRoundRobinDocumentSearchPolicy(
                        action_count=config.action_count,
                        station_count=config.num_base_stations,
                        beams_per_group=config.beams_per_group,
                    )
                ): policy.act_group(masks),
            ),
        )
        for policy_name, provider in policy_providers:
            if policy_name not in selected_policies:
                continue
            print(f"seed={seed}，正在评价 {policy_name} ...", flush=True)
            policies[policy_name] = evaluate_cycle(
                environment,
                seed,
                provider,
                evaluation_cycles=args.evaluation_cycles,
            )
            intuitive_delay = policies[policy_name][
                "mean_capped_discovery_delay_after_first_coverable_s"
            ]
            intuitive_delay_text = (
                "不可用"
                if intuitive_delay is None
                else f"{float(intuitive_delay):.4f}s"
            )
            print(
                f"seed={seed}，{policy_name} 条件AUC="
                f"{policies[policy_name]['conditional_discovery_auc']:.6f}，"
                f"平均发现等待={intuitive_delay_text}",
                flush=True,
            )
        records.append({"seed": seed, "policies": policies})

    report = {
        "checkpoint": str(checkpoint),
        "scenario_profile": payload.get("scenario_profile", "legacy-unknown"),
        "actor_execution": "argmax" if args.deterministic else "sampled",
        "intent_sharing_enabled": training.intent_sharing_enabled,
        "intent_sharing_version": training.intent_sharing_version,
        "subslot_context_enabled": training.subslot_context_enabled,
        "subslot_critic_enabled": training.subslot_critic_enabled,
        "subslot_credit_weight": training.subslot_credit_weight,
        "evaluation_cycles": args.evaluation_cycles,
        "policies": selected_policies,
        "primary_metric": "conditional_discovery_auc",
        "intuitive_discovery_speed_metric": (
            "mean_capped_discovery_delay_after_first_coverable_s"
        ),
        "intuitive_discovery_speed_metric_direction": "lower_is_better",
        "intuitive_discovery_speed_metric_definition": (
            "mean delay from first geometrically coverable time to first "
            "discovery; an undiscovered target is censored at evaluation end"
        ),
        "search_cycle_duration_s": config.search_cycle_duration_s,
        "inter_cycle_tracking_interval_s": (
            config.inter_cycle_tracking_interval_s
        ),
        "cycle_duration_s": config.cycle_duration_s,
        "moving_targets_enabled": not config.static_target_positions,
        "preserve_moving_targets_outside_surveillance": (
            config.preserve_moving_targets_outside_surveillance
        ),
        "conditional_denominator": (
            "original_target_ids_coverable_at_least_once_during_cycle"
        ),
        "range_bin_reference": (
            "first_geometrically_coverable_responsible_station_range"
        ),
        "interference_primary_metric": (
            "inter_bs_interference_avoidance_score"
        ),
        "interference_penalty_weight": config.interference_penalty_weight,
        "other_target_interference_penalty_weight": (
            config.other_target_interference_penalty_weight
        ),
        "interference_tail_fraction": config.interference_tail_fraction,
        "inter_bs_interference_loss_scale_db": (
            config.inter_bs_interference_loss_scale_db
        ),
        "other_target_interference_loss_scale_db": (
            config.other_target_interference_loss_scale_db
        ),
        "inter_bs_interference_gain_db": (
            config.inter_bs_interference_gain_db
        ),
        "suspicious_observation_enabled": config.suspicious_observation_enabled,
        "suspicious_false_alarm_probability": (
            config.suspicious_false_alarm_probability
        ),
        "suspicious_background_cell_count": (
            config.suspicious_background_cell_count
        ),
        "suspicious_neighbor_observation_enabled": (
            config.suspicious_neighbor_observation_enabled
        ),
        "suspicious_neighbor_radius": config.suspicious_neighbor_radius,
        "suspicious_neighbor_decay": config.suspicious_neighbor_decay,
        "suspicious_coverage_observation_enabled": (
            config.suspicious_coverage_observation_enabled
        ),
        "suspicious_coverage_samples_per_axis": (
            config.suspicious_coverage_samples_per_axis
        ),
        "suspicious_measurement_observation_enabled": (
            config.suspicious_measurement_observation_enabled
        ),
        "suspicious_measurement_top_k": config.suspicious_measurement_top_k,
        "suspicious_measurement_range_noise_std_bins": (
            config.suspicious_measurement_range_noise_std_bins
        ),
        "suspicious_measurement_doppler_noise_std_bins": (
            config.suspicious_measurement_doppler_noise_std_bins
        ),
        "suspicious_measurement_range_association_bins": (
            config.suspicious_measurement_range_association_bins
        ),
        "suspicious_measurement_doppler_association_bins": (
            config.suspicious_measurement_doppler_association_bins
        ),
        "suspicious_measurement_likelihood_temperature": (
            config.suspicious_measurement_likelihood_temperature
        ),
        "suspicious_ablation_contract": (
            "同一断点、同一场景/物理seed、同一动作采样seed；"
            "唯一差异是送入Actor前是否将全部可疑观测切片置零"
        ),
        "records": records,
        "summary": summarize_multiseed_results(records),
    }
    output = (
        args.output.resolve()
        if args.output is not None
        else checkpoint.parents[1] / "multiseed_evaluation.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"结果已保存：{output}")


if __name__ == "__main__":
    main()
