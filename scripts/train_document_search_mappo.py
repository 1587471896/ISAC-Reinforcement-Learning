"""训练文档式 19 站、每组 8 波束的搜索 MAPPO。"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_mappo import MAPPOConfig  # noqa: E402
from blind_search_physical_profiles import load_physical_profile  # noqa: E402
from document_search_environment import (  # noqa: E402
    DocumentSearchConfig,
    DocumentSearchEnvironment,
)
from document_search_evaluation import (  # noqa: E402
    evaluate_actor_cycle,
    evaluate_random_without_replacement_cycle,
    evaluate_sequential_cycle,
)
from document_search_mappo import (  # noqa: E402
    DocumentSearchMAPPOTrainer,
    scheduled_interference_penalty_weight,
)
from document_search_physics import (  # noqa: E402
    DocumentSearchPhysicalFeedback,
    DocumentSearchSmokeFeedback,
)


DEFAULT_PROFILE = (
    ROOT / "configs" / "document_search" / "reference_400mhz_v1.json"
)
FIXED_1095_PROFILE = (
    ROOT
    / "configs"
    / "document_search"
    / "reference_200mhz_v17_static_1095_v1.json"
)
DEFAULT_PATTERN = (
    ROOT
    / "Main_20260727_range_only_20MHz_reference_package"
    / "codebook_generation"
    / "单天线方向图原始数据.xlsx"
)
MAX_VALIDATION_DETECTION_RATE_DROP = 0.01


def interference_constrained_selection(
    mappo_detection_rate: float,
    sequential_detection_rate: float,
    mappo_avoidance_score: float,
    sequential_avoidance_score: float,
) -> tuple[bool, float, float]:
    """先限制发现率下降不超过1个百分点，再按干扰规避得分选优。"""
    detection_margin = mappo_detection_rate - sequential_detection_rate
    eligible = detection_margin >= -MAX_VALIDATION_DETECTION_RATE_DROP
    avoidance_delta = mappo_avoidance_score - sequential_avoidance_score
    selection_score = (
        avoidance_delta if eligible else -100.0 + detection_margin
    )
    return eligible, detection_margin, selection_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="训练无初始先验、检测后Oracle预测的文档式分组搜索MAPPO"
    )
    parser.add_argument("--scenes", type=int, default=1, help="训练到的总场景数")
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument(
        "--scenario-profile",
        choices=("legacy-608", "fixed-1095-debug", "random-1095-train"),
        default="legacy-608",
        help=(
            "现有608场景、固定周期重放1095调试场景，"
            "或逐场景随机1095正式训练场景"
        ),
    )
    parser.add_argument("--initial-targets", type=int, default=None)
    parser.add_argument(
        "--moving-targets",
        action="store_true",
        help=(
            "启用恒速运动；保留原目标身份，目标移出300--1000 m范围后"
            "不删除或重生"
        ),
    )
    parser.add_argument(
        "--bandwidth-hz",
        type=float,
        default=None,
        help="覆盖场景配置带宽；固定/随机1095场景默认200 MHz",
    )
    parser.add_argument(
        "--inter-cycle-tracking-interval-s",
        type=float,
        default=0.0,
        help="每轮149波束扫描后的无动作跟踪空闲时间",
    )
    parser.add_argument(
        "--feedback-mode", choices=("smoke", "physical"), default="smoke"
    )
    parser.add_argument(
        "--detection-mode",
        choices=("unique-responsibility", "multi-station-fusion"),
        default="multi-station-fusion",
        help="唯一责任站检测，或所有覆盖站检测后全网融合去重",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--physics-device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument(
        "--subslot-credit-weight",
        type=float,
        default=0.5,
        help="组优势中逐子槽奖励差异信用的权重；设为0可恢复旧更新方式",
    )
    parser.add_argument(
        "--subslot-context",
        action="store_true",
        help="Actor逐子槽追加进度和本组已选波束掩码；Critic仍用组级观测",
    )
    parser.add_argument(
        "--subslot-critic",
        action="store_true",
        help="启用读取19站联合组内历史并按子槽计算GAE的集中式Critic",
    )
    parser.add_argument(
        "--intent-sharing",
        action="store_true",
        help=(
            "启用两阶段Actor：先交换波束概率意图，再输入149维站间"
            "直达干扰风险图做最终决策"
        ),
    )
    parser.add_argument(
        "--intent-sharing-version",
        type=int,
        choices=(1, 2),
        default=1,
        help="意图共享实现版本；2启用独立Intent Head和可微风险重算",
    )
    parser.add_argument(
        "--intent-consistency-coefficient",
        type=float,
        default=0.05,
        help="V5.1意图分布拟合最终动作分布的KL损失权重",
    )
    parser.add_argument(
        "--intent-risk-log-gain",
        type=float,
        default=1000.0,
        help="V5.1风险图log1p压缩增益；0表示不压缩",
    )
    parser.add_argument(
        "--interference-penalty-weight",
        type=float,
        default=0.0,
        help="站间干扰尾部SINR损失的归一化惩罚权重",
    )
    parser.add_argument(
        "--smooth-interference-penalty",
        action="store_true",
        help="按每个子槽的站间干扰损失直接计算平滑惩罚",
    )
    parser.add_argument(
        "--shared-subslot-interference-penalty",
        action="store_true",
        help="启用逐子槽团队与受扰站混合干扰信用",
    )
    parser.add_argument(
        "--shared-subslot-team-weight",
        type=float,
        default=1.0,
        help="混合信用中全网团队惩罚占比；V5.1建议0.5",
    )
    parser.add_argument(
        "--inter-bs-smooth-penalty-scale-db",
        type=float,
        default=0.35,
    )
    parser.add_argument(
        "--interference-penalty-warmup-updates", type=int, default=16
    )
    parser.add_argument(
        "--interference-penalty-ramp-updates", type=int, default=24
    )
    parser.add_argument(
        "--other-target-interference-penalty-weight",
        type=float,
        default=0.0,
        help="本站其他目标反射干扰尾部SINR损失的归一化惩罚权重",
    )
    parser.add_argument(
        "--interference-tail-fraction",
        type=float,
        default=0.05,
        help="每站用于CVaR式惩罚的最严重目标观测比例",
    )
    parser.add_argument(
        "--inter-bs-interference-loss-scale-db",
        type=float,
        default=1.0,
        help="站间干扰损失归一化到1时对应的dB尺度",
    )
    parser.add_argument(
        "--other-target-interference-loss-scale-db",
        type=float,
        default=0.02,
        help="本站其他目标反射损失归一化到1时对应的dB尺度",
    )
    parser.add_argument(
        "--inter-bs-interference-gain-db",
        type=float,
        default=0.0,
        help="仅用于压力测试的邻站直达波与双基地干扰功率增强量",
    )
    parser.add_argument(
        "--validation-every",
        type=int,
        default=1,
        help="每隔多少场景运行一次双策略物理验证；最终场景始终验证",
    )
    parser.add_argument(
        "--validation-cycles",
        type=int,
        default=1,
        help="每个验证seed连续评价的完整搜索周期数",
    )
    parser.add_argument(
        "--validation-seeds",
        type=str,
        default="20360818,20360819,20360820",
        help="用于中间选模的固定种子，逗号分隔；不得与最终测试种子重合",
    )
    parser.add_argument(
        "--validation-stability-coefficient",
        type=float,
        default=0.5,
        help="稳健选择分数中规避评分标准差的惩罚系数",
    )
    parser.add_argument(
        "--validation-min-eligible-seeds",
        type=int,
        default=2,
        help="最终发现率下降不超过1个百分点的最少验证种子数",
    )
    parser.add_argument(
        "--validation-min-conditional-auc",
        type=float,
        default=0.8823,
        help="中间选模要求的最低平均条件发现AUC",
    )
    parser.add_argument(
        "--suspicious-observation",
        action="store_true",
        help="启用逐波束双门限可疑信号观测，不改变正式检测器和奖励",
    )
    parser.add_argument(
        "--suspicious-false-alarm-probability",
        type=float,
        default=1.0e-3,
        help="可疑弱峰候选门限对应的单元虚警概率",
    )
    parser.add_argument(
        "--suspicious-background-cell-count",
        type=int,
        default=64,
        help="每站每个已扫描波束用于噪声弱峰代理的背景单元数",
    )
    parser.add_argument(
        "--suspicious-neighbor-observation",
        action="store_true",
        help="把已扫描弱峰按二维DFT邻接关系传播到未扫描候选波束",
    )
    parser.add_argument(
        "--suspicious-neighbor-radius",
        type=int,
        default=1,
        help="可疑弱峰在二维DFT网格上的传播半径",
    )
    parser.add_argument(
        "--suspicious-neighbor-decay",
        type=float,
        default=0.5,
        help="可疑弱峰每传播一个DFT网格距离后的分数衰减",
    )
    parser.add_argument(
        "--suspicious-coverage-observation",
        action="store_true",
        help="用标称方向图把已扫描弱响应投影到未扫描主覆盖波束",
    )
    parser.add_argument(
        "--suspicious-coverage-samples-per-axis",
        type=int,
        default=5,
        help="构造主覆盖区域耦合矩阵时每个方向轴的采样数",
    )
    parser.add_argument(
        "--suspicious-measurement-observation",
        action="store_true",
        help="启用带距离—多普勒单元身份的Top-K可疑测量后验v4",
    )
    parser.add_argument("--suspicious-measurement-top-k", type=int, default=8)
    parser.add_argument(
        "--suspicious-measurement-range-noise-std-bins", type=float, default=0.5
    )
    parser.add_argument(
        "--suspicious-measurement-doppler-noise-std-bins", type=float, default=0.5
    )
    parser.add_argument(
        "--suspicious-measurement-range-association-bins", type=int, default=1
    )
    parser.add_argument(
        "--suspicious-measurement-doppler-association-bins", type=int, default=1
    )
    parser.add_argument(
        "--suspicious-measurement-likelihood-temperature", type=float, default=0.1
    )
    parser.add_argument("--physical-profile", type=Path, default=None)
    parser.add_argument("--element-pattern", type=Path, default=DEFAULT_PATTERN)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "document_search" / "run_01",
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _build_base_search_config(args: argparse.Namespace) -> DocumentSearchConfig:
    """把命令行场景名解析为显式环境配置，避免参数静默混用。"""
    fixed_bandwidth_hz = (
        200e6 if args.bandwidth_hz is None else args.bandwidth_hz
    )
    if args.scenario_profile == "fixed-1095-debug":
        if args.initial_targets not in {None, 1095}:
            raise ValueError("fixed-1095-debug 的目标数固定为1095")
        return DocumentSearchConfig.fixed_1095_debug(
            detection_mode=args.detection_mode,
            interference_penalty_weight=args.interference_penalty_weight,
            other_target_interference_penalty_weight=(
                args.other_target_interference_penalty_weight
            ),
            interference_tail_fraction=args.interference_tail_fraction,
            inter_bs_interference_loss_scale_db=(
                args.inter_bs_interference_loss_scale_db
            ),
            other_target_interference_loss_scale_db=(
                args.other_target_interference_loss_scale_db
            ),
            inter_bs_interference_gain_db=args.inter_bs_interference_gain_db,
            suspicious_observation_enabled=args.suspicious_observation,
            suspicious_false_alarm_probability=(
                args.suspicious_false_alarm_probability
            ),
            suspicious_background_cell_count=(
                args.suspicious_background_cell_count
            ),
            suspicious_neighbor_observation_enabled=(
                args.suspicious_neighbor_observation
            ),
            suspicious_neighbor_radius=args.suspicious_neighbor_radius,
            suspicious_neighbor_decay=args.suspicious_neighbor_decay,
            suspicious_coverage_observation_enabled=(
                args.suspicious_coverage_observation
            ),
            suspicious_coverage_samples_per_axis=(
                args.suspicious_coverage_samples_per_axis
            ),
            suspicious_measurement_observation_enabled=(
                args.suspicious_measurement_observation
            ),
            suspicious_measurement_top_k=args.suspicious_measurement_top_k,
            suspicious_measurement_range_noise_std_bins=(
                args.suspicious_measurement_range_noise_std_bins
            ),
            suspicious_measurement_doppler_noise_std_bins=(
                args.suspicious_measurement_doppler_noise_std_bins
            ),
            suspicious_measurement_range_association_bins=(
                args.suspicious_measurement_range_association_bins
            ),
            suspicious_measurement_doppler_association_bins=(
                args.suspicious_measurement_doppler_association_bins
            ),
            suspicious_measurement_likelihood_temperature=(
                args.suspicious_measurement_likelihood_temperature
            ),
            bandwidth_hz=fixed_bandwidth_hz,
            inter_cycle_tracking_interval_s=(
                args.inter_cycle_tracking_interval_s
            ),
        )
    if args.scenario_profile == "random-1095-train":
        if args.initial_targets not in {None, 1095}:
            raise ValueError("random-1095-train 的目标数固定为1095")
        return DocumentSearchConfig.random_1095_training(
            detection_mode=args.detection_mode,
            interference_penalty_weight=args.interference_penalty_weight,
            other_target_interference_penalty_weight=(
                args.other_target_interference_penalty_weight
            ),
            interference_tail_fraction=args.interference_tail_fraction,
            inter_bs_interference_loss_scale_db=(
                args.inter_bs_interference_loss_scale_db
            ),
            other_target_interference_loss_scale_db=(
                args.other_target_interference_loss_scale_db
            ),
            inter_bs_interference_gain_db=args.inter_bs_interference_gain_db,
            suspicious_observation_enabled=args.suspicious_observation,
            suspicious_false_alarm_probability=(
                args.suspicious_false_alarm_probability
            ),
            suspicious_background_cell_count=(
                args.suspicious_background_cell_count
            ),
            suspicious_neighbor_observation_enabled=(
                args.suspicious_neighbor_observation
            ),
            suspicious_neighbor_radius=args.suspicious_neighbor_radius,
            suspicious_neighbor_decay=args.suspicious_neighbor_decay,
            suspicious_coverage_observation_enabled=(
                args.suspicious_coverage_observation
            ),
            suspicious_coverage_samples_per_axis=(
                args.suspicious_coverage_samples_per_axis
            ),
            suspicious_measurement_observation_enabled=(
                args.suspicious_measurement_observation
            ),
            suspicious_measurement_top_k=args.suspicious_measurement_top_k,
            suspicious_measurement_range_noise_std_bins=(
                args.suspicious_measurement_range_noise_std_bins
            ),
            suspicious_measurement_doppler_noise_std_bins=(
                args.suspicious_measurement_doppler_noise_std_bins
            ),
            suspicious_measurement_range_association_bins=(
                args.suspicious_measurement_range_association_bins
            ),
            suspicious_measurement_doppler_association_bins=(
                args.suspicious_measurement_doppler_association_bins
            ),
            suspicious_measurement_likelihood_temperature=(
                args.suspicious_measurement_likelihood_temperature
            ),
            bandwidth_hz=fixed_bandwidth_hz,
            inter_cycle_tracking_interval_s=(
                args.inter_cycle_tracking_interval_s
            ),
        )
    return DocumentSearchConfig(
        initial_target_count=(
            608 if args.initial_targets is None else args.initial_targets
        ),
        bandwidth_hz=(
            400e6 if args.bandwidth_hz is None else args.bandwidth_hz
        ),
        inter_cycle_tracking_interval_s=(
            args.inter_cycle_tracking_interval_s
        ),
        detection_mode=args.detection_mode,
        interference_penalty_weight=args.interference_penalty_weight,
        other_target_interference_penalty_weight=(
            args.other_target_interference_penalty_weight
        ),
        interference_tail_fraction=args.interference_tail_fraction,
        inter_bs_interference_loss_scale_db=(
            args.inter_bs_interference_loss_scale_db
        ),
        other_target_interference_loss_scale_db=(
            args.other_target_interference_loss_scale_db
        ),
        inter_bs_interference_gain_db=args.inter_bs_interference_gain_db,
        suspicious_observation_enabled=args.suspicious_observation,
        suspicious_false_alarm_probability=(
            args.suspicious_false_alarm_probability
        ),
        suspicious_background_cell_count=args.suspicious_background_cell_count,
        suspicious_neighbor_observation_enabled=(
            args.suspicious_neighbor_observation
        ),
        suspicious_neighbor_radius=args.suspicious_neighbor_radius,
        suspicious_neighbor_decay=args.suspicious_neighbor_decay,
        suspicious_coverage_observation_enabled=(
            args.suspicious_coverage_observation
        ),
        suspicious_coverage_samples_per_axis=(
            args.suspicious_coverage_samples_per_axis
        ),
        suspicious_measurement_observation_enabled=(
            args.suspicious_measurement_observation
        ),
        suspicious_measurement_top_k=args.suspicious_measurement_top_k,
        suspicious_measurement_range_noise_std_bins=(
            args.suspicious_measurement_range_noise_std_bins
        ),
        suspicious_measurement_doppler_noise_std_bins=(
            args.suspicious_measurement_doppler_noise_std_bins
        ),
        suspicious_measurement_range_association_bins=(
            args.suspicious_measurement_range_association_bins
        ),
        suspicious_measurement_doppler_association_bins=(
            args.suspicious_measurement_doppler_association_bins
        ),
        suspicious_measurement_likelihood_temperature=(
            args.suspicious_measurement_likelihood_temperature
        ),
    )


def build_search_config(args: argparse.Namespace) -> DocumentSearchConfig:
    return replace(
        _build_base_search_config(args),
        static_target_positions=not args.moving_targets,
        preserve_moving_targets_outside_surveillance=args.moving_targets,
        # 搜索模块不实现跟踪滤波器，但移动目标正式检出后，其匀速预测
        # 作为外部跟踪接口的理想输出跨周期保留。未检出目标仍不可见。
        clear_oracle_tracks_each_cycle=not args.moving_targets,
        smooth_interference_penalty_enabled=args.smooth_interference_penalty,
        shared_subslot_interference_penalty_enabled=(
            args.shared_subslot_interference_penalty
        ),
        shared_subslot_team_weight=args.shared_subslot_team_weight,
        inter_bs_smooth_penalty_scale_db=(
            args.inter_bs_smooth_penalty_scale_db
        ),
    )


def build_environment(
    config: DocumentSearchConfig,
    args: argparse.Namespace,
) -> tuple[DocumentSearchEnvironment, dict | None]:
    if args.feedback_mode == "smoke":
        return (
            DocumentSearchEnvironment(
                config, feedback_provider=DocumentSearchSmokeFeedback(config)
            ),
            None,
        )
    physics_device = args.physics_device
    if physics_device == "auto":
        import torch

        physics_device = "cuda" if torch.cuda.is_available() else "cpu"
    profile_path = args.physical_profile
    if profile_path is None:
        profile_path = (
            FIXED_1095_PROFILE
            if args.scenario_profile in {
                "fixed-1095-debug",
                "random-1095-train",
            }
            else DEFAULT_PROFILE
        )
    profile = load_physical_profile(profile_path, config)
    if not abs(
        profile.link_parameters.range_doppler.chirp_duration_s
        - config.pulse_width_s
    ) < 1e-15:
        raise ValueError("物理配置的LFM脉宽与文档搜索子时隙宽度不一致")
    feedback = DocumentSearchPhysicalFeedback(
        config=config,
        pattern_path=args.element_pattern,
        parameters=profile.link_parameters,
        device=physics_device,
    )
    return (
        DocumentSearchEnvironment(config, feedback_provider=feedback),
        {
            "profile_id": profile.profile_id,
            "status": profile.status,
            "array_port_power_w": profile.effective_transmit_power_w,
            "transmit_array_peak_gain_db": (
                profile.transmit_array_peak_gain_db
            ),
            "max_eirp_dbm": profile.max_eirp_dbm,
            "assumptions": profile.assumptions,
            "physics_device": physics_device,
            "runtime_optimizations": {
                "candidate_station_batching": True,
                "deferred_result_transfer": True,
                "static_geometry_cache": config.static_target_positions,
            },
        },
    )


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_validation_seeds(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds:
        raise ValueError("validation-seeds 至少需要一个种子")
    if len(set(seeds)) != len(seeds):
        raise ValueError("validation-seeds 不能包含重复种子")
    return seeds


def conditional_discovery_metrics(
    evaluation,
    environment: DocumentSearchEnvironment,
) -> dict[str, float | int]:
    """返回评价过程中累计的动态可探测目标口径。"""
    return {
        "coverable_target_count": evaluation.coverable_target_count,
        "conditional_discovery_auc": evaluation.conditional_discovery_auc,
        "conditional_final_detection_rate": evaluation.conditional_detection_rate,
    }


def aggregate_multiseed_validation(
    seed_results: list[dict],
    stability_coefficient: float,
    min_eligible_seeds: int,
    min_conditional_auc: float,
) -> dict[str, float | int | bool]:
    """按发现率约束和均值减标准差准则生成稳定选模分数。"""
    if not seed_results:
        raise ValueError("多种子验证结果不能为空")
    if stability_coefficient < 0.0:
        raise ValueError("稳定性惩罚系数不能为负")
    if not 1 <= min_eligible_seeds <= len(seed_results):
        raise ValueError("合格种子数必须位于1和验证种子总数之间")
    mappo_auc = np.asarray(
        [item["mappo_conditional_discovery_auc"] for item in seed_results]
    )
    mappo_final = np.asarray(
        [item["mappo_conditional_final_detection_rate"] for item in seed_results]
    )
    sequential_final = np.asarray(
        [
            item["sequential_conditional_final_detection_rate"]
            for item in seed_results
        ]
    )
    mappo_avoidance = np.asarray(
        [
            item.get(
                "mappo_inter_bs_interference_avoidance_score",
                item["mappo_interference_avoidance_score"],
            )
            for item in seed_results
        ]
    )
    sequential_avoidance = np.asarray(
        [
            item.get(
                "sequential_inter_bs_interference_avoidance_score",
                item["sequential_interference_avoidance_score"],
            )
            for item in seed_results
        ]
    )
    random_final = np.asarray(
        [
            item.get(
                "random_conditional_final_detection_rate",
                item["sequential_conditional_final_detection_rate"],
            )
            for item in seed_results
        ]
    )
    random_avoidance = np.asarray(
        [
            item.get(
                "random_inter_bs_interference_avoidance_score",
                item.get(
                    "random_interference_avoidance_score",
                    item.get(
                        "sequential_inter_bs_interference_avoidance_score",
                        item["sequential_interference_avoidance_score"],
                    ),
                ),
            )
            for item in seed_results
        ]
    )
    detection_deltas = mappo_final - sequential_final
    eligible_seed_count = int(
        np.count_nonzero(
            detection_deltas >= -MAX_VALIDATION_DETECTION_RATE_DROP
        )
    )
    mean_detection_delta = float(np.mean(detection_deltas))
    mean_auc = float(np.mean(mappo_auc))
    avoidance_mean = float(np.mean(mappo_avoidance))
    avoidance_std = float(np.std(mappo_avoidance))
    avoidance_deltas = mappo_avoidance - sequential_avoidance
    avoidance_delta_mean = float(np.mean(avoidance_deltas))
    avoidance_delta_std = float(np.std(avoidance_deltas))
    robust_score = (
        avoidance_delta_mean - stability_coefficient * avoidance_delta_std
    )
    eligible = bool(
        mean_detection_delta >= -MAX_VALIDATION_DETECTION_RATE_DROP
        and eligible_seed_count >= min_eligible_seeds
        and mean_auc >= min_conditional_auc
        and avoidance_delta_mean >= 0.0
    )
    if eligible:
        selection_score = robust_score
    else:
        constraint_margin = min(
            mean_detection_delta + MAX_VALIDATION_DETECTION_RATE_DROP,
            mean_auc - min_conditional_auc,
            (eligible_seed_count - min_eligible_seeds) / len(seed_results),
            avoidance_delta_mean,
        )
        selection_score = -100.0 + constraint_margin
    return {
        "selection_eligible": eligible,
        "selection_score": float(selection_score),
        "robust_avoidance_score": float(robust_score),
        "mappo_conditional_discovery_auc_mean": mean_auc,
        "mappo_conditional_discovery_auc_std": float(np.std(mappo_auc)),
        "mappo_conditional_final_detection_rate_mean": float(
            np.mean(mappo_final)
        ),
        "sequential_conditional_final_detection_rate_mean": float(
            np.mean(sequential_final)
        ),
        "random_conditional_final_detection_rate_mean": float(
            np.mean(random_final)
        ),
        "detection_rate_delta_mean": mean_detection_delta,
        "eligible_seed_count": eligible_seed_count,
        "mappo_interference_avoidance_score_mean": avoidance_mean,
        "mappo_interference_avoidance_score_std": avoidance_std,
        "inter_bs_avoidance_score_delta_mean": avoidance_delta_mean,
        "inter_bs_avoidance_score_delta_std": avoidance_delta_std,
        "avoidance_score_delta_vs_sequential": float(robust_score),
        "mappo_interference_avoidance_score": avoidance_mean,
        "detection_rate_delta_vs_sequential": mean_detection_delta,
        "interference_cost_delta_vs_sequential": float(
            np.mean(
                [
                    item.get(
                        "mappo_inter_bs_sinr_loss_tail_db_mean",
                        100.0 / item["mappo_interference_avoidance_score"]
                        - 1.0,
                    )
                    - item.get(
                        "sequential_inter_bs_sinr_loss_tail_db_mean",
                        100.0
                        / item["sequential_interference_avoidance_score"]
                        - 1.0,
                    )
                    for item in seed_results
                ]
            )
        ),
        "sequential_interference_avoidance_score_mean": float(
            np.mean(sequential_avoidance)
        ),
        "random_interference_avoidance_score_mean": float(
            np.mean(random_avoidance)
        ),
        "detection_rate_delta_vs_random": float(
            np.mean(mappo_final - random_final)
        ),
        "inter_bs_avoidance_score_delta_vs_random_mean": float(
            np.mean(mappo_avoidance - random_avoidance)
        ),
        "random_avoidance_win_count": int(
            np.count_nonzero(mappo_avoidance > random_avoidance)
        ),
        "avoidance_win_count": int(np.count_nonzero(avoidance_deltas > 0.0)),
    }


def existing_best_score(log_path: Path) -> float:
    if not log_path.exists():
        return float("-inf")
    best = float("-inf")
    for line in log_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("event") == "validation":
            best = max(
                best,
                float(
                    record.get(
                        "selection_score",
                        record.get("auc_delta_vs_sequential", float("-inf")),
                    )
                ),
            )
    return best


def synchronize_cuda() -> None:
    """在计时边界等待默认CUDA设备，得到可比较的墙钟耗时。"""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main() -> None:
    args = parse_args()
    validation_seeds = parse_validation_seeds(args.validation_seeds)
    if args.scenes <= 0:
        raise ValueError("scenes 必须大于零")
    if args.validation_every <= 0:
        raise ValueError("validation-every 必须大于零")
    if args.interference_penalty_warmup_updates < 0:
        raise ValueError("interference-penalty-warmup-updates 不能为负")
    if args.interference_penalty_ramp_updates < 0:
        raise ValueError("interference-penalty-ramp-updates 不能为负")
    if args.validation_stability_coefficient < 0.0:
        raise ValueError("validation-stability-coefficient 不能为负")
    if args.intent_sharing_version == 2 and not args.intent_sharing:
        raise ValueError("intent-sharing-version=2时必须同时启用intent-sharing")
    if args.intent_consistency_coefficient < 0.0:
        raise ValueError("intent-consistency-coefficient不能为负")
    if args.intent_risk_log_gain < 0.0:
        raise ValueError("intent-risk-log-gain不能为负")
    if not 0.0 <= args.shared_subslot_team_weight <= 1.0:
        raise ValueError("shared-subslot-team-weight必须位于[0,1]")
    if not 1 <= args.validation_min_eligible_seeds <= len(validation_seeds):
        raise ValueError(
            "validation-min-eligible-seeds 必须位于1和验证种子总数之间"
        )
    if not 0.0 <= args.validation_min_conditional_auc <= 1.0:
        raise ValueError("validation-min-conditional-auc 必须位于[0,1]")
    output_dir = args.output_dir.resolve()
    latest_path = output_dir / "checkpoints" / "latest.pt"
    best_path = output_dir / "checkpoints" / "best.pt"
    log_path = output_dir / "metrics.jsonl"
    if not args.resume and (latest_path.exists() or log_path.exists()):
        raise FileExistsError("实验目录已有结果，请更换名称或使用 --resume")
    if args.resume and not latest_path.exists():
        raise FileNotFoundError(f"找不到续训断点: {latest_path}")

    config = build_search_config(args)
    if not 1 <= args.validation_cycles <= config.windows_per_scene:
        raise ValueError("validation-cycles必须位于1和场景周期数之间")
    environment, physical_metadata = build_environment(config, args)
    trainer = DocumentSearchMAPPOTrainer(
        environment_config=config,
        environment=environment,
        training_config=MAPPOConfig(
            actor_hidden_dim=args.hidden_dim,
            critic_hidden_dim=args.hidden_dim,
            ppo_epochs=args.ppo_epochs,
            minibatch_size=args.minibatch_size,
            subslot_credit_weight=args.subslot_credit_weight,
            subslot_context_enabled=args.subslot_context,
            subslot_critic_enabled=args.subslot_critic,
            intent_sharing_enabled=args.intent_sharing,
            intent_sharing_version=args.intent_sharing_version,
            intent_consistency_coefficient=(
                args.intent_consistency_coefficient
            ),
            intent_risk_log_gain=args.intent_risk_log_gain,
            device=args.device,
        ),
        seed=args.seed,
    )
    completed_scenes = 0
    physical_profile_id = (
        None if physical_metadata is None else physical_metadata["profile_id"]
    )
    if args.resume:
        payload = trainer.load_checkpoint(
            latest_path,
            expected_physical_profile_id=physical_profile_id,
        )
        completed_scenes = int(payload["completed_scenes"])
    if completed_scenes >= args.scenes:
        print(f"断点已经完成 {completed_scenes} 个场景，无需继续训练。")
        return

    append_jsonl(
        log_path,
        {
            "event": "run_start" if not args.resume else "run_resume",
            "seed": args.seed,
            "target_scenes": args.scenes,
            "completed_scenes": completed_scenes,
            "feedback_mode": args.feedback_mode,
            "detection_mode": args.detection_mode,
            "scenario_profile": args.scenario_profile,
            "validation_every": args.validation_every,
            "validation_cycles": args.validation_cycles,
            "validation_seeds": validation_seeds,
            "validation_stability_coefficient": (
                args.validation_stability_coefficient
            ),
            "validation_min_eligible_seeds": (
                args.validation_min_eligible_seeds
            ),
            "validation_min_conditional_auc": (
                args.validation_min_conditional_auc
            ),
            "fixed_cycle_replay": args.scenario_profile == "fixed-1095-debug",
            "initial_target_count": config.initial_target_count,
            "bandwidth_hz": config.bandwidth_hz,
            "static_target_positions": config.static_target_positions,
            "moving_targets_enabled": not config.static_target_positions,
            "preserve_moving_targets_outside_surveillance": (
                config.preserve_moving_targets_outside_surveillance
            ),
            "clear_oracle_tracks_each_cycle": (
                config.clear_oracle_tracks_each_cycle
            ),
            "target_velocity_component_std_mps": (
                config.target_velocity_component_std_mps
            ),
            "pulse_width_s": config.pulse_width_s,
            "subslot_duration_s": config.subslot_duration_s,
            "beams_per_group": config.beams_per_group,
            "groups_per_cycle": config.slots_per_window,
            "cycles_per_scene": config.windows_per_scene,
            "inter_cycle_tracking_interval_s": (
                config.inter_cycle_tracking_interval_s
            ),
            "search_cycle_duration_s": config.search_cycle_duration_s,
            "cycle_duration_s": config.cycle_duration_s,
            "scene_duration_s": (
                config.windows_per_scene * config.cycle_duration_s
            ),
            "subslot_credit_weight": args.subslot_credit_weight,
            "subslot_context_enabled": args.subslot_context,
            "subslot_critic_enabled": args.subslot_critic,
            "intent_sharing_enabled": args.intent_sharing,
            "intent_sharing_version": args.intent_sharing_version,
            "intent_consistency_coefficient": (
                args.intent_consistency_coefficient
            ),
            "intent_risk_log_gain": args.intent_risk_log_gain,
            "critic_observation_dim": trainer.observation_dim,
            "actor_observation_dim": trainer.actor_observation_dim,
            "subslot_critic_input_dim": (
                trainer.critic.input_dim
                if args.subslot_critic
                else trainer.num_agents * trainer.observation_dim
            ),
            "interference_penalty_weight": (
                config.interference_penalty_weight
            ),
            "smooth_interference_penalty_enabled": (
                config.smooth_interference_penalty_enabled
            ),
            "shared_subslot_interference_penalty_enabled": (
                config.shared_subslot_interference_penalty_enabled
            ),
            "shared_subslot_team_weight": config.shared_subslot_team_weight,
            "inter_bs_smooth_penalty_scale_db": (
                config.inter_bs_smooth_penalty_scale_db
            ),
            "interference_penalty_warmup_updates": (
                args.interference_penalty_warmup_updates
            ),
            "interference_penalty_ramp_updates": (
                args.interference_penalty_ramp_updates
            ),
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
            "suspicious_observation_enabled": (
                config.suspicious_observation_enabled
            ),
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
            "physical": physical_metadata,
        },
    )
    print("文档式搜索：无初始先验，检测后解锁Oracle状态")
    print("每组8波束，19组/周期，380 ms/周期，8周期/场景")
    print(
        f"反馈={args.feedback_mode}，检测模式={args.detection_mode}，"
        f"训练设备={trainer.device}，目标数={config.initial_target_count}"
    )
    print(
        f"Actor逐子槽差异信用权重={args.subslot_credit_weight:g}"
        "（0表示旧的整组同优势方式）"
    )
    print(
        f"Actor动态子槽上下文={'开启' if args.subslot_context else '关闭'}，"
        f"Actor/Critic输入维数="
        f"{trainer.actor_observation_dim}/{trainer.observation_dim}"
    )
    print(
        f"两阶段意图共享={'开启' if args.intent_sharing else '关闭'}，"
        "风险图维数="
        f"{config.action_count if args.intent_sharing else 0}"
    )
    print(
        f"集中式子槽Critic={'开启' if args.subslot_critic else '关闭'}，"
        f"实际Critic输入维数="
        f"{trainer.critic.input_dim if args.subslot_critic else trainer.num_agents * trainer.observation_dim}"
    )
    print(
        f"站间/本站其他目标干扰惩罚权重="
        f"{config.interference_penalty_weight:g}/"
        f"{config.other_target_interference_penalty_weight:g}，"
        f"损失尺度={config.inter_bs_interference_loss_scale_db:g}/"
        f"{config.other_target_interference_loss_scale_db:g} dB，"
        f"尾部比例={config.interference_tail_fraction:g}，"
        f"邻站干扰增强={config.inter_bs_interference_gain_db:g} dB"
    )
    print(
        f"逐子槽平滑站间惩罚="
        f"{'开启' if config.smooth_interference_penalty_enabled else '关闭'}，"
        f"全网共享="
        f"{'开启' if config.shared_subslot_interference_penalty_enabled else '关闭'}，"
        f"尺度={config.inter_bs_smooth_penalty_scale_db:g} dB，"
        f"预热/线性升权={args.interference_penalty_warmup_updates}/"
        f"{args.interference_penalty_ramp_updates} 次更新"
    )
    print(
        f"可疑信号观测={'开启' if config.suspicious_observation_enabled else '关闭'}，"
        f"候选Pfa={config.suspicious_false_alarm_probability:g}，"
        f"背景单元={config.suspicious_background_cell_count}，"
        f"邻近候选={'开启' if config.suspicious_neighbor_observation_enabled else '关闭'}，"
        f"半径={config.suspicious_neighbor_radius}，"
        f"衰减={config.suspicious_neighbor_decay:g}，"
        f"主覆盖候选={'开启' if config.suspicious_coverage_observation_enabled else '关闭'}，"
        f"每轴采样={config.suspicious_coverage_samples_per_axis}，"
        f"测量后验v4={'开启' if config.suspicious_measurement_observation_enabled else '关闭'}，"
        f"Top-K={config.suspicious_measurement_top_k}"
    )
    if physical_metadata is not None:
        print(
            f"物理配置={physical_metadata['profile_id']} "
            f"({physical_metadata['status']})，物理设备={physical_metadata['physics_device']}"
        )

    best_score = existing_best_score(log_path)
    sequential_validation_cache: dict[int, tuple[object, dict]] = {}
    random_validation_cache: dict[int, tuple[object, dict]] = {}
    for scene_index in range(completed_scenes, args.scenes):
        scene_seed = args.seed + scene_index
        if args.scenario_profile != "fixed-1095-debug":
            trainer.begin_scene(seed=scene_seed)
        for cycle_index in range(config.windows_per_scene):
            if args.scenario_profile == "fixed-1095-debug":
                # 固定调试阶段每周期完整重放物理随机流，只更新网络参数。
                scene_seed = args.seed
                trainer.begin_scene(seed=scene_seed)
            effective_interference_weight = (
                scheduled_interference_penalty_weight(
                    config.interference_penalty_weight,
                    trainer.update_count,
                    args.interference_penalty_warmup_updates,
                    args.interference_penalty_ramp_updates,
                )
            )
            trainer.environment.set_interference_penalty_weight(
                effective_interference_weight
            )
            synchronize_cuda()
            cycle_started = time.perf_counter()
            rollout = trainer.collect_cycle()
            synchronize_cuda()
            rollout_finished = time.perf_counter()
            metrics = trainer.update(rollout)
            synchronize_cuda()
            update_finished = time.perf_counter()
            rollout_elapsed_s = rollout_finished - cycle_started
            update_elapsed_s = update_finished - rollout_finished
            record = {
                "event": "cycle_update",
                "scene": scene_index + 1,
                "cycle": cycle_index + 1,
                "scene_seed": scene_seed,
                "update_count": trainer.update_count,
                "effective_interference_penalty_weight": (
                    effective_interference_weight
                ),
                "rollout_elapsed_s": rollout_elapsed_s,
                "update_elapsed_s": update_elapsed_s,
                "cycle_elapsed_s": update_finished - cycle_started,
                **metrics,
            }
            append_jsonl(log_path, record)
            print(
                f"场景 {scene_index + 1}/{args.scenes}，"
                f"周期 {cycle_index + 1}/8，"
                f"reward={metrics['mean_team_reward']:.5f}，"
                f"actor_loss={metrics['actor_loss']:.4f}，"
                f"critic_loss={metrics['critic_loss']:.4f}，"
                f"站间/其他目标损失="
                f"{metrics['mean_inter_bs_sinr_loss_tail_db']:.4f}/"
                f"{metrics['mean_other_target_sinr_loss_tail_db']:.4f} dB，"
                f"规避得分={metrics['mean_interference_avoidance_score']:.2f}，"
                f"当前站间权重={effective_interference_weight:.5f}，"
                f"惩罚={metrics['mean_interference_penalty']:.5f}，"
                f"可疑分数={metrics['mean_suspicious_signal_score']:.5f}，"
                f"邻近候选均值={metrics['mean_suspicious_neighbor_score']:.5f}，"
                f"邻近候选最大={metrics['max_suspicious_neighbor_score']:.5f}，"
                f"主覆盖候选均值={metrics['mean_suspicious_coverage_score']:.5f}，"
                f"主覆盖候选最大={metrics['max_suspicious_coverage_score']:.5f}，"
                f"v4测量数={metrics['mean_suspicious_measurement_count']:.2f}，"
                f"v4后验最大={metrics['max_suspicious_measurement_posterior']:.5f}，"
                f"物理采样={rollout_elapsed_s:.2f}s，"
                f"PPO={update_elapsed_s:.2f}s"
            )

        completed = scene_index + 1
        trainer.save_checkpoint(
            latest_path,
            completed_scenes=completed,
            physical_profile_id=physical_profile_id,
            scenario_profile=args.scenario_profile,
        )
        should_validate = (
            completed % args.validation_every == 0
            or completed == args.scenes
        )
        if not should_validate:
            print(
                f"场景边界断点：{latest_path}；"
                f"本场景按 validation-every={args.validation_every} 跳过验证"
            )
            continue
        validation_started = time.perf_counter()
        mappo_validation_elapsed_s = 0.0
        sequential_validation_elapsed_s = 0.0
        sequential_cache_hits = 0
        random_validation_elapsed_s = 0.0
        random_cache_hits = 0
        seed_results = []
        for validation_seed in validation_seeds:
            mappo_started = time.perf_counter()
            mappo_environment, _ = build_environment(config, args)
            mappo = evaluate_actor_cycle(
                trainer.actor,
                mappo_environment,
                trainer.device,
                seed=validation_seed,
                deterministic=True,
                intent_actor=trainer.intent_actor,
                intent_risk_log_gain=trainer.training_config.intent_risk_log_gain,
                evaluation_cycles=args.validation_cycles,
            )
            synchronize_cuda()
            mappo_validation_elapsed_s += time.perf_counter() - mappo_started
            mappo_conditional = conditional_discovery_metrics(
                mappo,
                mappo_environment,
            )

            if validation_seed not in sequential_validation_cache:
                sequential_started = time.perf_counter()
                sequential_environment, _ = build_environment(config, args)
                sequential = evaluate_sequential_cycle(
                    sequential_environment,
                    seed=validation_seed,
                    evaluation_cycles=args.validation_cycles,
                )
                synchronize_cuda()
                sequential_validation_elapsed_s += (
                    time.perf_counter() - sequential_started
                )
                sequential_validation_cache[validation_seed] = (
                    sequential,
                    conditional_discovery_metrics(
                        sequential,
                        sequential_environment,
                    ),
                )
            else:
                sequential_cache_hits += 1
            sequential, sequential_conditional = (
                sequential_validation_cache[validation_seed]
            )

            if validation_seed not in random_validation_cache:
                random_started = time.perf_counter()
                random_environment, _ = build_environment(config, args)
                random_baseline = evaluate_random_without_replacement_cycle(
                    random_environment,
                    seed=validation_seed,
                    evaluation_cycles=args.validation_cycles,
                )
                synchronize_cuda()
                random_validation_elapsed_s += (
                    time.perf_counter() - random_started
                )
                random_validation_cache[validation_seed] = (
                    random_baseline,
                    conditional_discovery_metrics(
                        random_baseline,
                        random_environment,
                    ),
                )
            else:
                random_cache_hits += 1
            random_baseline, random_conditional = random_validation_cache[
                validation_seed
            ]
            seed_results.append(
                {
                    "seed": validation_seed,
                    "evaluation_cycles": args.validation_cycles,
                    "mappo_cycle_new_detection_counts": (
                        mappo.cycle_new_detection_counts.tolist()
                    ),
                    "mappo_cycle_conditional_discovery_auc": (
                        mappo.cycle_conditional_discovery_auc.tolist()
                    ),
                    "sequential_cycle_new_detection_counts": (
                        sequential.cycle_new_detection_counts.tolist()
                    ),
                    "random_cycle_new_detection_counts": (
                        random_baseline.cycle_new_detection_counts.tolist()
                    ),
                    "coverable_target_count": mappo_conditional[
                        "coverable_target_count"
                    ],
                    "mappo_conditional_discovery_auc": mappo_conditional[
                        "conditional_discovery_auc"
                    ],
                    "mappo_conditional_final_detection_rate": (
                        mappo_conditional["conditional_final_detection_rate"]
                    ),
                    "mappo_interference_avoidance_score": (
                        mappo.interference_avoidance_score
                    ),
                    "mappo_inter_bs_interference_avoidance_score": (
                        mappo.inter_bs_interference_avoidance_score
                    ),
                    "mappo_inter_bs_sinr_loss_tail_db_mean": (
                        mappo.inter_bs_sinr_loss_tail_db_mean
                    ),
                    "mappo_combined_interference_sinr_loss_tail_db_mean": (
                        mappo.combined_interference_sinr_loss_tail_db_mean
                    ),
                    "mappo_duplicate_detection_count": (
                        mappo.duplicate_detection_count
                    ),
                    "sequential_conditional_discovery_auc": (
                        sequential_conditional["conditional_discovery_auc"]
                    ),
                    "sequential_conditional_final_detection_rate": (
                        sequential_conditional[
                            "conditional_final_detection_rate"
                        ]
                    ),
                    "sequential_interference_avoidance_score": (
                        sequential.interference_avoidance_score
                    ),
                    "sequential_inter_bs_interference_avoidance_score": (
                        sequential.inter_bs_interference_avoidance_score
                    ),
                    "sequential_inter_bs_sinr_loss_tail_db_mean": (
                        sequential.inter_bs_sinr_loss_tail_db_mean
                    ),
                    "sequential_combined_interference_sinr_loss_tail_db_mean": (
                        sequential.combined_interference_sinr_loss_tail_db_mean
                    ),
                    "sequential_duplicate_detection_count": (
                        sequential.duplicate_detection_count
                    ),
                    "random_conditional_discovery_auc": (
                        random_conditional["conditional_discovery_auc"]
                    ),
                    "random_conditional_final_detection_rate": (
                        random_conditional["conditional_final_detection_rate"]
                    ),
                    "random_interference_avoidance_score": (
                        random_baseline.interference_avoidance_score
                    ),
                    "random_inter_bs_interference_avoidance_score": (
                        random_baseline.inter_bs_interference_avoidance_score
                    ),
                    "random_inter_bs_sinr_loss_tail_db_mean": (
                        random_baseline.inter_bs_sinr_loss_tail_db_mean
                    ),
                    "random_combined_interference_sinr_loss_tail_db_mean": (
                        random_baseline.combined_interference_sinr_loss_tail_db_mean
                    ),
                    "random_duplicate_detection_count": (
                        random_baseline.duplicate_detection_count
                    ),
                }
            )

        validation_summary = aggregate_multiseed_validation(
            seed_results,
            args.validation_stability_coefficient,
            args.validation_min_eligible_seeds,
            args.validation_min_conditional_auc,
        )
        validation_finished = time.perf_counter()
        selection_score = float(validation_summary["selection_score"])
        append_jsonl(
            log_path,
            {
                "event": "validation",
                "scene": completed,
                "seeds": validation_seeds,
                "seed_count": len(validation_seeds),
                "evaluation_cycles": args.validation_cycles,
                "detection_mode": args.detection_mode,
                "mappo_validation_elapsed_s": mappo_validation_elapsed_s,
                "sequential_validation_elapsed_s": (
                    sequential_validation_elapsed_s
                ),
                "sequential_baseline_cache_hits": sequential_cache_hits,
                "random_validation_elapsed_s": random_validation_elapsed_s,
                "random_baseline_cache_hits": random_cache_hits,
                "validation_elapsed_s": (
                    validation_finished - validation_started
                ),
                "selection_max_detection_rate_drop": (
                    MAX_VALIDATION_DETECTION_RATE_DROP
                ),
                "selection_min_conditional_auc": (
                    args.validation_min_conditional_auc
                ),
                "selection_min_eligible_seeds": (
                    args.validation_min_eligible_seeds
                ),
                "selection_stability_coefficient": (
                    args.validation_stability_coefficient
                ),
                "selection_metric": (
                    "paired_inter_bs_avoidance_delta_mean_minus_k_std_"
                    "subject_to_detection_and_nonnegative_gain_constraints"
                ),
                "seed_results": seed_results,
                **validation_summary,
            },
        )
        if (
            validation_summary["selection_eligible"]
            and selection_score > best_score
        ):
            best_score = selection_score
            trainer.save_checkpoint(
                best_path,
                completed_scenes=completed,
                physical_profile_id=physical_profile_id,
                scenario_profile=args.scenario_profile,
            )
        print(
            f"{len(validation_seeds)}种子中间验证："
            f"条件AUC="
            f"{validation_summary['mappo_conditional_discovery_auc_mean']:.4f}，"
            f"最终发现率差="
            f"{validation_summary['detection_rate_delta_mean']:+.4f}，"
            f"合格种子="
            f"{validation_summary['eligible_seed_count']}/"
            f"{len(validation_seeds)}，"
            f"规避得分MAPPO/顺序="
            f"{validation_summary['mappo_interference_avoidance_score_mean']:.2f}/"
            f"{validation_summary['sequential_interference_avoidance_score_mean']:.2f}，"
            f"随机不放回="
            f"{validation_summary['random_interference_avoidance_score_mean']:.2f}，"
            f"规避标准差="
            f"{validation_summary['mappo_interference_avoidance_score_std']:.2f}，"
            f"选择分数={selection_score:+.4f}，"
            f"验证耗时={validation_finished - validation_started:.2f}s"
        )
        print(f"场景边界断点：{latest_path}")
    print(f"训练完成：{args.scenes} 个场景，{trainer.update_count} 次MAPPO更新")


if __name__ == "__main__":
    main()
