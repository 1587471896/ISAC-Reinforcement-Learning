"""固定1095文档搜索断点的多seed配对评价汇总。"""

import numpy as np


METRIC_NAMES = (
    "conditional_discovery_auc",
    "conditional_discovery_physical_time_auc",
    "evaluation_physical_duration_s",
    "mean_discovery_delay_after_first_coverable_s",
    "median_discovery_delay_after_first_coverable_s",
    "mean_capped_discovery_delay_after_first_coverable_s",
    "time_to_50pct_coverable_s",
    "time_to_80pct_coverable_s",
    "time_to_90pct_coverable_s",
    "all_target_discovery_auc",
    "conditional_final_detection_rate",
    "all_target_final_detection_rate",
    "raw_detection_count",
    "duplicate_detection_count",
    "full_cycle_redundant_detection_count",
    "range_300_600_target_count",
    "range_300_600_discovery_auc",
    "range_300_600_final_detection_rate",
    "range_600_800_target_count",
    "range_600_800_discovery_auc",
    "range_600_800_final_detection_rate",
    "range_800_1000_target_count",
    "range_800_1000_discovery_auc",
    "range_800_1000_final_detection_rate",
    "inter_bs_pd_loss_tail_mean",
    "inter_bs_pd_loss_tail_max",
    "inter_bs_sinr_loss_tail_db_mean",
    "other_target_sinr_loss_tail_db_mean",
    "combined_interference_sinr_loss_tail_db_mean",
    "inter_bs_interference_avoidance_score",
    "interference_avoidance_score",
)


def summarize_multiseed_results(
    records: list[dict[str, object]],
) -> dict[str, object]:
    """按策略汇总多seed均值/标准差，并计算MAPPO相对随机基线表现。"""
    if not records:
        raise ValueError("多seed评价记录不能为空")
    policy_names = tuple(records[0]["policies"].keys())
    policies = {}
    for policy_name in policy_names:
        policy_summary = {}
        for metric in METRIC_NAMES:
            values = [
                float(record["policies"][policy_name][metric])
                for record in records
                if (
                    metric in record["policies"][policy_name]
                    and record["policies"][policy_name][metric] is not None
                )
            ]
            if not values:
                continue
            array = np.asarray(values, dtype=np.float64)
            policy_summary[f"{metric}_mean"] = float(np.mean(array))
            policy_summary[f"{metric}_std"] = float(np.std(array))
        policies[policy_name] = policy_summary

    comparison = {}
    random_name = "random_without_replacement"
    if "mappo" in policy_names and random_name in policy_names:
        mappo_auc = np.asarray(
            [
                record["policies"]["mappo"]["conditional_discovery_auc"]
                for record in records
            ],
            dtype=np.float64,
        )
        random_auc = np.asarray(
            [
                record["policies"][random_name]["conditional_discovery_auc"]
                for record in records
            ],
            dtype=np.float64,
        )
        delta = mappo_auc - random_auc
        comparison = {
            "conditional_auc_mean_delta": float(np.mean(delta)),
            "conditional_auc_std_delta": float(np.std(delta)),
            "conditional_auc_win_rate": float(np.mean(delta > 0.0)),
            "conditional_auc_tie_rate": float(np.mean(delta == 0.0)),
            "per_seed_delta": delta.tolist(),
        }
        if all(
            "inter_bs_pd_loss_tail_mean" in record["policies"]["mappo"]
            and "inter_bs_pd_loss_tail_mean"
            in record["policies"][random_name]
            for record in records
        ):
            mappo_interference = np.asarray(
                [
                    record["policies"]["mappo"][
                        "inter_bs_pd_loss_tail_mean"
                    ]
                    for record in records
                ],
                dtype=np.float64,
            )
            random_interference = np.asarray(
                [
                    record["policies"][random_name][
                        "inter_bs_pd_loss_tail_mean"
                    ]
                    for record in records
                ],
                dtype=np.float64,
            )
            interference_delta = mappo_interference - random_interference
            comparison.update(
                {
                    "inter_bs_pd_loss_tail_mean_delta": float(
                        np.mean(interference_delta)
                    ),
                    "inter_bs_pd_loss_tail_std_delta": float(
                        np.std(interference_delta)
                    ),
                    "inter_bs_pd_loss_tail_avoidance_win_rate": float(
                        np.mean(interference_delta < 0.0)
                    ),
                    "inter_bs_pd_loss_tail_per_seed_delta": (
                        interference_delta.tolist()
                    ),
                }
            )
        if all(
            "interference_avoidance_score" in record["policies"]["mappo"]
            and "interference_avoidance_score"
            in record["policies"][random_name]
            for record in records
        ):
            mappo_score = np.asarray(
                [
                    record["policies"]["mappo"][
                        "interference_avoidance_score"
                    ]
                    for record in records
                ],
                dtype=np.float64,
            )
            random_score = np.asarray(
                [
                    record["policies"][random_name][
                        "interference_avoidance_score"
                    ]
                    for record in records
                ],
                dtype=np.float64,
            )
            score_delta = mappo_score - random_score
            comparison.update(
                {
                    "interference_avoidance_score_mean_delta": float(
                        np.mean(score_delta)
                    ),
                    "interference_avoidance_score_std_delta": float(
                        np.std(score_delta)
                    ),
                    "interference_avoidance_score_win_rate": float(
                        np.mean(score_delta > 0.0)
                    ),
                    "interference_avoidance_score_per_seed_delta": (
                        score_delta.tolist()
                    ),
                }
            )
    suspicious_ablation = {}
    measured_name = "mappo_suspicious_measured"
    zero_name = "mappo_suspicious_zero"
    if measured_name in policy_names and zero_name in policy_names:
        paired_metrics = (
            "conditional_discovery_auc",
            "conditional_final_detection_rate",
            "raw_detection_count",
            "duplicate_detection_count",
        )
        for metric in paired_metrics:
            measured = np.asarray(
                [
                    record["policies"][measured_name][metric]
                    for record in records
                ],
                dtype=np.float64,
            )
            zero = np.asarray(
                [record["policies"][zero_name][metric] for record in records],
                dtype=np.float64,
            )
            delta = measured - zero
            short_name = (
                "conditional_auc"
                if metric == "conditional_discovery_auc"
                else metric
            )
            suspicious_ablation[f"{short_name}_mean_delta"] = float(
                np.mean(delta)
            )
            suspicious_ablation[f"{short_name}_std_delta"] = float(
                np.std(delta)
            )
            suspicious_ablation[f"{short_name}_per_seed_delta"] = delta.tolist()
            if metric == "conditional_discovery_auc":
                suspicious_ablation["conditional_auc_win_rate"] = float(
                    np.mean(delta > 0.0)
                )
                suspicious_ablation["conditional_auc_tie_rate"] = float(
                    np.mean(delta == 0.0)
                )
    return {
        "seed_count": len(records),
        "seeds": [int(record["seed"]) for record in records],
        "policies": policies,
        "mappo_vs_random": comparison,
        "suspicious_observation_ablation": suspicious_ablation,
    }
