"""只读评价v4候选后验对未发现目标主覆盖波束的离线可分性。"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_physical_profiles import load_physical_profile  # noqa: E402
from document_search_baselines import (  # noqa: E402
    SequentialDocumentSearchPolicy,
)
from document_search_environment import (  # noqa: E402
    DocumentSearchConfig,
    DocumentSearchEnvironment,
)
from document_search_information_diagnostics import (  # noqa: E402
    summarize_candidate_information,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "不训练网络；用特权主覆盖标签离线诊断v4候选后验的"
            "ROC-AUC、Precision@K和随机提升"
        )
    )
    parser.add_argument("--seeds", default="20360808")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--groups",
        type=int,
        default=18,
        help="每个seed评价的搜索组数；默认避开周期完成后的掩码重置点",
    )
    parser.add_argument(
        "--physics-device", choices=("cpu", "cuda"), default="cuda"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT
            / "outputs"
            / "document_search"
            / "suspicious_measurement_v4_information.json"
        ),
    )
    return parser.parse_args()


def parse_seeds(raw: str) -> list[int]:
    seeds = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not seeds:
        raise ValueError("至少需要一个评价seed")
    return seeds


def build_environment(device: str) -> DocumentSearchEnvironment:
    config = DocumentSearchConfig.random_1095_training(
        suspicious_observation_enabled=True,
        suspicious_measurement_observation_enabled=True,
    )
    profile = load_physical_profile(PROFILE, config)
    feedback = DocumentSearchPhysicalFeedback(
        config=config,
        pattern_path=PATTERN,
        parameters=profile.link_parameters,
        device=device,
        collect_diagnostics=False,
        collect_beam_gain_diagnostics=False,
    )
    return DocumentSearchEnvironment(config, feedback)


def evaluate_seed(
    environment: DocumentSearchEnvironment,
    seed: int,
    groups: int,
    top_k: int,
) -> tuple[list[dict[str, float | int | None]], np.ndarray, np.ndarray]:
    observations, _ = environment.reset(seed=seed)
    del observations
    policy = SequentialDocumentSearchPolicy(environment.config.beams_per_group)
    records = []
    all_scores = []
    all_labels = []
    posterior_slice = environment.observation_layout[
        "beam_suspicious_measurement_posterior"
    ]
    for group_index in range(groups):
        actions = policy.act_group(environment.action_masks())
        observations, _, terminated, _, _ = environment.step(actions)
        labels = environment.privileged_undiscovered_primary_beam_labels()
        available = environment.action_masks()
        posterior = observations[:, posterior_slice]
        for station in range(environment.config.num_base_stations):
            station_available = available[station]
            if not np.any(station_available):
                continue
            score = posterior[station, station_available]
            label = labels[station, station_available]
            summary = summarize_candidate_information(score, label, top_k)
            records.append(
                {
                    "seed": seed,
                    "group": group_index + 1,
                    "station": station,
                    **summary,
                }
            )
            all_scores.append(score)
            all_labels.append(label)
        if terminated:
            break
    return records, np.concatenate(all_scores), np.concatenate(all_labels)


def main() -> None:
    args = parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k必须为正整数")
    if not 1 <= args.groups < 19:
        raise ValueError("--groups必须位于[1, 18]")
    environment = build_environment(args.physics_device)
    records = []
    all_scores = []
    all_labels = []
    for seed in parse_seeds(args.seeds):
        seed_records, seed_scores, seed_labels = evaluate_seed(
            environment, seed, args.groups, args.top_k
        )
        records.extend(seed_records)
        all_scores.append(seed_scores)
        all_labels.append(seed_labels)
    aggregate = summarize_candidate_information(
        np.concatenate(all_scores),
        np.concatenate(all_labels),
        args.top_k,
    )
    auc_values = np.asarray(
        [record["roc_auc"] for record in records if record["roc_auc"] is not None],
        dtype=np.float64,
    )
    precision_values = np.asarray(
        [record["precision_at_k"] for record in records], dtype=np.float64
    )
    lift_values = np.asarray(
        [
            record["precision_lift_vs_random"]
            for record in records
            if record["precision_lift_vs_random"] is not None
        ],
        dtype=np.float64,
    )
    per_seed = []
    for seed in parse_seeds(args.seeds):
        seed_records = [record for record in records if record["seed"] == seed]
        seed_auc = np.asarray(
            [
                record["roc_auc"]
                for record in seed_records
                if record["roc_auc"] is not None
            ],
            dtype=np.float64,
        )
        seed_precision = np.asarray(
            [record["precision_at_k"] for record in seed_records],
            dtype=np.float64,
        )
        seed_lift = np.asarray(
            [
                record["precision_lift_vs_random"]
                for record in seed_records
                if record["precision_lift_vs_random"] is not None
            ],
            dtype=np.float64,
        )
        per_seed.append(
            {
                "seed": seed,
                "snapshot_mean_roc_auc": (
                    float(np.mean(seed_auc)) if seed_auc.size else None
                ),
                "snapshot_mean_precision_at_k": float(
                    np.mean(seed_precision)
                ),
                "snapshot_mean_precision_lift_vs_random": (
                    float(np.mean(seed_lift)) if seed_lift.size else None
                ),
                "valid_auc_snapshot_count": int(seed_auc.size),
            }
        )
    pooled_candidate_summary = {
        key: value
        for key, value in aggregate.items()
        if key
        not in {
            "top_k",
            "precision_at_k",
            "precision_lift_vs_random",
        }
    }
    report = {
        "diagnostic": "privileged-undiscovered-primary-beam-v1",
        "label_scope": (
            "标签只用于离线诊断：未发现且满足距离/扇区条件目标的标称主覆盖波束；"
            "不是Actor输入，也不是精确的下一次伯努利新增检测反事实。"
        ),
        "seeds": parse_seeds(args.seeds),
        "groups_per_seed": args.groups,
        "top_k": args.top_k,
        "pooled_candidates": pooled_candidate_summary,
        "snapshot_mean_roc_auc": (
            float(np.mean(auc_values)) if auc_values.size else None
        ),
        "snapshot_std_roc_auc": (
            float(np.std(auc_values)) if auc_values.size else None
        ),
        "snapshot_mean_precision_at_k": float(np.mean(precision_values)),
        "snapshot_mean_precision_lift_vs_random": (
            float(np.mean(lift_values)) if lift_values.size else None
        ),
        "seed_precision_lift_win_rate": float(
            np.mean(
                [
                    row["snapshot_mean_precision_lift_vs_random"] > 1.0
                    for row in per_seed
                    if row["snapshot_mean_precision_lift_vs_random"] is not None
                ]
            )
        ),
        "per_seed": per_seed,
        "records": records,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, ensure_ascii=False, indent=2))
    print(f"结果已保存：{output}")


if __name__ == "__main__":
    main()
