"""离线评价固定1095文档搜索策略的站间干扰SINR损失。"""

import argparse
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
from document_search_baselines import SequentialDocumentSearchPolicy  # noqa: E402
from document_search_environment import (  # noqa: E402
    DocumentSearchConfig,
    DocumentSearchEnvironment,
)
from document_search_evaluation import (  # noqa: E402
    _actor_group_actions,
    restore_checkpoint_environment_config,
)
from document_search_mappo import DocumentSearchMAPPOTrainer  # noqa: E402
from document_search_physics import (  # noqa: E402
    DocumentSearchPhysicalFeedback,
    summarize_inter_bs_loss,
)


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
        description="比较固定1095目标MAPPO与顺序扫描的InterBSLoss95"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--physical-profile",
        type=Path,
        default=PROFILE,
        help="物理配置JSON；完整多径断点必须传入训练时使用的同一文件",
    )
    parser.add_argument("--seed", type=int, default=20360807)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--physics-device", choices=("cpu", "cuda"), default="cuda"
    )
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def build_physical_environment(
    config: DocumentSearchConfig,
    physics_device: str,
    profile_path: Path = PROFILE,
) -> tuple[
    DocumentSearchEnvironment,
    DocumentSearchPhysicalFeedback,
    str,
]:
    profile = load_physical_profile(profile_path, config)
    feedback = DocumentSearchPhysicalFeedback(
        config=config,
        pattern_path=PATTERN,
        parameters=profile.link_parameters,
        device=physics_device,
        collect_diagnostics=True,
        collect_beam_gain_diagnostics=False,
    )
    return DocumentSearchEnvironment(config, feedback), feedback, profile.profile_id


def evaluate_cycle(
    environment: DocumentSearchEnvironment,
    feedback: DocumentSearchPhysicalFeedback,
    seed: int,
    action_provider,
) -> dict[str, object]:
    observations, _ = environment.reset(seed=seed)
    state = environment.privileged_state()
    coverable = int(
        np.count_nonzero(
            np.any(
                environment.detection_candidate_mask(
                    state["target_positions_m"]
                ),
                axis=1,
            )
        )
    )
    cumulative = []
    diagnostics = []
    discovered = 0.0
    inter_bs_loss_db = []
    other_target_loss_db = []
    combined_loss_db = []
    for _ in range(environment.config.slots_per_window):
        actions = action_provider(observations, environment.action_masks())
        observations, _, _, _, info = environment.step(actions)
        # 发现率只统计新发现目标，不能把训练用的干扰惩罚混入AUC。
        discovered += float(info["group_fused_new_detection_count"])
        cumulative.append(discovered)
        inter_bs_loss_db.append(
            float(info["group_mean_inter_bs_sinr_loss_tail_db"])
        )
        other_target_loss_db.append(
            float(info["group_mean_other_target_sinr_loss_tail_db"])
        )
        combined_loss_db.append(
            float(info["group_mean_combined_interference_sinr_loss_tail_db"])
        )
        diagnostics.extend(feedback.last_group_diagnostics())

    curve = np.asarray(cumulative, dtype=np.float64)
    result = summarize_inter_bs_loss(diagnostics)
    result.update(
        {
            "coverable_target_count": coverable,
            "geometric_coverage_rate": (
                coverable / environment.config.initial_target_count
            ),
            "all_target_discovery_auc": float(
                np.mean(curve / environment.config.initial_target_count)
            ),
            "conditional_discovery_auc": float(
                np.mean(curve / max(coverable, 1))
            ),
            "all_target_final_detection_rate": float(
                curve[-1] / environment.config.initial_target_count
            ),
            "conditional_final_detection_rate": float(
                curve[-1] / max(coverable, 1)
            ),
            "inter_bs_sinr_loss_tail_db_mean": float(
                np.mean(inter_bs_loss_db)
            ),
            "other_target_sinr_loss_tail_db_mean": float(
                np.mean(other_target_loss_db)
            ),
            "combined_interference_sinr_loss_tail_db_mean": float(
                np.mean(combined_loss_db)
            ),
            "interference_avoidance_score": float(
                100.0 / (1.0 + np.mean(combined_loss_db))
            ),
        }
    )
    return result


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") != "document-search-mappo-v1":
        raise ValueError("断点不是文档式搜索MAPPO v1格式")

    saved_environment = payload["environment_config"]
    config = restore_checkpoint_environment_config(saved_environment)
    saved_training = MAPPOConfig(**payload["training_config"])
    training = replace(saved_training, device=args.device)
    actor_environment, actor_feedback, physical_profile_id = build_physical_environment(
        config, args.physics_device, args.physical_profile
    )
    trainer = DocumentSearchMAPPOTrainer(
        environment_config=config,
        environment=actor_environment,
        training_config=training,
        seed=int(payload.get("update_count", 0)) + args.seed,
    )
    trainer.load_checkpoint(
        checkpoint,
        expected_physical_profile_id=physical_profile_id,
    )
    generator = torch.Generator(device=trainer.device).manual_seed(
        args.seed ^ 0xA271
    )

    def actor_actions(observations: np.ndarray, masks: np.ndarray) -> np.ndarray:
        return _actor_group_actions(
            trainer.actor,
            observations,
            masks,
            actor_environment,
            config.beams_per_group,
            trainer.device,
            args.deterministic,
            generator,
            intent_actor=trainer.intent_actor,
            intent_risk_log_gain=training.intent_risk_log_gain,
        )

    actor_result = evaluate_cycle(
        actor_environment,
        actor_feedback,
        args.seed,
        actor_actions,
    )

    (
        sequential_environment,
        sequential_feedback,
        _,
    ) = build_physical_environment(
        config, args.physics_device, args.physical_profile
    )
    sequential_policy = SequentialDocumentSearchPolicy(config.beams_per_group)
    sequential_result = evaluate_cycle(
        sequential_environment,
        sequential_feedback,
        args.seed,
        lambda _observations, masks: sequential_policy.act_group(masks),
    )
    report = {
        "checkpoint": str(checkpoint),
        "seed": args.seed,
        "actor_execution": "argmax" if args.deterministic else "sampled",
        "definition": (
            "分别移除站间直达+双基地干扰、本站其他目标反射干扰，计算最差5%"
            "目标的SINR损失；规避得分=100/(1+两类合计损失dB)"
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
        "mappo": actor_result,
        "sequential": sequential_result,
    }
    output = (
        args.output.resolve()
        if args.output is not None
        else checkpoint.parents[1] / "inter_bs_evaluation.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"结果已保存：{output}")


if __name__ == "__main__":
    main()
