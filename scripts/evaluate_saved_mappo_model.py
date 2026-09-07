"""Evaluate a saved ISAC19 MAPPO model directory.

Example:
    py -3 scripts\\evaluate_saved_mappo_model.py ^
        --model-dir outputs\\ISAC19_mmWave_MAPPO_element_pattern\\saved_models\\isac19_mappo_model_20260714_125301 ^
        --episodes 50
"""

import argparse
import json
import os
import sys

import numpy as np
import torch


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RL_DIR = os.path.join(REPO_ROOT, "src", "rl")
if RL_DIR not in sys.path:
    sys.path.insert(0, RL_DIR)

from ISAC19_mmWave_MAPPO_cooperative_scanning import (  # noqa: E402
    ISAC19Constants,
    ISAC19Environment,
    MAPPOTrainer,
    RoundRobinBaseline,
    SeedManager,
)


def load_config(model_dir: str) -> dict:
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Missing config.json: {config_path}")
    with open(config_path, "r", encoding="utf-8") as file:
        return json.load(file)


def build_constants(config: dict) -> ISAC19Constants:
    constants = ISAC19Constants()
    constants.load_mode = config.get("load_mode", constants.load_mode)
    constants.antenna_model = config.get("antenna_model", constants.antenna_model)
    if "action_mask_top_k" in config:
        constants.action_mask_top_k = config["action_mask_top_k"]
    if "discovery_threshold_db" in config:
        constants.sinr_discovery_threshold_db = float(config["discovery_threshold_db"])
    if "soft_detection_temperature_db" in config:
        constants.soft_detection_temperature_db = float(config["soft_detection_temperature_db"])
    if "element_pattern_power" in config:
        constants.element_pattern_power = float(config["element_pattern_power"])
    if "back_lobe_attenuation_db" in config:
        constants.back_lobe_attenuation_db = float(config["back_lobe_attenuation_db"])
    return constants


def load_saved_weights(trainer: MAPPOTrainer, model_dir: str) -> None:
    actor_path = os.path.join(model_dir, "shared_actor.pth")
    critic_path = os.path.join(model_dir, "central_critic.pth")
    if not os.path.isfile(actor_path):
        raise FileNotFoundError(f"Missing shared_actor.pth: {actor_path}")
    if not os.path.isfile(critic_path):
        raise FileNotFoundError(f"Missing central_critic.pth: {critic_path}")

    trainer.actor.load_state_dict(torch.load(actor_path, map_location="cpu"))
    trainer.critic.load_state_dict(torch.load(critic_path, map_location="cpu"))
    trainer.actor.eval()
    trainer.critic.eval()


def print_comparison(mappo_results: dict, rr_results: dict) -> None:
    min_improvement = (
        (mappo_results["min_sinr"] - rr_results["min_sinr"])
        / max(abs(rr_results["min_sinr"]), 1e-12)
        * 100
    )
    avg_improvement = (
        (mappo_results["avg_sinr"] - rr_results["avg_sinr"])
        / max(abs(rr_results["avg_sinr"]), 1e-12)
        * 100
    )
    paired = np.asarray(mappo_results["episode_min_sinr_values"]) - np.asarray(
        rr_results["episode_min_sinr_values"]
    )
    wins = paired > np.maximum(1e-12, np.abs(rr_results["episode_min_sinr_values"]) * 1e-9)

    print("\n" + "=" * 40)
    print("Saved MAPPO vs Round-Robin")
    print("=" * 40)
    print(f"min SINR提升: {min_improvement:.2f}%")
    print(f"avg SINR提升: {avg_improvement:.2f}%")
    print(f"MAPPO发现率: {mappo_results['discovery_rate']:.2%}")
    print(f"Round-Robin发现率: {rr_results['discovery_rate']:.2%}")
    print(f"配对min SINR胜率: {wins.mean()*100:.1f}% ({wins.sum()}/{len(wins)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved ISAC19 MAPPO model.")
    parser.add_argument("--model-dir", required=True, help="Directory containing shared_actor.pth/config.json.")
    parser.add_argument("--episodes", type=int, default=50, help="Number of evaluation episodes.")
    parser.add_argument("--seed", type=int, default=20260720, help="Base seed used to create evaluation scenes.")
    args = parser.parse_args()

    model_dir = os.path.abspath(args.model_dir)
    config = load_config(model_dir)
    constants = build_constants(config)

    print(f"加载模型目录: {model_dir}")
    print(f"天线模型: {constants.antenna_model}")
    print(f"负载模式: {constants.load_mode}")
    print(f"发现门限: {constants.sinr_discovery_threshold_db:.1f} dB")
    print(f"评估episodes: {args.episodes}")

    trainer = MAPPOTrainer(constants, use_fixed_seed=True, base_seed=args.seed)
    load_saved_weights(trainer, model_dir)

    eval_seed = trainer.seed_manager.get_evaluation_seed()
    mappo_results = trainer.evaluate(num_episodes=args.episodes, eval_seed=eval_seed)
    rr_env = ISAC19Environment(constants, SeedManager(eval_seed))
    rr_results = RoundRobinBaseline(constants).evaluate(num_episodes=args.episodes, eval_env=rr_env)
    print_comparison(mappo_results, rr_results)


if __name__ == "__main__":
    main()
