"""无位置先验盲搜索训练任务的显式配置。"""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class BlindSearchTrainingProfile:
    """一次可复现训练任务所需的稳定参数。"""

    profile_id: str
    status: str
    feedback_mode: str
    scenes: int
    seed: int
    initial_target_count: int
    device: str
    physics_device: str
    hidden_dim: int
    ppo_epochs: int
    minibatch_size: int
    local_advantage_weight: float
    team_advantage_weight: float
    counterfactual_advantage_weight: float
    counterfactual_warmup_updates: int
    counterfactual_ramp_updates: int
    validation_interval_scenes: int
    validation_seeds: tuple[int, ...]
    slots_per_validation: int
    assumptions: dict[str, str]


class TrainingRunLog:
    """以逐行 JSON 追加训练事件，便于中断后继续分析。"""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()

    def append(self, record: dict) -> None:
        """原样保存一次窗口、验证或断点事件，并补充 UTC 时间。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **record,
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n"
            )
            stream.flush()

    def best_validation_score(self) -> float | None:
        """读取历史独立验证的最佳分数，供恢复训练继续比较。"""
        if not self.path.is_file():
            return None
        scores = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                score = float(record["score"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            if record.get("record_type") == "validation" and math.isfinite(score):
                scores.append(score)
        return max(scores) if scores else None


def load_training_profile(
    profile_path: str | Path,
) -> BlindSearchTrainingProfile:
    """严格加载训练配置，避免调试规模被误当成正式实验。"""
    path = Path(profile_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        mappo = data["mappo"]
        validation = data["validation"]
        profile = BlindSearchTrainingProfile(
            profile_id=str(data["profile_id"]),
            status=str(data["status"]),
            feedback_mode=str(data["feedback_mode"]),
            scenes=int(data["scenes"]),
            seed=int(data["seed"]),
            initial_target_count=int(data["initial_target_count"]),
            device=str(data["device"]),
            physics_device=str(data["physics_device"]),
            hidden_dim=int(mappo["hidden_dim"]),
            ppo_epochs=int(mappo["ppo_epochs"]),
            minibatch_size=int(mappo["minibatch_size"]),
            local_advantage_weight=float(
                mappo["local_advantage_weight"]
            ),
            team_advantage_weight=float(
                mappo["team_advantage_weight"]
            ),
            counterfactual_advantage_weight=float(
                mappo.get("counterfactual_advantage_weight", 0.0)
            ),
            counterfactual_warmup_updates=int(
                mappo.get("counterfactual_warmup_updates", 8)
            ),
            counterfactual_ramp_updates=int(
                mappo.get("counterfactual_ramp_updates", 16)
            ),
            validation_interval_scenes=int(
                validation["interval_scenes"]
            ),
            validation_seeds=tuple(
                int(seed) for seed in validation["seeds"]
            ),
            slots_per_validation=int(validation["slots"]),
            assumptions={
                str(key): str(value)
                for key, value in data["assumptions"].items()
            },
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"无法加载训练配置 {path}: {error}") from error

    if profile.feedback_mode not in {"smoke", "physical"}:
        raise ValueError("feedback_mode 必须是 smoke 或 physical")
    positive_values = {
        "scenes": profile.scenes,
        "initial_target_count": profile.initial_target_count,
        "hidden_dim": profile.hidden_dim,
        "ppo_epochs": profile.ppo_epochs,
        "minibatch_size": profile.minibatch_size,
        "validation_interval_scenes": profile.validation_interval_scenes,
        "slots_per_validation": profile.slots_per_validation,
    }
    invalid = [name for name, value in positive_values.items() if value <= 0]
    if invalid:
        raise ValueError("训练配置必须为正数：" + "、".join(invalid))
    if not profile.validation_seeds:
        raise ValueError("训练配置至少需要一个独立验证 seed")
    return profile
