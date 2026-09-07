"""无先验 MAPPO 多 seed 配对消融的数据结构与汇总。"""

from dataclasses import dataclass
from statistics import mean

from blind_search_baselines import RandomWithoutReplacementPolicy
from blind_search_evaluation import evaluate_policy


@dataclass(frozen=True)
class AblationTrial:
    """一个配置在一对训练/测试 seed 上的早期发现结果。"""

    configuration: str
    train_seed: int
    test_seed: int
    train_before: int
    train_after: int
    test_before: int
    test_after: int
    test_random_baseline: int


@dataclass(frozen=True)
class AblationSummary:
    """一个配置跨 seed 的配对增量与胜率。"""

    configuration: str
    trial_count: int
    mean_train_delta: float
    mean_test_delta: float
    mean_test_minus_random: float
    test_improvement_win_rate: float
    random_baseline_win_rate: float


def run_ablation_trial(
    configuration: str,
    trainer,
    environment_factory,
    train_seed: int,
    test_seed: int,
    evaluation_slots: int,
    iterations: int,
) -> AblationTrial:
    """训练前后评价一对隔离 seed，并返回可汇总的早期发现计数。"""
    if train_seed == test_seed:
        raise ValueError("训练 seed 与测试 seed 必须不同")
    execution_policy = trainer.execution_policy()

    def detected(seed: int) -> int:
        report = evaluate_policy(
            environment=environment_factory(),
            policy=execution_policy,
            seed=seed,
            slots=evaluation_slots,
        )
        return report.observable.total_new_detection_count

    train_before = detected(train_seed)
    test_before = detected(test_seed)
    config = trainer.environment_config
    random_report = evaluate_policy(
        environment=environment_factory(),
        policy=RandomWithoutReplacementPolicy(
            config.num_base_stations,
            config.action_count,
        ),
        seed=test_seed,
        slots=evaluation_slots,
    )
    trainer.overfit_fixed_window(
        scene_seed=train_seed,
        iterations=iterations,
    )
    return AblationTrial(
        configuration=configuration,
        train_seed=int(train_seed),
        test_seed=int(test_seed),
        train_before=train_before,
        train_after=detected(train_seed),
        test_before=test_before,
        test_after=detected(test_seed),
        test_random_baseline=(
            random_report.observable.total_new_detection_count
        ),
    )


def summarize_ablation_trials(
    trials: list[AblationTrial],
) -> list[AblationSummary]:
    """按配置汇总配对增量；不允许空输入。"""
    if not trials:
        raise ValueError("消融试验不能为空")
    grouped: dict[str, list[AblationTrial]] = {}
    for trial in trials:
        if trial.train_seed == trial.test_seed:
            raise ValueError("训练 seed 与测试 seed 必须不同")
        grouped.setdefault(trial.configuration, []).append(trial)

    summaries = []
    for configuration, items in grouped.items():
        train_deltas = [
            item.train_after - item.train_before
            for item in items
        ]
        test_deltas = [
            item.test_after - item.test_before
            for item in items
        ]
        baseline_deltas = [
            item.test_after - item.test_random_baseline
            for item in items
        ]
        summaries.append(
            AblationSummary(
                configuration=configuration,
                trial_count=len(items),
                mean_train_delta=float(mean(train_deltas)),
                mean_test_delta=float(mean(test_deltas)),
                mean_test_minus_random=float(mean(baseline_deltas)),
                test_improvement_win_rate=float(
                    mean(delta > 0 for delta in test_deltas)
                ),
                random_baseline_win_rate=float(
                    mean(delta > 0 for delta in baseline_deltas)
                ),
            )
        )
    return summaries
