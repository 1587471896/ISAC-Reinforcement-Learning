"""训练过程中与随机无放回策略配对的独立验证。"""

from dataclasses import asdict, dataclass

from blind_search_baselines import RandomWithoutReplacementPolicy
from blind_search_evaluation import PolicyEvaluationReport, evaluate_policy


@dataclass(frozen=True)
class PairedValidationResult:
    """同一组场景 seed 下 Actor 与随机基线的配对结果。"""

    metric: str
    score: float
    baseline_score: float
    score_delta: float
    per_seed_scores: tuple[float, ...]
    baseline_per_seed_scores: tuple[float, ...]
    reports: tuple[PolicyEvaluationReport, ...]
    baseline_reports: tuple[PolicyEvaluationReport, ...]

    def as_log_record(self) -> dict:
        """转换为可直接写入 JSONL 的普通数据。"""
        return {
            "metric": self.metric,
            "score": self.score,
            "baseline_score": self.baseline_score,
            "score_delta": self.score_delta,
            "per_seed_scores": self.per_seed_scores,
            "baseline_per_seed_scores": self.baseline_per_seed_scores,
            "reports": [asdict(report) for report in self.reports],
            "baseline_reports": [
                asdict(report) for report in self.baseline_reports
            ],
        }


def evaluate_paired_validation(
    environment,
    actor_policy,
    seeds: tuple[int, ...],
    slots: int,
    initial_target_count: int,
) -> PairedValidationResult:
    """在完全相同的场景 seed 下评价 Actor 与随机无放回基线。"""
    if not seeds:
        raise ValueError("配对验证至少需要一个场景 seed")
    actor_reports = tuple(
        evaluate_policy(
            environment=environment,
            policy=actor_policy,
            seed=seed,
            slots=slots,
        )
        for seed in seeds
    )
    random_policy = RandomWithoutReplacementPolicy(
        environment.config.num_base_stations,
        environment.config.action_count,
    )
    baseline_reports = tuple(
        evaluate_policy(
            environment=environment,
            policy=random_policy,
            seed=seed,
            slots=slots,
        )
        for seed in seeds
    )
    use_privileged_metric = all(
        report.privileged is not None
        for report in actor_reports + baseline_reports
    )
    metric = (
        "mean_cycle_detection_rate"
        if use_privileged_metric
        else "observable_new_detection_rate"
    )

    def score(report: PolicyEvaluationReport) -> float:
        if use_privileged_metric:
            return float(report.privileged.mean_cycle_detection_rate)
        return min(
            report.observable.total_new_detection_count
            / initial_target_count,
            1.0,
        )

    per_seed_scores = tuple(score(report) for report in actor_reports)
    baseline_per_seed_scores = tuple(
        score(report) for report in baseline_reports
    )
    actor_score = sum(per_seed_scores) / len(per_seed_scores)
    baseline_score = sum(baseline_per_seed_scores) / len(
        baseline_per_seed_scores
    )
    return PairedValidationResult(
        metric=metric,
        score=actor_score,
        baseline_score=baseline_score,
        score_delta=actor_score - baseline_score,
        per_seed_scores=per_seed_scores,
        baseline_per_seed_scores=baseline_per_seed_scores,
        reports=actor_reports,
        baseline_reports=baseline_reports,
    )
