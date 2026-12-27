from typing import Iterable

from magents_eval.evaluator import EvaluationResult

from .memory import normalize_signature
from .types import BudgetLimits, BudgetUsage, CandidateRecord


class BudgetController:
    def __init__(self, limits: BudgetLimits):
        self.limits = limits

    def after_initial(self, evidence: EvaluationResult, usage: BudgetUsage) -> str:
        if evidence.ok:
            return "accept"
        return "review" if usage.model_calls < self.limits.max_model_calls else "stop"

    def after_repair(
        self,
        before: EvaluationResult,
        after: EvaluationResult,
        usage: BudgetUsage,
    ) -> str:
        if after.ok:
            return "accept"
        exhausted = (
            usage.model_calls >= self.limits.max_model_calls
            or usage.repair_rounds >= self.limits.max_repair_rounds
            or usage.completion_tokens >= self.limits.max_completion_tokens
        )
        same_signature = (
            before.failure_type == after.failure_type
            and normalize_signature(before.message) == normalize_signature(after.message)
        )
        if (
            same_signature
            and usage.role_switches < self.limits.max_role_switches
            and not exhausted
        ):
            return "switch"
        return "stop" if exhausted or same_signature else "review"


class CandidateSelector:
    _FAILURE_SCORE = {
        None: 5,
        "assertion_error": 4,
        "wrong_answer": 4,
        "missing_entry_point": 2,
        "runtime_error": 1,
        "timeout": 0,
        "runner_error": 0,
    }

    def select(self, records: Iterable[CandidateRecord]) -> CandidateRecord:
        values = list(records)
        if not values:
            raise ValueError("candidate list must not be empty")

        def key(record):
            return (
                1 if record.evidence.ok else 0,
                1 if record.confirmed_improvement else 0,
                self._FAILURE_SCORE.get(record.evidence.failure_type, 0),
                -record.index,
            )

        return max(values, key=key)
