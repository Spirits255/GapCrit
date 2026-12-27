from dataclasses import dataclass, replace
from typing import Callable, Dict, Iterable, Optional, Tuple

from magents_eval.datasets import CodeTask
from magents_eval.evaluator import EvaluationResult

from .backend import TextGenerationBackend, extract_candidate
from .budget import BudgetController, CandidateSelector
from .memory import ExperienceCard, OutcomeGate
from .prompts import (
    REVIEWER_SYSTEM,
    REVIEWER_SYSTEM_V2,
    ROLE_SWITCH_TO_DRIVER,
    ROLE_SWITCH_TO_REVIEWER,
    ROLE_SWITCH_TO_REVIEWER_V2,
    driver_messages,
    repair_message,
    reviewer_message,
)
from .retrieval import MemoryRetriever, RetrievalQuery
from .types import (
    BudgetLimits,
    BudgetUsage,
    CandidateRecord,
    parse_review_decision,
)


@dataclass(frozen=True)
class PairCoderOutcome:
    final_code: str
    initial_code: str
    candidates: Tuple[CandidateRecord, ...]
    traces: Tuple[Dict, ...]
    usage: BudgetUsage
    stop_reason: str
    provisional_card: Optional[ExperienceCard]


class PairCoderRunner:
    def __init__(
        self,
        backend: TextGenerationBackend,
        verifier: Callable[[str], EvaluationResult],
        cards: Iterable[ExperienceCard],
        limits: BudgetLimits,
        retriever: Optional[MemoryRetriever] = None,
        protocol_version: str = "v1",
        reviewer_max_new_tokens: int = 512,
        repair_malformed_reviews: bool = False,
    ):
        if protocol_version not in ("v1", "v2"):
            raise ValueError("unknown PairCoder protocol: " + protocol_version)
        if (
            isinstance(reviewer_max_new_tokens, bool)
            or not isinstance(reviewer_max_new_tokens, int)
            or reviewer_max_new_tokens <= 0
        ):
            raise ValueError("reviewer_max_new_tokens must be a positive integer")
        self.backend = backend
        self.verifier = verifier
        self.cards = list(cards)
        self.limits = limits
        self.retriever = retriever or MemoryRetriever(
            protocol_version=protocol_version
        )
        self.protocol_version = protocol_version
        self.reviewer_max_new_tokens = reviewer_max_new_tokens
        self.repair_malformed_reviews = bool(repair_malformed_reviews)
        self.controller = BudgetController(limits)

    def _remaining_tokens(self, usage: BudgetUsage, requested: int) -> int:
        return min(requested, self.limits.max_completion_tokens - usage.completion_tokens)

    def _can_call(self, usage: BudgetUsage) -> bool:
        return (
            usage.model_calls < self.limits.max_model_calls
            and usage.completion_tokens < self.limits.max_completion_tokens
        )

    def _repair_message(self, task, code, decision):
        """Historical EP interface; specialized runners may pass the diagnosis."""
        return repair_message(task, code, decision.concrete_evidence, decision.repair_plan)

    def run(self, task: CodeTask, source_run_id: str) -> PairCoderOutcome:
        return self._run(task, source_run_id, frozen_initial=None)

    def run_from_initial(
        self, task: CodeTask, initial_code: str, source_run_id: str
    ) -> PairCoderOutcome:
        """Run Reviewer repair from a frozen candidate without regenerating it."""
        if not isinstance(initial_code, str) or not initial_code.strip():
            raise ValueError("initial_code must be a non-empty string")
        return self._run(task, source_run_id, frozen_initial=initial_code)

    def _run(
        self, task: CodeTask, source_run_id: str, frozen_initial: Optional[str]
    ) -> PairCoderOutcome:
        usage = BudgetUsage()
        traces = []
        histories = {
            "agent_a": driver_messages(task),
            "agent_b": [
                {
                    "role": "system",
                    "content": (
                        REVIEWER_SYSTEM_V2
                        if self.protocol_version == "v2"
                        else REVIEWER_SYSTEM
                    ),
                }
            ],
        }
        driver_agent = "agent_a"
        reviewer_agent = "agent_b"
        generated = None
        if frozen_initial is None:
            generated = self.backend.generate(
                list(histories[driver_agent]), "driver", 512
            )
            histories[driver_agent].append(
                {"role": "assistant", "content": generated.text}
            )
            usage = usage.with_generation(generated)
            initial = extract_candidate(generated.text, task.entry_point)
        else:
            initial = frozen_initial
            histories[driver_agent].append(
                {"role": "assistant", "content": initial}
            )
        initial_evidence = self.verifier(initial)
        candidates = [
            CandidateRecord(0, initial, initial_evidence, "initial", False)
        ]
        initial_trace = {
            "round": 0,
            "role": "driver",
            "agent_id": driver_agent,
            "generation": generated.__dict__ if generated is not None else None,
            "verification": initial_evidence.to_dict(),
            "budget": usage.__dict__,
        }
        if frozen_initial is not None:
            initial_trace["source"] = "frozen_candidate"
        traces.append(initial_trace)
        if self.controller.after_initial(initial_evidence, usage) == "accept":
            return self._finish(
                initial, candidates, traces, usage, "initial_passed", None
            )

        current = candidates[-1]
        provisional = None
        while usage.repair_rounds < self.limits.max_repair_rounds:
            query = RetrievalQuery(
                task.prompt,
                current.code,
                current.evidence.failure_type or "unknown",
                current.evidence.message,
                (),
            )
            retrieval_candidates = ()
            if self.protocol_version == "v2":
                retrieved, retrieval_candidates = self.retriever.retrieve_with_trace(
                    query,
                    self.cards,
                    self.limits.max_memory_cards,
                    self.limits.max_memory_tokens,
                )
            else:
                retrieved = self.retriever.retrieve(
                    query,
                    self.cards,
                    self.limits.max_memory_cards,
                    self.limits.max_memory_tokens,
                )
            if not self._can_call(usage):
                return self._finish(
                    initial, candidates, traces, usage, "budget_exhausted", provisional
                )
            review_text = reviewer_message(
                task,
                current.code,
                "%s: %s"
                % (current.evidence.failure_type, current.evidence.message),
                retrieved,
                protocol_version=self.protocol_version,
            )
            histories[reviewer_agent].append(
                {"role": "user", "content": review_text}
            )
            injected_card_ids = tuple(item.card.card_id for item in retrieved)
            decision = None
            for review_attempt in (1, 2):
                if review_attempt == 2:
                    if not self._can_call(usage):
                        break
                    histories[reviewer_agent].append({
                        "role": "user",
                        "content": (
                            "Your previous response was not valid JSON for the "
                            "required schema. Return exactly one compact valid JSON "
                            "object with every required field and no Markdown."
                        ),
                    })
                review_token_limit = self._remaining_tokens(
                    usage, self.reviewer_max_new_tokens
                )
                reviewed = self.backend.generate(
                    list(histories[reviewer_agent]),
                    "reviewer",
                    review_token_limit,
                )
                histories[reviewer_agent].append(
                    {"role": "assistant", "content": reviewed.text}
                )
                usage = usage.with_generation(reviewed)
                decision = parse_review_decision(
                    reviewed.text,
                    allowed_card_ids=(
                        injected_card_ids if self.protocol_version == "v2" else None
                    ),
                    normalize_aliases=self.protocol_version == "v2",
                    repair_malformed_json=self.repair_malformed_reviews,
                )
                reviewer_trace = {
                    "round": usage.repair_rounds + 1,
                    "review_attempt": review_attempt,
                    "role": "reviewer",
                    "agent_id": reviewer_agent,
                    "generation": reviewed.__dict__,
                    "max_new_tokens": review_token_limit,
                    "review": decision.to_dict(
                        include_audit_fields=self.protocol_version == "v2"
                    ),
                    "retrievals": [
                        {"card_id": item.card.card_id, "score": item.score}
                        for item in retrieved
                    ],
                    "budget": usage.__dict__,
                }
                if self.protocol_version == "v2":
                    reviewer_trace.update(
                        injected_card_ids=list(injected_card_ids),
                        retrieval_candidates=[
                            item.__dict__ for item in retrieval_candidates
                        ],
                    )
                traces.append(reviewer_trace)
                if decision.parsed:
                    break
            if not decision.parsed or decision.decision != "revise":
                return self._finish(
                    initial, candidates, traces, usage, "review_no_op", provisional
                )
            if not self._can_call(usage):
                return self._finish(
                    initial, candidates, traces, usage, "budget_exhausted", provisional
                )
            repair_text = self._repair_message(task, current.code, decision)
            histories[driver_agent].append(
                {"role": "user", "content": repair_text}
            )
            repaired = self.backend.generate(
                list(histories[driver_agent]),
                "driver",
                self._remaining_tokens(usage, 512),
            )
            histories[driver_agent].append(
                {"role": "assistant", "content": repaired.text}
            )
            usage = usage.with_generation(repaired)
            usage = replace(usage, repair_rounds=usage.repair_rounds + 1)
            code = extract_candidate(repaired.text, task.entry_point)
            evidence = self.verifier(code)
            improved = not current.evidence.ok and evidence.ok
            record = CandidateRecord(
                len(candidates), code, evidence, "repair", improved
            )
            candidates.append(record)
            card = OutcomeGate().build_card(
                task.task_id,
                source_run_id,
                task.prompt[:300],
                current.code,
                code,
                current.evidence,
                evidence,
                decision,
            )
            if card is not None:
                provisional = card
            traces.append(
                {
                    "round": usage.repair_rounds,
                    "role": "driver",
                    "agent_id": driver_agent,
                    "generation": repaired.__dict__,
                    "verification": evidence.to_dict(),
                    "budget": usage.__dict__,
                }
            )
            action = self.controller.after_repair(
                current.evidence, evidence, usage
            )
            if action == "accept":
                return self._finish(
                    initial, candidates, traces, usage, "repair_passed", provisional
                )
            if action == "switch":
                driver_agent, reviewer_agent = reviewer_agent, driver_agent
                histories[driver_agent].append(
                    {"role": "system", "content": ROLE_SWITCH_TO_DRIVER}
                )
                histories[reviewer_agent].append(
                    {
                        "role": "system",
                        "content": (
                            ROLE_SWITCH_TO_REVIEWER_V2
                            if self.protocol_version == "v2"
                            else ROLE_SWITCH_TO_REVIEWER
                        ),
                    }
                )
                usage = replace(usage, role_switches=usage.role_switches + 1)
            elif action == "stop":
                break
            current = record
        return self._finish(
            initial,
            candidates,
            traces,
            usage,
            "repair_budget_exhausted",
            provisional,
        )

    def _finish(
        self, initial, candidates, traces, usage, stop_reason, provisional
    ) -> PairCoderOutcome:
        selected = CandidateSelector().select(candidates)
        return PairCoderOutcome(
            selected.code,
            initial,
            tuple(candidates),
            tuple(traces),
            usage,
            stop_reason,
            provisional,
        )
