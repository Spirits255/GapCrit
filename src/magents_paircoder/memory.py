from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable, List, Optional, Tuple

from magents_eval.evaluator import EvaluationResult

from .types import ReviewDecision


def _code_hash(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def normalize_signature(value: str) -> str:
    value = re.sub(r"0x[0-9a-fA-F]+", "<addr>", value)
    value = re.sub(r"\d+", "<n>", value.lower())
    return " ".join(value.split())[:500]


@dataclass(frozen=True)
class ExperienceCard:
    card_id: str
    source_task_id: str
    source_run_id: str
    task_summary: str
    failure_type: str
    failure_signature: str
    root_cause_tags: Tuple[str, ...]
    diagnosis: str
    repair_strategy: str
    before_code_hash: str
    after_code_hash: str
    base_before_passed: bool
    base_after_passed: bool
    support_plus_verified: bool
    transfer_attempts: int
    transfer_successes: int
    status: str

    @classmethod
    def create(cls, **value):
        identity = {
            key: value[key]
            for key in (
                "source_task_id",
                "source_run_id",
                "task_summary",
                "failure_type",
                "failure_signature",
                "diagnosis",
                "repair_strategy",
            )
        }
        card_id = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return cls(
            card_id=card_id,
            source_task_id=value["source_task_id"],
            source_run_id=value["source_run_id"],
            task_summary=value["task_summary"],
            failure_type=value["failure_type"],
            failure_signature=normalize_signature(value["failure_signature"]),
            root_cause_tags=tuple(value.get("root_cause_tags", ())),
            diagnosis=value["diagnosis"],
            repair_strategy=value["repair_strategy"],
            before_code_hash=_code_hash(value["before_code"]),
            after_code_hash=_code_hash(value["after_code"]),
            base_before_passed=bool(value["base_before_passed"]),
            base_after_passed=bool(value["base_after_passed"]),
            support_plus_verified=bool(value.get("support_plus_verified", False)),
            transfer_attempts=int(value.get("transfer_attempts", 0)),
            transfer_successes=int(value.get("transfer_successes", 0)),
            status=value["status"],
        )

    def to_dict(self):
        value = asdict(self)
        value["root_cause_tags"] = list(self.root_cause_tags)
        return value

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        value["root_cause_tags"] = tuple(value.get("root_cause_tags", ()))
        return cls(**value)

    def promote(self) -> "ExperienceCard":
        return replace(self, status="verified", support_plus_verified=True)

    def retrieval_text(self) -> str:
        return " ".join(
            (
                self.task_summary,
                self.failure_signature,
                self.diagnosis,
                self.repair_strategy,
                " ".join(self.root_cause_tags),
            )
        )


class OutcomeGate:
    def build_card(
        self,
        source_task_id: str,
        source_run_id: str,
        task_summary: str,
        before_code: str,
        after_code: str,
        before_base: EvaluationResult,
        after_base: EvaluationResult,
        decision: ReviewDecision,
    ) -> Optional[ExperienceCard]:
        if before_code.strip() == after_code.strip():
            return None
        if not decision.parsed or decision.decision != "revise":
            return None
        if not decision.concrete_evidence or not decision.repair_plan:
            return None
        if before_base.ok or not after_base.ok:
            return None
        tags = tuple(sorted(set(re.findall(r"[a-z_]+", decision.root_cause.lower()))))
        return ExperienceCard.create(
            source_task_id=source_task_id,
            source_run_id=source_run_id,
            task_summary=task_summary,
            failure_type=before_base.failure_type or "unknown",
            failure_signature=before_base.message or decision.concrete_evidence,
            root_cause_tags=tags,
            diagnosis=decision.root_cause,
            repair_strategy=decision.repair_plan,
            before_code=before_code,
            after_code=after_code,
            base_before_passed=before_base.ok,
            base_after_passed=after_base.ok,
            status="provisional",
        )


def _snapshot_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_snapshot(
    path: Path, cards: Iterable[ExperienceCard], verified_only: bool
) -> str:
    selected = [card for card in cards if not verified_only or card.status == "verified"]
    selected.sort(key=lambda card: card.card_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for card in selected:
            handle.write(json.dumps(card.to_dict(), sort_keys=True) + "\n")
    return _snapshot_hash(path)


def load_snapshot(
    path: Path, expected_sha256: Optional[str] = None
) -> List[ExperienceCard]:
    if expected_sha256 and _snapshot_hash(path) != expected_sha256:
        raise ValueError("snapshot hash mismatch: " + str(path))
    cards = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                cards.append(ExperienceCard.from_dict(json.loads(line)))
    return cards
