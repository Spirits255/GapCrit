from dataclasses import dataclass, replace
import json
import re
from typing import Any, Dict, Iterable, Optional, Tuple

from magents_eval.evaluator import EvaluationResult


@dataclass(frozen=True)
class GenerationResult:
    raw_text: str
    text: str
    input_tokens: int
    output_tokens: int
    duration_ms: float
    role: str
    terminated_by_eos: Optional[bool] = None


@dataclass(frozen=True)
class ReviewDecision:
    decision: str
    failure_type: Optional[str]
    concrete_evidence: str
    root_cause: str
    repair_plan: str
    confidence: float
    used_card_ids: Tuple[str, ...]
    parsed: bool
    raw_text: str
    normalized_from: Optional[str] = None
    invalid_card_ids: Tuple[str, ...] = ()
    repaired_from_malformed_json: bool = False

    @classmethod
    def no_op(cls, raw_text: str) -> "ReviewDecision":
        return cls("accept", None, "", "", "", 0.0, (), False, raw_text)

    def to_dict(self, include_audit_fields: bool = False) -> Dict[str, Any]:
        value = {
            "decision": self.decision,
            "failure_type": self.failure_type,
            "concrete_evidence": self.concrete_evidence,
            "root_cause": self.root_cause,
            "repair_plan": self.repair_plan,
            "confidence": self.confidence,
            "used_card_ids": list(self.used_card_ids),
            "parsed": self.parsed,
            "raw_text": self.raw_text,
        }
        if include_audit_fields:
            value.update(
                normalized_from=self.normalized_from,
                invalid_card_ids=list(self.invalid_card_ids),
                repaired_from_malformed_json=self.repaired_from_malformed_json,
            )
        return value


def repair_malformed_review_json(text: str) -> Optional[str]:
    """Repair conservative JSON-string errors without inventing missing content."""
    if not isinstance(text, str):
        return None

    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        return None
    candidate = text[start:end + 1]

    repaired = []
    in_string = False
    array_depth = 0
    index = 0
    while index < len(candidate):
        char = candidate[index]
        if not in_string:
            repaired.append(char)
            if char == '"':
                in_string = True
            elif char == "[":
                array_depth += 1
            elif char == "]":
                array_depth = max(0, array_depth - 1)
            index += 1
            continue

        if char == "\\":
            if index + 1 >= len(candidate):
                repaired.append("\\\\")
                index += 1
                continue
            escaped = candidate[index + 1]
            if escaped in '"\\/bfnrt':
                repaired.extend((char, escaped))
                index += 2
                continue
            if (
                escaped == "u"
                and index + 5 < len(candidate)
                and all(
                    digit in "0123456789abcdefABCDEF"
                    for digit in candidate[index + 2:index + 6]
                )
            ):
                repaired.extend(candidate[index:index + 6])
                index += 6
                continue
            repaired.append("\\\\")
            index += 1
            continue

        if char == '"':
            next_index = index + 1
            while (
                next_index < len(candidate)
                and candidate[next_index].isspace()
            ):
                next_index += 1
            next_char = (
                candidate[next_index]
                if next_index < len(candidate)
                else ""
            )
            closes_string = next_char in (":", "}") or not next_char
            if next_char == "]" and array_depth:
                closes_string = True
            elif next_char == ",":
                remainder = candidate[next_index + 1:]
                closes_string = bool(
                    re.match(r'\s*"[^"\\]+"\s*:', remainder)
                ) or array_depth > 0
            if closes_string:
                repaired.append(char)
                in_string = False
            else:
                repaired.append('\\"')
            index += 1
            continue

        if char == "\n":
            repaired.append("\\n")
        elif char == "\r":
            repaired.append("\\r")
        elif char == "\t":
            repaired.append("\\t")
        elif ord(char) < 0x20:
            repaired.append("\\u{:04x}".format(ord(char)))
        else:
            repaired.append(char)
        index += 1

    if in_string:
        return None
    repaired_text = "".join(repaired)
    try:
        value = json.loads(repaired_text)
    except (TypeError, ValueError):
        return None
    if not isinstance(value, dict):
        return None
    return repaired_text


def parse_review_decision(
    text: str,
    allowed_card_ids: Optional[Iterable[str]] = None,
    normalize_aliases: bool = False,
    repair_malformed_json: bool = False,
) -> ReviewDecision:
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text,
                        flags=re.DOTALL | re.IGNORECASE)
    candidates = blocks + re.findall(r"\{.*\}", text, flags=re.DOTALL)
    for candidate in candidates:
        repaired_from_malformed_json = False
        try:
            value = json.loads(candidate)
        except (TypeError, ValueError):
            if not repair_malformed_json:
                continue
            repaired_candidate = repair_malformed_review_json(candidate)
            if repaired_candidate is None:
                continue
            try:
                value = json.loads(repaired_candidate)
            except (TypeError, ValueError):
                continue
            repaired_from_malformed_json = True
        raw_decision = value.get("decision")
        concrete_evidence = str(
            value.get("concrete_evidence", value.get("evidence", ""))
        ).strip()
        repair_plan = str(value.get("repair_plan", "")).strip()
        normalized_from = None
        if (
            normalize_aliases
            and raw_decision == "reject"
            and concrete_evidence
            and repair_plan
        ):
            decision = "revise"
            normalized_from = "reject"
        else:
            decision = raw_decision
        if decision not in ("accept", "revise"):
            continue
        if normalize_aliases and decision == "revise" and (
            not concrete_evidence or not repair_plan
        ):
            continue
        try:
            confidence = min(1.0, max(0.0, float(value.get("confidence", 0.0))))
        except (TypeError, ValueError):
            continue
        declared_card_ids = value.get("used_card_ids", [])
        if not isinstance(declared_card_ids, list):
            continue
        declared_card_ids = tuple(str(item) for item in declared_card_ids)
        invalid_card_ids = ()
        if allowed_card_ids is None:
            card_ids = declared_card_ids
        else:
            allowed = set(str(item) for item in allowed_card_ids)
            card_ids = tuple(item for item in declared_card_ids if item in allowed)
            invalid_card_ids = tuple(
                item for item in declared_card_ids if item not in allowed
            )
        return ReviewDecision(
            decision=decision,
            failure_type=value.get("failure_type"),
            concrete_evidence=concrete_evidence,
            root_cause=str(value.get("root_cause", "")).strip(),
            repair_plan=repair_plan,
            confidence=confidence,
            used_card_ids=card_ids,
            parsed=True,
            raw_text=text,
            normalized_from=normalized_from,
            invalid_card_ids=invalid_card_ids,
            repaired_from_malformed_json=repaired_from_malformed_json,
        )
    return ReviewDecision.no_op(text)


@dataclass(frozen=True)
class BudgetLimits:
    max_model_calls: int = 5
    max_repair_rounds: int = 2
    max_role_switches: int = 1
    max_completion_tokens: int = 2048
    max_memory_cards: int = 3
    max_memory_tokens: int = 600


@dataclass(frozen=True)
class BudgetUsage:
    model_calls: int = 0
    completion_tokens: int = 0
    repair_rounds: int = 0
    role_switches: int = 0
    no_improvement_rounds: int = 0

    def with_generation(self, result: GenerationResult) -> "BudgetUsage":
        return replace(
            self,
            model_calls=self.model_calls + 1,
            completion_tokens=self.completion_tokens + result.output_tokens,
        )

    def can_generate(self, limits: BudgetLimits, requested_tokens: int) -> bool:
        return (
            self.model_calls < limits.max_model_calls
            and self.completion_tokens + requested_tokens <= limits.max_completion_tokens
        )


@dataclass(frozen=True)
class CandidateRecord:
    index: int
    code: str
    evidence: EvaluationResult
    source: str
    confirmed_improvement: bool
