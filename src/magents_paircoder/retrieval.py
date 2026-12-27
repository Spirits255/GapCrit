import ast
from collections import Counter
from dataclasses import dataclass, replace
import math
import re
from typing import Iterable, List, Optional, Tuple

from .memory import ExperienceCard


_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "by",
    "candidate",
    "code",
    "correctly",
    "does",
    "each",
    "for",
    "from",
    "function",
    "given",
    "in",
    "input",
    "is",
    "it",
    "not",
    "of",
    "on",
    "output",
    "return",
    "returns",
    "should",
    "solution",
    "that",
    "the",
    "this",
    "to",
    "use",
    "using",
    "with",
}


@dataclass(frozen=True)
class RetrievalQuery:
    prompt: str
    code: str
    failure_type: str
    failure_signature: str
    root_cause_tags: Tuple[str, ...]


@dataclass(frozen=True)
class RetrievedCard:
    card: ExperienceCard
    score: float
    estimated_tokens: int


@dataclass(frozen=True)
class RetrievalTrace:
    card_id: str
    semantic_score: float
    shared_semantic_terms: int
    final_score: Optional[float]
    estimated_tokens: int
    accepted: bool
    rejection_reason: Optional[str]


def _tokens(value: str):
    return Counter(
        token
        for token in re.findall(r"[a-z_][a-z_0-9]+", value.lower())
        if token not in _STOPWORDS
    )


def _cosine(left: Counter, right: Counter) -> float:
    common = set(left) & set(right)
    numerator = sum(left[key] * right[key] for key in common)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    return numerator / (left_norm * right_norm) if left_norm and right_norm else 0.0


def semantic_statistics(left_text: str, right_text: str) -> Tuple[float, int]:
    """Return the v2 cosine score and number of shared unique terms."""
    left_tokens = _tokens(left_text)
    right_tokens = _tokens(right_text)
    return _cosine(left_tokens, right_tokens), len(set(left_tokens) & set(right_tokens))


def _ast_features(code: str):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    names = {type(node).__name__.lower() for node in ast.walk(tree)}
    return names & {
        "for",
        "while",
        "if",
        "return",
        "subscript",
        "list",
        "dict",
        "set",
        "call",
    }


def _code_semantic_terms(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    terms = set(_ast_features(code))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            terms.add(node.id.lower())
        elif isinstance(node, ast.arg):
            terms.add(node.arg.lower())
        elif isinstance(node, ast.Attribute):
            terms.add(node.attr.lower())
    return " ".join(sorted(terms))


class MemoryRetriever:
    LEXICAL_WEIGHT = 0.45
    FAILURE_WEIGHT = 0.25
    TAG_WEIGHT = 0.10
    UTILITY_WEIGHT = 0.20
    COST_WEIGHT = 0.05

    V2_SEMANTIC_WEIGHT = 0.65
    V2_FAILURE_WEIGHT = 0.15
    V2_TAG_WEIGHT = 0.10
    V2_UTILITY_WEIGHT = 0.10
    V2_COST_WEIGHT = 0.05

    def __init__(
        self,
        min_score: float = 0.25,
        protocol_version: str = "v1",
        min_semantic_score: float = 0.12,
        min_shared_semantic_terms: int = 2,
        min_final_score: float = 0.25,
    ):
        if protocol_version not in ("v1", "v2"):
            raise ValueError("unknown retrieval protocol: " + protocol_version)
        self.min_score = min_score
        self.protocol_version = protocol_version
        self.min_semantic_score = min_semantic_score
        self.min_shared_semantic_terms = min_shared_semantic_terms
        self.min_final_score = min_final_score

    def configuration(self):
        config = {
            "protocol_version": self.protocol_version,
            "min_score": self.min_score,
            "lexical_weight": self.LEXICAL_WEIGHT,
            "failure_weight": self.FAILURE_WEIGHT,
            "tag_weight": self.TAG_WEIGHT,
            "utility_weight": self.UTILITY_WEIGHT,
            "cost_weight": self.COST_WEIGHT,
            "unobserved_transfer_utility": 0.0,
            "lexical_stopword_filter": True,
        }
        if self.protocol_version == "v2":
            config.update(
                min_semantic_score=self.min_semantic_score,
                min_shared_semantic_terms=self.min_shared_semantic_terms,
                min_final_score=self.min_final_score,
                semantic_weight=self.V2_SEMANTIC_WEIGHT,
                failure_weight=self.V2_FAILURE_WEIGHT,
                tag_weight=self.V2_TAG_WEIGHT,
                utility_weight=self.V2_UTILITY_WEIGHT,
                cost_weight=self.V2_COST_WEIGHT,
            )
        return config

    def retrieve(
        self,
        query: RetrievalQuery,
        cards: Iterable[ExperienceCard],
        limit: int,
        max_tokens: int,
    ) -> List[RetrievedCard]:
        if self.protocol_version == "v2":
            return self.retrieve_with_trace(query, cards, limit, max_tokens)[0]
        return self._retrieve_v1(query, cards, limit, max_tokens)

    def _retrieve_v1(
        self,
        query: RetrievalQuery,
        cards: Iterable[ExperienceCard],
        limit: int,
        max_tokens: int,
    ) -> List[RetrievedCard]:
        query_text = " ".join(
            (
                query.prompt,
                query.failure_signature,
                " ".join(query.root_cause_tags),
                " ".join(sorted(_ast_features(query.code))),
            )
        )
        query_tokens = _tokens(query_text)
        ranked = []
        for card in cards:
            if card.status != "verified":
                continue
            lexical = _cosine(query_tokens, _tokens(card.retrieval_text()))
            failure_match = 1.0 if card.failure_type == query.failure_type else 0.0
            tag_union = set(query.root_cause_tags) | set(card.root_cause_tags)
            tag_overlap = (
                len(set(query.root_cause_tags) & set(card.root_cause_tags))
                / float(len(tag_union))
                if tag_union
                else 0.0
            )
            utility = (
                card.transfer_successes / float(card.transfer_attempts)
                if card.transfer_attempts
                else 0.0
            )
            estimated_tokens = max(1, len(card.retrieval_text().split()))
            cost = min(1.0, estimated_tokens / float(max(1, max_tokens)))
            score = max(
                0.0,
                self.LEXICAL_WEIGHT * lexical
                + self.FAILURE_WEIGHT * failure_match
                + self.TAG_WEIGHT * tag_overlap
                + self.UTILITY_WEIGHT * utility
                - self.COST_WEIGHT * cost,
            )
            if score >= self.min_score:
                ranked.append(RetrievedCard(card, score, estimated_tokens))
        ranked.sort(key=lambda item: (-item.score, item.card.card_id))
        selected = []
        used_tokens = 0
        for item in ranked:
            if len(selected) >= limit:
                break
            if used_tokens + item.estimated_tokens > max_tokens:
                continue
            selected.append(item)
            used_tokens += item.estimated_tokens
        return selected

    def retrieve_with_trace(
        self,
        query: RetrievalQuery,
        cards: Iterable[ExperienceCard],
        limit: int,
        max_tokens: int,
    ) -> Tuple[List[RetrievedCard], Tuple[RetrievalTrace, ...]]:
        if self.protocol_version != "v2":
            raise ValueError("retrieval traces require protocol_version='v2'")

        query_text = " ".join(
            (
                query.prompt,
                _code_semantic_terms(query.code),
                " ".join(query.root_cause_tags),
            )
        )
        diagnostics = []
        ranked = []
        for card in cards:
            estimated_tokens = max(1, len(card.retrieval_text().split()))
            if card.status != "verified":
                diagnostics.append(
                    RetrievalTrace(
                        card.card_id,
                        0.0,
                        0,
                        None,
                        estimated_tokens,
                        False,
                        "unverified_card",
                    )
                )
                continue

            card_text = " ".join(
                (
                    card.task_summary,
                    card.diagnosis,
                    card.repair_strategy,
                    " ".join(card.root_cause_tags),
                )
            )
            semantic_score, shared_terms = semantic_statistics(query_text, card_text)
            diagnostic_index = len(diagnostics)
            if (
                semantic_score < self.min_semantic_score
                or shared_terms < self.min_shared_semantic_terms
            ):
                diagnostics.append(
                    RetrievalTrace(
                        card.card_id,
                        semantic_score,
                        shared_terms,
                        None,
                        estimated_tokens,
                        False,
                        "semantic_gate_rejected",
                    )
                )
                continue

            failure_match = 1.0 if card.failure_type == query.failure_type else 0.0
            tag_union = set(query.root_cause_tags) | set(card.root_cause_tags)
            tag_overlap = (
                len(set(query.root_cause_tags) & set(card.root_cause_tags))
                / float(len(tag_union))
                if tag_union
                else 0.0
            )
            utility = (
                card.transfer_successes / float(card.transfer_attempts)
                if card.transfer_attempts
                else 0.0
            )
            cost = min(1.0, estimated_tokens / float(max(1, max_tokens)))
            final_score = max(
                0.0,
                self.V2_SEMANTIC_WEIGHT * semantic_score
                + self.V2_FAILURE_WEIGHT * failure_match
                + self.V2_TAG_WEIGHT * tag_overlap
                + self.V2_UTILITY_WEIGHT * utility
                - self.V2_COST_WEIGHT * cost,
            )
            if final_score < self.min_final_score:
                diagnostics.append(
                    RetrievalTrace(
                        card.card_id,
                        semantic_score,
                        shared_terms,
                        final_score,
                        estimated_tokens,
                        False,
                        "final_score_rejected",
                    )
                )
                continue

            diagnostics.append(
                RetrievalTrace(
                    card.card_id,
                    semantic_score,
                    shared_terms,
                    final_score,
                    estimated_tokens,
                    False,
                    None,
                )
            )
            ranked.append(
                (
                    RetrievedCard(card, final_score, estimated_tokens),
                    diagnostic_index,
                )
            )

        ranked.sort(key=lambda value: (-value[0].score, value[0].card.card_id))
        selected = []
        used_tokens = 0
        for item, diagnostic_index in ranked:
            if len(selected) >= limit:
                diagnostics[diagnostic_index] = replace(
                    diagnostics[diagnostic_index],
                    rejection_reason="card_limit_rejected",
                )
                continue
            if used_tokens + item.estimated_tokens > max_tokens:
                diagnostics[diagnostic_index] = replace(
                    diagnostics[diagnostic_index],
                    rejection_reason="token_budget_rejected",
                )
                continue
            selected.append(item)
            used_tokens += item.estimated_tokens
            diagnostics[diagnostic_index] = replace(
                diagnostics[diagnostic_index], accepted=True
            )
        return selected, tuple(diagnostics)
