from typing import Iterable

from magents_eval.datasets import CodeTask

from .retrieval import RetrievedCard


DRIVER_SYSTEM = (
    "You are the Driver. Produce a correct Python implementation matching the exact "
    "function name and signature. Return code only."
)
STDIO_DRIVER_SYSTEM = (
    "You are the Driver. Produce a complete Python program that reads from standard "
    "input and writes the required answer to standard output. Return code only."
)
REVIEWER_SYSTEM = (
    "You are the Reviewer. Diagnose only concrete correctness defects supported by the "
    "task, execution evidence, or verified memories. Do not request style-only changes."
)
REVIEWER_SYSTEM_V2 = REVIEWER_SYSTEM + (
    " A candidate with failed execution evidence must not be accepted. "
    "Return a concrete revision even when confidence is low."
)
ROLE_SWITCH_TO_DRIVER = "ROLE SWITCH. " + DRIVER_SYSTEM
ROLE_SWITCH_TO_REVIEWER = "ROLE SWITCH. " + REVIEWER_SYSTEM
ROLE_SWITCH_TO_REVIEWER_V2 = "ROLE SWITCH. " + REVIEWER_SYSTEM_V2


def driver_messages(task: CodeTask):
    system_prompt = (
        STDIO_DRIVER_SYSTEM
        if getattr(task, "evaluation_mode", "python") in ("apps_stdio", "codecontests_stdio")
        else DRIVER_SYSTEM
    )
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": task.prompt
            + "\nReturn only the complete Python implementation without Markdown fences.",
        },
    ]


def _memory_text(cards: Iterable[RetrievedCard]) -> str:
    lines = []
    for item in cards:
        card = item.card
        lines.append(
            "CARD %s | failure=%s | symptom=%s | diagnosis=%s | strategy=%s"
            % (
                card.card_id,
                card.failure_type,
                card.failure_signature,
                card.diagnosis,
                card.repair_strategy,
            )
        )
    return "\n".join(lines) if lines else "No verified memory matched."


def reviewer_message(
    task: CodeTask,
    code: str,
    evidence: str,
    cards: Iterable[RetrievedCard],
    protocol_version: str = "v1",
) -> str:
    if protocol_version not in ("v1", "v2"):
        raise ValueError("unknown reviewer protocol: " + protocol_version)
    v2_constraints = ""
    if protocol_version == "v2":
        v2_constraints = (
            "\n\nProtocol constraints:\n"
            "- Execution evidence is failed, so you must not return accept.\n"
            "- Return revise with concrete evidence and a minimal repair plan, even at "
            "low confidence. Do not use reject.\n"
            "- used_card_ids may contain only IDs listed in the verified memories.\n"
            "- Use a memory only when its task semantics directly match this task."
        )
    return (
        "Task:\n%s\n\nCandidate:\n%s\n\nExecution evidence:\n%s\n\n"
        "Verified cross-task memories:\n%s%s\n\n"
        "Return exactly one JSON object with this schema and no Markdown:\n"
        '{"decision":"accept|revise","failure_type":"string|null",'
        '"concrete_evidence":"string","root_cause":"string",'
        '"repair_plan":"string","confidence":0.0,"used_card_ids":[]}'
    ) % (task.prompt, code, evidence, _memory_text(cards), v2_constraints)


def repair_message(
    task: CodeTask, code: str, concrete_evidence: str, repair_plan: str
) -> str:
    return (
        "Task:\n%s\n\nCurrent code:\n%s\n\nConcrete failure evidence:\n%s\n\n"
        "Required repair:\n%s\n\nReturn only the complete corrected Python implementation."
    ) % (task.prompt, code, concrete_evidence, repair_plan)


def _required_text(name: str, value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(name + " must be a string")
    if not value.strip():
        raise ValueError(name + " must not be empty")
    return value


def evidence_only_repair_message(task: CodeTask, code: str, evidence: str) -> str:
    prompt = _required_text("task.prompt", task.prompt)
    code = _required_text("code", code)
    evidence = _required_text("evidence", evidence)
    return (
        "Task:\n%s\n\nCurrent code:\n%s\n\nBase execution evidence:\n%s\n\n"
        "Return only the complete corrected Python implementation."
    ) % (prompt, code, evidence)


def review_conditioned_repair_message(
    task: CodeTask,
    code: str,
    execution_evidence: str,
    concrete_evidence: str,
    repair_plan: str,
) -> str:
    prompt = _required_text("task.prompt", task.prompt)
    code = _required_text("code", code)
    execution_evidence = _required_text("execution_evidence", execution_evidence)
    concrete_evidence = _required_text("concrete_evidence", concrete_evidence)
    repair_plan = _required_text("repair_plan", repair_plan)
    return (
        "Task:\n%s\n\nCurrent code:\n%s\n\nBase execution evidence:\n%s\n\n"
        "Diagnosis evidence:\n%s\n\nRequired repair:\n%s\n\n"
        "Return only the complete corrected Python implementation."
    ) % (prompt, code, execution_evidence, concrete_evidence, repair_plan)
