"""Terminal Reviewer submission under the shared controller."""
import json


def should_attempt_final_reviewer_rescue(enabled, stop_reason):
    return bool(enabled) and stop_reason == "repair_budget_exhausted"


def final_reviewer_rescue_messages(task, outcome):
    history = []
    for candidate in outcome.candidates:
        history.append(
            "Candidate %d (%s):\n%s\n\nBase execution evidence:\n%s"
            % (
                candidate.index,
                candidate.source,
                candidate.code,
                json.dumps(candidate.evidence.to_dict(), ensure_ascii=True, sort_keys=True),
            )
        )
    diagnoses = []
    for trace in outcome.traces:
        review = trace.get("review") or {}
        if trace.get("role") != "reviewer" or not review.get("parsed"):
            continue
        diagnoses.append(
            "Evidence: %s\nRoot cause: %s\nRepair plan: %s"
            % (
                review.get("concrete_evidence", ""),
                review.get("root_cause", ""),
                review.get("repair_plan", ""),
            )
        )
    content = (
        "Task:\n%s\n\nPrevious code attempts and public results:\n%s\n\n"
        "Previous Reviewer diagnoses:\n%s\n\nLatest code:\n%s\n\n"
        "The normal repair budget is exhausted. Make one final correctness repair. "
        "Return code only: one complete corrected Python implementation without Markdown."
        % (
            task.prompt,
            "\n\n---\n\n".join(history),
            "\n\n---\n\n".join(diagnoses) if diagnoses else "No parsed diagnosis was available.",
            outcome.final_code,
        )
    )
    return [
        {
            "role": "system",
            "content": (
                "You are the Reviewer acting as the final code repair agent. Use the "
                "complete public attempt history and return only corrected Python code."
            ),
        },
        {"role": "user", "content": content},
    ]


def attempt_final_reviewer_rescue(
    task, outcome, backend, base_evaluator, plus_evaluator, *, max_new_tokens=512,
):
    from magents_paircoder.backend import extract_candidate

    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise ValueError("final Reviewer rescue tokens must be a positive integer")
    generated = backend.generate(final_reviewer_rescue_messages(task, outcome), "reviewer", max_new_tokens,)
    code = extract_candidate(generated.text, task.entry_point)
    base = base_evaluator(task, code)
    plus = plus_evaluator(task, code)
    accepted = bool(base.ok)
    return {
        "accepted": accepted,
        "candidate_code": code,
        "final_code": code if accepted else outcome.final_code,
        "base": base,
        "plus": plus,
        "generation": generated,
        "usage": outcome.usage.with_generation(generated),
    }
