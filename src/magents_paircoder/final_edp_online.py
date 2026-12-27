"""Local-only online execution of the frozen three-field EDP protocol.

Offline K5 verification is deliberately not used as the online repair schedule.
Generations are checkpointed before CPU execution; Plus never controls a call.
"""
from dataclasses import asdict, replace
import hashlib
import json

from magents_eval.evaluator import EvaluationResult
from .backend import SamplingSettings, extract_candidate
from .budget import BudgetController, CandidateSelector
from .protocol import coder_messages, parse_edp, reviewer_messages
from .prompts import driver_messages
from .types import BudgetLimits, BudgetUsage, CandidateRecord, GenerationResult


ONLINE_VERSION = "final-edp-v4-online-seed0-pilot-v1"


def identity_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, default=str).encode()).hexdigest()


def public_evidence(task, result):
    lines = ["反馈测试范围：APPS Base中的首个input_output用例。", "是否通过：" + ("是" if result.ok else "否")]
    if result.failure_type:
        lines.append("错误类型：" + result.failure_type)
    if task.base_input:
        lines.append("输入：" + json.dumps(task.base_input[0], ensure_ascii=False, default=str))
    if task.oracle_base_output:
        lines.append("期望输出：" + json.dumps(task.oracle_base_output[0], ensure_ascii=False, default=str))
    if result.message:
        lines.append("执行信息：" + result.message[:2000])
    return "\n".join(lines)


def rescue_messages(task, candidates, reviews, selected):
    """Preserve the previous local Reviewer's complete-public-history rescue prompt."""
    history = ["Candidate %d (%s):\n%s\n\nBase execution evidence:\n%s" % (
        c.index, c.source, c.code, json.dumps(c.evidence.to_dict(), ensure_ascii=True, sort_keys=True)
    ) for c in candidates]
    diagnoses = ["Evidence: %s\nRoot cause: %s\nRepair plan: %s" % (
        r["concrete_evidence"], r["root_cause"], r["repair_plan"]
    ) for r in reviews if r is not None]
    content = (
        "Task:\n%s\n\nPrevious code attempts and public results:\n%s\n\n"
        "Previous Reviewer diagnoses:\n%s\n\nLatest code:\n%s\n\n"
        "The normal repair budget is exhausted. Make one final correctness repair. "
        "Return code only: one complete corrected Python implementation without Markdown."
    ) % (task.prompt, "\n\n---\n\n".join(history), "\n\n---\n\n".join(diagnoses) if diagnoses else "No parsed diagnosis was available.", selected.code)
    return [dict(role="system", content="You are the Reviewer acting as the final code repair agent. Use the complete public attempt history and return only corrected Python code."), dict(role="user", content=content)]


def run_trajectory(task, backend, verify, inference_seed=0, state=None, checkpoint=None):
    """One complete trajectory. ``verify(code, suite)`` returns EvaluationResult."""
    if state is None:
        state = {}
    binding = identity_hash(dict(version=ONLINE_VERSION, task=asdict(task), inference_seed=inference_seed))
    if state.get("identity", binding) != binding:
        raise ValueError("trajectory resume identity mismatch")
    state.setdefault("identity", binding)
    state.setdefault("generations", [])
    state.setdefault("evaluations", {})
    if state.get("status") == "complete":
        return state["result"]
    cursor = 0
    traces = []
    candidates = []
    reviews = []
    has_plus = bool(task.plus_input or task.plus_test_methods)

    def save():
        if checkpoint is not None:
            checkpoint(state)

    def generate(messages, role, limit, stage, sampling=None):
        nonlocal cursor
        request = dict(messages=messages, role=role, max_new_tokens=limit,
                       sampling=asdict(sampling) if sampling is not None else None, stage=stage)
        fingerprint = identity_hash(request)
        if cursor < len(state["generations"]):
            cached = state["generations"][cursor]
            if cached["request_hash"] != fingerprint:
                raise ValueError("generation resume identity mismatch")
            if "inference_metadata" in cached["generation"]:
                from .continuous_backend import ContinuousGenerationResult
                generated = ContinuousGenerationResult(**cached["generation"])
            else:
                generated = GenerationResult(**cached["generation"])
        else:
            generated = backend.generate(messages, role, limit, sampling=sampling)
            if not 0 <= generated.output_tokens <= limit:
                raise RuntimeError("generation output exceeds frozen token budget")
            state["generations"].append(dict(request=request, request_hash=fingerprint, generation=asdict(generated)))
            save()
        cursor += 1
        traces.append(dict(stage=stage, role=role, max_new_tokens=limit, generation=asdict(generated)))
        return generated

    evaluated = {}
    def evaluate(code, suite):
        key = (code, suite)
        if key not in evaluated:
            saved_key = identity_hash(key)
            saved = state["evaluations"].get(saved_key)
            result = EvaluationResult(**saved) if saved is not None else verify(code, suite)
            if result.failure_type in {"runner_error", "oracle_unavailable", "invalid_suite"}:
                raise RuntimeError("evaluation infrastructure failure: " + result.message)
            if saved is None:
                state["evaluations"][saved_key] = result.to_dict()
                save()
            evaluated[key] = result
        return evaluated[key]

    def candidate(generated, source, previous=None):
        code = extract_candidate(generated.text, task.entry_point)
        result = evaluate(code, "base")
        record = CandidateRecord(len(candidates), code, result, source,
                                 bool(previous is not None and not previous.evidence.ok and result.ok))
        candidates.append(record)
        return record

    initial_generation = generate(driver_messages(task), "driver", 512, "initial", SamplingSettings(inference_seed))
    initial = candidate(initial_generation, "initial")
    current = initial
    usage = BudgetUsage()
    limits = BudgetLimits(max_model_calls=4, max_repair_rounds=2, max_role_switches=1,
                          max_completion_tokens=2048, max_memory_cards=0, max_memory_tokens=0)
    controller = BudgetController(limits)
    reason = "initial_passed" if initial.evidence.ok else "repair_budget_exhausted"
    while not current.evidence.ok and usage.repair_rounds < 2:
        parsed = None
        for attempt in (1, 2):
            remaining = min(1024, 2048 - usage.completion_tokens)
            if usage.model_calls >= 4 or remaining <= 0:
                break
            messages = reviewer_messages(task.prompt, current.code or "# Empty candidate", public_evidence(task, current.evidence))
            if attempt == 2:
                messages[1]["content"] += "\n\n上次输出不符合格式；请重新只输出三个必需非空字符串字段的合法JSON，不要Markdown或其他内容。"
            generated = generate(messages, "reviewer", remaining, "review_%d_%d" % (usage.repair_rounds + 1, attempt))
            usage = usage.with_generation(generated)
            try:
                parsed = parse_edp(generated.text)
            except ValueError:
                parsed = None
            traces[-1]["edp"] = parsed
            traces[-1]["parsed"] = parsed is not None
            reviews.append(parsed)
            if parsed is not None:
                break
        if parsed is None:
            reason = "review_no_op"
            break
        remaining = min(1024, 2048 - usage.completion_tokens)
        if usage.model_calls >= 4 or remaining <= 0:
            reason = "budget_exhausted"
            break
        messages = coder_messages(task.prompt, current.code or "# Empty candidate", public_evidence(task, current.evidence), parsed)
        generated = generate(messages, "driver", remaining, "repair_%d" % (usage.repair_rounds + 1))
        usage = replace(usage.with_generation(generated), repair_rounds=usage.repair_rounds + 1)
        repaired = candidate(generated, "repair", current)
        action = controller.after_repair(current.evidence, repaired.evidence, usage)
        current = repaired
        if action == "accept":
            reason = "repair_passed"
            break
        if action == "switch":
            # Prior runner swaps logical agent histories, while adapter selection
            # remains tied to reviewer/driver call roles. Fresh prompts have no history.
            usage = replace(usage, role_switches=usage.role_switches + 1)
            traces[-1]["logical_role_switch"] = True
        if action == "stop":
            break
    selected = CandidateSelector().select(candidates)
    pre = selected
    regular_usage = asdict(usage)
    rescue = reason == "repair_budget_exhausted" and not selected.evidence.ok
    if rescue:
        generated = generate(rescue_messages(task, candidates, reviews, selected), "reviewer", 1024, "rescue")
        usage = usage.with_generation(generated)
        rescued = candidate(generated, "rescue", selected)
        if rescued.evidence.ok:
            selected = rescued

    # All online decisions are now fixed. Plus can only score these outputs.
    def score(record):
        plus = evaluate(record.code, "plus").to_dict() if has_plus else None
        return dict(code=record.code, source=record.source, base=record.evidence.to_dict(), plus=plus)

    result = dict(task_id=task.task_id, has_plus=has_plus, evaluation_mode=task.evaluation_mode,
                  inference_seed=inference_seed, stop_reason=reason, rescue_attempted=rescue,
                  initial=score(initial), pre_rescue=score(pre), final=score(selected),
                  initial_usage=dict(model_calls=1, completion_tokens=initial_generation.output_tokens),
                  regular_usage=regular_usage, correction_usage=asdict(usage), traces=traces,
                  candidates=[dict(index=c.index, code=c.code, source=c.source, base=c.evidence.to_dict()) for c in candidates])
    state.update(status="complete", result=result)
    save()
    return result


def paired_summary(rows):
    paired = [r for r in rows.values() if set(r) == {"baseline", "tuned"}]
    def ok(row, stage, suite):
        return bool(row[stage]["base"]["ok"] and (suite == "base" or row[stage]["plus"]["ok"]))
    methods = {}
    comparisons = {}
    for method in ("baseline", "tuned"):
        values = [r[method] for r in paired]
        stages = {}
        for stage in ("initial", "pre_rescue", "final"):
            stages[stage] = {}
            for suite in ("base", "plus"):
                applicable = [r for r in values if suite == "base" or r["has_plus"]]
                count = sum(ok(r, stage, suite) for r in applicable)
                stages[stage][suite] = dict(passed=count, total=len(applicable), rate=count / len(applicable) if applicable else None)
        stages["diagnostics"] = dict(
            model_calls=sum(1 + r["correction_usage"]["model_calls"] for r in values),
            output_tokens=sum(r["initial_usage"]["completion_tokens"] + r["correction_usage"]["completion_tokens"] for r in values),
            rescue_attempts=sum(r["rescue_attempted"] for r in values),
            review_calls=sum(t["stage"].startswith("review_") for r in values for t in r["traces"]),
            invalid_reviews=sum(t.get("parsed") is False for r in values for t in r["traces"]),
        )
        methods[method] = stages
    for stage in ("initial", "pre_rescue", "final"):
        comparisons[stage] = {}
        for suite in ("base", "plus"):
            applicable = [r for r in paired if suite == "base" or r["baseline"]["has_plus"]]
            wins = sum(ok(r["tuned"], stage, suite) and not ok(r["baseline"], stage, suite) for r in applicable)
            losses = sum(ok(r["baseline"], stage, suite) and not ok(r["tuned"], stage, suite) for r in applicable)
            comparisons[stage][suite] = dict(wins=wins, losses=losses, total=len(applicable), delta_pp=100 * (wins - losses) / len(applicable) if applicable else None)
    return dict(paired_tasks=len(paired), methods=methods, paired=comparisons)
