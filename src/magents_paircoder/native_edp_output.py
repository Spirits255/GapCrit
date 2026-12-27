"""Coder-support supervision and parsing for the output ablation."""
import json
import re
from .final_edp_online import identity_hash
from .native_edp_k4 import EDP, EDP_SYSTEM

OUTPUT_SYSTEM = (
    EDP_SYSTEM.replace(
        "concrete_evidence、root_cause、repair_plan三个字段",
        "concrete_evidence、root_cause、repair_plan、output四个字段",
    )
    .replace("每个字段均为非空字符串。", "前三字段为非空字符串，output为整数0或1。")
    .replace(
        "不输出完整修复代码、Markdown围栏、Outcome、额外字段或JSON之外的文字。",
        "output表示同一EDP在既定预算内有Coder修复成功记录为1，否则为0；在线时依据可见信息预测。" "不输出完整代码、Markdown、额外字段或JSON之外的文字。",
    )
    .replace(
        "concrete_evidence、root_cause、repair_plan。仅输出这些字段组成的JSON对象，值为非空字符串。",
        "concrete_evidence、root_cause、repair_plan、output。仅输出这四字段的JSON对象。",
    )
)


def output_messages(user):
    return [dict(role="system", content=OUTPUT_SYSTEM), dict(role="user", content=user)]


def parse_output(text):
    if not isinstance(text, str):
        raise ValueError("output JSON must be text")

    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError("duplicate JSON field: " + k)
            result[k] = v
        return result

    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    try:
        value = json.loads(text, object_pairs_hook=pairs)
    except (ValueError, TypeError) as exc:
        raise ValueError("invalid output JSON: " + str(exc))
    if (
        not isinstance(value, dict)
        or set(value) != set(EDP) | {"output"}
        or any(not isinstance(value[k], str) or not value[k].strip() for k in EDP)
        or type(value["output"]) is not int
        or value["output"] not in (0, 1)
    ):
        raise ValueError("three nonempty EDP strings and integer output0/1 required")
    return (
        {k: value[k].strip() for k in EDP} | {"output": value["output"]}
        if hasattr(dict, "__or__")
        else dict([(k, value[k].strip()) for k in EDP] + [("output", value["output"])])
    )


def _label_proof(state, target, task_id):
    result = state.get("result", {})
    if (
        state.get("status") != "complete"
        or result.get("task_id") != task_id
        or result.get("target") != target
    ):
        raise ValueError("complete task/target provenance required")

    def score(code, suite, saved):
        if (
            not isinstance(code, str)
            or not isinstance(saved, dict)
            or type(saved.get("ok")) is not bool
            or saved.get("suite") != suite
            or saved.get("task_id") != task_id
            or saved.get("failure_type") in ("runner_error", "oracle_unavailable", "invalid_suite")
            or state.get("executions", {}).get(identity_hash((code, suite))) != saved
        ):
            raise ValueError("valid saved execution proof required")
        return saved["ok"]

    if result.get("status") == "local_rescued":
        local = result["local"]
        if (
            local.get("rescued") is not True
            or local.get("feedback") != target
            or local.get("usage", {}).get("repair_rounds") != 1
            or not score(local["code"], "base", local["base"])
        ):
            raise ValueError("local EDP Coder-success proof missing")
        return (
            1,
            "base",
            dict(valid_attempts=1, successful_seeds=[0], source="local same EDP Coder repair; Base only"),
        )
    if result.get("status") != "teacher_completed" or result.get("teacher_edp") != target:
        raise ValueError("valid Teacher feedback record required")
    attempts = result.get("branches", {}).get("edp", [])
    if len(attempts) != 4 or [c.get("seed") for c in attempts] != list(range(4)):
        raise ValueError("four complete EDP Coder attempts required")
    successes = [c["seed"] for c in attempts if score(c["code"], "plus", c["score"])]
    if result.get("branch_success", {}).get("edp") is not bool(successes):
        raise ValueError("branch summary disagrees with executions")
    return (
        int(bool(successes)),
        "plus",
        dict(
            valid_attempts=4,
            successful_seeds=successes,
            source="same Teacher EDP, four frozen Coder repairs; Plus",
        ),
    )
