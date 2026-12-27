"""Field validation and prompt construction for the matched schemas."""
import json
import re
from .protocol import REVIEWER_SYSTEM

EP = ("concrete_evidence", "repair_plan")
EDP = ("concrete_evidence", "root_cause", "repair_plan")


def parse_fields(text, keys):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate field: " + key)
            result[key] = value
        return result

    if not isinstance(text, str):
        raise ValueError("feedback must be text")
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    try:
        result = json.loads(text, object_pairs_hook=pairs)
    except (ValueError, TypeError) as exc:
        raise ValueError("invalid feedback JSON: " + str(exc))
    if not isinstance(result, dict) or set(result) != set(keys):
        raise ValueError("expected fields: " + ",".join(keys))
    if any(not isinstance(result[k], str) or not result[k].strip() for k in keys):
        raise ValueError("all requested fields must be nonempty strings")
    return {key: result[key].strip() for key in keys}


def part_messages(user, part):
    if part in ("ep", "edp"):
        # Preserve the frozen EDP instruction verbatim except the requested D
        # definition and output schema for EP. A two-field arm is a fresh generation.
        system = REVIEWER_SYSTEM
        if part == "ep":
            system = system.replace("D（Diagnosis，对应root_cause）解释具体代码或算法缺陷及其如何导致上述现象，无法确定时说明不确定性；", "")
            system = system.replace("结构化EDP反馈", "结构化EP反馈").replace(
                "concrete_evidence、root_cause、repair_plan三个字段", "concrete_evidence、repair_plan两个字段"
            )
        keys = EP if part == "ep" else EDP
    else:
        raise ValueError("unknown generation part")
    system += "\n本次必须输出的字段：" + "、".join(keys) + "。仅输出这些字段组成的JSON对象，值为非空字符串。"
    return [dict(role="system", content=system), dict(role="user", content=user)]
