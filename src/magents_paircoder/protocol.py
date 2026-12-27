"""EDP prompt primitives and atomic writes for collected records."""
import json
import os
import re
import tempfile
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable

EDP_KEYS = ("concrete_evidence", "root_cause", "repair_plan")
REVIEWER_SYSTEM = (
    "你是代码审查与修复指导助手。请根据题目、当前代码和公开执行证据，生成结构化EDP反馈。"
    "E（Evidence，对应concrete_evidence）描述题面、可见代码或公开执行支持的具体错误证据，区分观察与推断；"
    "D（Diagnosis，对应root_cause）解释具体代码或算法缺陷及其如何导致上述现象，无法确定时说明不确定性；"
    "P（Plan，对应repair_plan）给出具体、可执行的修复步骤，保持题目约束与接口。"
    "只能依据输入提供的信息，不得编造测试结果或隐藏测试信息，不得假设能访问先前会话、未来修复或Teacher Final。"
    "只输出一个JSON对象，且恰好按顺序包含concrete_evidence、root_cause、repair_plan三个字段，"
    "每个字段均为非空字符串。不输出完整修复代码、Markdown围栏、Outcome、额外字段或JSON之外的文字。"
)
CODER_SYSTEM = (
    "你是代码修复助手。请根据题目、当前代码、公开执行证据和EDP反馈修复代码。"
    "E（Evidence，对应concrete_evidence）描述错误证据，D（Diagnosis，对应root_cause）解释错误原因，"
    "P（Plan，对应repair_plan）给出修复步骤。请依据这些反馈完成修复，满足题目要求，"
    "并保留要求的函数签名或标准输入输出接口。只能使用当前提供的信息，不编造测试结果，不依赖先前会话。"
    "只输出完整的修复后Python代码，不输出解释，不使用Markdown代码围栏。"
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("EDP JSON contains a duplicate field")
        result[key] = value
    return result


def parse_edp(value: Any) -> dict:
    """Parse an EDP and require exactly the three frozen non-empty text fields."""
    if isinstance(value, str):
        value = value.strip()
        fenced = re.fullmatch(
            r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", value, flags=re.DOTALL | re.IGNORECASE
        )
        if fenced is not None:
            value = fenced.group(1)
        try:
            value = json.loads(value, object_pairs_hook=_unique_object)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError("EDP must be valid JSON") from exc
    if not isinstance(value, Mapping) or set(value) != set(EDP_KEYS):
        raise ValueError("EDP must contain exactly the three required fields")
    result = {}
    for key in EDP_KEYS:
        item = value[key]
        if not isinstance(item, str) or not item.strip():
            raise ValueError("EDP fields must be non-empty strings")
        result[key] = unicodedata.normalize("NFC", item.replace("\r\n", "\n").replace("\r", "\n")).strip()
    return result


def reviewer_messages(task_prompt: str, candidate_code: str, public_evidence: str) -> list:
    return _messages(
        REVIEWER_SYSTEM,
        "【题目】\n%s\n\n【当前代码】\n%s\n\n【反馈测试执行证据】\n%s"
        % (
            _required_text(task_prompt, "task_prompt"),
            _required_text(candidate_code, "candidate_code"),
            public_evidence.strip()
            if isinstance(public_evidence, str) and public_evidence.strip()
            else "无可用反馈测试执行证据。",
        ),
    )


def coder_messages(task_prompt: str, candidate_code: str, public_evidence: str, edp: Any) -> list:
    return _messages(
        CODER_SYSTEM, _feedback_user(task_prompt, candidate_code, public_evidence, parse_edp(edp))
    )


def _feedback_user(task_prompt: str, candidate_code: str, public_evidence: str, edp: dict) -> str:
    user = reviewer_messages(task_prompt, candidate_code, public_evidence)[1]["content"]
    return user + (
        "\n\n【EDP反馈】\nE｜Evidence｜错误证据：\n%s\n\n"
        "D｜Diagnosis｜错误原因：\n%s\n\nP｜Plan｜修复计划：\n%s" % tuple(edp[key] for key in EDP_KEYS)
    )


def _messages(system: str, user: str) -> list:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _required_text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + " must be a non-empty string")
    return value


def atomic_write_json(path: os.PathLike, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_jsonl(path: os.PathLike, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
