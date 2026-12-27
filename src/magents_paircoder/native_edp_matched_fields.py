"""Matched-field projections of an EDP example."""
from .feedback import part_messages

MODES = ("ep", "ed", "dp")
MAX_LENGTH = 2112
FIELDS = dict(
    ep=("concrete_evidence", "repair_plan"),
    ed=("concrete_evidence", "root_cause"),
    dp=("root_cause", "repair_plan"),
)


def fields(mode):
    if mode not in MODES:
        raise ValueError("matched field mode must be ep, ed, or dp")
    return FIELDS[mode]


def feedback_system(mode):
    fields(mode)
    if mode == "ep":
        return part_messages("", "ep")[0]["content"]
    from .native_feedback_k4 import make_protocol

    return make_protocol(mode).SYSTEM


def messages(user, mode):
    if not isinstance(user, str):
        raise ValueError("user must remain text")
    return [dict(role="system", content=feedback_system(mode)), dict(role="user", content=user)]
