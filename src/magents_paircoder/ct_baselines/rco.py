"""Critique utility uses pairwise revision-vs-original judging, not pass rate."""
import math


def judgement_score(value, *, repair_first):
    if set(value) != {'winner', 'reason'} or value['winner'] not in ('A', 'B', 'tie') or not isinstance(value['reason'], str):
        raise ValueError('invalid pairwise judgement')
    if value['winner'] == 'tie':
        return 0.5
    return float((value['winner'] == 'A') == repair_first)


def aggregate_utility(scores):
    if len(scores) != 10 or any(type(s) not in (int, float) or not math.isfinite(s) or s not in (0, 0.5, 1) for s in scores):
        raise ValueError('ten completed directional judgements are required')
    return sum(scores) / 10


def judge_messages(context, repair, repair_first):
    import json
    a, b = (repair, context.initial_code) if repair_first else (context.initial_code, repair)
    return [dict(role='system', content=(
        'Compare two programs against the task and supplied public evidence. Judge correctness, compliance, '
        'and supported improvement; do not invent tests. Ignore presentation order. '
        'Return exactly JSON {"winner":"A"|"B"|"tie","reason":"brief grounded reason"}.')),
        dict(role='user', content=json.dumps(dict(task=context.task_prompt, public_evidence=context.visible_evidence(), A=a, B=b), ensure_ascii=False))]
