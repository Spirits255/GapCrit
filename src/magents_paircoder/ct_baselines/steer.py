"""Student preference selection with independent reorder confirmation."""
import json


def validate_judgement(value):
    if not isinstance(value, dict) or set(value) != {'accepted', 'best', 'worst', 'reason'} or type(value['accepted']) is not bool or not isinstance(value['reason'], str) or not value['reason'].strip():
        raise ValueError('invalid preference judgement')
    if value['accepted'] and (any(type(value[k]) is not int or not 0 <= value[k] < 10 for k in ('best','worst')) or value['best'] == value['worst']):
        raise ValueError('invalid candidate index')
    return value


def parse_judgement(text):
    from .records import parse_json
    return validate_judgement(parse_json(text))


def preference_pair(candidates, first, second, order):
    if len(candidates) != 10 or sorted(order) != list(range(10)):
        raise ValueError('ten candidates and a permutation are required')
    for value in (first, second):
        validate_judgement(value)
        if not value['accepted']:
            return None
        if type(value['best']) is not int or type(value['worst']) is not int or not (0 <= value['best'] < 10 and 0 <= value['worst'] < 10):
            raise ValueError('invalid candidate index')
    best, worst = first['best'], first['worst']
    if best == worst or best != order[second['best']] or worst != order[second['worst']] or candidates[best] == candidates[worst]:
        return None
    return candidates[best], candidates[worst]


def judge_messages(context, candidates, order):
    return [dict(role='system', content=(
        'Evaluate high-level code critiques for grounded correctness, clarity, and nonintrusive guidance. '
        'Critiques must not give code, commands, exact changes, technical prescriptions or replacement solutions. '
        'Choose a clearly valid best and a meaningfully worse worst, indexed 0..9 in the displayed list. '
        'Reject if equivalent, all faulty, or evidence is insufficient. Do not infer quality from model identity '
        'or task outcome. Return exactly JSON {"accepted":true|false,"best":0,"worst":1,"reason":"..."}.')),
        dict(role='user', content=json.dumps(dict(task=context.task_prompt, code=context.initial_code,
             public_evidence=context.visible_evidence(), candidates=[candidates[i] for i in order]), ensure_ascii=False))]
