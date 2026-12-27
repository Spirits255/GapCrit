"""Execution-guided critique synthesis and rewards, adapted to common EDP."""
import json


INFRASTRUCTURE_FAILURES = ('runner_error', 'oracle_unavailable', 'invalid_suite')


def checked_execution(value):
    if hasattr(value, 'to_dict'):
        value = value.to_dict()
    if type(value.get('ok')) is not bool or value.get('failure_type') in INFRASTRUCTURE_FAILURES:
        raise RuntimeError('execution infrastructure failure')
    return value


def training_reward(base, plus, has_plus=True):
    base = checked_execution(base)
    plus = checked_execution(plus) if has_plus else base
    return float(base['ok'] and plus['ok'])


def synthesis_messages(messages, execution):
    """This extra user turn never appears in the exported SFT prompt."""
    summary = {suite: {k: value.get(k) for k in ('ok', 'failure_type', 'passed_cases', 'total_cases')}
               for suite, value in execution.items()}
    return messages + [dict(role='user', content=(
        'Offline training hint (not available at deployment): ' + json.dumps(summary, sort_keys=True) +
        '. Use it to calibrate the critique. Never quote this private hint or invent private input/output. '
        'Return only the three-field EDP JSON.'))]


def validate_synthesis(text):
    from .records import parse_edp
    value = parse_edp(text)
    joined = ' '.join(value.values()).lower()
    if any(term in joined for term in ('offline training hint', 'private hint', '隐藏测试', 'private test')):
        raise ValueError('private synthesis hint leaked into target')
    return value


def group_advantages(rewards):
    import math
    if len(rewards) != 8 or any(r not in (0, 1) for r in rewards):
        raise ValueError('CTRL requires eight completed binary rewards')
    mean = sum(rewards) / 8
    std = math.sqrt(sum((v - mean) ** 2 for v in rewards) / 8)
    return [(v - mean) / (std + 1e-6) for v in rewards]


def grpo_loss(current, old, reference, advantage, beta=0.001, clip=0.2):
    import torch
    if current.numel() == 0 or current.shape != old.shape or current.shape != reference.shape:
        raise ValueError('token probability lengths differ')
    ratio = (current - old.detach()).exp()
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1-clip, 1+clip) * advantage)
    delta = reference.detach() - current
    return (-surrogate + beta * (delta.exp() - delta - 1)).mean()
