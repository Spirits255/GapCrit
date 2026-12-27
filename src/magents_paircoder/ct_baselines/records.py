"""Validated supervision records, separate from provenance and execution audit."""
import json
import math

KEYS = ('concrete_evidence', 'root_cause', 'repair_plan')


def parse_json(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate JSON field')
            result[key] = value
        return result
    return json.loads(text, object_pairs_hook=unique)


def parse_edp(text):
    from magents_paircoder.feedback import parse_fields
    return parse_fields(text, KEYS)


def canonical_edp(text):
    return json.dumps(parse_edp(text), ensure_ascii=False, separators=(',', ':'))


def validate_messages(messages):
    if not isinstance(messages, list) or len(messages) != 2 or [m.get('role') for m in messages] != ['system', 'user']:
        raise ValueError('expected system and user messages')
    if any(set(m) != {'role', 'content'} or not isinstance(m['content'], str) or not m['content'].strip() for m in messages):
        raise ValueError('invalid message content')


def validate_sft_row(row):
    if set(row) != {'messages', 'target', 'loss_weight'} or row['loss_weight'] != 1.0:
        raise ValueError('SFT uses only target-only, unit-weight supervision')
    validate_messages(row['messages'])
    parse_edp(row['target'])


def validate_rco_group(row):
    if set(row) != {'messages', 'feedbacks', 'utilities'}:
        raise ValueError('invalid RCO record')
    validate_messages(row['messages'])
    if len(row['feedbacks']) != 4 or len(row['utilities']) != 4:
        raise ValueError('RCO requires four independent candidates')
    for text in row['feedbacks']:
        parse_edp(text)
    if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in row['utilities']):
        raise ValueError('invalid utility')


def validate_preference(row):
    if set(row) != {'messages', 'chosen', 'rejected'}:
        raise ValueError('invalid preference record')
    validate_messages(row['messages'])
    parse_edp(row['chosen'])
    parse_edp(row['rejected'])
    if row['chosen'] == row['rejected']:
        raise ValueError('identical feedback has no strict preference')


def token_pair(tokenizer, messages, target):
    """Full chat encoding, assistant-only mask, including the actual EOS suffix."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,return_dict=False)
    full = tokenizer.apply_chat_template(messages + [dict(role='assistant', content=target)], tokenize=True, add_generation_prompt=False,return_dict=False)
    prompt, full = list(prompt), list(full)
    if full[:len(prompt)] != prompt or len(full) <= len(prompt):
        raise ValueError('chat template must preserve the prompt and a nonempty response')
    return prompt, full[len(prompt):]
