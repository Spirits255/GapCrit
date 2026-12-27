"""Teacher critique SFT; no utility-based sample selection."""
from .config import system_for
from .records import canonical_edp, validate_sft_row
from .store import file_hash


def messages_for(context, method):
    return [dict(role='system', content=system_for(method)), dict(role='user', content=context.user_text())]


def build_sft_row(context, target, method):
    row = dict(messages=messages_for(context, method), target=canonical_edp(target), loss_weight=1.0)
    validate_sft_row(row)
    return row


def reuse_teacher(state, messages, settings):
    """Exact request match only. Old templates are not silently relabelled."""
    result = state.get('result', {})
    if result.get('status') != 'teacher_completed':
        return None
    for attempt in state.get('teacher_attempts', []):
        if attempt.get('messages') == messages and attempt.get('settings') == settings:
            response = attempt.get('response', {})
            if response.get('model') == settings.get('model') and not response.get('truncated'):
                try:
                    return canonical_edp(response['text'])
                except (KeyError, ValueError):
                    pass
    return None


def audit_teacher_reuse(contexts, directory, settings):
    """Missing provenance is a rejection, even when the old text looks useful."""
    from collections import Counter
    import json
    from pathlib import Path
    contexts={c.task_id:c for c in contexts}
    reasons={key:'no_historical_teacher' for key in contexts}
    targets={}
    for path in sorted(Path(directory).glob('*/*.json')):
        state=json.loads(path.read_text())
        result=state.get('result',{})
        key=result.get('task_id')
        if key not in contexts or result.get('status')!='teacher_completed':continue
        context=contexts[key]
        if path.parent.name!=context.partition or result.get('selection',{}).get('code')!=context.initial_code:
            reasons[key]='different_initial_code';continue
        target=reuse_teacher(state,messages_for(context,'cft'),settings)
        if target is None:
            reasons[key]='request_settings_or_response_not_exact'
        else:
            targets[key]=dict(target=target,source=str(path.resolve()),sha256=file_hash(path))
            reasons[key]='compatible'
    return targets,dict(contexts=len(contexts),counts=dict(Counter(reasons.values())),reasons=reasons,
        compatible_sources={key:{k:v for k,v in value.items() if k!='target'} for key,value in targets.items()})
