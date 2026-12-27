"""Four-field Reviewer predictions under the unchanged two-round EDP policy."""
from copy import deepcopy
import json
import re
from types import FunctionType

from .native_edp_k4 import EDP, EDP_SYSTEM
from .native_edp_k4_full_online import EDPOnlineRunner, ONLINE_VERSION, run_trajectory as _original
from .native_edp_output import OUTPUT_SYSTEM, parse_output
from .types import ReviewDecision


def parse_review(text, **kwargs):
    """The prediction is audited separately and has no controller meaning."""
    try:
        fields = parse_output(text)
    except (ValueError, TypeError):
        return ReviewDecision.no_op(text)
    return ReviewDecision('revise', None, fields['concrete_evidence'], fields['root_cause'],
                          fields['repair_plan'], 1., (), True, text)


def _edp_history(text):
    fields = parse_output(text)
    # The trained format appends output. Preserve the original EDP JSON bytes,
    # including its spacing, whenever it follows that canonical field order.
    stripped, count = re.subn(r',\s*"output"\s*:\s*[01](?=\s*}\s*$)', '', text)
    if count == 1:
        return stripped
    return json.dumps({key: fields[key] for key in EDP}, ensure_ascii=False)


class _CoderHistory:
    """Keep raw Reviewer responses in the cache, remove prediction at Coder input."""
    def __init__(self, backend):
        self.backend = backend
        self.reviews = {}

    def generate(self, messages, role, max_new_tokens, sampling=None):
        if role == 'driver':
            messages = deepcopy(messages)
            for message in messages:
                content = message['content']
                if message['role'] == 'system' and content == OUTPUT_SYSTEM:
                    message['content'] = EDP_SYSTEM
                elif message['role'] == 'assistant' and content in self.reviews:
                    message['content'] = self.reviews[content]
        value = self.backend.generate(messages, role, max_new_tokens, sampling)
        if role == 'reviewer':
            try:
                self.reviews[value.text] = _edp_history(value.text)
            except (ValueError, TypeError):
                # A failed schema attempt can precede a successful retry and a
                # role switch. Its raw prediction must not enter Coder history.
                self.reviews[value.text] = ('[Invalid EDP review]' if '"output"' in value.text
                                            else value.text)
        return value


class OutputRunner(EDPOnlineRunner):
    def __init__(self, backend, *args, **kwargs):
        super().__init__(_CoderHistory(backend), *args, **kwargs)


_old_run = EDPOnlineRunner._run
OutputRunner._run = FunctionType(_old_run.__code__, dict(_old_run.__globals__,
    REVIEWER_SYSTEM=OUTPUT_SYSTEM, REVIEWER_SYSTEM_V2=OUTPUT_SYSTEM,
    ROLE_SWITCH_TO_REVIEWER=OUTPUT_SYSTEM, ROLE_SWITCH_TO_REVIEWER_V2=OUTPUT_SYSTEM,
    parse_review_decision=parse_review), _old_run.__name__, _old_run.__defaults__, _old_run.__closure__)

_tuned = FunctionType(_original.__code__, dict(_original.__globals__, FormatOnlyRunner=OutputRunner),
                      _original.__name__, _original.__defaults__, _original.__closure__)
_tuned.__kwdefaults__ = deepcopy(_original.__kwdefaults__)


def run_trajectory(task, backend, verify, inference_seed, state=None, checkpoint=None,
                   *, coder_feedback='edp', condition='tuned'):
    """Share C0's old identity; the enclosing evaluation has a new protocol identity."""
    if condition not in ('baseline', 'tuned'):
        raise ValueError('unknown output evaluation condition')
    runner = _original if condition == 'baseline' else _tuned
    return runner(task, backend, verify, inference_seed, state, checkpoint, coder_feedback=coder_feedback)
