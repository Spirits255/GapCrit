"""Matched two-field interfaces under the frozen full EDP online policy.

The enclosing evaluator versions the intervention. Task identities deliberately
remain the original EDP identities so the same audited C0 is reused in all arms.
No historical module namespace is mutated.
"""
from copy import deepcopy
from functools import lru_cache
import inspect
from types import FunctionType, SimpleNamespace

from . import legacy_k4_format_online as legacy
from .native_edp_k4 import EDPRunner, _reviewer_message, repair_message_edp
from .native_edp_k4_full_online import ONLINE_VERSION, run_trajectory as original_trajectory
from .feedback import parse_fields
from .types import ReviewDecision


def _bind(fn, **overrides):
    result = FunctionType(fn.__code__, dict(fn.__globals__, **overrides), fn.__name__,
                          fn.__defaults__, fn.__closure__)
    result.__kwdefaults__ = deepcopy(fn.__kwdefaults__)
    return result


def _compile(fn, replacements, **overrides):
    source = inspect.getsource(fn)
    for before, after in replacements:
        if source.count(before) != 1:
            raise ValueError('frozen matched-fields policy source changed: '+before)
        source = source.replace(before, after, 1)
    namespace = dict(fn.__globals__, **overrides)
    exec(compile(source, __file__+':'+fn.__name__, 'exec'), namespace)
    return namespace[fn.__name__]


def parse_review(text, *, mode, **kwargs):
    from .native_edp_matched_fields import fields
    try:
        value = parse_fields(text, fields(mode))
    except (ValueError, TypeError):
        return ReviewDecision.no_op(text)
    return ReviewDecision('revise', None, value.get('concrete_evidence', ''),
        value.get('root_cause', ''), value.get('repair_plan', ''), 1., (), True, text)


@lru_cache(maxsize=3)
def make_protocol(mode):
    from .native_edp_matched_fields import fields, feedback_system
    selected = fields(mode); system = feedback_system(mode)
    missing = (set(('concrete_evidence', 'root_cause', 'repair_plan'))-set(selected)).pop()
    section = dict(concrete_evidence='Concrete failure evidence:\\n%s\\n\\n',
                   root_cause='Root cause:\\n%s\\n\\n',
                   repair_plan='Required repair:\\n%s\\n\\n')[missing]
    arguments = dict(concrete_evidence='evidence', root_cause='diagnosis', repair_plan='plan')
    remaining = ', '.join(['task.prompt', 'code']+[arguments[k] for k in
        ('concrete_evidence', 'root_cause', 'repair_plan') if k != missing])
    repair = _compile(repair_message_edp, [(section, ''),
        ('(task.prompt, code, evidence, diagnosis, plan)', '('+remaining+')')])

    def feedback_version(coder_feedback):
        if coder_feedback != mode:
            raise ValueError('matched-fields Coder feedback must be '+mode)
        return ONLINE_VERSION

    def parse(text, **kwargs):
        return parse_review(text, mode=mode, **kwargs)

    class MatchedRunner(EDPRunner):
        def __init__(self, *args, coder_feedback=mode, **kwargs):
            feedback_version(coder_feedback)
            super().__init__(*args, **kwargs)

        def _repair_message(self, task, code, decision):
            return repair(task, code, decision.concrete_evidence,
                          decision.root_cause, decision.repair_plan)

    MatchedRunner._run = _bind(EDPRunner._run, REVIEWER_SYSTEM=system,
        REVIEWER_SYSTEM_V2=system, ROLE_SWITCH_TO_REVIEWER=system,
        ROLE_SWITCH_TO_REVIEWER_V2=system, reviewer_message=_reviewer_message,
        parse_review_decision=parse)

    from magents_paircoder.submission import (attempt_final_reviewer_rescue,
        final_reviewer_rescue_messages, should_attempt_final_reviewer_rescue)
    labels = dict(concrete_evidence='Evidence: %s', root_cause='Root cause: %s',
                  repair_plan='Repair plan: %s')
    rescue_prompt = _compile(final_reviewer_rescue_messages, [
        ('Evidence: %s\\nRoot cause: %s\\nRepair plan: %s',
         '\\n'.join(labels[k] for k in ('concrete_evidence', 'root_cause', 'repair_plan') if k != missing)),
        ('                review.get("%s", ""),\n'%missing, '')])
    rescue = _bind(attempt_final_reviewer_rescue, final_reviewer_rescue_messages=rescue_prompt)
    run = _compile(legacy.run_trajectory, [
        ('    from magents_paircoder.submission import attempt_final_reviewer_rescue, should_attempt_final_reviewer_rescue\n', '')],
        FormatOnlyRunner=MatchedRunner, feedback_version=feedback_version,
        attempt_final_reviewer_rescue=rescue,
        should_attempt_final_reviewer_rescue=should_attempt_final_reviewer_rescue)
    return SimpleNamespace(mode=mode, FIELDS=selected, SYSTEM=system, Runner=MatchedRunner,
        run_trajectory=run, final_reviewer_rescue_messages=rescue_prompt)


def run_trajectory(task, backend, verify, inference_seed, state=None, checkpoint=None,
                   *, mode, coder_feedback=None, condition='tuned'):
    from .native_edp_matched_fields import fields
    fields(mode)
    if condition not in ('baseline', 'tuned'):
        raise ValueError('unknown matched-fields evaluation condition')
    expected = 'edp' if condition == 'baseline' else mode
    if coder_feedback not in (None, expected):
        raise ValueError('matched-fields Coder feedback must be '+expected)
    run = original_trajectory if condition == 'baseline' else make_protocol(mode).run_trajectory
    return run(task, backend, verify, inference_seed, state, checkpoint, coder_feedback=expected)
