"""Independent ED and DP feedback with the shared collection and online policies."""
from copy import deepcopy
from functools import lru_cache, partial
import inspect
import json
from types import FunctionType, SimpleNamespace

from . import legacy_k4_format_online as _legacy_online
from . import native_edp_k4 as _edp
from . import native_edp_k4_full_online as _online
from .protocol import REVIEWER_SYSTEM as _EDP_SYSTEM
from .feedback import parse_fields
from .runner import PairCoderRunner
from .types import ReviewDecision

Replay = _edp.Replay
select_initial = _edp.select_initial
validate_base_generation = _edp.validate_base_generation

FIELDS = dict(ed=('concrete_evidence', 'root_cause'), dp=('root_cause', 'repair_plan'))
_DEFINITIONS = dict(
    concrete_evidence='E（Evidence，对应concrete_evidence）描述题面、可见代码或公开执行支持的具体错误证据，区分观察与推断；',
    repair_plan='P（Plan，对应repair_plan）给出具体、可执行的修复步骤，保持题目约束与接口。',
)


def _bind(function, namespace, name=None):
    """Clone a frozen function without changing its defining module."""
    result = FunctionType(function.__code__, namespace, name or function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = deepcopy(function.__kwdefaults__)
    result.__doc__ = function.__doc__
    return result


def _replace_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError('frozen native policy source no longer matches: ' + before)
    return source.replace(before, after, 1)


def _compile(function, namespace, replacements):
    source = inspect.getsource(function)
    for before, after in replacements:
        source = _replace_once(source, before, after)
    exec(compile(source, __file__ + ':' + function.__name__, 'exec'), namespace)
    return namespace[function.__name__]


def _system(mode, fields):
    removed = 'repair_plan' if mode == 'ed' else 'concrete_evidence'
    system = _replace_once(_EDP_SYSTEM, _DEFINITIONS[removed], '')
    system = _replace_once(system, '结构化EDP反馈', '结构化' + mode.upper() + '反馈')
    system = _replace_once(system, 'concrete_evidence、root_cause、repair_plan三个字段',
                           '、'.join(fields) + '两个字段')
    return system + '\n本次必须输出的字段：' + '、'.join(fields) + '。仅输出这些字段组成的JSON对象，值为非空字符串。'


@lru_cache(maxsize=2)
def make_protocol(mode):
    """Return one isolated protocol; ``mode`` must be exactly ``ed`` or ``dp``."""
    if mode not in FIELDS:
        raise ValueError('native feedback mode must be ed or dp')
    fields = FIELDS[mode]
    branches = ('e', 'ed', 'control') if mode == 'ed' else ('d', 'dp', 'control')
    version = 'native-%s-k4-sequential-base-reviewer-v1' % mode
    online_version = 'native-%s-k4-full-online-five-draw-v1' % mode
    system = _system(mode, fields)

    def feedback_messages(prompt, code, evidence):
        text = evidence if isinstance(evidence, str) else json.dumps(evidence, ensure_ascii=True, sort_keys=True)
        user = '【题目】\n%s\n\n【当前代码】\n%s\n\n【反馈测试执行证据】\n%s' % (prompt, code, text)
        return [dict(role='system', content=system), dict(role='user', content=user)]

    def reviewer_message(task, code, evidence, cards, protocol_version='v2'):
        if cards:
            raise ValueError('native K4 has no memory cards')
        return feedback_messages(task.prompt, code, evidence)[1]['content']

    def parse_review(text, **kwargs):
        try:
            value = parse_fields(text, fields)
        except (ValueError, TypeError):
            return ReviewDecision.no_op(text)
        return ReviewDecision('revise', None, value.get('concrete_evidence', ''),
                              value['root_cause'], value.get('repair_plan', ''),
                              1., (), True, text)

    def feedback_version(coder_feedback):
        if coder_feedback != mode:
            raise ValueError('native online Coder feedback must be ' + mode)
        return online_version

    # Match the frozen EDP repair prompt, deleting only the unavailable field.
    # Real public test results remain in Reviewer inputs and every offline
    # branch's shared context, as in the original protocol.
    absent_section = ('Concrete failure evidence:\\n%s\\n\\n' if mode == 'dp'
                      else '\\n\\nRequired repair:\\n%s')
    repair_message = _compile(_edp.repair_message_edp, dict(_edp.__dict__), [
        (absent_section, ''),
        ('(task.prompt, code, evidence, diagnosis, plan)',
         '(task.prompt, code, diagnosis, plan)' if mode == 'dp' else '(task.prompt, code, evidence, diagnosis)'),
    ])

    class ReviewerRunner(PairCoderRunner):
        def __init__(self, backend, verifier, *args, coder_feedback=mode, **kwargs):
            feedback_version(coder_feedback)
            super().__init__(backend, verifier, *args, **kwargs)

        def _repair_message(self, task, code, decision):
            return repair_message(task, code, decision.concrete_evidence,
                                  decision.root_cause, decision.repair_plan)

    ReviewerRunner.__name__ = mode.upper() + 'Runner'
    run_namespace = dict(PairCoderRunner._run.__globals__,
        REVIEWER_SYSTEM=system, REVIEWER_SYSTEM_V2=system,
        ROLE_SWITCH_TO_REVIEWER=system, ROLE_SWITCH_TO_REVIEWER_V2=system,
        reviewer_message=reviewer_message, parse_review_decision=parse_review)
    ReviewerRunner._run = _bind(PairCoderRunner._run, run_namespace)

    def branch_messages(task, code, public, feedback, branch):
        value = parse_fields(json.dumps(feedback), fields)
        if branch not in branches:
            raise ValueError('unknown native ' + mode.upper() + ' branch')
        if branch == branches[0]:
            selected = fields[:1]
        else:
            selected = fields
        labels = (dict(concrete_evidence='Control evidence', root_cause='Control cause', repair_plan='Control plan')
                  if branch == 'control' else
                  dict(concrete_evidence='Teacher evidence', root_cause='Root cause', repair_plan='Repair plan'))
        parts = []
        for key in selected:
            text = value[key]
            if branch == 'control':
                text = ' '.join(['generic'] * max(1, len(text.split())))
            parts.append('%s:\n%s' % (labels[key], text))
        user = ('Task:\n%s\n\nCurrent code:\n%s\n\nPublic execution evidence:\n%s\n\n%s\n\n'
                'Return only the complete corrected Python implementation.') % (
                    task.prompt, code, json.dumps(public, ensure_ascii=True, sort_keys=True), '\n\n'.join(parts))
        return [dict(role='system', content='You are the Driver. Return code only.'), dict(role='user', content=user)]

    def classify(success):
        if set(success) != set(branches) or any(type(v) is not bool for v in success.values()):
            raise ValueError('three completed branch conditions are required')
        if success[mode] and not success['control']:
            return mode + ('_helpful' if success[branches[0]] else '_incremental'), 1.
        return 'neutral_failure', .25

    run_task = partial(
        _edp.run_task, version=version, mode=mode, fields=fields, runner=ReviewerRunner,
        feedback_messages=feedback_messages, branch_names=branches,
        build_branch=branch_messages, classify=classify,
    )

    from magents_paircoder.submission import (attempt_final_reviewer_rescue, should_attempt_final_reviewer_rescue,
                                    final_reviewer_rescue_messages as _frozen_rescue_messages)
    removed = 'concrete_evidence' if mode == 'dp' else 'repair_plan'
    final_reviewer_rescue_messages = _compile(_frozen_rescue_messages, dict(_frozen_rescue_messages.__globals__), [
        ('Evidence: %s\\nRoot cause: %s\\nRepair plan: %s',
         'Root cause: %s\\nRepair plan: %s' if mode == 'dp' else 'Evidence: %s\\nRoot cause: %s'),
        ('                review.get("%s", ""),\n' % removed, ''),
    ])
    rescue = _bind(attempt_final_reviewer_rescue, dict(attempt_final_reviewer_rescue.__globals__,
        final_reviewer_rescue_messages=final_reviewer_rescue_messages))
    trajectory_namespace = dict(_legacy_online.run_trajectory.__globals__,
        FormatOnlyRunner=ReviewerRunner, feedback_version=feedback_version,
        attempt_final_reviewer_rescue=rescue, should_attempt_final_reviewer_rescue=should_attempt_final_reviewer_rescue)
    run_trajectory = _compile(_legacy_online.run_trajectory, trajectory_namespace, [
        ('    from magents_paircoder.submission import attempt_final_reviewer_rescue, should_attempt_final_reviewer_rescue\n', ''),
        ("coder_feedback='ep'", 'coder_feedback=%r' % mode),
    ])
    online_namespace = dict(_online.__dict__, ONLINE_VERSION=online_version)
    return SimpleNamespace(mode=mode, VERSION=version, ONLINE_VERSION=online_version,
        FIELDS=fields, SYSTEM=system, BRANCHES=branches, feedback_messages=feedback_messages,
        ReviewerRunner=ReviewerRunner, OnlineRunner=ReviewerRunner, parse_review=parse_review,
        run_task=run_task, branch_messages=branch_messages, classify=classify,
        run_trajectory=run_trajectory, final_reviewer_rescue_messages=final_reviewer_rescue_messages,
        initial_prefix=_bind(_online.initial_prefix, online_namespace),
        validate_provenance=_bind(_online.validate_provenance, online_namespace),
        trajectory_report=_online.trajectory_report, evaluation_groups=_online.evaluation_groups,
        select_initial=select_initial, Replay=Replay, validate_base_generation=validate_base_generation)
