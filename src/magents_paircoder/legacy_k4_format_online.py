"""Legacy PairCoder policy with three-field reviews and explicit EP/EDP Coder input."""
from dataclasses import asdict
from types import FunctionType

from magents_eval.evaluator import EvaluationResult
from .backend import SamplingSettings, extract_candidate
from .continuous_backend import ContinuousGenerationResult
from .external_review import task_identity_hash
from .protocol import REVIEWER_SYSTEM, parse_edp, reviewer_messages
from .final_edp_online import identity_hash
from .prompts import driver_messages
from .runner import PairCoderRunner
from .types import BudgetLimits, ReviewDecision

VERSION = 'legacy-k4-online-three-field-format-only-v1'
EDP_VERSION = 'legacy-k4-online-three-field-coder-edp-v1'


def feedback_version(coder_feedback):
    if coder_feedback not in ('ep', 'edp'):
        raise ValueError('unknown coder feedback mode: ' + str(coder_feedback))
    return EDP_VERSION if coder_feedback == 'edp' else VERSION


def reviewer_message(task, code, evidence, cards, protocol_version='v2'):
    if cards:
        raise ValueError('format-only legacy experiment has no memory cards')
    return reviewer_messages(task.prompt, code, evidence)[1]['content']


def parse_review(text, **kwargs):
    try:
        edp = parse_edp(text)
    except (ValueError, TypeError):
        return ReviewDecision.no_op(text)
    # Legacy control plumbing only: these fields are not generated or trained.
    return ReviewDecision('revise', None, edp['concrete_evidence'], edp['root_cause'],
                          edp['repair_plan'], 1.0, (), True, text)


class FormatOnlyRunner(PairCoderRunner):
    def __init__(self, *args, coder_feedback='ep', **kwargs):
        feedback_version(coder_feedback)
        self.coder_feedback = coder_feedback
        super().__init__(*args, **kwargs)

    def _repair_message(self, task, code, decision):
        if self.coder_feedback == 'ep':
            return super()._repair_message(task, code, decision)
        return (
            "Task:\n%s\n\nCurrent code:\n%s\n\nConcrete failure evidence:\n%s\n\n"
            "Root cause:\n%s\n\nRequired repair:\n%s\n\n"
            "Return only the complete corrected Python implementation."
        ) % (task.prompt, code, decision.concrete_evidence, decision.root_cause, decision.repair_plan)


# Keep legacy history, role switches, retries and selection. The instance method
# above changes only the Coder feedback in the separately versioned EDP mode.
_old_run = PairCoderRunner._run
FormatOnlyRunner._run = FunctionType(_old_run.__code__, dict(
    _old_run.__globals__, REVIEWER_SYSTEM=REVIEWER_SYSTEM, REVIEWER_SYSTEM_V2=REVIEWER_SYSTEM,
    ROLE_SWITCH_TO_REVIEWER=REVIEWER_SYSTEM, ROLE_SWITCH_TO_REVIEWER_V2=REVIEWER_SYSTEM,
    reviewer_message=reviewer_message, parse_review_decision=parse_review),
    name=_old_run.__name__, argdefs=_old_run.__defaults__, closure=_old_run.__closure__)


def run_trajectory(task, backend, verify, inference_seed, state=None, checkpoint=None, *, coder_feedback='ep'):
    """Save every generation before tests; replay an interrupted legacy trajectory."""
    from magents_paircoder.submission import attempt_final_reviewer_rescue, should_attempt_final_reviewer_rescue
    state = {} if state is None else state
    version = feedback_version(coder_feedback)
    binding = task_identity_hash(dict(version=version, task=asdict(task), inference_seed=inference_seed))
    if state.get('identity', binding) != binding:
        raise ValueError('legacy trajectory task/seed identity changed')
    state['identity'] = binding
    generations = state.setdefault('generations', [])
    evaluations = state.setdefault('evaluations', {})
    cursor = 0

    def save():
        if checkpoint:
            checkpoint(state)

    class CachedBackend:
        def generate(self, messages, role, max_new_tokens, sampling=None):
            nonlocal cursor
            request = dict(messages=messages, role=role, max_new_tokens=max_new_tokens,
                           sampling=asdict(sampling) if sampling else None,
                           stage='initial' if cursor == 0 else 'legacy_call_%d' % cursor)
            digest = identity_hash(request)
            if cursor < len(generations):
                old = generations[cursor]
                if old['request_hash'] != digest or old['request'] != request:
                    raise ValueError('saved legacy request prefix changed')
                result = ContinuousGenerationResult(**old['generation'])
            else:
                result = backend.generate(messages, role, max_new_tokens, sampling)
                generations.append(dict(request=request, request_hash=digest, generation=asdict(result)))
                save()
            cursor += 1
            return result

    def execute(code, suite):
        key = identity_hash((code, suite))
        if key not in evaluations:
            result = verify(code, suite)
            if result.failure_type in ('runner_error', 'oracle_unavailable', 'invalid_suite'):
                raise RuntimeError('infrastructure verification failure: ' + str(result))
            evaluations[key] = result.to_dict()
            save()
        return EvaluationResult(**evaluations[key])

    cached = CachedBackend()
    initial = cached.generate(driver_messages(task), 'driver', 512, SamplingSettings(inference_seed))
    code = extract_candidate(initial.text, task.entry_point)
    if not code.strip():
        # A generated empty program is a real failure; keep the legacy runner's
        # nonempty frozen-initial API without giving it any extra solution text.
        code = '# Empty generated program\n'
    limits = BudgetLimits(max_model_calls=4, max_completion_tokens=2048, max_repair_rounds=2,
                          max_role_switches=1, max_memory_cards=0, max_memory_tokens=0)
    outcome = FormatOnlyRunner(cached, lambda candidate: execute(candidate, 'base'), [], limits,
        protocol_version='v2', reviewer_max_new_tokens=512, repair_malformed_reviews=True,
        coder_feedback=coder_feedback,
        ).run_from_initial(task, code, 'legacy-format-seed%d' % inference_seed)
    final_code = outcome.final_code
    final_base = execute(final_code, 'base')
    final_plus = execute(final_code, 'plus')
    initial_base, initial_plus = execute(code, 'base'), execute(code, 'plus')
    pre_rescue = dict(code=final_code, base=final_base.to_dict(), plus=final_plus.to_dict())
    rescue = None
    stop_reason = outcome.stop_reason
    if should_attempt_final_reviewer_rescue(True, outcome.stop_reason):
        rescue = attempt_final_reviewer_rescue(task, outcome, cached,
            lambda task, code: execute(code, 'base'), lambda task, code: execute(code, 'plus'), max_new_tokens=512)
        if rescue['accepted']:
            final_code, final_base, final_plus = rescue['final_code'], rescue['base'], rescue['plus']
        stop_reason = 'reviewer_rescue_passed' if rescue['accepted'] else 'reviewer_rescue_failed'
    if cursor != len(generations):
        raise ValueError('saved legacy trajectory has an unreachable generation suffix')
    result = dict(task_id=task.task_id, inference_seed=inference_seed, evaluation_mode=task.evaluation_mode,
        has_plus=True, initial=dict(code=code, base=initial_base.to_dict(), plus=initial_plus.to_dict()),
        pre_rescue=pre_rescue,
        final=dict(code=final_code, base=final_base.to_dict(), plus=final_plus.to_dict()),
        regular_usage=asdict(outcome.usage), total_usage=asdict(rescue['usage'] if rescue else outcome.usage),
        traces=list(outcome.traces), candidates=[asdict(c) for c in outcome.candidates],
        rescue_attempted=rescue is not None, rescue_accepted=bool(rescue and rescue['accepted']),
        stop_reason=stop_reason)
    if state.get('status') == 'complete' and state.get('result') != result:
        raise ValueError('saved legacy result disagrees with replay')
    state.update(status='complete', result=result)
    save()
    return result
