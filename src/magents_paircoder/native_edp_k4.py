"""Collection and replay for EDP and independent two-field feedback protocols."""
from dataclasses import asdict
from copy import deepcopy
import json
from types import FunctionType

from magents_eval.evaluator import EvaluationResult
from .backend import SamplingSettings, extract_candidate
from .continuous_backend import ContinuousGenerationResult
from .final_edp_online import identity_hash
from .prompts import driver_messages
from .feedback import EDP, parse_fields, part_messages
from .runner import PairCoderRunner
from .types import BudgetLimits, ReviewDecision

VERSION = 'native-edp-k4-sequential-base-reviewer-v1'
EDP_SYSTEM = part_messages('', 'edp')[0]['content']


def edp_messages(prompt, code, evidence):
    text = evidence if isinstance(evidence, str) else json.dumps(evidence, ensure_ascii=True, sort_keys=True)
    user = '【题目】\n%s\n\n【当前代码】\n%s\n\n【反馈测试执行证据】\n%s' % (prompt, code, text)
    return part_messages(user, 'edp')


def select_initial(get_candidate):
    """Visit seeds in order, preserving seed0 fallback without probing later seeds."""
    first, visited = None, []
    for seed in range(4):
        row = get_candidate(seed)
        score = row.get('base_outcome', {})
        if row.get('seed') != seed or type(score.get('ok')) is not bool:
            raise ValueError('initial execution or seed is incomplete')
        if score.get('failure_type') in ('runner_error', 'oracle_unavailable', 'invalid_suite'):
            raise RuntimeError('initial execution infrastructure failed')
        if not isinstance(row.get('code'), str) or not row['code'].strip():
            raise ValueError('initial candidate code is missing')
        visited.append(seed)
        first = row if first is None else first
        if score['ok']:
            return dict(selected_seed=seed, passed=True, code=row['code'], base_outcome=score, attempted_seeds=visited)
    return dict(selected_seed=0, passed=False, code=first['code'], base_outcome=first['base_outcome'], attempted_seeds=visited)


def _reviewer_message(task, code, evidence, cards, protocol_version='v2'):
    if cards:
        raise ValueError('native K4 has no memory cards')
    return edp_messages(task.prompt, code, evidence)[1]['content']


def _parse_review(text, **kwargs):
    try:
        value = parse_fields(text, EDP)
    except (ValueError, TypeError):
        return ReviewDecision.no_op(text)
    return ReviewDecision('revise', None, value['concrete_evidence'], value['root_cause'], value['repair_plan'], 1., (), True, text)


def repair_message_edp(task, code, evidence, diagnosis, plan):
    """Pass the complete three-field review to the Coder on every repair."""
    return (
        "Task:\n%s\n\nCurrent code:\n%s\n\nConcrete failure evidence:\n%s\n\n"
        "Root cause:\n%s\n\nRequired repair:\n%s\n\n"
        "Return only the complete corrected Python implementation."
    ) % (task.prompt, code, evidence, diagnosis, plan)


def coder_messages_edp(task, code, evidence, diagnosis, plan):
    return driver_messages(task) + [dict(role='assistant', content=code),
        dict(role='user', content=repair_message_edp(task, code, evidence, diagnosis, plan))]


class EDPRunner(PairCoderRunner):
    """Original K4 controller with an exact EDP schema and complete Coder input."""
    def _repair_message(self, task, code, decision):
        return repair_message_edp(task, code, decision.concrete_evidence,
            decision.root_cause, decision.repair_plan)


_old_run = PairCoderRunner._run
EDPRunner._run = FunctionType(_old_run.__code__, dict(_old_run.__globals__,
    REVIEWER_SYSTEM=EDP_SYSTEM, REVIEWER_SYSTEM_V2=EDP_SYSTEM,
    ROLE_SWITCH_TO_REVIEWER=EDP_SYSTEM, ROLE_SWITCH_TO_REVIEWER_V2=EDP_SYSTEM,
    reviewer_message=_reviewer_message, parse_review_decision=_parse_review),
    name=_old_run.__name__, argdefs=_old_run.__defaults__, closure=_old_run.__closure__)


def branch_messages(task, code, public, feedback, branch):
    evidence, diagnosis, plan = (feedback[k] for k in EDP)
    if branch == 'e':
        text = 'Teacher evidence:\n' + evidence
    elif branch == 'ed':
        text = 'Teacher evidence:\n%s\n\nRoot cause:\n%s' % (evidence, diagnosis)
    elif branch == 'edp':
        text = 'Teacher evidence:\n%s\n\nRoot cause:\n%s\n\nRepair plan:\n%s' % (evidence, diagnosis, plan)
    elif branch == 'control':
        generic = lambda value: ' '.join(['generic'] * max(1, len(value.split())))
        text = 'Control evidence:\n%s\n\nControl cause:\n%s\n\nControl plan:\n%s' % (generic(evidence), generic(diagnosis), generic(plan))
    else:
        raise ValueError('unknown native EDP branch')
    user = ('Task:\n%s\n\nCurrent code:\n%s\n\nPublic execution evidence:\n%s\n\n'
            '%s\n\nReturn only the complete corrected Python implementation.') % (
                task.prompt, code, json.dumps(public, ensure_ascii=True, sort_keys=True), text)
    return [dict(role='system', content='You are the Driver. Return code only.'), dict(role='user', content=user)]


def classify_edp(success):
    if set(success) != {'e', 'ed', 'edp', 'control'} or any(type(v) is not bool for v in success.values()):
        raise ValueError('four completed branch conditions are required')
    if success['edp'] and not success['control']:
        return ('strong_causal_v7' if not success['e'] and not success['ed'] else 'helpful'), 1.
    return 'neutral_failure', .25


def validate_base_generation(generation, task_id):
    meta = generation.inference_metadata or {}
    if (meta.get('adapter') != 'base' or meta.get('task_id') != task_id or
            meta.get('attention_implementation') != 'flash_attention_2'):
        raise ValueError('native collection requires verified base weights and FA2 task provenance')


class Replay:
    def __init__(self, state, backend, verify, checkpoint=None):
        self.state, self.backend, self.verify, self.checkpoint = state, backend, verify, checkpoint
        state.setdefault('generations', {})
        state.setdefault('executions', {})

    def save(self):
        if self.checkpoint:
            self.checkpoint(self.state)

    def generate(self, key, messages, role, max_new_tokens, sampling=None):
        request = dict(messages=messages, role=role, max_new_tokens=max_new_tokens,
            sampling=asdict(sampling) if sampling else None)
        digest = identity_hash(request)
        rows = self.state['generations']
        if key in rows:
            row = rows[key]
            if row['request'] != request or row['request_hash'] != digest:
                raise ValueError('native saved request changed')
            return ContinuousGenerationResult(**row['generation'])
        value = self.backend.generate(messages, role, max_new_tokens, sampling)
        rows[key] = dict(request=request, request_hash=digest, generation=asdict(value))
        self.save()
        return value

    def execute(self, code, suite):
        key = identity_hash((code, suite))
        rows = self.state['executions']
        if key not in rows:
            value = self.verify(code, suite)
            value = value.to_dict() if hasattr(value, 'to_dict') else value
            if type(value.get('ok')) is not bool or value.get('failure_type') in ('runner_error', 'oracle_unavailable', 'invalid_suite'):
                raise RuntimeError('native execution infrastructure failed')
            rows[key] = value
            self.save()
        return EvaluationResult(**rows[key])


def run_task(task, selection, backend, teacher, verify, state, checkpoint=None, *,
             version=VERSION, mode='edp', fields=EDP, runner=EDPRunner,
             feedback_messages=edp_messages, branch_names=('e', 'ed', 'edp', 'control'),
             build_branch=branch_messages, classify=classify_edp):
    """Run a shared collection policy with schema-specific prompts and labels."""
    binding = identity_hash(dict(version=version, task=asdict(task), selection=selection))
    if state.get('identity', binding) != binding:
        raise ValueError('native task identity changed')
    state['identity'] = binding
    cache = Replay(state, backend, verify, checkpoint)
    code = selection['code']
    result = dict(task_id=task.task_id, selection=selection, target=None, loss_weight=None)
    def finish(status):
        result['status'] = status
        if mode != 'edp':
            result['mode'] = mode
            if 'teacher_edp' in result:
                feedback = result.pop('teacher_edp')
                result['teacher_feedback'] = result['teacher_' + mode] = feedback
        if state.get('status') == 'complete' and state.get('result') != result:
            raise ValueError('saved native task result changed during replay')
        state.update(status='complete', result=result)
        cache.save()
        return result
    if selection['passed']:
        return finish('initial_pass_skip')
    cursor = [0]
    class LocalBackend:
        def generate(self, messages, role, max_new_tokens, sampling=None):
            key = 'local/%d' % cursor[0]
            cursor[0] += 1
            value = cache.generate(key, messages, role, max_new_tokens, sampling)
            validate_base_generation(value, task.task_id)
            return value
    limits = BudgetLimits(max_model_calls=3, max_completion_tokens=1536, max_repair_rounds=1,
        max_role_switches=0, max_memory_cards=0, max_memory_tokens=0)
    outcome = runner(LocalBackend(), lambda candidate: cache.execute(candidate, 'base'), [], limits,
        protocol_version='v2', reviewer_max_new_tokens=512, repair_malformed_reviews=False,
        ).run_from_initial(task, code, version)
    feedback = None
    for item in outcome.traces:
        review = item.get('review') or {}
        if item.get('role') == 'reviewer' and review.get('parsed') and review.get('decision') == 'revise':
            feedback = {k: review[k] for k in fields}
            break
    final = cache.execute(outcome.final_code, 'base')
    rescued = bool(feedback and outcome.usage.repair_rounds == 1 and final.ok and outcome.final_code != code)
    result['local'] = dict(feedback=feedback, rescued=rescued, code=outcome.final_code,
        base=final.to_dict(), usage=asdict(outcome.usage), traces=list(outcome.traces), stop_reason=outcome.stop_reason)
    public = cache.execute(code, 'base').to_dict()
    # Keep the inherited K4 schema retry loop; False disables JSON repair only.
    # The local runner formats the same public result into a compact text string.
    local_requests = state['generations']
    first_local = local_requests['local/0']['request']['messages']
    result['local_messages'] = first_local
    if rescued:
        result.update(target=feedback, label='reviewer_rescued_strong', loss_weight=1.,
                      training_messages=first_local)
        return finish('local_rescued')
    messages = feedback_messages(task.prompt, code, public)
    attempts=state.setdefault('teacher_attempts',[])
    teacher_edp=None;parse_error=None
    # Preserve the old routing limit of three schema attempts. Save each
    # response before parsing; a restart must never redraw a rejected prefix.
    for attempt in range(3):
        current=deepcopy(messages)
        if attempt:
            current[0]['content']+=' The previous response failed schema validation; correct only its format.'
        request_hash=identity_hash(current)
        if attempt<len(attempts):
            saved=attempts[attempt]
            if saved['request_hash']!=request_hash or saved['messages']!=current:
                raise ValueError('saved Teacher request changed')
        else:
            saved=dict(messages=current,request_hash=request_hash,response=teacher(current))
            attempts.append(saved)
            cache.save()
        state['teacher']=saved
        response=saved['response']
        try:
            if response.get('finish_reason')=='length':
                raise ValueError('Teacher reached output limit')
            teacher_edp=parse_fields(response['text'],fields)
        except (ValueError,KeyError,TypeError) as exc:
            parse_error=str(exc)
            cache.save()
        else:
            cache.save()
            break
    if teacher_edp is None:
        result.update(parse_error=parse_error, teacher_edp=None)
        return finish('invalid_teacher')
    branches = {}
    for branch in branch_names:
        candidates = []
        prompts = build_branch(task, code, public, teacher_edp, branch)
        for seed in range(4):
            generated = cache.generate('teacher/%s/%d' % (branch, seed), prompts, 'driver', 512, SamplingSettings(seed))
            validate_base_generation(generated, task.task_id)
            repaired = extract_candidate(generated.text, task.entry_point)
            tested = cache.execute(repaired, 'plus')
            candidates.append(dict(seed=seed, code=repaired, score=tested.to_dict(),
                output_tokens=generated.output_tokens, terminated_by_eos=generated.terminated_by_eos))
        branches[branch] = candidates
    successes = {k: any(c['score']['ok'] for c in v) for k, v in branches.items()}
    label, weight = classify(successes)
    result.update(teacher_edp=teacher_edp, branches=branches, branch_success=successes,
        target=teacher_edp, training_messages=messages, label=label, loss_weight=weight)
    return finish('teacher_completed')
