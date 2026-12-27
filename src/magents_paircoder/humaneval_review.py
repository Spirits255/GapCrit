"""HumanEval adaptation of the frozen online protocol, without editing APPS sources."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import sys
import threading

from magents_eval.datasets import load_tasks
import magents_eval.evaluator as original_evaluator
from . import final_edp_online as original_online
from .protocol import atomic_write_json
from .final_edp_online import ONLINE_VERSION, identity_hash
from .backend import SamplingSettings
from .prompts import driver_messages


def load_humaneval_tasks(base_path, plus_path):
    base, plus = load_tasks(base_path), load_tasks(plus_path)
    ids = [t.task_id for t in base]
    plus_ids = [t.task_id for t in plus]
    if (len(ids) != 164 or len(set(ids)) != 164 or len(plus_ids) != 164
            or len(set(plus_ids)) != 164 or set(ids) != set(plus_ids)
            or set(ids) != {'HumanEval/%d' % i for i in range(164)}):
        raise ValueError('expected the same complete164-task HumanEval and HumanEval+ sets')
    by_id = {t.task_id: t for t in plus}
    tasks = []
    for task in base:
        score = by_id[task.task_id]
        if task.entry_point != score.entry_point or task.test != score.test or not score.plus_input:
            raise ValueError('HumanEval test alignment mismatch: ' + task.task_id)
        tasks.append(replace(task, canonical_solution=score.canonical_solution,
                             base_input=score.base_input, plus_input=score.plus_input,
                             contract=score.contract, atol=score.atol))
    return tasks, by_id


def public_evidence(task, result):
    lines = ['反馈测试范围：HumanEval Base完整check测试；未使用增强测试。',
             '是否通过：' + ('是' if result.ok else '否')]
    if result.failure_type:
        lines.append('错误类型：' + result.failure_type)
    if result.message:
        lines.append('执行信息：' + result.message[:2000])
    return '\n'.join(lines)


def _private_module(source, name):
    spec = importlib.util.spec_from_file_location(name, source.__file__)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_online = _private_module(original_online, 'magents_paircoder._humaneval_online')
_online.public_evidence = public_evidence
run_trajectory = _online.run_trajectory


# EvalPlus0.3.1 HumanEval semantics: polynomial-root validity and float tolerance.
# Only the private subprocess runner is changed; the frozen APPS evaluator stays intact.
_HUMANEVAL_MATCH = '''
def humaneval_match(entry_point, expected, actual, args, atol):
    import numpy as np
    if entry_point == "find_zero":
        return abs(sum(coeff * math.pow(actual, i) for i, coeff in enumerate(args[0]))) <= atol
    exact = actual == expected
    floating = isinstance(expected, float) or (
        isinstance(expected, (list, tuple)) and bool(expected)
        and all(isinstance(v, float) for v in expected))
    if atol == 0 and floating:
        atol = 1e-6
    if not exact and atol != 0:
        if type(actual) != type(expected):
            return False
        if isinstance(expected, (list, tuple)) and len(actual) != len(expected):
            return False
        return bool(np.allclose(actual, expected, rtol=1e-7, atol=atol))
    return bool(exact)

'''
_evaluator = _private_module(original_evaluator, 'magents_eval._humaneval_evaluator')
_target = 'matches = mbpp_special_match(\n                            entry_point, expected, actual, args, payload["atol"]\n                        )'
if _evaluator._CHILD_SCRIPT.count(_target) != 1:
    raise RuntimeError('HumanEval evaluator hook no longer matches the frozen runner')
_evaluator._CHILD_SCRIPT = _evaluator._CHILD_SCRIPT.replace('def mbpp_special_match(', _HUMANEVAL_MATCH + 'def mbpp_special_match(', 1)
_evaluator._CHILD_SCRIPT = _evaluator._CHILD_SCRIPT.replace(_target, _target.replace('mbpp_special_match', 'humaneval_match'), 1)


class HumanEvalVerifier:
    def __init__(self, plus_tasks, timeout_seconds=5.0, plus_timeout_seconds=60.0):
        self.plus_tasks = plus_tasks
        self.timeout_seconds = timeout_seconds
        self.plus_timeout_seconds = plus_timeout_seconds

    def __call__(self, task, code, suite):
        scoring_task = task if suite == 'base' else self.plus_tasks[task.task_id]
        if suite == 'plus' and scoring_task.entry_point == 'find_zero':
            # The root oracle checks the polynomial, never reference root equality.
            # Avoid executing the reference Newton solver merely to discard its output.
            scoring_task = replace(scoring_task, canonical_solution='    return 0.0\n')
        timeout = self.timeout_seconds if suite == 'base' else self.plus_timeout_seconds
        return _evaluator.evaluate_task(scoring_task, code, suite=suite, timeout_seconds=timeout)


def evaluate_condition(tasks, owner, run_dir, identity, condition, verify, inference_seed=0,
                       progress=None, task_workers=32, verify_workers=4, smoke=False):
    """Single arm with generation-before-test checkpointing and isolated CPU tests."""
    run_dir = Path(run_dir)
    lock, gate, abort = threading.Lock(), threading.BoundedSemaphore(verify_workers), threading.Event()
    rows = {}

    def process(task):
        if abort.is_set():
            raise RuntimeError('another HumanEval worker failed')
        path = run_dir/'states'/(identity_hash(task.task_id)[:24]+'.'+condition+'.json')
        state = json.loads(path.read_text()) if path.exists() else dict(evaluation_identity=identity)
        binding = identity_hash(dict(version=ONLINE_VERSION, task=asdict(task), inference_seed=inference_seed))
        if state.get('evaluation_identity') != identity or state.get('identity', binding) != binding:
            raise ValueError('saved HumanEval task identity changed')
        initial_request = dict(messages=driver_messages(task),role='driver',max_new_tokens=512,
                               sampling=asdict(SamplingSettings(inference_seed)),stage='initial')
        for index,item in enumerate(state.get('generations',[])):
            request,generation = item['request'],item['generation']
            if item['request_hash'] != identity_hash(request) or (index == 0 and request != initial_request):
                raise ValueError('saved HumanEval generation request changed')
            metadata = generation.get('inference_metadata')
            if not metadata and not (smoke and index == 0):
                raise ValueError('saved HumanEval generation provenance is missing')
            if metadata:
                expected_condition = 'baseline' if index == 0 else condition
                expected_adapter = 'reviewer' if expected_condition == 'tuned' and request['role'] == 'reviewer' else 'base'
                if (metadata.get('condition') != expected_condition or metadata.get('adapter') != expected_adapter
                        or metadata.get('task_id') != task.task_id or generation['role'] != request['role']):
                    raise ValueError('saved HumanEval generation provenance changed')
        if state.get('status') == 'complete':
            result = state['result']
            if result.get('task_id') != task.task_id or result.get('inference_seed') != inference_seed:
                raise ValueError('saved HumanEval result task changed')
        else:
            bound = owner.for_condition_task(condition, task.task_id)
            if smoke and condition == 'baseline':
                delegate = bound
                class ForceBadInitial:
                    def generate(self, messages, role, max_new_tokens, sampling=None):
                        if sampling is not None:
                            from .types import GenerationResult
                            text = 'def f(x):\n    return x-1' if task.entry_point == 'f' else 'print(int(input())-1)'
                            return GenerationResult(text,text,0,1,0.0,role,True)
                        return delegate.generate(messages,role,max_new_tokens,sampling)
                bound = ForceBadInitial()
            def checked_verify(code, suite):
                with gate:
                    if abort.is_set():
                        raise RuntimeError('another HumanEval worker failed')
                    return verify(task, code, suite)
            class CheckedBackend:
                def generate(self, *args, **kwargs):
                    if abort.is_set():
                        raise RuntimeError('another HumanEval worker failed')
                    return bound.generate(*args, **kwargs)
            try:
                result = run_trajectory(task, CheckedBackend(), checked_verify, inference_seed, state,
                                        checkpoint=lambda saved:atomic_write_json(path,saved))
            except BaseException:
                abort.set()
                raise
        with lock:
            rows[task.task_id] = result
            if progress:
                progress(rows, task.task_id)
            print(json.dumps(dict(event='trajectory_complete',condition=condition,task_id=task.task_id,
                                  initial_base=result['initial']['base']['ok'],final_base=result['final']['base']['ok'],
                                  final_plus=result['final']['plus']['ok'] if result['has_plus'] else None,
                                  completed=len(rows))),flush=True)
        return result

    with ThreadPoolExecutor(max_workers=task_workers) as pool:
        futures = [pool.submit(process, task) for task in tasks]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            abort.set()
            for future in futures:
                future.cancel()
            raise
    return rows
