"""Current EDP protocol for external datasets; frozen APPS/HE modules stay untouched."""
from concurrent.futures import Future
from dataclasses import replace
import hashlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

from magents_eval.datasets import load_tasks
import magents_eval.evaluator as original_evaluator
from . import final_edp_online, humaneval_review, reviewer_only
from .adapters import sha256_file
from .humaneval_review import _private_module


def task_identity_hash(value):
    """Preserve legacy hashes; encode Python-valued test mappings when needed."""
    try:
        return final_edp_online.identity_hash(value)
    except TypeError:
        # EvalPlus inputs include dictionaries keyed by tuples and mixed types.
        # JSON's default=str does not handle mapping keys. Preserve their types,
        # contents and order independence instead of dropping or stringifying keys.
        def typed(item):
            if isinstance(item, dict):
                pairs = [[typed(k),typed(v)] for k,v in item.items()]
                return ['dict',sorted(pairs,key=lambda p:json.dumps(p[0],sort_keys=True))]
            if isinstance(item,(set,frozenset)):
                return [type(item).__name__,sorted((typed(v) for v in item),key=lambda v:json.dumps(v,sort_keys=True))]
            if isinstance(item,(list,tuple)):
                return [type(item).__name__,[typed(v) for v in item]]
            return [type(item).__module__+'.'+type(item).__qualname__,repr(item)]
        return final_edp_online.identity_hash(['external-typed-task-v1',typed(value)])


def load_external_tasks(base_path, plus_path, expected_ids):
    base = load_tasks(base_path)
    # Our external snapshots store identical combined Base/Plus task records.
    # Same physical input can be loaded once; callers check both file digests.
    plus = base if base_path == plus_path else load_tasks(plus_path)
    ids, plus_ids = [t.task_id for t in base], [t.task_id for t in plus]
    if (len(ids) != len(set(ids)) or len(plus_ids) != len(set(plus_ids))
            or len(expected_ids) != len(set(expected_ids))
            or set(ids) != set(expected_ids) or set(plus_ids) != set(expected_ids)):
        raise ValueError('external dataset membership mismatch')
    by_id, scoring = {t.task_id:t for t in base}, {t.task_id:t for t in plus}
    tasks = []
    for key in expected_ids:
        task, score = by_id[key], scoring[key]
        if (task.prompt != score.prompt or task.entry_point != score.entry_point
                or task.test != score.test or task.evaluation_mode != score.evaluation_mode
                or not (score.plus_input or score.plus_test_methods or
                        (score.evaluation_mode == 'python' and score.base_input))):
            raise ValueError('external Base/Plus alignment mismatch: '+key)
        if task.evaluation_mode in ('apps_stdio','lcb_functional'):
            if (score.oracle_base_output is None or score.oracle_plus_output is None
                    or len(score.oracle_base_output) != len(score.base_input)
                    or len(score.oracle_plus_output) != len(score.plus_input)):
                raise ValueError('external public/hidden oracle alignment mismatch: '+key)
        tasks.append(replace(task, canonical_solution=score.canonical_solution,
                             base_input=score.base_input, plus_input=score.plus_input,
                             oracle_base_output=score.oracle_base_output, oracle_plus_output=score.oracle_plus_output,
                             contract=score.contract, atol=score.atol,
                             base_test_methods=score.base_test_methods, plus_test_methods=score.plus_test_methods))
    return tasks, scoring


def public_evidence(task, result):
    name = task.task_id.split('/')[0]
    scope = ('公开unittest方法' if task.evaluation_mode == 'unittest_split' else
             '公开输入输出用例' if task.evaluation_mode in ('apps_stdio', 'lcb_functional') else
             'Base完整check测试')
    lines = ['反馈测试范围：%s %s；未使用隐藏测试。' % (name, scope),
             '是否通过：'+('是' if result.ok else '否')]
    if result.failure_type:
        lines.append('错误类型：'+result.failure_type)
    if task.base_test_methods:
        lines.append('公开方法：'+', '.join(task.base_test_methods))
    if task.evaluation_mode in ('apps_stdio','lcb_functional'):
        # These are the same public fields exposed by the frozen APPS protocol.
        import json
        if task.base_input:
            lines.append('输入：'+json.dumps(task.base_input[0], ensure_ascii=False, default=str))
        if task.oracle_base_output:
            lines.append('期望输出：'+json.dumps(task.oracle_base_output[0], ensure_ascii=False, default=str))
    if result.message:
        lines.append('执行信息：'+result.message[:2000])
    return '\n'.join(lines)


# Keep the previously sealed files and their hash identities unchanged. Private
# module copies supply only the dataset-accurate evidence hook and executor.
_online = _private_module(final_edp_online, 'magents_paircoder._external_edp_online')
_online.public_evidence = public_evidence
_online.identity_hash = task_identity_hash
# MBPPPlus/793 has zero additional inputs: its registered Plus suite still
# executes its Base inputs with the existing MBPP comparison semantics.
_trajectory_source = inspect.getsource(_online.run_trajectory)
_plus_guard = 'has_plus = bool(task.plus_input or task.plus_test_methods)'
if _trajectory_source.count(_plus_guard) != 1:
    raise RuntimeError('external Plus availability hook no longer matches the frozen online runner')
exec(compile(_trajectory_source.replace(_plus_guard,
    'has_plus = bool(task.base_input or task.plus_input or task.plus_test_methods)'),
    '<external_edp_online>', 'exec'), _online.__dict__)
run_trajectory = _online.run_trajectory
_executor = _private_module(humaneval_review, 'magents_paircoder._external_edp_executor')
_executor.run_trajectory = run_trajectory
_executor.identity_hash = task_identity_hash
evaluate_condition = _executor.evaluate_condition

_reuse = _private_module(reviewer_only,'magents_paircoder._external_reviewer_reuse')
_reuse.identity_hash = task_identity_hash


def prepare_reuse(tasks, source_dir, source_manifest, identity=None):
    """Use the frozen initial-only reuse audit with Python-valued task hashes."""
    states,hashes = {},{}
    for task in tasks:
        name = task_identity_hash(task.task_id)[:24]+'.baseline.json'
        path = Path(source_dir)/'states'/name
        digest = sha256_file(path)
        states[task.task_id] = _reuse.reuse_baseline_state(task,json.loads(path.read_text()),
            identity or 'preflight',source_manifest['identity'],digest)
        hashes[name] = digest
    return states,hashes


class ExternalVerifier:
    def __init__(self, plus_tasks, timeout_seconds, python_executable=None):
        self.plus_tasks, self.timeout_seconds = plus_tasks, timeout_seconds
        self.evaluator = _private_module(original_evaluator, 'magents_eval._external_evaluator_'+str(id(self)))
        marker = 'namespace = {"__name__": "__candidate__"}'
        if self.evaluator._CHILD_SCRIPT.count(marker) != 3:
            raise RuntimeError('external candidate module hook no longer matches the frozen runner')
        helper = '''
def _external_namespace():
    import types
    module = types.ModuleType('__candidate__')
    module.__file__ = sys.argv[2]
    sys.modules['__candidate__'] = module
    return module.__dict__

'''
        self.evaluator._CHILD_SCRIPT = self.evaluator._CHILD_SCRIPT.replace('def load_namespace(',helper+'def load_namespace(',1)
        self.evaluator._CHILD_SCRIPT = self.evaluator._CHILD_SCRIPT.replace(marker,'namespace = _external_namespace()')
        memory_limit = '_set_limit(resource, resource.RLIMIT_AS, 2 * 1024 ** 3, 2 * 1024 ** 3)'
        if self.evaluator._CHILD_SCRIPT.count(memory_limit) != 1:
            raise RuntimeError('external memory-limit hook no longer matches the frozen runner')
        self.evaluator._CHILD_SCRIPT = self.evaluator._CHILD_SCRIPT.replace(memory_limit,
            '_external_memory = (8 if evaluation_mode == "unittest_split" else 2) * 1024 ** 3\n'
            '        _set_limit(resource, resource.RLIMIT_AS, _external_memory, _external_memory)')
        if python_executable:
            # The independent verifier uses Python3.11, like the inference host.
            self.evaluator.sys = SimpleNamespace(executable=str(python_executable), version_info=sys.version_info)
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                           MKL_NUM_THREADS='1', MPLBACKEND='Agg', TF_CPP_MIN_LOG_LEVEL='3',
                           TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1')
        environment['NLTK_DATA'] = os.environ.get('NLTK_DATA', str(Path.home()/'nltk_data'))
        library_path = os.environ.get('EDP_EXTERNAL_CPU_LIBRARY_PATH')
        if library_path:
            environment['LD_LIBRARY_PATH'] = library_path+(':'+environment['LD_LIBRARY_PATH'] if environment.get('LD_LIBRARY_PATH') else '')
        def popen(*args, **kwargs):
            return subprocess.Popen(*args, **dict(kwargs, env=environment))
        self.evaluator.subprocess = SimpleNamespace(Popen=popen, TimeoutExpired=subprocess.TimeoutExpired)
        recovery_path = Path(__file__).resolve().parents[2]/'third_party/CTRL/ctrl/local_apps/oracle_recovery.py'
        spec = importlib.util.spec_from_file_location('_external_oracle_'+str(id(self)),recovery_path)
        self.recovery = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.recovery)
        self.recovery.original_evaluate_task = self.evaluator.evaluate_task

    def __call__(self, task, code, suite):
        scoring = task if suite == 'base' else self.plus_tasks[task.task_id]
        if suite == 'plus' and scoring.task_id in self.recovery.CANONICAL and scoring.oracle_precompute_skipped:
            return self.recovery.evaluate_task(scoring,code,suite,self.timeout_seconds)
        return self.evaluator.evaluate_task(scoring, code, suite, self.timeout_seconds, apps_stdio_float_tolerance=True)


class CachedVerifier:
    """One execution for identical code/task/suite, including concurrent callers."""
    def __init__(self, verify):
        self.verify, self.lock, self.cache = verify, threading.Lock(), {}
        self.hits, self.misses = 0, 0

    def __call__(self, task, code, suite):
        key = (task.task_id, hashlib.sha256(code.encode()).hexdigest(), suite)
        with self.lock:
            future = self.cache.get(key)
            own = future is None
            if own:
                future = self.cache[key] = Future()
                self.misses += 1
            else:
                self.hits += 1
        if own:
            try:
                future.set_result(self.verify(task, code, suite))
            except BaseException as exc:
                with self.lock:
                    self.cache.pop(key, None)
                future.set_exception(exc)
        return future.result()

    def stats(self):
        with self.lock:
            return dict(hits=self.hits, misses=self.misses, entries=len(self.cache))
