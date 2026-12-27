"""Resumable per-context collection with injected generation and execution."""
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from contextlib import nullcontext
import json
from pathlib import Path
import random
import threading

from .cft import build_sft_row, messages_for
from .config import VERSION, system_for
from .ctrl import checked_execution, synthesis_messages, validate_synthesis
from .records import canonical_edp, parse_edp, parse_json, validate_preference, validate_rco_group
from .rco import aggregate_utility, judgement_score, judge_messages as rco_judge
from .steer import judge_messages as steer_judge, preference_pair, parse_judgement
from .store import DurableStore, atomic_json, digest, file_hash, write_jsonl


class InvalidGeneration(ValueError):
    pass


def code_identity():
    folder = Path(__file__).parent
    from .config import ROOT
    paths = list(folder.glob('*.py')) + list((ROOT/'scripts').glob('*ct_baseline*.py'))
    paths += [ROOT/p for p in (
        'src/magents_paircoder/native_edp_k4.py', 'src/magents_paircoder/native_edp_k4_full_online.py',
        'src/magents_paircoder/runner.py', 'src/magents_paircoder/prompts.py',
        'src/magents_paircoder/legacy_k4_format_online.py', 'src/magents_paircoder/external_review.py',
        'src/magents_paircoder/apps_easyhard500.py', 'src/magents_paircoder/humaneval_review.py',
        'src/magents_paircoder/continuous_backend.py', 'src/magents_paircoder/backend.py',
        'src/magents_eval/evaluator.py', 'third_party/CTRL/ctrl/local_apps/runtime.py')]
    from .provenance import compatible_code_identity
    return compatible_code_identity({str(p.relative_to(ROOT)): file_hash(p) for p in sorted(set(paths))})


def valid_response(response):
    if response.get('truncated') or response.get('finish_reason') == 'length':
        raise InvalidGeneration('truncated')
    if not isinstance(response.get('text'), str) or not response['text'].strip():
        raise InvalidGeneration('empty_content')
    return response['text']


class Collector:
    def __init__(self, root, method, identity, *, local=None, api=None, verify=None, adapter_identity=None, reuse_targets=None):
        self.root, self.method, self.identity = Path(root), method, identity
        self.local, self.api, self.verify = local, api, verify
        self.verify_gate = threading.BoundedSemaphore(4)
        self.api_gate = threading.BoundedSemaphore(4)
        self.adapter_identity = adapter_identity
        self.reuse_targets = reuse_targets or {}
        self.score_executor = None

    def generate(self, state, key, messages, *, api=False, role='reviewer', seed=None, budget=512, temperature=0.8, top_p=0.95):
        backend = self.api if api else self.local
        if backend is None:
            raise RuntimeError('required generation backend is unavailable')
        if api:
            seed=None
            temperature=backend.identity.get('temperature')
            top_p=backend.identity.get('top_p')
        request = dict(messages=messages, role=role, seed=seed, budget=budget, temperature=temperature,
                       top_p=top_p, generator=backend.identity, kind='api' if api else 'local')
        def produce():
            if api:
                with self.api_gate:
                    return backend(messages, role=role, budget=budget)
            return backend(messages, role, budget, seed=seed, temperature=temperature, top_p=top_p)
        return state.get_or_create(key, request, produce)

    def parsed(self, state, key, messages, parser, *, api=False, role='reviewer', seed=None):
        failures = []
        budget=4096 if api else 512
        for attempt in range(3):
            current = [dict(m) for m in messages]
            if attempt:
                current[0]['content'] += '\nPrevious response failed validation. Return complete valid JSON only.'
            response = self.generate(state, '%s/format%d' % (key, attempt), current, api=api, role=role,
                                     seed=seed, budget=budget)
            try:
                return parser(valid_response(response))
            except (ValueError, TypeError, KeyError) as exc:
                failures.append(dict(attempt=attempt, error=type(exc).__name__, reason=str(exc)))
                with state.lock:
                    state.data.setdefault('invalid', {})[key] = failures
                    state.save()
                if api and (response.get('truncated') or response.get('finish_reason')=='length'):
                    budget=min(16384,budget*2)
        raise InvalidGeneration('three invalid attempts: ' + key)

    def execute(self, state, context, code, suite):
        if self.verify is None or context.task is None:
            raise RuntimeError('execution requires normalized task and verifier')
        request = dict(task=context.identity, task_suite=suite, code=code, verifier=self.identity.get('verifier'))
        def produce():
            with self.verify_gate:
                return checked_execution(self.verify(context.task, code, suite))
        return state.get_or_create('execution/' + digest(request), request, produce)

    def repair(self, state, context, feedback, key, seed):
        from magents_paircoder.native_edp_k4 import coder_messages_edp
        from magents_paircoder.backend import extract_candidate
        value = parse_edp(feedback)
        messages = coder_messages_edp(context.task, context.initial_code, *(value[k] for k in value))
        response = self.generate(state, key, messages, role='driver', seed=seed)
        # Code at its output limit is scored as generated; unlike incomplete JSON,
        # it remains a genuine Coder attempt, without hidden retry selection.
        code = extract_candidate(response['text'], context.task.entry_point)
        return code if code.strip() else '# Empty generated program\n'

    def score_repair(self, state, context, code, i, j):
        for suite in ('base', 'plus'):
            self.execute(state, context, code, suite)
        scores = []
        for order in (True, False):
            scores.append(self.parsed(state, 'judge/%d/%d/%d' % (i, j, order), rco_judge(context, code, order),
                lambda text, order=order: judgement_score(parse_json(text), repair_first=order), api=True))
        return scores

    def collect_rco(self, state, context, messages):
        feedbacks, groups, pending = [], [], []
        try:
            for i in range(4):
                feedback = self.parsed(state, 'feedback/%d' % i, messages, canonical_edp, seed=100+i)
                scores = []
                for j in range(5):
                    code = self.repair(state, context, feedback, 'repair/%d/%d' % (i, j), seed=200+10*i+j)
                    if self.score_executor is None:
                        scores.append(self.score_repair(state, context, code, i, j))
                    else:
                        future = self.score_executor.submit(self.score_repair, state, context, code, i, j)
                        pending.append(future)
                        scores.append(future)
                feedbacks.append(feedback)
                groups.append(scores)
        finally:
            # All state writers must finish before rejection/completion is saved.
            wait(pending)
            for future in pending:
                future.result()
        utilities = [aggregate_utility([score for pair in group
            for score in (pair.result() if hasattr(pair, 'result') else pair)]) for group in groups]
        return dict(messages=messages, feedbacks=feedbacks, utilities=utilities)

    def collect_one(self, context):
        path = self.root / 'states' / context.partition / (digest(context.task_id) + '.json')
        binding = digest(dict(collection=self.identity, context=context.identity))
        state = DurableStore(path, binding)
        if state.data.get('status') == 'complete':
            return context, state.data['row'], state.data.get('rejection')
        try:
            messages = messages_for(context, self.method)
            if self.method in ('cft', 'steer-sft'):
                reused=self.reuse_targets.get(context.task_id) if self.method=='cft' else None
                if reused:
                    if file_hash(reused['source'])!=reused['sha256']:raise ValueError('historical teacher source changed')
                    state.data['reused_teacher']=reused
                    target=reused['target']
                else:target = self.parsed(state, 'teacher', messages, canonical_edp, api=True)
                row = build_sft_row(context, target, self.method)
            elif self.method == 'ctrl-sft':
                execution = {suite: self.execute(state, context, context.initial_code, suite) for suite in ('base', 'plus')}
                target = self.parsed(state, 'synthesis', synthesis_messages(messages, execution),
                                     lambda text: json.dumps(validate_synthesis(text), ensure_ascii=False))
                row = build_sft_row(context, target, self.method)
            elif self.method == 'rco':
                row = self.collect_rco(state, context, messages)
                validate_rco_group(row)
            elif self.method == 'steer-dpo':
                candidates = [self.parsed(state, 'candidate/%d' % i, messages, canonical_edp, seed=300+i) for i in range(10)]
                order = list(range(10))
                random.Random(int(digest(context.task_id)[:12], 16)).shuffle(order)
                first = self.parsed(state, 'preference/first', steer_judge(context, candidates, list(range(10))), parse_judgement, api=True)
                second = self.parsed(state, 'preference/reordered', steer_judge(context, candidates, order), parse_judgement, api=True)
                pair = preference_pair(candidates, first, second, order)
                row = None if pair is None else dict(messages=messages, chosen=pair[0], rejected=pair[1])
                if row:
                    validate_preference(row)
                else:
                    state.data['rejection'] = 'no_consistent_strict_preference'
            else:
                raise ValueError('collection method has no offline target stage')
            state.data.update(status='complete', row=row)
        except InvalidGeneration as exc:
            state.data.update(status='complete', row=None, rejection=str(exc))
        state.save()
        return context, state.data['row'], state.data.get('rejection')

    def run(self, partitions, workers=32, efficient=None):
        from .provenance import efficient_enabled
        efficient = efficient_enabled() if efficient is None else efficient
        manager = ThreadPoolExecutor(max_workers=8) if efficient and self.method == 'rco' else nullcontext(None)
        with manager as scoring:
            self.score_executor = scoring
            try:
                return self._run(partitions, workers)
            finally:
                self.score_executor = None

    def _run(self, partitions, workers):
        results = {}
        contexts = [c for rows in partitions.values() for c in rows]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(self.collect_one, context) for context in contexts]
            for future in as_completed(futures):
                context, row, rejection = future.result()
                results[context.task_id] = (row, rejection)
                atomic_json(self.root/'progress.json', dict(completed=len(results), total=len(contexts), method=self.method))
        manifest = dict(status='completed', method=self.method, identity=self.identity, counts={}, files={})
        for partition, contexts in partitions.items():
            rows, audit = [], []
            for context in contexts:
                row, rejection = results[context.task_id]
                audit.append(dict(task_id=context.task_id, partition=partition, context_identity=context.identity,
                    line=None if row is None else len(rows)+1, rejection=rejection))
                if row is not None:
                    rows.append(row)
            output, audit_path = self.root/'data'/partition/'records.jsonl', self.root/'audit'/(partition+'.jsonl')
            write_jsonl(output, rows)
            write_jsonl(audit_path, audit)
            manifest['counts'][partition] = dict(contexts=len(contexts), accepted=len(rows), rejected=len(contexts)-len(rows))
            for path in (output, audit_path):
                manifest['files'][str(path.relative_to(self.root))] = file_hash(path)
        atomic_json(self.root/'manifest.json', manifest)
        from .reporting import collection_costs
        atomic_json(self.root/'costs.json',collection_costs(self.root))
        return manifest
