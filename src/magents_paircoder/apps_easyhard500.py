"""Fixed APPS test sampling and public-only feedback for the format-only run."""
import ast
from collections import Counter
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import re
import time
from math import comb

from magents_eval.datasets import CodeTask, load_tasks
from magents_eval.evaluator import EvaluationResult
from .adapters import sha256_file
from .external_review import ExternalVerifier
from .protocol import atomic_write_json

QUOTAS = dict(introductory=100, interview=300, competition=100)
VERSION = 'apps-official-test-easyhard500-public-examples-v1'


def select_ids(rows, seed=0, quotas=None):
    selected = []
    for difficulty, count in (quotas or QUOTAS).items():
        candidates = [r['source_id'] for r in rows if r['difficulty'] == difficulty]
        if len(candidates) < count:
            raise ValueError('insufficient ' + difficulty + ' tasks')
        candidates.sort(key=lambda s: hashlib.sha256(
            ('apps-easyhard-p500:v1:%d:%s' % (seed, s)).encode()).hexdigest())
        selected.extend(candidates[:count])
    if len(selected) != len(set(selected)):
        raise ValueError('duplicate source IDs')
    return selected


def public_examples(question):
    """Extract only explicitly labelled examples from the problem statement."""
    examples, active, mode, current_in, current_out = [], False, None, [], []
    def finish():
        if current_in and current_out:
            examples.append(('\n'.join(current_in).strip() + '\n',
                             '\n'.join(current_out).strip() + '\n'))
    for line in question.splitlines():
        cleaned = line.strip().strip('-= ').strip()
        if not cleaned and mode == 'output' and current_out:
            # APPS statements often separate an unlabelled explanation from the
            # output using a blank paragraph. Keep multi-line list literals.
            output_text = '\n'.join(current_out)
            if output_text.count('[') <= output_text.count(']') and output_text.count('{') <= output_text.count('}'):
                finish(); current_in, current_out, mode = [], [], None
            continue
        if re.match(r'^(?:examples?|примеры)(?:\s*\d+)?\s*:?(?:\s*)$', cleaned, re.I):
            if current_out:
                finish(); current_in, current_out = [], []
            active, mode = True, None
            continue
        match = re.match(r'^(?:(sample|example)\s+)?(input|output)(?:\s*\d+)?\s*:?\s*(.*)$', cleaned, re.I)
        if cleaned.lower() in ('входные данные', 'выходные данные'):
            match = re.match(r'^(input|output)$', 'input' if cleaned.lower().startswith('вход') else 'output')
            kind, rest, explicit = match[1].lower(), '', False
        elif match:
            explicit, kind, rest = bool(match[1]), match[2].lower(), match[3]
        else:
            kind, rest, explicit = None, '', False
        if kind and (active or explicit):
            active = True
            if kind == 'input' and current_out:
                finish(); current_in, current_out = [], []
            mode = kind
            if rest:
                (current_in if kind == 'input' else current_out).append(rest)
            continue
        if re.match(r'^(explanation|notes?|constraints?|примечани[ея])\b', cleaned, re.I):
            finish(); current_in, current_out = [], []
            mode, active = None, False
            continue
        if mode and cleaned:
            (current_in if mode == 'input' else current_out).append(line.rstrip())
    finish()
    return examples


def _literal(value):
    try:
        return json.loads(value)
    except ValueError:
        return ast.literal_eval(value)


def _function_args(value):
    # Parse a call expression without evaluating code, including named examples.
    tree = ast.parse('_f(' + value.strip() + ')', mode='eval').body
    if not isinstance(tree, ast.Call) or any(k.arg is None for k in tree.keywords):
        raise ValueError('unsupported function example')
    return [ast.literal_eval(n) for n in tree.args] + [ast.literal_eval(k.value) for k in tree.keywords]


def _stdio_case(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(s, str) for s in value):
        return '\n'.join(value) + ('\n' if value else '')
    raise ValueError('invalid official stdio case')


def _check(inputs, outputs):
    return ('def check(candidate):\n'
            '    import math\n'
            '    def eq(a,b):\n'
            '        if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):\n'
            '            return len(a)==len(b) and all(eq(x,y) for x,y in zip(a,b))\n'
            '        if isinstance(a,(int,float)) and isinstance(b,(int,float)):\n'
            '            return math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-6)\n'
            '        return a==b\n'
            '    for args, expected in %r:\n'
            '        assert eq(candidate(*args),expected), "public example failed"\n'
            % list(zip(inputs, outputs)))


def make_record(folder):
    folder = Path(folder)
    metadata = json.loads((folder / 'metadata.json').read_text())
    payload = json.loads((folder / 'input_output.json').read_text())
    question = (folder / 'question.txt').read_text().strip()
    inputs, outputs = payload['inputs'], payload['outputs']
    if not inputs or len(inputs) != len(outputs):
        raise ValueError('invalid official test count: ' + folder.name)
    function = bool(payload.get('fn_name'))
    public_in, public_out, rejected = [], [], []
    for raw_in, raw_out in public_examples(question):
        try:
            parsed_in = _function_args(raw_in) if function else raw_in
            parsed_out = _literal(raw_out) if function else raw_out
        except (ValueError, SyntaxError) as exc:
            rejected.append(dict(input=raw_in, output=raw_out, reason=str(exc)))
            continue
        public_in.append(parsed_in); public_out.append(parsed_out)
    entry = payload['fn_name'] if function else 'solve'
    if not function:
        inputs, outputs = list(map(_stdio_case, inputs)), list(map(_stdio_case, outputs))
    prompt = '# APPS %s %s task\n\n%s' % (metadata['difficulty'].title(), 'function' if function else 'stdio', question)
    if function:
        starter = folder / 'starter_code.py'
        signature = starter.read_text() if starter.exists() else ''
        prompt += ('\n\nFunction name: %s\n%s\nImplement the function named `%s`; '
                   'a top-level function or the provided Solution method is accepted.' % (entry, signature, entry))
    return dict(task_id='APPS/test/' + folder.name, source_task_id=folder.name,
        official_split='test', difficulty=metadata['difficulty'], prompt=prompt, canonical_solution='',
        entry_point=entry, test=_check(public_in, public_out) if function else '',
        base_input=public_in, plus_input=inputs, oracle_base_output=public_out, oracle_plus_output=outputs,
        evaluation_mode='apps_json' if function else 'apps_stdio', atol=1e-6,
        contract='Public examples only online; all official cases used for final scoring.',
        public_scope='question-labelled examples; no hidden-case fallback',
        public_example_rejections=rejected,
        source_sha256={name: sha256_file(folder / name) for name in
                       ('metadata.json', 'question.txt', 'input_output.json')},
        source_reference_present=(folder / 'solutions.json').exists())


def prepare_panel(raw_root, output_root):
    raw_root, output_root = Path(raw_root).resolve(), Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    rows = [dict(source_id=p.name, difficulty=json.loads((p / 'metadata.json').read_text())['difficulty'])
            for p in sorted(raw_root.iterdir()) if p.is_dir()]
    counts = dict(Counter(r['difficulty'] for r in rows))
    if counts != dict(introductory=1000, interview=3000, competition=1000):
        raise ValueError('expected complete official test5000')
    ids = select_ids(rows)
    panel = dict(version=VERSION, seed=0, quotas=QUOTAS, source_counts=counts,
                 sampling='SHA256(apps-easyhard-p500:v1:0: + four-digit official source ID)',
                 source_root=str(raw_root), task_ids=['APPS/test/' + s for s in ids])
    path = output_root / 'panel.json'
    if path.exists() and json.loads(path.read_text()) != panel:
        raise ValueError('frozen panel changed')
    atomic_write_json(path, panel)  # Membership is frozen before loading reference/test contents.
    records = [make_record(raw_root / s) for s in ids]
    data_path = output_root / 'tasks.jsonl.gz'
    content = ''.join(json.dumps(r, ensure_ascii=True, separators=(',', ':')) + '\n' for r in records).encode()
    packed = gzip.compress(content, mtime=0)
    if data_path.exists() and data_path.read_bytes() != packed:
        raise ValueError('frozen APPS task snapshot changed')
    data_path.write_bytes(packed)
    manifest = dict(panel, dataset_sha256=sha256_file(data_path), panel_sha256=sha256_file(path),
        total_tasks=len(records), modes=dict(Counter(r['evaluation_mode'] for r in records)),
        reference_missing=sum(not r['source_reference_present'] for r in records),
        no_public_example_ids=[r['task_id'] for r in records if not r['base_input']],
        public_example_rejections={r['task_id']:r['public_example_rejections'] for r in records if r['public_example_rejections']},
        suite_labels=dict(base='public_examples', plus='all_official_tests; legacy storage key only'),
        official_test_case_count=sum(len(r['plus_input']) for r in records))
    atomic_write_json(output_root / 'dataset_manifest.json', manifest)
    return manifest


def load_panel(root):
    root = Path(root)
    manifest = json.loads((root / 'dataset_manifest.json').read_text())
    if (manifest['dataset_sha256'] != sha256_file(root / 'tasks.jsonl.gz')
            or manifest['panel_sha256'] != sha256_file(root / 'panel.json')):
        raise ValueError('frozen APPS files changed')
    tasks = load_tasks(root / 'tasks.jsonl.gz')
    if [t.task_id for t in tasks] != manifest['task_ids'] or len(tasks) != 500:
        raise ValueError('invalid panel membership')
    return tasks, manifest


class APPSVerifier:
    def __init__(self, tasks, python_executable=None):
        self.tasks = tasks
        self.public = ExternalVerifier(tasks, 5., python_executable)
        official_tasks = {key: replace(task, base_input=(), oracle_base_output=()) for key, task in tasks.items()}
        self.official = ExternalVerifier(official_tasks, 60., python_executable)

    def __call__(self, task, code, suite):
        if suite not in ('base', 'plus'):
            raise ValueError('invalid suite')
        if suite == 'base' and not task.base_input:
            start = time.perf_counter()
            try:
                ast.parse(code)
                ok, failure, message = True, None, 'No executable public example; syntax check only.'
            except SyntaxError as exc:
                ok, failure, message = False, 'syntax_error', str(exc)
            return EvaluationResult(task.task_id, suite, ok, 0, 0, failure, message, (time.perf_counter()-start)*1000)
        if task.evaluation_mode == 'apps_json':
            # Official APPS function problems allow Solution methods. Keep the raw
            # model output in the trajectory; add only the execution interface.
            code = ('from typing import *\n' + code + '\n'
                    'if %r not in globals() and "Solution" in globals():\n'
                    '    def %s(*args, **kwargs):\n'
                    '        return Solution().%s(*args, **kwargs)\n' % (task.entry_point, task.entry_point, task.entry_point))
        return (self.public if suite == 'base' else self.official)(task, code, suite)


def official_statistics(rows, task_ids):
    """APPS success uses official cases directly; public checks control the policy."""
    if len(set(task_ids)) != len(task_ids):
        raise ValueError('duplicate reporting IDs')
    report = dict(total_tasks=len(task_ids), seeds=list(range(5)), methods={},
                  score='all official input_output.json cases; public score reported separately',
                  estimator='mean(1-C(5-c,k)/C(5,k)); all five complete draws required')
    for arm in ('baseline', 'tuned'):
        report['methods'][arm] = {}
        for phase in ('initial', 'pre_rescue', 'final'):
            values = [[rows.get(t, {}).get(arm, {}).get(seed) for seed in range(5)] for t in task_ids]
            matrix = [[r[phase]['plus']['ok'] if r else None for r in row] for row in values]
            per_seed = []
            for seed in range(5):
                completed = sum(row[seed] is not None for row in matrix)
                passed = sum(row[seed] is True for row in matrix)
                per_seed.append(dict(seed=seed, total=len(task_ids), completed=completed, passed=passed,
                                     rate=passed/len(task_ids) if task_ids and completed == len(task_ids) else None))
            complete = sum(all(x is not None for x in row) for row in matrix)
            estimates = []
            for k in range(1, 6):
                rate = None
                if task_ids and complete == len(task_ids):
                    rate = sum(1-comb(5-sum(row), k)/comb(5, k) if 5-sum(row) >= k else 1
                               for row in matrix)/len(task_ids)
                estimates.append(dict(k=k, rate=rate, complete_five_tasks=complete, total=len(task_ids)))
            report['methods'][arm][phase] = dict(per_seed=per_seed, estimated_pass_at_k=estimates)
    report['status'] = 'completed' if task_ids and all(
        all(s in rows.get(t, {}).get(arm, {}) for s in range(5))
        for t in task_ids for arm in ('baseline', 'tuned')) else 'running'
    return report
