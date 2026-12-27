"""Unfiltered seed0 contexts from the original task-level adaptation pool."""
from dataclasses import dataclass, field
import json
from pathlib import Path

from .store import digest, file_hash, read_jsonl


class SourceError(ValueError):
    pass


@dataclass
class Candidate:
    code: str
    base_outcome: dict
    prompt: list
    raw: dict


@dataclass
class Context:
    task_id: str
    partition: str
    initial_code: str
    evidence: dict
    initial_by_seed: dict = field(default_factory=dict)
    task_prompt: str = ''
    task: object = None
    model_revision: str = ''

    def visible_evidence(self):
        if 'message' in self.evidence:
            return '%s: %s' % (self.evidence.get('failure_type'), self.evidence['message'])
        return json.dumps({k:v for k,v in self.evidence.items() if k not in ('task_id','duration_ms','suite')},ensure_ascii=True,sort_keys=True)

    def user_text(self):
        return '【题目】\n%s\n\n【当前代码】\n%s\n\n【反馈测试执行证据】\n%s' % (
            self.task_prompt, self.initial_code, self.visible_evidence())

    @property
    def identity(self):
        return digest(dict(task_id=self.task_id, partition=self.partition, code=self.initial_code,
                           task_prompt=self.task_prompt, evidence=self.evidence, model_revision=self.model_revision))


@dataclass
class SourcePool:
    train: list
    dev: list
    manifest: dict


def load_source_pool(source, expected_total=1000, require_all_seeds=4, model_revision=None, tasks=None):
    root = Path(source)
    split_path = root / 'splits/adaptation.json'
    candidate_path = root / 'trajectory_k4/support/trajectories/candidates.jsonl'
    if not split_path.exists():
        split_path, candidate_path = root / 'adaptation_split.json', root / 'candidates.jsonl'
    if not split_path.is_file() or not candidate_path.is_file():
        raise SourceError('requires original task split and candidates, not a selected training export')
    split = json.loads(split_path.read_text())
    if set(split) != {'train', 'dev'}:
        raise SourceError('expected train/dev task split')
    ids = split['train'] + split['dev']
    if len(set(ids)) != len(ids):
        raise SourceError('split overlap or duplicate task')
    if len(ids) != expected_total or (expected_total == 1000 and (len(split['train']), len(split['dev'])) != (875, 125)):
        raise SourceError('original source pool count changed')
    lookup, revisions = {}, set()
    selected_ids = set(ids)
    for row in read_jsonl(candidate_path):
        if row['task_id'] not in selected_ids:
            continue
        key = row['task_id'], row['seed']
        if key in lookup:
            raise SourceError('duplicate candidate')
        revisions.add(row['model_revision'])
        if model_revision is not None and row['model_revision'] != model_revision:
            raise SourceError('model revision changed')
        if not row.get('code', '').strip() or type(row.get('base_outcome', {}).get('ok')) is not bool:
            raise SourceError('incomplete code or public execution')
        from magents_paircoder.training import normalized_code_hash
        import hashlib
        # Test fixtures may use raw hashes; historical files use normalized hashes.
        valid_hashes = {normalized_code_hash(row['code']), hashlib.sha256(row['code'].encode()).hexdigest()}
        if row.get('code_sha256') not in valid_hashes:
            raise SourceError('initial code hash changed')
        if row['base_outcome'].get('failure_type') in ('runner_error', 'invalid_suite', 'oracle_unavailable'):
            raise SourceError('execution infrastructure failure')
        lookup[key] = Candidate(row['code'], row['base_outcome'], row['prompt'], row)
    if len(revisions) != 1:
        raise SourceError('mixed model revisions')
    partitions = {}
    for partition in ('train', 'dev'):
        contexts = []
        for task_id in split[partition]:
            missing = [seed for seed in range(require_all_seeds) if (task_id, seed) not in lookup]
            if missing:
                raise SourceError('missing candidate for ' + task_id)
            seeds = {seed: lookup[task_id, seed] for seed in range(require_all_seeds)}
            first = seeds[0]
            task = tasks.get(task_id) if tasks is not None else None
            if tasks is not None and task is None:
                raise SourceError('normalized task missing')
            if task is not None:
                from magents_paircoder.prompts import driver_messages, DRIVER_SYSTEM
                expected = driver_messages(task)
                historical = [dict(role='system', content=DRIVER_SYSTEM), expected[1]]
                if first.prompt != expected and first.prompt != historical:
                    raise SourceError('initial task prompt changed')
                prompt = task.prompt
            else:
                prompt = '\n'.join(m['content'] for m in first.prompt if m['role'] == 'user')
            contexts.append(Context(task_id, partition, first.code, first.base_outcome, seeds, prompt, task, next(iter(revisions))))
        partitions[partition] = contexts
    manifest = dict(source=str(root.resolve()), source_sha256={str(p.resolve()): file_hash(p) for p in (split_path, candidate_path)},
                    model_revision=next(iter(revisions)), counts={s: len(partitions[s]) for s in partitions},
                    contexts={c.task_id: c.identity for part in partitions.values() for c in part})
    return SourcePool(partitions['train'], partitions['dev'], manifest)


def select_smoke(pool):
    result = {}
    for partition, count in (('train', 2), ('dev', 1)):
        rows = getattr(pool, partition)
        selected = []
        for passed in (False, True):
            candidates = sorted((c for c in rows if c.evidence['ok'] is passed), key=lambda c: digest(c.task_id))
            if len(candidates) < count:
                raise SourceError('smoke requires public passes and failures in each partition')
            selected.extend(candidates[:count])
        result[partition] = selected
    return result
