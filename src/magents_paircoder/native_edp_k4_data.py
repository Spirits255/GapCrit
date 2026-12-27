"""Original K4 candidate replay and independently verified native EDP exports."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from .adapters import sha256_file
from .protocol import atomic_write_json, atomic_write_jsonl
from .native_edp_k4 import VERSION, EDP, select_initial
from .feedback import parse_fields, part_messages
from .training import normalized_code_hash


def validate_edp_row(row):
    """Exactly the inference template and three EDP fields; metadata stays in audit."""
    if set(row) != {'messages', 'target', 'loss_weight'}:
        raise ValueError('EDP supervision must contain no auxiliary task or metadata')
    if row['loss_weight'] not in (1., .25):
        raise ValueError('historical weights must remain 1.0/0.25')
    parse_fields(row['target'], EDP)
    messages = row['messages']
    if not isinstance(messages, list) or len(messages) != 2 or messages != part_messages(messages[1]['content'], 'edp'):
        raise ValueError('EDP training prompt must match EDP inference exactly')


def prepare_source(source, revision, expected_count=1000):
    source = Path(source)
    split_path = source/'adaptation_split.json'
    candidates_path = source/'candidates.jsonl'
    split = json.loads(split_path.read_text())
    ids = split['train'] + split['dev']
    if len(set(ids)) != len(ids) or len(ids) != expected_count:
        raise ValueError('source partition count or overlap changed')
    if expected_count == 1000 and (len(split['train']), len(split['dev'])) != (875, 125):
        raise ValueError('APPS1000 adaptation split must remain 875/125')
    rows = {}
    for line in candidates_path.read_text().splitlines():
        row = json.loads(line)
        if row['task_id'] not in set(ids):
            continue
        key = row['task_id'], row['seed']
        if key in rows or row['model_revision'] != revision:
            raise ValueError('source candidate duplicate or model revision mismatch')
        if normalized_code_hash(row['code']) != row['code_sha256']:
            raise ValueError('source initial code hash mismatch')
        rows[key] = row
    selections = {}
    for task_id in sorted(ids):
        provenance = []
        def get(seed):
            if (task_id, seed) not in rows:
                raise ValueError('required sequential candidate missing: ' + task_id)
            row = rows[task_id, seed]
            provenance.append(dict(seed=seed, code_sha256=row['code_sha256'],
                base_outcome=row['base_outcome'], source='saved_original_k4_candidate'))
            return row
        selection = select_initial(get)
        selection['source_candidates'] = provenance
        selections[task_id] = selection
    visited = sum(len(x['attempted_seeds']) for x in selections.values())
    audit = dict(source_root=str(source.resolve()), tasks=len(ids),
        split_counts={k:len(split[k]) for k in ('train','dev')},
        source_sha256={str(p.resolve()):sha256_file(p) for p in (split_path,candidates_path)},
        visited_candidates=visited, avoided_candidates=4*len(ids)-visited,
        initial_passed=sum(x['passed'] for x in selections.values()),
        initial_failed=sum(not x['passed'] for x in selections.values()),
        reuse='replay original saved candidates in seed order; no historical compute retroactively saved')
    return split, selections, audit


def compact_row(row, tokenizer, max_length=2112):
    validate_edp_row(row)
    def length(value):
        return len(tokenizer.apply_chat_template(value['messages'] +
            [dict(role='assistant', content=value['target'])], tokenize=True, add_generation_prompt=False, return_dict=False))
    original_length = length(row)
    if original_length <= max_length:
        return row, None
    user = row['messages'][1]['content']
    start, remainder = user.split('\n\n【当前代码】\n', 1)
    prompt = start.removeprefix('【题目】\n') if hasattr(start,'removeprefix') else start[len('【题目】\n'):]
    marker = '\n[题面中部按长度预算省略]\n'
    def variant(n):
        head, tail = (n+1)//2, n//2
        retained = prompt[:head]+marker+(prompt[-tail:] if tail else '')
        value = deepcopy(row)
        value['messages'][1]['content'] = '【题目】\n'+retained+'\n\n【当前代码】\n'+remainder
        return value
    best = variant(0)
    if length(best) > max_length:
        raise ValueError('complete code/evidence/EDP target cannot fit training length')
    lo, hi = 0, len(prompt)-1
    while lo <= hi:
        mid = (lo+hi)//2
        value = variant(mid)
        if length(value) <= max_length:
            best, lo = value, mid+1
        else:
            hi = mid-1
    validate_edp_row(best)
    return best, dict(original_length=original_length, final_length=length(best),
        original_prompt_chars=len(prompt), policy='task head-tail only; complete target/code/evidence retained')


def export_collection(run, split, tokenizer, collection_identity, source_hashes, expected_ids):
    run = Path(run)
    datasets = {s:[] for s in ('train','dev')}
    audit = {s:[] for s in ('train','dev')}
    invalid, too_long, status = [], [], Counter()
    state_hashes = {}
    for task_id in sorted(expected_ids):
        part = 'train' if task_id in set(split['train']) else 'dev'
        path = run/'states'/part/( __import__('hashlib').sha256(task_id.encode()).hexdigest()+'.json')
        state = json.loads(path.read_text())
        if state.get('collection_identity') != collection_identity or state.get('status') != 'complete':
            raise ValueError('export requires complete matching task states')
        state_hashes[str(path.resolve())] = sha256_file(path)
        result = state['result'];status[result['status']] += 1
        if result['target'] is None:
            if result['status']=='invalid_teacher':invalid.append(dict(task_id=task_id,parse_error=result['parse_error'],state_path=str(path)))
            continue
        row = dict(messages=result['training_messages'],
            target=json.dumps(result['target'],ensure_ascii=False,separators=(',',':')),loss_weight=result['loss_weight'])
        validate_edp_row(row)
        try:
            row, compaction = compact_row(row,tokenizer)
        except ValueError as exc:
            too_long.append(dict(task_id=task_id,error=str(exc),state_path=str(path)))
            continue
        datasets[part].append(row)
        audit[part].append(dict(task_id=task_id,split=part,line=len(datasets[part]),label=result['label'],
            loss_weight=result['loss_weight'],compaction=compaction,state_path=str(path),state_sha256=state_hashes[str(path.resolve())]))
    counts = {}
    for part in ('train','dev'):
        atomic_write_jsonl(run/'data'/part/'reviewer_sft.jsonl',datasets[part])
        atomic_write_jsonl(run/'audit'/(part+'.jsonl'),audit[part])
        counts[part]=dict(examples=len(datasets[part]),weights=dict(Counter(str(x['loss_weight']) for x in datasets[part])),
            labels=dict(Counter(x['label'] for x in audit[part])),compacted=sum(x['compaction'] is not None for x in audit[part]))
    atomic_write_jsonl(run/'audit/invalid_teacher.jsonl',invalid)
    atomic_write_jsonl(run/'audit/unfittable_rows.jsonl',too_long)
    value=dict(status='completed',protocol_version=VERSION,collection_identity=collection_identity,
        source_root=str(run.resolve()),source_sha256=dict(source_hashes,**state_hashes),
        split_sha256=sha256_file(run/'adaptation_split.json'),counts=counts,
        output_sha256={str(p.relative_to(run)):sha256_file(p) for folder in ('data','audit') for p in (run/folder).rglob('*.jsonl')},
        outcome=False,feedback_correction=False,invalid_teacher_count=len(invalid),unfittable_count=len(too_long),
        task_status=dict(status),task_count=len(expected_ids))
    atomic_write_json(run/'manifest.json',value)
    return value


def verify_export(root):
    root=Path(root)
    value=json.loads((root/'manifest.json').read_text())
    if value.get('status')!='completed' or value.get('protocol_version')!=VERSION:
        raise ValueError('expected native EDP collection export')
    if sha256_file(root/'adaptation_split.json')!=value['split_sha256']:
        raise ValueError('adaptation split changed')
    for name,digest in value['source_sha256'].items():
        if sha256_file(Path(name))!=digest:raise ValueError('native source changed: '+name)
    for name,digest in value['output_sha256'].items():
        if sha256_file(root/name)!=digest:raise ValueError('native export changed: '+name)
    seen=set()
    split=json.loads((root/'adaptation_split.json').read_text())
    for part in ('train','dev'):
        rows=[json.loads(s) for s in (root/'data'/part/'reviewer_sft.jsonl').read_text().splitlines()]
        audit=[json.loads(s) for s in (root/'audit'/(part+'.jsonl')).read_text().splitlines()]
        if len(rows)!=len(audit) or len(rows)!=value['counts'][part]['examples']:raise ValueError('native audit alignment changed')
        for row,entry in zip(rows,audit):
            validate_edp_row(row)
            task_id=entry['task_id']
            if task_id in seen or task_id not in split[part]:raise ValueError('native partition overlap')
            if entry['loss_weight']!=row['loss_weight']:raise ValueError('native weight changed')
            seen.add(task_id)
    return value


def encode_rows(tokenizer, rows, max_length):
    from magents_paircoder.encoding import encode_sft_messages
    features = []
    stats = dict(examples=len(rows), target_tokens=0, max_sequence=0, truncated_targets=0,
                 over_legacy_2048=0, field_text_tokens=dict(concrete_evidence=0, root_cause=0, repair_plan=0),
                 field_token_scope='independent raw field-value encodings; target_tokens includes actual JSON/chat tokens')
    for row in rows:
        validate_edp_row(row)
        encoded = encode_sft_messages(tokenizer, row['messages'], row['target'], max_length)
        features.append(dict(encoded, loss_weight=float(row['loss_weight'])))
        stats['target_tokens'] += sum(x != -100 for x in encoded['labels'])
        stats['max_sequence'] = max(stats['max_sequence'], len(encoded['input_ids']))
        stats['over_legacy_2048'] += len(encoded['input_ids']) > 2048
        target = json.loads(row['target'])
        for key in EDP:
            stats['field_text_tokens'][key] += len(tokenizer.encode(target[key], add_special_tokens=False))
    return features, stats
