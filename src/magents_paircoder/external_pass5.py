"""Five-trajectory statistics shared with the controller."""
from math import comb

SEEDS=tuple(range(5))
METHODS=('baseline','tuned')
PHASES=('initial','pre_rescue','final')


def _success(row,phase,suite):
    if row is None:
        return None
    base=row[phase]['base']
    if not isinstance(base.get('ok'),bool):
        raise ValueError('missing Base result')
    if suite=='base':
        return base['ok']
    plus=row[phase].get('plus')
    if plus is None or not isinstance(plus.get('ok'),bool):
        raise ValueError('missing registered Plus result')
    return base['ok'] and plus['ok']


def _counts(values,**extra):
    total=len(values);known=sum(v is not None for v in values);passed=sum(v is True for v in values)
    return dict(extra,total=total,known=known,unknown=total-known,passed=passed,
                rate=passed/total if total and known==total else None)


def aggregate_trajectories(rows,task_ids,plus_ids,seeds=SEEDS):
    """Unknown trajectories remain unknown; estimator and ordered OR are separate."""
    seeds=tuple(seeds)
    if seeds!=SEEDS:
        raise ValueError('expected the five ordered seeds0–4')
    if len(task_ids)!=len(set(task_ids)) or len(plus_ids)!=len(set(plus_ids)) or not set(plus_ids)<=set(task_ids):
        raise ValueError('invalid task membership')
    if not set(rows)<=set(task_ids):
        raise ValueError('unexpected task')
    for task_id,methods in rows.items():
        for method,draws in methods.items():
            if method not in METHODS or not set(draws)<=set(seeds):
                raise ValueError('unexpected method or seeds')
            for seed,row in draws.items():
                if row['task_id']!=task_id or row['inference_seed']!=seed:
                    raise ValueError('trajectory task or seed mismatch')
    report=dict(total_tasks=len(task_ids),plus_tasks=len(plus_ids),seeds=list(seeds),methods={},
                estimator='mean over tasks of 1-C(5-c,k)/C(5,k); all five complete draws required',
                prefix='OR over ordered seeds0..k-1; unknown is never a failure')
    for method in METHODS:
        report['methods'][method]={}
        for phase in PHASES:
            suites={}
            for suite,ids in (('base',task_ids),('plus',plus_ids)):
                matrix=[[_success(rows.get(t,{}).get(method,{}).get(s),phase,suite) for s in seeds] for t in ids]
                per_seed=[_counts([v[i] for v in matrix],seed=s) for i,s in enumerate(seeds)]
                prefixes=[]
                for k in range(1,6):
                    values=[True if any(x is True for x in v[:k]) else
                            False if all(x is not None for x in v[:k]) else None for v in matrix]
                    prefixes.append(_counts(values,k=k))
                complete=sum(all(x is not None for x in v) for v in matrix)
                estimated=[]
                for k in range(1,6):
                    rate=None
                    if ids and complete==len(ids):
                        rate=sum(1-comb(5-sum(v),k)/comb(5,k) if 5-sum(v)>=k else 1 for v in matrix)/len(ids)
                    estimated.append(dict(k=k,rate=rate,total=len(ids),complete_five_tasks=complete))
                suites[suite]=dict(per_seed=per_seed,ordered_prefix=prefixes,estimated_pass_at_k=estimated)
            report['methods'][method][phase]=suites
    report['status']='completed' if all(
        all(s in rows.get(t,{}).get(m,{}) for s in seeds) for t in task_ids for m in METHODS) else 'running'
    return report
