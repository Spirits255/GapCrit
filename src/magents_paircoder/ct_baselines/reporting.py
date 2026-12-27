"""Paired five-draw estimates without conflating training and inference seeds."""
import math


def collection_costs(directory):
    import json
    from pathlib import Path
    api=dict(logical_requests=0,physical_calls=0,truncated_responses=0,empty_responses=0,usage={})
    report=dict(api=api,local_requests=0,executions=0,invalid_responses=0,transport_failure_records=0,
        duration_seconds=0.,reused_teacher_targets=0,fee=None,
        fee_note='Provider usage as recorded; monetary fees require actual provider billing. Failed transports may have unreported usage.')
    def merge_usage(total,value):
        for key,item in value.items():
            if isinstance(item,dict):merge_usage(total.setdefault(key,{}),item)
            elif type(item) in (int,float):total[key]=total.get(key,0)+item
    for path in sorted((Path(directory)/'states').glob('*/*.json')):
        state=json.loads(path.read_text())
        report['invalid_responses']+=sum(len(v) for v in state.get('invalid',{}).values())
        report['transport_failure_records']+=len(state.get('errors',[]))
        report['reused_teacher_targets']+=int('reused_teacher' in state)
        for key,item in state.get('requests',{}).items():
            request,response=item['request'],item['response']
            report['duration_seconds']+=item['ended']-item['started']
            if request.get('kind')=='api':
                api['logical_requests']+=1
                api['physical_calls']+=response.get('physical_calls',1)
                api['truncated_responses']+=int(bool(response.get('truncated')))
                api['empty_responses']+=int(not response.get('text','').strip())
                merge_usage(api['usage'],response.get('usage',{}))
            elif request.get('kind')=='local':report['local_requests']+=1
            elif key.startswith('execution/'):report['executions']+=1
    report['duration_note']='Sum of request service durations; overlaps are included, this is not wall-clock time.'
    return report


def pass_estimates(successes):
    if len(successes)!=5:
        return {'complete':False,**{'pass%d'%k:None for k in range(1,6)}}
    if any(type(value) is not bool for value in successes):
        raise ValueError('five boolean outcomes are required')
    c=sum(successes)
    result={'complete':True}
    for k in range(1,6):
        result['pass%d'%k]=1-(math.comb(5-c,k) if 5-c>=k else 0)/math.comb(5,k)
    return result


def summarize(task_ids, results, dataset=None,inference_seeds=None):
    seeds=list(range(5)) if inference_seeds is None else list(inference_seeds)
    if not seeds or len(set(seeds))!=len(seeds) or any(s not in range(5) for s in seeds):
        raise ValueError('inference seeds must be a nonempty subset of 0..4')
    report=dict(tasks=len(task_ids),completed_trajectories=len(results),phases={})
    for phase in ('initial','pre_rescue','final'):
        values={}
        for suite in ('base','plus'):
            per_task=[];observed=[]
            for task_id in task_ids:
                chosen=[results.get((task_id,seed)) for seed in seeds]
                if all(row is not None for row in chosen):
                    observed.append(sum(bool(row[phase]['plus']['ok']) if suite=='plus' and dataset=='apps500' else
                        bool(row[phase]['base']['ok'] and (row[phase]['plus']['ok'] if suite=='plus' else True)) for row in chosen)/len(seeds))
                rows=[results.get((task_id,seed)) for seed in range(5)]
                if any(row is None for row in rows):continue
                if suite=='plus' and dataset=='apps500':
                    successes=[bool(row[phase]['plus']['ok']) for row in rows]
                else:successes=[bool(row[phase]['base']['ok'] and (row[phase]['plus']['ok'] if suite=='plus' else True)) for row in rows]
                per_task.append(pass_estimates(successes))
            values[suite]=dict(complete_tasks=len(per_task),**{
                'pass%d'%k:sum(row['pass%d'%k] for row in per_task)/len(per_task) if len(per_task)==len(task_ids) and per_task else None
                for k in range(1,6)})
            rate=sum(observed)/len(task_ids) if task_ids and len(observed)==len(task_ids) else None
            values[suite]['observed_pass1']=rate
            if seeds==[0]:values[suite]['pass1']=rate
        report['phases'][phase]=values
    report['status']='completed' if all((task_id,seed) in results for task_id in task_ids for seed in seeds) else 'partial'
    report['inference_seeds']=seeds
    report['sampling_scope']='selected complete online trajectories per problem; fixed training checkpoint; pass@2..5 require all five'
    report['suite_meanings']=dict(base='public' if dataset=='apps500' else 'Base',
        plus='all official APPS cases' if dataset=='apps500' else 'Base and Plus both pass')
    return report
