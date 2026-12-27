"""Full legacy online trajectories with native EDP feedback and five-draw scoring."""
from copy import deepcopy
from dataclasses import asdict
from types import FunctionType

from .apps_easyhard500 import official_statistics
from .backend import SamplingSettings,extract_candidate
from .external_pass5 import aggregate_trajectories
from .external_review import task_identity_hash
from .final_edp_online import identity_hash
from .native_edp_k4 import EDPRunner
from .prompts import driver_messages

ONLINE_VERSION='native-edp-k4-full-online-five-draw-v1'


def evaluation_groups():
    """Finish all HE/MBPP draws before starting the expensive APPS panel."""
    return [(name,seed,arm) for phase in [('humaneval','mbppplus'),('apps500',)]
        for seed in range(5) for name in phase for arm in ('baseline','tuned')]


def feedback_version(mode):
    if mode!='edp':raise ValueError('native online Coder feedback must be edp')
    return ONLINE_VERSION


class EDPOnlineRunner(EDPRunner):
    def __init__(self,*args,coder_feedback='edp',**kwargs):
        feedback_version(coder_feedback)
        super().__init__(*args,**kwargs)


# Keep the old two-round policy, histories, retry, role switch and terminal
# rescue body byte-for-byte. Bind only the EDP controller and protocol identity.
from .legacy_k4_format_online import run_trajectory as _old_trajectory
run_trajectory=FunctionType(_old_trajectory.__code__,dict(_old_trajectory.__globals__,
    FormatOnlyRunner=EDPOnlineRunner,feedback_version=feedback_version),
    name='run_trajectory',argdefs=_old_trajectory.__defaults__,closure=_old_trajectory.__closure__)
run_trajectory.__kwdefaults__=dict(deepcopy(_old_trajectory.__kwdefaults__), coder_feedback='edp')


def initial_prefix(task,source,source_identity,new_identity,seed):
    """Import an audited old C0 initial; never copy old Reviewer or repair calls."""
    if source.get('status')!='complete' or source.get('evaluation_identity')!=source_identity:
        raise ValueError('initial source must be complete under its manifest')
    result=source.get('result',{})
    if result.get('task_id')!=task.task_id or result.get('inference_seed')!=seed:
        raise ValueError('initial source task or seed changed')
    first=deepcopy(source['generations'][0])
    request=dict(messages=driver_messages(task),role='driver',max_new_tokens=512,
        sampling=asdict(SamplingSettings(seed)),stage='initial')
    if first.get('request')!=request or first.get('request_hash')!=identity_hash(request):
        raise ValueError('initial request or complete task prompt changed')
    generation=first['generation'];meta=generation.get('inference_metadata') or {}
    if (generation.get('role')!='driver' or not 0<=generation.get('output_tokens',-1)<=512 or
            meta.get('condition')!='baseline' or meta.get('adapter')!='base' or
            meta.get('task_id')!=task.task_id or meta.get('requested_seed')!=seed or
            meta.get('attention_implementation')!='flash_attention_2'):
        raise ValueError('initial model/sampling/attention provenance changed')
    extracted=extract_candidate(generation['text'],task.entry_point)
    code=extracted if extracted.strip() else '# Empty generated program\n'
    if code!=result['initial']['code']:raise ValueError('initial code differs from raw generation')
    cached={}
    for suite in ('base','plus'):
        score=result['initial'].get(suite)
        key=identity_hash((code,suite))
        if (not isinstance(score,dict) or type(score.get('ok')) is not bool or
                source.get('evaluations',{}).get(key)!=score or score.get('task_id')!=task.task_id or
                score.get('suite')!=suite or score.get('failure_type') in ('runner_error','oracle_unavailable','invalid_suite')):
            raise ValueError('initial cached execution evidence changed or is incomplete')
        cached[key]=deepcopy(score)
    return dict(evaluation_identity=new_identity,
        identity=task_identity_hash(dict(version=ONLINE_VERSION,task=asdict(task),inference_seed=seed)),
        generations=[first],evaluations=cached,
        reuse=dict(scope='shared original base Coder initial and its scores only',
            source_identity=source_identity,source_state_sha256=identity_hash(source)))


def validate_provenance(task,state,seed,condition,*,shared_initial=True):
    if state.get('identity')!=task_identity_hash(dict(version=ONLINE_VERSION,task=asdict(task),inference_seed=seed)):
        raise ValueError('online trajectory task or seed identity changed')
    for index,item in enumerate(state['generations']):
        req,gen=item['request'],item['generation'];meta=gen.get('inference_metadata') or {}
        expected='baseline' if index==0 and shared_initial else condition
        adapter='reviewer' if expected=='tuned' and req['role']=='reviewer' else 'base'
        if (item['request_hash']!=identity_hash(req) or gen['role']!=req['role'] or
                not 0<=gen['output_tokens']<=req['max_new_tokens'] or meta.get('condition')!=expected or
                meta.get('adapter')!=adapter or meta.get('task_id')!=task.task_id or
                meta.get('attention_implementation')!='flash_attention_2' or
                (index==0 and meta.get('requested_seed')!=seed)):
            raise ValueError('online generation role/adapter/seed/budget provenance changed')


def trajectory_report(dataset,task_ids,rows):
    if dataset=='apps500':return official_statistics(rows,task_ids)
    if dataset not in ('humaneval','mbppplus'):raise ValueError('unknown native online dataset')
    return aggregate_trajectories(rows,task_ids,task_ids)


def wait_status(parent,parent_alive,child_alive):
    if parent.get('status') in ('failed','interrupted'):
        raise RuntimeError('upstream native EDP queue did not complete: '+str(parent.get('error',parent['status'])))
    if parent.get('status')!='completed' and not parent_alive and not child_alive:
        raise RuntimeError('upstream native EDP queue exited without completion')
    return 'ready' if parent.get('status')=='completed' and not parent_alive and not child_alive else 'waiting'
