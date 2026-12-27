"""Frozen-Coder/trained-Reviewer policy and audited reuse of baseline initials."""
from copy import deepcopy
from dataclasses import asdict, replace

from .adapter_continuous import AdapterContinuousBackend
from .backend import SamplingSettings, extract_candidate
from .continuous_backend import ContinuousBatchBackend
from .final_edp_online import ONLINE_VERSION, identity_hash
from .prompts import driver_messages


REFERENCE_KEYS = (
    'version', 'inference_seed', 'training_seed', 'precision', 'base_revision',
    'model_path', 'dataset_sha256', 'split_sha256', 'adaptation_split_sha256',
    'runtime', 'adapter_identities', 'timeout_seconds', 'initial', 'correction',
    'rescue', 'teacher_online', 'outcome_online', 'plus_controls_calls',
    'backend', 'batch_size', 'task_workers', 'verify_workers', 'cache_blocks',
    'page_size', 'max_batch_tokens', 'cohort_seconds', 'apps_stdio_comparison',
    'smoke_only', 'compact_smoke',
)


class ReviewerOnlyContinuousBackend(AdapterContinuousBackend):
    def for_condition_task(self, condition, task_id):
        bound = super().for_condition_task(condition, task_id)
        class Bound:
            def generate(self, messages, role, max_new_tokens, sampling=None):
                result = bound.generate(messages, role, max_new_tokens, sampling)
                if condition == 'tuned' and role == 'driver':
                    result = replace(result, inference_metadata=dict(result.inference_metadata, adapter='base'))
                return result
        return Bound()

    def _cohort(self, mode, blocks, active):
        if mode[0] == 'tuned:driver':
            # Keep base weights throughout the native engine's whole lifetime.
            with self.backend.model.disable_adapter():
                ContinuousBatchBackend._cohort(self, mode, blocks, active)
        else:
            super()._cohort(mode, blocks, active)


def validate_reference_protocol(reference, current):
    if reference.get('status') != 'completed':
        raise ValueError('reference evaluation is not completed')
    previous = reference['protocol']
    for key in REFERENCE_KEYS:
        if previous.get(key) != current.get(key):
            raise ValueError('reference protocol mismatch: ' + key)
    if previous['task_ids'][:len(current['task_ids'])] != current['task_ids']:
        raise ValueError('reference task order or task set changed')
    for name, digest in current['source_sha256'].items():
        if previous.get('source_sha256', {}).get(name) != digest:
            raise ValueError('reference frozen source changed: ' + name)


def reuse_baseline_state(task, source, new_identity, source_identity, source_sha256, inference_seed=0):
    if source.get('status') != 'complete' or source.get('evaluation_identity') != source_identity:
        raise ValueError('baseline source is incomplete or has the wrong evaluation identity')
    result = source['result']
    if result['task_id'] != task.task_id or result['evaluation_mode'] != task.evaluation_mode:
        raise ValueError('baseline source task mismatch')
    binding = identity_hash(dict(version=ONLINE_VERSION, task=asdict(task), inference_seed=inference_seed))
    if source.get('identity') != binding or result['inference_seed'] != inference_seed:
        raise ValueError('baseline source trajectory identity mismatch')
    request = dict(messages=driver_messages(task), role='driver', max_new_tokens=512,
                   sampling=asdict(SamplingSettings(inference_seed)), stage='initial')
    first = source['generations'][0]
    if first['request'] != request or first['request_hash'] != identity_hash(request):
        raise ValueError('baseline initial generation request mismatch')
    generation = first['generation']
    if generation['role'] != 'driver' or generation['output_tokens'] > 512:
        raise ValueError('baseline initial generation role or budget mismatch')
    metadata = generation.get('inference_metadata', {})
    if metadata and (metadata.get('condition') != 'baseline' or metadata.get('adapter') != 'base'):
        raise ValueError('baseline initial was not generated with base weights')
    initial = result['initial']
    if extract_candidate(generation['text'], task.entry_point) != initial['code']:
        raise ValueError('baseline initial code differs from the saved generation')
    evaluations = {}
    for suite in ('base', 'plus'):
        if initial[suite] is None:
            continue
        key = identity_hash((initial['code'], suite))
        if source.get('evaluations', {}).get(key) != initial[suite]:
            raise ValueError('baseline initial execution evidence mismatch')
        evaluations[key] = deepcopy(initial[suite])
    provenance = dict(source_evaluation_identity=source_identity, source_state_sha256=source_sha256,
                      source_condition='baseline', shared_initial_request_hash=first['request_hash'])
    control = deepcopy(source)
    control.update(evaluation_identity=new_identity, reuse=dict(provenance, scope='complete_control'))
    treatment = dict(evaluation_identity=new_identity, identity=binding,
                     generations=[deepcopy(first)], evaluations=evaluations,
                     reuse=dict(provenance, scope='initial_generation_and_its_execution_only'))
    return dict(baseline=control, tuned=treatment)
