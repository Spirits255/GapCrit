#!/usr/bin/env python3
"""Collect native EDP from APPS1000 with old K4 branches and a base Reviewer."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')

from magents_eval.datasets import load_tasks
from magents_eval.evaluator import evaluate_task
from magents_paircoder.adapters import sha256_file
from magents_paircoder.protocol import atomic_write_json
from magents_paircoder.final_edp_online import identity_hash
from magents_paircoder.native_edp_k4 import VERSION,run_task
from magents_paircoder.native_edp_k4_data import prepare_source,export_collection,verify_export
from magents_paircoder.native_edp_k4_runtime import BaseFA2Backend,load_base,teacher_client
from magents_paircoder.teacher import DEFAULT_MODEL,DEFAULT_SECRET,DEFAULT_TRAIN,_read_secret

DEFAULT_SOURCE=ROOT/'artifacts/collection'
DEFAULT_RUN=ROOT/'work/collection/edp'
SOURCE_FILES=tuple(str(p.relative_to(ROOT)) for directory in ("scripts", "src")
                   for p in sorted((ROOT/directory).rglob("*.py")))

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--model-path',type=Path,default=DEFAULT_MODEL)
    parser.add_argument('--dataset',type=Path,default=DEFAULT_TRAIN)
    parser.add_argument('--secret-file',type=Path,default=DEFAULT_SECRET)
    parser.add_argument('--api-base',default='https://api.minimaxi.com/v1')
    parser.add_argument('--teacher-model',default='MiniMax-M2.7')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv);run=args.run_dir.resolve()
    split,selections,source=prepare_source(args.source,args.model_path.name)
    if (source['tasks'],source['initial_passed'],source['initial_failed'])!=(1000,635,365):
        raise ValueError('fixed APPS1000 initial routing differs from audited EP experiment')
    by_id={t.task_id:t for t in load_tasks(args.dataset)}
    ids=sorted(selections)
    if set(ids)-set(by_id):raise ValueError('normalized APPS missing source task')
    if args.smoke:
        # Only adaptation data; two failed train cases and one failed dev case.
        ids=[]
        for part,count in [('train',2),('dev',1)]:
            available=sorted((len(by_id[k].prompt)+len(selections[k]['code']),k) for k in split[part] if not selections[k]['passed'])
            ids.extend(k for _,k in available[:count])
    hashes=dict(source['source_sha256'])
    hashes[str(args.dataset.resolve())]=sha256_file(args.dataset)
    hashes.update({str((ROOT/p).resolve()):sha256_file(ROOT/p) for p in SOURCE_FILES})
    protocol=dict(version=VERSION,model_path=str(args.model_path.resolve()),dataset_path=str(args.dataset.resolve()),reviewer='unadapted-base-no-adapters',
        coder='unadapted-base',split_sha256=source['source_sha256'][str((args.source/'adaptation_split.json').resolve())],
        source_sha256=hashes,task_ids=ids,task_hashes={k:identity_hash(asdict(by_id[k])) for k in ids},
        initial='replay seed0..3 sequential until first Base pass; all fail uses seed0',
        local=dict(model_calls=3,tokens=1536,repair_rounds=1,role_switches=0,format_retry=True,malformed_json_repair=False,max_schema_attempts=2,coder_feedback='edp'),
        branches=['e','ed','edp','control'],candidates_per_condition=4,branch_suite='plus',feedback_tokens=512,repair_tokens=512,
        reviewer_schema=['concrete_evidence','root_cause','repair_plan'],outcome=False,feedback_correction=False,
        teacher=dict(model=args.teacher_model,endpoint=args.api_base,temperature=1.,top_p=1.,max_tokens=4096,max_schema_attempts=3),
        runtime=dict(attention='flash_attention_2',precision='float16',max_requests=16,task_workers=32,
            teacher_workers=4,verify_workers=4,cache_blocks=256,max_batch_tokens=4096,cohort_seconds=30.),smoke_only=args.smoke)
    identity=identity_hash(protocol)
    if args.preflight_only:
        print(json.dumps(dict(status='preflight_passed',identity=identity,tasks=len(ids),source=source),ensure_ascii=False),flush=True);return
    run.mkdir(parents=True,exist_ok=True)
    lock=(run/'collection.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest_path=run/'collection_manifest.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text())
        if not args.resume or old['identity']!=identity:raise ValueError('collection resume identity mismatch')
        if old['status']=='completed':verify_export(run);return
    report=dict(status='running',stage='loading_model',identity=identity,protocol=protocol,
        pid=os.getpid(),started_at_unix=time.time(),expected_tasks=len(ids),completed_tasks=0)
    atomic_write_json(manifest_path,report)
    atomic_write_json(run/'adaptation_split.json',split)
    atomic_write_json(run/'initial_selection_audit.json',source)
    atomic_write_json(run/'initial_selections.json',selections)
    started=time.monotonic()
    try:
        teacher=teacher_client(args.api_base,_read_secret(args.secret_file),args.teacher_model)
        backend=load_base(args.model_path)
        verify_gate=threading.BoundedSemaphore(4);teacher_gate=threading.BoundedSemaphore(4);abort=threading.Event()
        complete={}
        report.update(stage='collection');atomic_write_json(manifest_path,report)
        with BaseFA2Backend(backend,max_requests=16,cache_blocks=256,max_batch_tokens=4096,mode_seconds=30.,
                event_path=run/'inference_requests.jsonl') as owner:
            def process(task_id):
                if abort.is_set():raise RuntimeError('collection stopped after worker failure')
                part='train' if task_id in split['train'] else 'dev'
                path=run/'states'/part/(hashlib.sha256(task_id.encode()).hexdigest()+'.json')
                state=json.loads(path.read_text()) if path.exists() else dict(collection_identity=identity)
                if state.get('collection_identity')!=identity:raise ValueError('task collection identity changed')
                def verify(code,suite):
                    with verify_gate:
                        if abort.is_set():raise RuntimeError('collection stopped after worker failure')
                        return evaluate_task(by_id[task_id],code,suite,5.)
                def bounded_teacher(messages):
                    with teacher_gate:
                        if abort.is_set():raise RuntimeError('collection stopped after worker failure')
                        return teacher(messages)
                try:
                    result=run_task(by_id[task_id],selections[task_id],owner.for_task(task_id),bounded_teacher,verify,state,
                        checkpoint=lambda value:atomic_write_json(path,value))
                    return task_id,result
                except BaseException:
                    abort.set();raise
            with ThreadPoolExecutor(max_workers=32) as pool:
                futures=[pool.submit(process,k) for k in ids]
                for future in as_completed(futures):
                    task_id,result=future.result();complete[task_id]=result
                    if len(complete)%10==0 or len(complete)==len(ids):
                        report.update(completed_tasks=len(complete),task_status=dict(Counter(v['status'] for v in complete.values())),
                            elapsed_seconds=time.monotonic()-started,updated_at_unix=time.time())
                        atomic_write_json(manifest_path,report)
                        print(json.dumps({k:report[k] for k in ['stage','completed_tasks','expected_tasks','task_status','elapsed_seconds']}),flush=True)
            # No model calls after collection; tokenizer-only input sizing.
            export=export_collection(run,split,backend.tokenizer,identity,hashes,ids)
        if not export['counts']['train']['examples'] or not export['counts']['dev']['examples']:
            raise RuntimeError('no valid train/dev native EDP examples; inspect archived cases')
        report.update(status='completed',stage='completed',completed_tasks=len(ids),counts=export['counts'],
            invalid_teacher_count=export['invalid_teacher_count'],unfittable_count=export['unfittable_count'],
            elapsed_seconds=time.monotonic()-started,completed_at_unix=time.time())
        atomic_write_json(manifest_path,report);verify_export(run)
        print(json.dumps(dict(status='completed',counts=report['counts'],elapsed_seconds=report['elapsed_seconds'])),flush=True)
    except BaseException as exc:
        report.update(status='failed',error=repr(exc),traceback=traceback.format_exc(),updated_at_unix=time.time())
        atomic_write_json(manifest_path,report);raise


if __name__=='__main__':main()
