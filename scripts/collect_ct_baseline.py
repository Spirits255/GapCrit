#!/usr/bin/env python3
"""Collect method-specific APPS supervision, with durable per-request resume."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from magents_paircoder.ct_baselines.config import METHODS, MODEL, RUN, TEACHER_MODEL, NATIVE
from magents_paircoder.ct_baselines.collection import Collector, code_identity
from magents_paircoder.ct_baselines.runtime import TeacherAPI, inference_generator
from magents_paircoder.ct_baselines.sources import select_smoke
from magents_paircoder.ct_baselines.store import atomic_json, digest, exclusive_lock
from scripts.prepare_ct_baseline_sources import prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--model-path', type=Path, default=MODEL)
    parser.add_argument('--adapter-path', type=Path)
    parser.add_argument('--secret-file', type=Path, default=ROOT/'.secrets/minimax_api_key')
    parser.add_argument('--api-base', default='https://api.minimaxi.com/v1')
    parser.add_argument('--teacher-model', default=TEACHER_MODEL)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--serial', action='store_true', help='use serial FA2 generation, for backend diagnosis')
    args = parser.parse_args(argv)
    if args.method == 'ctrl-grpo':
        raise ValueError('CTRL GRPO performs online rollouts in the training entrypoint')
    pool = prepare()
    partitions = select_smoke(pool) if args.smoke else {'train': pool.train, 'dev': pool.dev}
    if args.method in ('rco', 'steer-dpo'):
        partitions.pop('dev')
    root = args.run_dir/('smoke' if args.smoke else 'full')/args.method/'collection'
    needs_local = args.method in ('ctrl-sft', 'rco', 'steer-dpo')
    if args.method == 'steer-dpo':
        # The paper training runner exports its SFT adapter below --work.
        if not args.preflight_only or args.adapter_path is not None:
            if not args.adapter_path or not (args.adapter_path / "adapter_config.json").is_file():
                raise ValueError("Pass --adapter-path from a completed steer-sft fit")
            report = json.loads((args.adapter_path.parent / "completed.json").read_bytes())
            if report["fit"] != "steer-sft":
                raise ValueError("Steer candidates require a Steer SFT checkpoint")
    identity = dict(version='ct-collection-v1', method=args.method, source=pool.manifest,
        model_path=str(args.model_path.resolve()), smoke=args.smoke, code=code_identity(),
        teacher_model=args.teacher_model, api_base=args.api_base,
        task_ids={p: [c.task_id for c in rows] for p, rows in partitions.items()})
    identity['format_retry_policy']=dict(attempts=3,api_initial_budget=4096,
        on_length='double budget, maximum16384',local_budget=512)
    from magents_paircoder.ct_baselines.store import file_hash
    identity['verifier']=dict(source=file_hash(ROOT/'src/magents_eval/evaluator.py'),timeout_seconds=5.,
        suites=['base','plus'],runtime='frozen external CPU verifier',apps_stdio_float_tolerance=True)
    if args.adapter_path:
        identity['adapter_files']={p.name:file_hash(p) for p in args.adapter_path.glob('*') if p.is_file()}
    reused,reuse_audit={},None
    if args.method=='cft':
        from magents_paircoder.ct_baselines.cft import audit_teacher_reuse
        # Equality includes every configured request setting, not just model name.
        settings=dict(model=args.teacher_model,max_tokens=4096,temperature=1.,top_p=1.,
            response_format={'type':'json_object'},reasoning_split=True)
        reused,reuse_audit=audit_teacher_reuse([c for rows in partitions.values() for c in rows],NATIVE/'states',settings)
        identity['teacher_reuse_audit']=reuse_audit
    if args.preflight_only:
        print(json.dumps(dict(status='preflight_passed', **identity))); return
    with exclusive_lock(root/'collection.lock'):
        from magents_paircoder.ct_baselines.provenance import execution_provenance
        atomic_json(root/'execution_lineage.json', execution_provenance())
        binding = root/'identity.json'
        if binding.exists():
            if not args.resume or json.loads(binding.read_text()) != identity:
                raise ValueError('existing collection requires matching --resume')
        else:
            atomic_json(binding, identity)
        if reuse_audit is not None:atomic_json(root/'teacher_reuse_audit.json',reuse_audit)
        api = None if args.method == 'ctrl-sft' else TeacherAPI(secret_file=args.secret_file,
                   base_url=args.api_base, model=args.teacher_model)
        from magents_paircoder.ct_baselines.execution import apps_training_verifier
        verify=apps_training_verifier([c for rows in partitions.values() for c in rows]) if args.method in ('rco','ctrl-sft') else None
        manager = inference_generator(args.model_path, args.adapter_path, continuous=not args.serial,
                                     event_path=root/'inference_requests.jsonl') if needs_local else nullcontext(None)
        with manager as local:
            report = Collector(root, args.method, identity, local=local, api=api, verify=verify,reuse_targets=reused).run(partitions)
        print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
