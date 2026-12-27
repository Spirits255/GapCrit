#!/usr/bin/env python3
"""Audit original APPS seed0 contexts without initializing GPU or calling APIs."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from magents_paircoder.ct_baselines.config import DATASET, MODEL_REVISION, RUN, SOURCE
from magents_paircoder.ct_baselines.sources import load_source_pool, select_smoke
from magents_paircoder.ct_baselines.store import atomic_json, file_hash


def prepare(source=SOURCE, dataset=DATASET):
    from magents_eval.datasets import load_tasks
    tasks = {task.task_id: task for task in load_tasks(dataset)}
    pool = load_source_pool(source, model_revision=MODEL_REVISION, tasks=tasks)
    pool.manifest['dataset_sha256'] = file_hash(dataset)
    return pool


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args(argv)
    pool = prepare(args.source, args.dataset)
    report = dict(status='preflight_passed', **pool.manifest,
        seed0_public_pass={p: sum(c.evidence['ok'] for c in getattr(pool, p)) for p in ('train', 'dev')},
        smoke={p: [c.task_id for c in rows] for p, rows in select_smoke(pool).items()})
    if not args.preflight_only:
        atomic_json(args.run_dir/'source_manifest.json', report)
    print(json.dumps(report, ensure_ascii=False))
    return report


if __name__ == '__main__':
    main()
