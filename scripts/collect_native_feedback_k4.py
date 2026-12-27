#!/usr/bin/env python3
"""Collect independently generated native ED or DP under the frozen K4 rules."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts import collect_native_edp_k4 as frozen
from scripts.native_feedback_k4_support import RUN, adapt, read, seal_manifest, option_path

DEFAULT_SOURCE = frozen.DEFAULT_SOURCE
DEFAULT_TRAIN = frozen.DEFAULT_TRAIN
DEFAULT_MODEL = frozen.DEFAULT_MODEL

SOURCE_FILES = frozen.SOURCE_FILES

def make_main(mode):
    from magents_paircoder.native_feedback_k4 import make_protocol
    from magents_paircoder.native_feedback_k4_data import make_data_protocol
    core, data = make_protocol(mode), make_data_protocol(mode)
    namespace = dict(frozen.__dict__, VERSION=core.VERSION, MODE=mode, FIELDS=core.FIELDS,
        BRANCHES=core.BRANCHES, run_task=core.run_task, prepare_source=data.prepare_source,
        export_collection=data.export_collection, verify_export=data.verify_export,
        DEFAULT_RUN=RUN / mode, SOURCE_FILES=SOURCE_FILES)
    return adapt(frozen.main, namespace, {
        "coder_feedback='edp'": "coder_feedback=MODE",
        "branches=['e','ed','edp','control']": "branches=list(BRANCHES)",
        "reviewer_schema=['concrete_evidence','root_cause','repair_plan']": "reviewer_schema=list(FIELDS)",
    }, '<native-feedback-collection>')


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--format', choices=('ed', 'dp'), required=True)
    own, rest = parser.parse_known_args(argv)
    make_main(own.format)(rest)
    if '--preflight-only' in rest:
        return
    run = option_path(rest, '--run-dir', RUN / own.format)
    manifest = run / 'collection_manifest.json'
    if read(manifest)['status'] != 'completed':
        raise ValueError('cannot seal an incomplete collection')
    paths = [p for p in run.rglob('*') if p.is_file() and p.suffix in ('.json', '.jsonl')]
    return seal_manifest(manifest, paths)


if __name__ == '__main__':
    main()
