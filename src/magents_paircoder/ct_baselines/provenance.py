"""Explicit compatibility for execution-only upgrades of frozen experiments."""
import json
import os
from pathlib import Path


def efficient_enabled():
    return os.environ.get('CT_BASELINE_EFFICIENT') == '1'


def compatible_code_identity(actual, path=None):
    path = path or os.environ.get('CT_BASELINE_EXECUTION_LEDGER')
    if not path:
        return actual
    ledger = json.loads(Path(path).read_text())
    if ledger.get('version') != 'ct-execution-lineage-v1':
        raise ValueError('unsupported execution lineage')
    if ledger.get('execution_code') != actual:
        raise ValueError('execution code changed after compatibility review')
    if not ledger.get('baseline_code'):
        raise ValueError('execution lineage lacks baseline code')
    return ledger['baseline_code']


def execution_provenance():
    path = os.environ.get('CT_BASELINE_EXECUTION_LEDGER')
    if not path:
        return dict(efficient=efficient_enabled())
    from .store import file_hash
    return dict(efficient=efficient_enabled(), ledger=str(Path(path).resolve()), sha256=file_hash(path))
