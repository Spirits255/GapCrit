"""Strict ED/DP data factories retaining the original partition and row budgets."""
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

from . import native_edp_k4_data as _original
from .native_feedback_k4 import _bind, _compile, make_protocol
from .feedback import parse_fields


@lru_cache(maxsize=2)
def make_data_protocol(mode):
    """Bind frozen source replay/export/compaction to the actual two-field schema."""
    protocol = make_protocol(mode)
    fields = protocol.FIELDS

    def validate_row(row):
        if not isinstance(row, dict) or set(row) != {'messages', 'target', 'loss_weight'}:
            raise ValueError('native feedback supervision must contain no auxiliary task or metadata')
        if type(row['loss_weight']) not in (int, float) or row['loss_weight'] not in (1., .25):
            raise ValueError('historical weights must remain 1.0/0.25')
        parse_fields(row['target'], fields)
        messages = row['messages']
        if (not isinstance(messages, list) or len(messages) != 2 or
                not isinstance(messages[1], dict) or not isinstance(messages[1].get('content'), str) or
                messages != [dict(role='system', content=protocol.SYSTEM),
                             dict(role='user', content=messages[1]['content'])]):
            raise ValueError(mode.upper() + ' training prompt must match inference exactly')

    namespace = dict(_original.__dict__, MODE=mode, FIELDS=fields, VERSION=protocol.VERSION,
                     EDP=fields, validate_edp_row=validate_row)
    compact_row = _bind(_original.compact_row, namespace)
    namespace['compact_row'] = compact_row
    export_original = _compile(_original.export_collection, namespace, [
        ('outcome=False,feedback_correction=False,',
         'mode=MODE,fields=list(FIELDS),outcome=False,feedback_correction=False,'),
        ("result = state['result'];status[result['status']] += 1",
         "result = state['result']\n        if result.get('mode') != MODE or result.get('task_id') != task_id:\n"
         "            raise ValueError('native task mode or identity changed')\n        status[result['status']] += 1"),
    ])
    verify_original = _bind(_original.verify_export, namespace)

    def export_collection(run, split, tokenizer, collection_identity, source_hashes, expected_ids):
        expected_ids = tuple(expected_ids)
        disk_split = json.loads((Path(run)/'adaptation_split.json').read_text())
        ids = split['train'] + split['dev']
        if (disk_split != split or len(set(ids)) != len(ids) or
                len(set(expected_ids)) != len(expected_ids) or not set(expected_ids) <= set(ids)):
            raise ValueError('native export split or expected task membership changed')
        return export_original(run, split, tokenizer, collection_identity, source_hashes, expected_ids)

    def verify_export(root):
        value = verify_original(root)
        if (value.get('mode') != mode or value.get('fields') != list(fields) or
                value.get('outcome') is not False or value.get('feedback_correction') is not False):
            raise ValueError('native export mode/schema or supervision changed')
        return value

    def encode_rows(tokenizer, rows, max_length):
        from magents_paircoder.encoding import encode_sft_messages
        features = []
        stats = dict(examples=len(rows), target_tokens=0, max_sequence=0, truncated_targets=0,
            over_legacy_2048=0, field_text_tokens={key:0 for key in fields},
            field_token_scope='independent raw field-value encodings; target_tokens includes actual JSON/chat tokens')
        for row in rows:
            validate_row(row)
            encoded = encode_sft_messages(tokenizer, row['messages'], row['target'], max_length)
            features.append(dict(encoded, loss_weight=float(row['loss_weight'])))
            stats['target_tokens'] += sum(x != -100 for x in encoded['labels'])
            stats['max_sequence'] = max(stats['max_sequence'], len(encoded['input_ids']))
            stats['over_legacy_2048'] += len(encoded['input_ids']) > 2048
            target = json.loads(row['target'])
            for key in fields:
                stats['field_text_tokens'][key] += len(tokenizer.encode(target[key], add_special_tokens=False))
        return features, stats

    return SimpleNamespace(mode=mode, VERSION=protocol.VERSION, FIELDS=fields,
        validate_row=validate_row, prepare_source=_original.prepare_source,
        compact_row=compact_row, export_collection=export_collection,
        verify_export=verify_export, encode_rows=encode_rows)
