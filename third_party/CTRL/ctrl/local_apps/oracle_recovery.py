"""Exact, bounded oracle representation for the two frozen MBPP+ outliers.

Only reference representation changes: candidate code, inputs, ordering and the
existing isolated evaluator remain unchanged. No shared evaluator monkeypatching
or dataset rewriting is needed. The lazy object's equality implements the same
recursive value comparison as the frozen evaluator, without materializing a
second combinatorial output beside the candidate's result.
"""

from dataclasses import replace
import hashlib

from magents_eval.evaluator import evaluate_task as original_evaluate_task


CANONICAL = {
    'MBPPPlus/255': ('combinations_colors', '\nfrom itertools import combinations_with_replacement \ndef combinations_colors(l, n):\n    return list(combinations_with_replacement(l, n))\n'),
    'MBPPPlus/630': ('get_coordinates', '\ndef adjac(ele, sub = []): \n  if not ele: \n     yield sub \n  else: \n     yield from [idx for j in range(ele[0] - 1, ele[0] + 2) \n                for idx in adjac(ele[1:], sub + [j])] \ndef get_coordinates(test_tup):\n  return list(adjac(test_tup))\n'),
}
RECOVERY_VERSION = 'mbppplus-lazy-exact-v1'
RECOVERY_TIMEOUT_SECONDS = 30

LAZY_SOURCE = '''
import itertools as _ctrl_itertools
import math as _ctrl_math


def _ctrl_same_value(left, right, atol):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if isinstance(left, int) and isinstance(right, int):
            return left == right
        try:
            return _ctrl_math.isclose(float(left), float(right), rel_tol=1e-7, abs_tol=atol)
        except OverflowError:
            return left == right
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _ctrl_same_value(a, b, atol) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _ctrl_same_value(left[key], right[key], atol) for key in left)
    return left == right


class _CtrlLazyReference:
    def __init__(self, kind, args, atol):
        self.kind, self.args, self.atol = kind, args, atol

    def __eq__(self, actual):
        if not isinstance(actual, (list, tuple)):
            return False
        if self.kind == 'colors':
            values, count = self.args
            expected_count = (_ctrl_math.comb(len(values) + count - 1, count)
                              if values else int(count == 0))
            expected = _ctrl_itertools.combinations_with_replacement(values, count)
            strings_only = all(type(value) is str for value in values)
        else:
            values, = self.args
            expected_count = 3 ** len(values)
            expected = _ctrl_itertools.product(*(range(v - 1, v + 2) for v in values))
            strings_only = False
        if len(actual) != expected_count:
            return False
        for reference, row in zip(expected, actual):
            # C tuple equality is exact for the string-only colors reference;
            # preserve the original list/tuple interchangeability as well.
            if strings_only and isinstance(row, (list, tuple)):
                if reference != tuple(row):
                    return False
            elif not _ctrl_same_value(reference, row, self.atol):
                return False
        return True


def combinations_colors(l, n):
    return _CtrlLazyReference('colors', (l, n), _CTRL_ATOL)


def get_coordinates(test_tup):
    return _CtrlLazyReference('coordinates', (test_tup,), _CTRL_ATOL)
'''


def policy():
    return dict(version=RECOVERY_VERSION, task_ids=sorted(CANONICAL),
                timeout_seconds=RECOVERY_TIMEOUT_SECONDS,
                canonical_sha256={key: hashlib.sha256(value[1].encode()).hexdigest()
                                  for key, value in CANONICAL.items()},
                comparison='exact lazy reference; frozen recursive value semantics',
                memory_limit_bytes=2 * 1024 ** 3)


def evaluate_task(task, candidate, suite='base', timeout_seconds=5):
    if suite != 'plus' or task.task_id not in CANONICAL or not task.oracle_precompute_skipped:
        return original_evaluate_task(task, candidate, suite=suite, timeout_seconds=timeout_seconds)
    entry_point, canonical = CANONICAL[task.task_id]
    if task.entry_point != entry_point or task.canonical_solution != canonical:
        raise ValueError('canonical oracle identity changed: ' + task.task_id)
    recovered = replace(task, canonical_solution=LAZY_SOURCE + '\n_CTRL_ATOL = ' + repr(task.atol),
                        oracle_precompute_skipped=False,
                        oracle_base_output=None, oracle_plus_output=None)
    return original_evaluate_task(recovered, candidate, suite=suite,
                                 timeout_seconds=max(timeout_seconds, RECOVERY_TIMEOUT_SECONDS))
