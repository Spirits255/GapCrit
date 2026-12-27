"""Utility weights and development-set selection."""
from collections import Counter
from copy import deepcopy
import math
from pathlib import Path
import random
import statistics

from .adapters import sha256_file

LABELS = ("reviewer_rescued_strong", "strong_causal_v7", "helpful", "neutral_failure")
FAILURE_WEIGHTS = {"W0": 0.25, "W1": 0.05, "W2": 0.1, "W3": 0.5, "W4": 1.0}


def relative_weights(failure, strong=1.0, helpful=1.0):
    return dict(zip(LABELS, (1.0, strong, helpful, failure)))


def normalized_weights(counts, relative):
    if set(counts) != set(LABELS) or set(relative) != set(LABELS):
        raise ValueError("four feedback classes required")
    if any(not math.isfinite(w) or w <= 0 for w in relative.values()):
        raise ValueError("positive finite weights required")
    scale = 170.0 / sum(counts[k] * relative[k] for k in LABELS)
    return {k: relative[k] * scale for k in LABELS}


def reweight_rows(rows, audit, weights):
    if len(rows) != len(audit):
        raise ValueError("audit/data rows differ")
    return [dict(deepcopy(row), loss_weight=weights[entry["label"]]) for row, entry in zip(rows, audit)]


def seal_artifacts(paths):
    return {str(Path(p).resolve()): sha256_file(Path(p)) for p in paths}


def verify_artifacts(report):
    ledger = report.get("artifact_sha256")
    if report.get("status") != "completed" or not ledger:
        raise ValueError("completed artifacts ledger required")
    for path, digest in ledger.items():
        if not Path(path).is_file() or sha256_file(Path(path)) != digest:
            raise ValueError("completed artifact changed: " + path)


def choose_stage1(reports):
    if set(reports) != set(FAILURE_WEIGHTS) or any(reports[k].get("pass1") is None for k in reports):
        raise ValueError("all five development evaluations must complete")
    return min(reports, key=lambda k: (-reports[k]["pass1"], k != "W0", abs(FAILURE_WEIGHTS[k] - 0.25), k))


def score_counts(flags):
    if not flags or any(len(v) != 5 or any(type(x) is not bool for x in v) for v in flags.values()):
        raise ValueError("five completed Boolean trajectories required per task")
    values = [sum(v) for v in flags.values()]
    n = len(values)
    rates = [
        sum(1 - math.comb(5 - c, k) / math.comb(5, k) if 5 - c >= k else 1.0 for c in values) / n
        for k in range(1, 6)
    ]
    return dict(
        pass1=rates[0],
        pass5=rates[4],
        pass_at_k=rates,
        tasks=n,
        successes=sum(values),
        covered=sum(c > 0 for c in values),
    )


def confirm_selection(groups, bootstrap=10000, weights=None):
    if "W0" not in groups or any(set(v) != {0, 1, 2} for v in groups.values()):
        raise ValueError("three completed training seeds including W0 required")
    if weights is None:
        if any(k not in FAILURE_WEIGHTS for k in groups):
            raise ValueError("stage2 relative weights required")
        weights = {k: relative_weights(FAILURE_WEIGHTS[k]) for k in groups}
    if set(weights) != set(groups) or any(set(v) != set(LABELS) for v in weights.values()):
        raise ValueError("relative weights required for every confirmation group")
    reference = relative_weights(0.25)

    def tie_key(name):
        changed = sum(weights[name][k] != reference[k] for k in LABELS)
        distance = sum(abs(weights[name][k] - reference[k]) for k in LABELS)
        return name != "W0", changed, distance, name

    ids = sorted(groups["W0"][0])
    summary = {}
    rng = random.Random(20261111)
    for name, seeds in groups.items():
        if any(sorted(flags) != ids for flags in seeds.values()):
            raise ValueError("dev membership differs")
        rates = [score_counts(seeds[s]) for s in range(3)]
        diffs = [sum((sum(seeds[s][t]) - sum(groups["W0"][s][t])) / 5 for s in range(3)) / 3 for t in ids]
        # Same task draw is shared across all three training seeds.
        histogram = Counter(diffs)
        values = list(histogram)
        frequencies = list(histogram.values())
        draws = sorted(
            100 * sum(rng.choices(values, weights=frequencies, k=len(ids))) / len(ids)
            for _ in range(bootstrap)
        )
        ci = (
            [draws[int(0.025 * (bootstrap - 1))], draws[int(0.975 * (bootstrap - 1))]]
            if bootstrap
            else [None, None]
        )
        summary[name] = dict(
            per_seed=rates,
            pass1_mean=statistics.mean(v["pass1"] for v in rates),
            pass1_sd=statistics.stdev(v["pass1"] for v in rates),
            pass5_mean=statistics.mean(v["pass5"] for v in rates),
            delta_pass1_pp=100 * statistics.mean(diffs),
            ci95_pp=ci,
        )
    best = min(summary, key=lambda k: (-summary[k]["pass1_mean"],) + tie_key(k))
    lower = summary[best]["ci95_pp"][0]
    recommended = best if best != "W0" and lower is not None and lower > 0 else "W0"
    return dict(
        status="completed",
        best_dev_point_estimate=best,
        recommended=recommended,
        groups=summary,
        rule="retain W0 unless selected candidate task-cluster interval lower bound >0; dev selection, not independent significance proof",
    )
