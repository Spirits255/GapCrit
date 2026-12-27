"""Tables 8–11, 13–14 and evaluation appendices. No model or candidate execution."""
import csv
import gzip
import json
import math
from collections import defaultdict

import numpy as np

from sources import BASELINES, GAP, DATA, DROPS, FIELDS, SETS, methods


def save(root, name, rows):
    rows = list(rows)
    path = root / name
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def load(folder, ds):
    systems, ref = {}, {}
    for name in methods(ds):
        with gzip.open(folder / ds / (name + ".csv.gz"), "rt") as f:
            rows = list(csv.DictReader(f))
        pairs = [(r["task"], int(r["draw"]), r["draft"], r["visible"], r["initial"]) for r in rows]
        group = "ds" if name.startswith("DS-") else "qwen"
        assert pairs == ref.setdefault(group, pairs), (ds, name, "unmatched drafts")
        assert len(rows) == 5 * SETS[ds] and pairs == sorted(pairs)
        assert all(x[1] == i % 5 for i, x in enumerate(pairs)) and len({x[0] for x in pairs}) == SETS[ds]
        systems[name] = {
            k: np.array([int(r[k]) for r in rows]).reshape(-1, 5)
            for k in rows[0]
            if k not in ("draft", "task")
        }
    return [t[0] for t in ref["qwen"][::5]], systems


def passk(flags, k):
    # Uniform k-subsets of five trajectories, with no replacement.
    rates = np.array([1 - math.comb(5 - i, k) / math.comb(5, k) for i in range(6)])
    return rates[flags.sum(1)]


def ci(values, idx, den=None):
    """Paired task bootstrap. Recompute conditional-rate denominators after sampling."""
    if den is None:
        den = np.ones(len(values), dtype=int)
    dist = 100 * values[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(dist, [2.5, 97.5])
    return dict(delta_pp=100 * values.sum() / den.sum(), low=lo, high=hi)


def estimates(arr):
    return dict(mean=100 * np.mean(arr), sd=100 * np.std(arr, ddof=1))


def main_scores(ds, s, ids, out):
    a = s["untuned"]
    n = len(ids)
    idx = np.random.default_rng(20261116).integers(n, size=(10000, n))
    for k in range(1, 6):
        u = passk(a["full"], k)
        values = np.stack([passk(s[m]["full"], k) for m in GAP])
        out["rq1/main.csv"].append(
            dict(
                dataset=ds,
                k=k,
                initial=100 * passk(a["initial"], k).mean(),
                untuned=100 * u.mean(),
                **estimates(values.mean(1)),
                **ci(values.mean(0) - u, idx),
                base_only=100 * np.mean([passk(s[m]["base"], k) for m in GAP])
                if ds != "apps500" and k in (1, 5)
                else ""
            )
        )
    for m in ["untuned"] + GAP:
        t = s[m]
        errors = 1 - t["initial"]
        detected = errors * t["visible"]
        net = t["full"] - a["full"]
        success = (t["full"] * errors).sum()
        out["rq1/recovery.csv"].append(
            dict(
                dataset=ds,
                method=m,
                errors=errors.sum(),
                detected=detected.sum(),
                recovered=success,
                detection_pct=100 * detected.sum() / errors.sum(),
                per_error=100 * success / errors.sum(),
                per_detected=100 * success / detected.sum(),
                wins=((net > 0) * errors).sum(),
                losses=((net < 0) * errors).sum(),
                before_net=(t["before"] - a["before"]).sum(),
                both_revised_net=(net * (t["rounds"] > 0) * (a["rounds"] > 0)).sum(),
            )
        )
    if ds == "apps500":
        with gzip.open(DATA / "evidence/apps.jsonl.gz") as f:
            levels = {r["task_id"]: r["difficulty"] for r in map(json.loads, f) if r["split"] == "test"}
        for level in ["introductory", "interview", "competition"]:
            mask = np.array([levels[i] == level for i in ids])
            for k in (1, 5):
                u = passk(a["full"][mask], k).mean()
                vals = [passk(s[m]["full"][mask], k).mean() for m in GAP]
                out["rq1/difficulty.csv"].append(
                    dict(
                        stratum=level,
                        n=mask.sum(),
                        k=k,
                        untuned=100 * u,
                        **estimates(vals),
                        delta_pp=100 * (np.mean(vals) - u)
                    )
                )


def ablations(ds, s, out):
    for label, group in (
        ("W0", GAP),
        ("W1", ["W1-seed%d" % i for i in range(3)]),
        ("W2", ["W2-seed%d" % i for i in range(3)]),
    ):
        if not all(m in s for m in group):
            continue
        for k in (1, 5):
            values = [passk(s[m]["full"], k).mean() for m in group]
            out["rq2/weights_mean.csv"].append(dict(dataset=ds, method=label, k=k, **estimates(values)))
    for label in (
        ["W0", "W3", "W4"]
        + (["W1-seed0"] if ds == "apps500" else [])
        + DROPS
        + FIELDS
        + ["output", "W0_rem", "no_local_rem"]
    ):
        if label not in s:
            continue
        control = "W0_rem" if label.endswith("_rem") else "W0"
        row = dict(dataset=ds, method=label, reference=control)
        for k in (1, 5):
            v = passk(s[label]["full"], k)
            diff = passk(s[control]["full"], k) - v
            row["pass%d" % k] = v.mean() * 100
            row["reference_minus_pass%d_pp" % k] = 100 * diff.mean()
            if label == "W3" and k == 1:
                idx = np.random.default_rng(20261213).integers(len(v), size=(10000, len(v)), dtype=np.int32)
                out["rq2/equal_intervals.csv"].append(dict(dataset=ds, **ci(diff, idx)))
        out["rq2/seed0.csv"].append(row)
    for suffix in ["", "_rem"] if ds == "apps500" else [""]:
        a, b = s["W0" + suffix], s["no_local" + suffix]
        ar, br = a["rounds"] > 0, b["rounds"] > 0
        diff = a["full"] - b["full"]
        v = a["visible"].astype(bool)
        out["rq2/opportunities.csv"].append(
            dict(
                dataset=ds,
                prompt=suffix or "original",
                visible=v.sum(),
                stopped_a=(v & ~ar).sum(),
                stopped_b=(v & ~br).sum(),
                both=diff[v & ar & br].sum(),
                only_a=diff[v & ar & ~br].sum(),
                only_b=diff[v & ~ar & br].sum(),
                neither=diff[v & ~ar & ~br].sum(),
                net=diff.sum(),
            )
        )
    if ds == "apps500":
        anchors(s, out)
    for family in ("native-ed", "native-dp", "DS", "DS-format"):
        if family + "-baseline" not in s:
            continue
        a, b = s[family + "-baseline"], s[family + "-tuned"]
        row = dict(dataset=ds, system=family, visible=a["visible"].sum())
        for key, arm in [("untuned", a), ("trained", b)]:
            row[key + "_parsed"] = (arm["visible"] - arm["invalid"]).sum()
            for k in (1, 5):
                row[key + "_pass%d" % k] = 100 * passk(arm["full"], k).mean()
        for k in (1, 5):
            row["delta%d_pp" % k] = row["trained_pass%d" % k] - row["untuned_pass%d" % k]
        out["appendix/" + ("transfer" if family.startswith("DS") else "native") + ".csv"].append(row)


def anchors(s, out):
    names = ["W0", "no_local", "W0_rem", "no_local_rem"]
    v = s["W0"]["visible"].astype(bool)
    common = v & np.all([s[m]["invalid"] == 0 for m in names], axis=0)
    idx = np.random.default_rng(20261217).integers(500, size=(20000, 500), dtype=np.int32)
    for name in names:
        t = s[name]
        out["rq2/format.csv"].append(
            dict(
                system=name,
                visible=v.sum(),
                invalid=t["invalid"].sum(),
                invalid_at_cap=(t["invalid"] * t["capped"]).sum(),
                parsed_pct=100 * (1 - t["invalid"].sum() / v.sum()),
                unrevised=(v & (t["rounds"] == 0)).sum(),
                two_revisions=(t["rounds"] == 2).sum(),
                pass1=t["full"].mean() * 100,
                pass5=t["full"].max(1).mean() * 100,
            )
        )
    for suffix in ("", "_rem"):
        a, b = s["W0" + suffix], s["no_local" + suffix]
        for scope, paired in (
            ("first", v & (a["invalid"] == 0) & (b["invalid"] == 0)),
            ("both_prompts", common),
        ):
            for stage in ("first_recovered", "full"):
                mask = paired & (a["initial"] == 0) if stage == "first_recovered" else paired
                left, right = a[stage] * mask, b[stage] * mask
                den = mask.sum(1)
                out["rq2/parsed.csv"].append(
                    dict(
                        prompt="reminder" if suffix else "original",
                        scope=scope,
                        stage=stage,
                        n=mask.sum(),
                        tasks=(den > 0).sum(),
                        w0=left.sum(),
                        no_local=right.sum(),
                        **ci((left - right).sum(1), idx, den)
                    )
                )
    a, b, c, d = [s[m]["full"] for m in names]
    for name, delta in [
        ("original", a - b),
        ("reminder", c - d),
        ("change", (c - d) - (a - b)),
        ("reminder_W0", c - a),
        ("reminder_no_local", d - b),
    ]:
        out["rq2/format_intervals.csv"].append(
            dict(comparison=name, net=delta.sum(), **ci(delta.mean(1), idx))
        )


def comparisons(ds, s, out, rng):
    n = len(s["W0"]["full"])
    ix = np.random.default_rng(20261217).integers(n, size=(20000, n), dtype=np.int32)
    for stage in ("full", "round1"):
        rq = "rq3" if stage == "full" else "rq4"
        for m in ["untuned"] + BASELINES + ["W0"]:
            t = s[m]
            out[rq + "/comparison.csv"].append(
                dict(
                    dataset=ds,
                    method=m,
                    successes=t[stage].sum(),
                    solved=t[stage].max(1).sum(),
                    pass1=100 * t[stage].mean(),
                    pass5=100 * t[stage].max(1).mean(),
                )
            )
        for m in BASELINES:
            # The RQ3 script uses one RNG stream over datasets, then over baselines.
            ids = rng.integers(n, size=(20000, n)) if stage == "full" else ix
            for k in (1, 5):
                delta = passk(s["W0"][stage], k) - passk(s[m][stage], k)
                out[rq + "/paired.csv"].append(
                    dict(dataset=ds, baseline=m, k=k, train_seed=0, draws=5, **ci(delta, ids))
                )
    u = s["untuned"]
    detected = (1 - u["initial"]) * u["visible"]
    common = detected * np.all([s[m]["invalid"] == 0 for m in GAP + ["untuned"]], axis=0)
    for label, mask in [("detected", detected), ("all_parsed", common)]:
        den = mask.sum(1)
        left = np.stack([(s[m]["round1"] * mask).sum(1) for m in GAP])
        right = (u["round1"] * mask).sum(1)
        out["rq4/recovery.csv"].append(
            dict(
                dataset=ds,
                scope=label,
                errors=den.sum(),
                untuned=right.sum(),
                seed0=left[0].sum(),
                seed1=left[1].sum(),
                seed2=left[2].sum(),
                untuned_pct=100 * right.sum() / den.sum(),
                trained_pct=100 * left.mean(0).sum() / den.sum(),
                **ci(left.mean(0) - right, ix, den)
            )
        )
    for stage, ref in [("round1", "round1"), ("before", "before"), ("full", "full"), ("round1", "full")]:
        left = np.mean([s[m][stage].mean(1) for m in GAP], axis=0)
        right = u[ref].mean(1)
        out["rq4/budget.csv"].append(
            dict(
                dataset=ds,
                gapcrit=stage,
                untuned=ref,
                trained_pct=100 * left.mean(),
                untuned_pct=100 * right.mean(),
                **ci(left - right, ix)
            )
        )
    if ds == "apps500":
        a, b = s["W0"], s["steer-sft"]
        both = detected * (1 - a["invalid"]) * (1 - b["invalid"])
        for stage in ("round1", "before", "full"):
            out["rq4/steer.csv"].append(
                dict(
                    stage=stage,
                    gapcrit=a[stage].sum(),
                    steer_sft=b[stage].sum(),
                    detected_both_parsed=both.sum(),
                    paired_net=(both * (a[stage] - b[stage])).sum(),
                )
            )


def resources(out):
    for stage in ("full", "round1", "before"):
        for name, group in [("GapCrit-mean3", GAP), ("untuned", ["untuned"])] + [
            (m, [m]) for m in ["W0"] + BASELINES
        ]:
            if stage != "full" and len(group) == 1 and name not in ("untuned", "W0", "steer-sft"):
                continue
            for ds in list(SETS)[:-1] + ["pooled"]:
                rows = [
                    r
                    for r in out["scores.csv"]
                    if r["method"] in group and (ds == "pooled" or r["dataset"] == ds)
                ]
                n = sum(r["n"] for r in rows) / len(group)
                totals = {
                    k: sum(r[stage + "_" + k] for r in rows) / len(group)
                    for k in ("calls", "input_tokens", "output_tokens")
                }
                out["rq4/usage.csv" if stage != "full" or len(group) > 1 else "rq3/online.csv"].append(
                    dict(
                        dataset=ds,
                        method=name,
                        stage=stage,
                        n=n,
                        **totals,
                        **{"mean_" + k: v / n for k, v in totals.items()}
                    )
                )


def development(s, ids, out):
    from magents_paircoder.native_edp_weights import confirm_selection

    weights = json.loads((DATA.parent / "config/weights.json").read_text())
    groups = {}
    for name, t in s.items():
        _, w, seed = name.split("-")
        out["appendix/dev125.csv"].append(
            dict(
                run=w,
                seed=seed,
                **weights[w],
                successes=t["full"].sum(),
                solved=t["full"].max(1).sum(),
                pass1=100 * t["full"].mean(),
                pass5=100 * t["full"].max(1).mean()
            )
        )
        if w in ("W0", "W3", "W6"):
            groups.setdefault(w, {})[int(seed[-1])] = dict(zip(ids, t["full"].astype(bool).tolist()))
    # The bootstrap shares a single Python RNG in confirmation order (reference, then top two).
    ranked = sorted(
        (w for w in groups if w != "W0"), key=lambda w: (-sum(map(sum, groups[w][0].values())), w)
    )
    groups = {w: groups[w] for w in ["W0"] + ranked}
    report = confirm_selection(groups, weights={w: weights[w] for w in groups})
    for w, r in report["groups"].items():
        out["appendix/dev_selection.csv"].append(
            dict(
                archive_id=w,
                chosen=w == report["recommended"],
                mean=100 * r["pass1_mean"],
                sd=100 * r["pass1_sd"],
                delta_pp=r["delta_pass1_pp"],
                low=r["ci95_pp"][0],
                high=r["ci95_pp"][1],
            )
        )


def evaluate(folder, output):
    out = defaultdict(list)
    rng = np.random.default_rng(83721)
    for ds in SETS:
        ids, s = load(folder, ds)
        print(ds, len(s), "paired arms", flush=True)
        if ds == "dev125":
            development(s, ids, out)
            continue
        for m, t in s.items():
            row = dict(
                dataset=ds,
                method=m,
                n=t["initial"].size,
                errors=(1 - t["initial"]).sum(),
                detected=((1 - t["initial"]) * t["visible"]).sum(),
                full_success=t["full"].sum(),
                full_repaired=((1 - t["initial"]) * t["full"]).sum(),
            )
            for stage in ("full", "round1", "before"):
                for k in (1, 5):
                    row[stage + "_pass%d" % k] = 100 * passk(t[stage], k).mean() if stage in t else ""
                for field in ("calls", "input_tokens", "output_tokens"):
                    key = stage + "_" + field
                    row[key] = t[key].sum() if key in t else ""
            out["scores.csv"].append(row)
        main_scores(ds, s, ids, out)
        ablations(ds, s, out)
        comparisons(ds, s, out, rng)
    resources(out)
    for name, records in out.items():
        save(output, name, records)
