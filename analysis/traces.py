"""Reconstruct strict decisions and token ledgers directly from saved states."""
import argparse
import csv
import gzip
import hashlib
from functools import lru_cache
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from sources import ARTIFACTS, BASELINES, GAP, ROOT, SETS, methods

sys.path.insert(0, str(ROOT / "src"))
from magents_paircoder.budget import CandidateSelector

SELECT = CandidateSelector()


def reduce_state(s, ds, method):
    r = s["result"]
    g = [v["generation"] for v in s["generations"]]
    assert s["status"] == "complete" and len(g) == len(r["traces"]) + int(r["rescue_attempted"])
    initial = r["initial"]
    visible = not initial["base"]["ok"]
    assert visible == (len(g) > 1)
    assert len(g) <= 6 and all(x["output_tokens"] <= 512 for x in g)

    def strict(item):
        return int((ds == "apps500" or item["base"]["ok"]) and (not r["has_plus"] or item["plus"]["ok"]))

    revisions = [i for i, t in enumerate(r["traces"]) if i and t["role"] == "driver"]
    cs = [SimpleNamespace(**dict(c, evidence=SimpleNamespace(**c["evidence"]))) for c in r["candidates"]]
    assert len(cs) == len(revisions) + 1 and cs[0].code == initial["code"]
    assert SELECT.select(cs).code == r["pre_rescue"]["code"]
    row = dict(
        task=r["task_id"],
        draw=r["inference_seed"],
        draft=hashlib.sha256(initial["code"].encode()).hexdigest(),
        initial=strict(initial),
        visible=int(visible),
        full=strict(r["final"]),
        base=int(r["final"]["base"]["ok"]),
        rounds=len(revisions),
        invalid=int(visible and not r["traces"][1]["review"]["parsed"]),
        capped=int(visible and g[1]["output_tokens"] == 512 and g[1]["terminated_by_eos"] is False),
    )
    stages = {}
    if method in GAP + ["untuned"] + BASELINES:
        row["before"] = strict(r["pre_rescue"])
        first = SELECT.select(cs[:2])
        for key in ("initial", "pre_rescue", "final"):
            if r[key]["code"] == first.code:
                row["round1"] = strict(r[key])
                break
        else:
            if ds == "apps500":
                digest = hashlib.sha256(json.dumps((first.code, "plus")).encode()).hexdigest()
                row["round1"] = int(s["evaluations"][digest]["ok"])
            else:
                assert not first.evidence.ok
                row["round1"] = 0
        stages = dict(
            round1=revisions[0] + 1 if revisions else len(g), before=len(r["traces"]), full=len(g)
        )
    if method in ("W0", "no_local", "W0_rem", "no_local_rem") and ds == "apps500":
        row["first_recovered"] = int(
            not row["initial"] and len(cs) > 1 and cs[1].evidence.ok and strict(r["pre_rescue"])
        )
    for stage, count in stages.items():
        row[stage + "_calls"] = count
        for k in ("input_tokens", "output_tokens"):
            row[stage + "_" + k] = sum(x[k] for x in g[:count])
    return row


@lru_cache(None)
def controller_and_tasks(ds, method):
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    from experiment import controller, tasks

    return controller(method), tasks(ds)[0]


def replay(saved, ds, name):
    run, bank = controller_and_tasks(ds, name)
    r = saved["result"]
    # Missing responses or checks must fail closed. Never execute model text here.
    def unexpected(*args, **kwargs):
        raise RuntimeError("Incomplete verifier cache")

    result = run(bank[r["task_id"]], None, unexpected, r["inference_seed"], saved)
    assert result == r, (ds, name, r["task_id"], r["inference_seed"])
    return reduce_state(saved, ds, name)


def read(job):
    folder, ds, name, out = job
    with gzip.open(folder / ds / (name + ".jsonl.gz")) as stream:
        rows = sorted(
            (replay(json.loads(s), ds, name) for s in stream), key=lambda r: (r["task"], r["draw"])
        )
    assert len(rows) == 5 * SETS[ds] and len({r["task"] for r in rows}) == SETS[ds]
    assert all(r["draw"] == i % 5 for i, r in enumerate(rows))
    target = out / ds / (name + ".csv.gz")
    target.parent.mkdir(exist_ok=True, parents=True)
    with gzip.open(target, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def rebuild(folder, out):
    with ProcessPoolExecutor(4) as pool:
        total = sum(pool.map(read, [(folder, d, m, out) for d in SETS for m in methods(d)]))
    print("Replayed", total, "trajectories", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ARTIFACTS / "trajectories")
    p.add_argument("--output", type=Path, default=ROOT / "work/decisions")
    a = p.parse_args()
    rebuild(a.input, a.output)
