"""Reconstruct the manuscript tables locally. No GPU, API or execution of generated code."""
import argparse
import csv
import gzip
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "analysis"), str(ROOT / "src"), str(ROOT / "scripts")]
from sources import DATA, ARTIFACTS
from scripts import assets
from matrix import matrix, ordered_fits
import metrics
import offline
import traces


def csv_rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def verify_inputs():
    from scripts import splits

    splits.verify()
    rows = csv_rows(ROOT / "config/experiments.csv")
    assert rows == [{k: str(v) for k, v in r.items()} for r in matrix()]
    assert len(rows) == 110 and len(list(ordered_fits())) == 36
    assert sum(int(r["tasks"]) * int(r["draws"]) for r in rows) == 170890
    for r in rows:
        for key in ("manifest", "decisions", "entry", "scores"):
            assert (ROOT / r[key]).is_file(), r[key]
        for key in ("train", "initials", "trajectories"):
            group = "traces" if key == "trajectories" else "inputs"
            assert str(Path(r[key]).relative_to("artifacts")) in assets.BUNDLES[group]["files"], r[key]
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        assert assets.sha256(ROOT / rel) == digest, rel
    print("Verified file hashes, experiment matrix and training dependencies", flush=True)


def check_reference(out):
    """Independent rounded records from the original manuscript review exports."""
    actual = {(r["dataset"], r["method"]): r for r in csv_rows(out / "scores.csv")}
    for r in csv_rows(out / "appendix/dev125.csv"):
        actual["dev125", f"dev-{r['run']}-{r['seed']}"] = dict(
            n=625, full_pass1=r["pass1"], full_pass5=r["pass5"]
        )
    ref = csv_rows(ROOT / "tests/reference.csv")
    assert len(actual) == len(ref) == 110
    count = 0
    for r in ref:
        key = r["dataset"], r["method"]
        a = actual.pop(key)
        for k, v in r.items():
            if k not in ("dataset", "method") and v:
                assert abs(float(a[k]) - float(v)) <= 0.00000051, (key, k, a[k], v)
                count += 1
    print("Matched", count, "original sample counts and strict scores across 110 groups", flush=True)


def same_cell(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-7)
    except ValueError:
        return False


def check_tables(output):
    ref = ROOT / "results"
    paths = lambda p: sorted(f.relative_to(p) for f in p.rglob("*.csv"))
    assert paths(output) == paths(ref)
    for rel in paths(ref):
        got, expected = csv_rows(output / rel), csv_rows(ref / rel)
        assert len(got) == len(expected) > 0, rel
        for i, (a, b) in enumerate(zip(got, expected)):
            assert a.keys() == b.keys(), rel
            for k in b:
                assert same_cell(a[k], b[k]), (rel, i + 2, k, a[k], b[k])
    print("Verified all", len(paths(ref)), "result tables", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep the audit checks enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--export-training",
        action="store_true",
        help="Write regenerated GapCrit and ablation examples under the output directory",
    )
    p.add_argument(
        "--verify-inputs",
        action="store_true",
        help="Rebuild compact evidence and training records using the optional inputs archive",
    )
    p.add_argument(
        "--from-traces", action="store_true", help="Rebuild decisions from all 170890 saved trajectories"
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Audit packaged inputs and compare fresh tables in a temporary directory",
    )
    p.add_argument("--output", type=Path, help="Output root (default work/). Incompatible with --check.")
    args = p.parse_args()
    if args.check and (args.output or args.export_training):
        p.error("--check only uses temporary files")
    with tempfile.TemporaryDirectory(prefix="gapcrit-") as temp:
        work = Path(temp) if args.check else (args.output or ROOT / "work").resolve()
        if work == ROOT or any(
            folder in (work, *work.parents) for folder in (DATA, ARTIFACTS, ROOT / "results")
        ):
            p.error("Choose a separate output directory to protect the paper inputs and results")
        if args.check:
            verify_inputs()
        if args.verify_inputs or args.export_training or args.from_traces:
            assets.require("inputs", verify=True)
        if args.verify_inputs or args.export_training:
            import evidence

            rebuilt = Path(temp) / "evidence"
            evidence.project(rebuilt, work / "training" if args.export_training else None)
            for path in (DATA / "evidence").glob("*.jsonl.gz"):
                assert gzip.decompress((rebuilt / path.name).read_bytes()) == gzip.decompress(
                    path.read_bytes()
                ), path
            print(
                "Verified collection, training records and token counts against the text archives",
                flush=True,
            )
        decisions = DATA / "decisions"
        if args.from_traces:
            assets.require("traces", verify=True)
            fresh = work / "replay_decisions"
            traces.rebuild(ARTIFACTS / "trajectories", fresh)
            for r in matrix():
                rel = Path(r["dataset"]) / (r["method"] + ".csv.gz")
                assert gzip.decompress((fresh / rel).read_bytes()) == gzip.decompress(
                    (decisions / rel).read_bytes()
                ), rel
            decisions = fresh
        out = work / "results"
        metrics.evaluate(decisions, out)
        check_reference(out)
        offline.run(out)
        if args.check:
            check_tables(out)
        else:
            print("Reconstructed tables in", out)


if __name__ == "__main__":
    main()
