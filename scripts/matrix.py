"""Print the paper run index or execute it in dependency order."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
from experiment import ROOT, FITS, fit_for
from sources import SETS, methods, backbone


def matrix():
    for ds, n in SETS.items():
        for m in methods(ds):
            name = fit_for(m)
            cfg = FITS[name]
            data = (
                "artifacts/collection/candidates.jsonl"
                if name == "ctrl-grpo"
                else f"artifacts/training/{cfg['dataset']}/train.jsonl"
            )
            yield dict(
                dataset=ds,
                method=m,
                tasks=n,
                draws=5,
                fit=name,
                parent=cfg.get("parent", ""),
                train=data,
                manifest=f"data/fits/{name}.json",
                initials=f"artifacts/initials/{ds}/{backbone(m)}.jsonl.gz",
                trajectories=f"artifacts/trajectories/{ds}/{m}.jsonl.gz",
                decisions=f"data/decisions/{ds}/{m}.csv.gz",
                scores="results/appendix/dev125.csv" if ds == "dev125" else "results/scores.csv",
                entry="scripts/experiment.py",
            )


def ordered_fits():
    seen = set()

    def schedule(name):
        if name in seen:
            return
        if "parent" in FITS[name]:
            yield from schedule(FITS[name]["parent"])
        seen.add(name)
        yield name

    for row in matrix():
        yield from schedule(row["fit"])
    assert seen == set(FITS), set(FITS) - seen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["index", "plan", "run"])
    p.add_argument("--work", type=Path, default=ROOT / "work")
    p.add_argument("--train-python", default=sys.executable)
    p.add_argument("--inference-python", default=sys.executable)
    a = p.parse_args()
    if a.action == "index":
        rows = list(matrix())
        w = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        return
    work = a.work.resolve()
    if a.action=="run":
        from scripts.assets import require
        require("inputs",verify=True)

    def run(interpreter, *args):
        cmd = [interpreter, "-B", str(ROOT / "scripts/experiment.py"), "--work", str(work), *args]
        import shlex

        print(shlex.join(cmd), flush=True)
        if a.action == "run":
            subprocess.run(cmd, check=True)

    for name in ordered_fits():
        if not (work / "fits" / name / "completed.json").is_file():
            run(a.train_python, "train", name)
    if not (work / "deepseek_dev/summary.json").is_file():
        run(a.inference_python, "pilot")
    for row in matrix():
        ds, name = row["dataset"], row["method"]
        if not (work / "evaluations" / ds / name / "summary.json").is_file():
            run(a.inference_python, "evaluate", ds, name)
    if a.action == "run":
        from metrics import evaluate

        evaluate(work / "decisions", work / "results")


if __name__ == "__main__":
    main()
