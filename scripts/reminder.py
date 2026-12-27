"""The 44-case DeepSeek development check in the transfer appendix."""
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from magents_paircoder.feedback import EDP, parse_fields

REMINDER = (
    "\n\nReview the failed program above. Return ONLY one compact JSON object "
    'with these three keys in order: "concrete_evidence", "root_cause", "repair_plan". '
    "Each value must be a nonempty string specific to this failure. "
    "No Markdown, code blocks, or text outside the JSON."
)
EXAMPLE = dict(zip(EDP, ["Observed discrepancy", "Cause of the defect", "How to fix it"]))
TEMPLATE = (
    "\n\nReview the failed program. Respond ONLY with one compact JSON object. "
    "Replace each description below with a short explanation specific to this failure. "
    "Use all three keys exactly as written. Do not include code blocks, Markdown, "
    "or any text outside the JSON.\n" + json.dumps(EXAMPLE, separators=(",", ":"))
)
VARIANTS = {"original": "", "reminder": TEMPLATE, "keys": REMINDER}


def flags(generation):
    try:
        fields = parse_fields(generation["text"], EDP)
    except ValueError:
        fields = {}
    return dict(
        valid=bool(fields),
        cap=generation["output_tokens"] == 512,
        echo=any(fields.get(k) == v for k, v in EXAMPLE.items()),
    )


def requests(rows):
    rows = list(rows)
    cases = {
        r["task"]: r["messages"] for r in rows if r["arm"] == "baseline" and r["variant"] == "original"
    }
    assert len(cases) == 44 and len(rows) == 264
    seen = {}
    for row in rows:
        task, arm, v = row["task"], row["arm"], row["variant"]
        m = cases[task]
        messages = m[:-1] + [dict(m[-1], content=m[-1]["content"] + VARIANTS[v])]
        assert row["messages"] == messages
        assert arm in ("baseline", "tuned") and (task, arm, v) not in seen
        seen[task, arm, v] = messages
    return seen


def summarize(rows):
    rows = list(rows)
    requests(rows)
    summary = defaultdict(Counter)
    for r in rows:
        measured = flags(r["generation"])
        assert all(r[k] == v for k, v in measured.items())
        summary[r["arm"] + "_" + r["variant"]].update(n=1, **{k: int(v) for k, v in measured.items()})
    return summary


def generate(owner, collection, out):
    with gzip.open(collection) as f:
        req = requests(map(json.loads, f))
    with ThreadPoolExecutor(max_workers=16) as pool, gzip.open(out / "records.jsonl.gz", "wt") as f:
        for arm in ("baseline", "tuned"):
            for v in VARIANTS:

                def one(task):
                    messages = req[task, arm, v]
                    g = asdict(owner.for_condition_task(arm, task).generate(messages, "reviewer", 512))
                    return dict(task=task, arm=arm, variant=v, messages=messages, generation=g, **flags(g))

                for row in pool.map(one, sorted(t for t, a, w in req if a == arm and w == v)):
                    print(json.dumps(row, ensure_ascii=False), file=f)
    with gzip.open(out / "records.jsonl.gz") as f:
        return summarize(map(json.loads, f))
