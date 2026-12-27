"""Replay APPS routing, branch grading, supervision and the offline resource ledger."""
from collections import Counter, defaultdict
import json
from statistics import mean


from sources import BASELINES, DATA, DROPS, SETS, TIERS
from metrics import save
from evidence import lines
from magents_paircoder.native_edp_k4 import classify_edp
from magents_paircoder.native_edp_weights import normalized_weights

COL = DATA / "collection"
FIT = DATA / "fits"
ORDER = ["edp", "control", "ed", "e"]
LABELS = ["T1", "T2a", "T2b", "T3"]
COST = [
    "local_calls",
    "local_input",
    "local_output",
    "checks",
    "api_calls",
    "api_input",
    "api_output",
    "api_total",
    "missing_usage",
]


def read(path):
    return json.loads(path.read_bytes())


def evidence(name):
    return lines(DATA / "evidence" / (name + ".jsonl.gz"))


def inputs(out, training):
    split = read(COL / "adaptation_split.json")
    bank, test = {}, []
    for t in evidence("apps"):
        if t["split"] == "test":
            test.append(t)
        else:
            bank[t["task_id"]] = t
    assert len(test) == 500 and len(bank) == 1000
    assert set(bank) == set(split["train"] + split["dev"])
    assert not {t["statement_hash"] for t in test} & {t["statement_hash"] for t in bank.values()}
    assert not set(bank) & {t["task_id"] for t in test}
    info = []
    for key, rows in [("adaptation", list(bank.values())), ("apps500", test)]:
        info.append(
            dict(
                dataset=key,
                tasks=len(rows),
                stdio=sum(t["evaluation_mode"] == "apps_stdio" for t in rows),
                functions=sum(t["evaluation_mode"] == "apps_json" for t in rows),
                without_visible=sum(not t["visible"] for t in rows),
                official_cases=sum(t["extra"] for t in rows) if key == "apps500" else "",
                no_reference=sum(not t["reference"] for t in rows),
            )
        )
    save(out, "setup/datasets.csv", info)
    initial = defaultdict(Counter)
    passed = {}
    rows = list(evidence("initials"))
    # Count each prompt up to and including the first visible pass, in seed order.
    by_task = defaultdict(dict)
    for r in rows:
        by_task[r["task_id"]][r["seed"]] = r["passed"]
    assert len(rows) == 4000 and set(by_task) == set(bank)
    selected = {}
    for k, scores in by_task.items():
        assert set(scores) == set(range(4))
        stop = next((i for i in range(4) if scores[i]), 3)
        selected[k] = list(range(stop + 1))
    for r in rows:
        key = r["task_id"]
        assert key in split[r["split"]]
        scopes = ["pool4000"]
        if r["seed"] in selected[key]:
            scopes.append("gap_init")
        if r["seed"] == 0:
            scopes.append("first1000")
            if r["split"] == "train":
                scopes.append("first875")
                passed[key] = r["passed"]
        for scope in scopes:
            initial[scope].update(
                local_calls=1,
                checks=1,
                local_input=r["input_tokens"],
                local_output=r["output_tokens"],
                generation_h=r["generation_ms"] / 3600000,
                check_h=r["check_ms"] / 3600000,
            )
    save(out, "rq3/initial.csv", [dict(scope=k, **v) for k, v in initial.items()])
    rows = [dict(method="source", n=len(passed), passed=sum(passed.values()))]
    for m in ["ctrl-sft", "steer-sft", "cft", "rco", "steer-dpo"]:
        ids = [t["task_id"] for t in training[m]]
        rows.append(dict(method=m, n=len(ids), passed=sum(passed[i] for i in ids)))
    save(out, "setup/initial_pass.csv", rows)
    return bank, selected, initial


def grade(state):
    # Conditional order from Appendix D.2. Always replay four draws of each requested branch.
    r = state
    b = r["branches"]
    wins = {k: sum(t["ok"] for t in b[k]) for k in ORDER}
    assert all([t["seed"] for t in b[k]] == list(range(4)) for k in ORDER)
    assert classify_edp({k: bool(v) for k, v in wins.items()})[0] == r["label"]
    if not wins["edp"]:
        depth, tier = 1, "T3"
    elif wins["control"]:
        depth, tier = 2, "T3"
    elif wins["ed"]:
        depth, tier = 3, "T2a"
    else:
        depth, tier = 4, "T2a" if wins["e"] else "T1"
    assert r["label"] == TIERS[LABELS.index(tier)]
    return wins, depth, tier


def collection(out, bank, selected, training):
    data = {}
    grading = defaultdict(Counter)
    statuses = defaultdict(Counter)
    local, teacher = Counter(), Counter()
    details, examples = [], []
    lengths = []
    for r in evidence("routing"):
        split, task = r["split"], r["task_id"]
        assert task not in data and r["attempted_seeds"] == selected[task]
        data[task] = r
        statuses[split][r["status"]] += 1
        if r["status"] in ("teacher_completed", "invalid_teacher"):
            statuses[split]["local_revisions"] += r["repair_rounds"]
        for usage in r["teacher"]:
            teacher.update(usage)
        local.update(r["local"])
        if not r.get("branches"):
            continue
        wins, depth, tier = grade(r)
        details.append(
            dict(
                split=split,
                task=task,
                tier=tier,
                **wins,
                conditional_repairs=4 * depth,
                extra_tests=bank[task]["extra"],
            )
        )
        if task.split("/")[-1] in ("1477", "1321"):
            examples.append(details[-1])
        if split == "train":
            for i in range(4):
                lengths.append([r["branches"][k][i]["input_tokens"] for k in ("edp", "control")])
        for mode, count in (("full", 4), ("conditional", depth)):
            c = grading[split, mode]
            codes = set()
            for branch in ORDER[:count]:
                for row in r["branches"][branch]:
                    codes.add(row["code_hash"])
                    c.update(
                        local_calls=1, local_input=row["input_tokens"], local_output=row["output_tokens"]
                    )
                    c[branch] += 1
            c["checks"] += len(codes)
    assert set(data) == set(bank)
    tier3 = Counter(
        "edp_and_control"
        if r["edp"] and r["control"]
        else "shorter_only"
        if r["ed"] or r["e"]
        else "all_failed"
        for r in details
        if r["split"] == "train" and r["tier"] == "T3"
    )
    save(out, "setup/tier3.csv", [dict(pattern=k, train=n) for k, n in sorted(tier3.items())])
    save(out, "setup/examples.csv", examples)
    save(out, "setup/branches.csv", details)
    rows = []
    for split in ("train", "dev"):
        counts = statuses[split]
        labels = Counter(s.get("label") for s in data.values() if s["split"] == split)
        rows.append(
            dict(
                split=split,
                source=sum(s["split"] == split for s in data.values()),
                screened=counts["initial_pass_skip"],
                local=counts["local_rescued"],
                sent=counts["teacher_completed"] + counts["invalid_teacher"],
                failed_revision=counts["local_revisions"],
                invalid=counts["invalid_teacher"],
                teacher=counts["teacher_completed"],
                retained=sum(labels[k] for k in TIERS),
                **{l: labels[k] for k, l in zip(TIERS, LABELS)},
            )
        )
    save(
        out,
        "setup/collection.csv",
        rows + [dict(split="total", **{k: sum(r[k] for r in rows) for k in rows[0] if k != "split"})],
    )
    for mode in ("full", "conditional"):
        grading["both", mode] = grading["train", mode] + grading["dev", mode]
    save(
        out,
        "rq3/grading.csv",
        [
            dict(split=part, mode=mode, **{k: v[k] for k in ORDER + COST[:4]})
            for (part, mode), v in grading.items()
        ],
    )
    audits = read(COL / "EDP_train.json")
    diagnostics = []
    for label in ("teacher", "local"):
        records = [
            (a, t) for a, t in zip(audits, training["W0"]) if (a["label"] == TIERS[2]) == (label == "local")
        ]
        diagnostics.append(
            dict(
                source=label,
                n=len(records),
                extra_tests=sum(bool(bank[a["task_id"]]["extra"]) for a, t in records),
                over512=sum(t["target_length"] > 512 for a, t in records),
                han=sum(t["han"] for a, t in records),
                edp_input=mean(x for x, y in lengths) if label == "teacher" else "",
                ctrl_input=mean(y for x, y in lengths) if label == "teacher" else "",
                longer=sum(x > y for x, y in lengths) if label == "teacher" else "",
            )
        )
    save(out, "setup/diagnostics.csv", diagnostics)
    return local, teacher, grading


def variants(out, training):
    rows = []
    audit = read(COL / "EDP_train.json")
    weights = normalized_weights(
        Counter(a["label"] for a in audit), read(DATA.parent / "config/weights.json")["W6"]
    )
    assert len(training["W0"]) == len(audit)
    for row, a in zip(training["W0"], audit):
        assert row["weight"] == weights[a["label"]]
    for m, tier in zip(["W0"] + DROPS, [None] + TIERS):
        retained = [t for t, a in zip(training["W0"], audit) if a["label"] != tier]
        fit = read(FIT / (("W0-seed0" if m == "W0" else m) + ".json"))
        assert len(retained) == fit["stats"]["train"]["examples"]
        rows.append(
            dict(
                method=m,
                records=len(retained),
                weight_share=100 * sum(x["weight"] for x in retained) / 170,
                updates=2368,
                passes=2368 / len(retained),
            )
        )
    save(out, "rq2/exposure.csv", rows)
    variants = []
    for name in ("ED", "DP"):
        counts = {split: len(read(COL / f"{name}_{split}.json")) for split in ("train", "dev")}
        variants.append(dict(native=name, updates=counts["train"] * 8, **counts))
    save(out, "appendix/native_collection.csv", variants)
    summary = defaultdict(Counter)
    for r in evidence("reminders"):
        summary[r["arm"] + "_" + r["variant"]].update(
            n=1, valid=int(r["valid"]), cap=int(r["cap"]), echo=int(r["echo"])
        )
    assert summary == read(COL / "deepseek_dev.json")
    save(out, "appendix/reminder_selection.csv", [dict(arm=k, **v) for k, v in sorted(summary.items())])


def run(out):
    from experiment import FITS

    training = defaultdict(list)
    for record in evidence("training"):
        training[record["method"]].append(record)

    save(
        out,
        "setup/benchmarks.csv",
        [
            dict(
                dataset=ds,
                tasks=SETS[ds],
                visible="public examples" if ds == "apps500" else "Base",
                strict="all official" if ds == "apps500" else "Base + EvalPlus",
            )
            for ds in ("humaneval", "mbppplus", "apps500")
        ],
    )
    save(
        out,
        "setup/training_runs.csv",
        [
            dict(
                fit=name,
                dataset=m["dataset"],
                parent=m.get("parent", ""),
                records=m["stats"]["train"]["examples"]
                if "stats" in m
                else m.get("train_examples", m["global_step"] // 8),
                epochs=m["config"].get("epochs", m["config"].get("num_train_epochs", 8)),
                accumulation=m["config"].get(
                    "accumulation", m["config"].get("gradient_accumulation_steps", 1)
                ),
                lr=m["config"].get("lr", m["config"].get("learning_rate")),
                steps=m["global_step"],
                status=m["status"],
                details="data/fits/" + name + ".json",
                sha256=m["source_sha256"],
            )
            for name, m in FITS.items()
        ],
    )
    bank, selected, initial = inputs(out, training)
    local, teacher, grading = collection(out, bank, selected, training)
    variants(out, training)
    ledger(out, training, initial, local, teacher, grading)


def training_costs(training):
    stages = {}
    for name in [
        "GapCrit",
        "ctrl-sft",
        "ctrl-grpo-parent",
        "ctrl-grpo",
        "steer-sft",
        "steer-dpo",
        "cft",
        "rco",
    ]:
        m = read(FIT / (("W0-seed0" if name == "GapCrit" else name) + ".json"))
        assert m["global_step"] == m["expected_steps"] and m["status"] == "completed"
        if name == "ctrl-grpo":
            lengths = read(DATA / "costs/grpo_token_lengths.json")
            assert len(lengths) == 14000
            seconds = sum(m["active_sessions_seconds"])
        else:
            lengths = []
            for row in training[m["dataset"]]:
                lengths.extend((row["prompt"], count) for count in row["targets"])
            if "target_tokens" in m:
                assert sum(y for x, y in lengths) == m["target_tokens"]
            lengths *= int(m.get("epoch", 8))
            seconds = m["timings"]["total"] if "timings" in m else m["duration_seconds"]
        cost = Counter(
            prompt=sum(x for x, y in lengths),
            target=sum(y for x, y in lengths),
            pairs=len(lengths),
            updates=m["global_step"],
            fit_h=seconds / 3600,
        )
        if "observed" in m:
            assert all(m["observed"][k] == cost[k] for k in ("prompt", "target"))
        if "parent" in m:
            cost.update(stages[m["parent"]])
        cost["sequence"] = cost["prompt"] + cost["target"]
        stages[name] = cost
    return stages


def ledger(out, training, initial, local, teacher, grading):
    stages = training_costs(training)
    costs = defaultdict(Counter)
    for item in lines(DATA / "costs/baselines.jsonl.gz"):
        method = item["method"]
        costs[method].update(item["counts"])
        if method == "ctrl-sft" and item["record"] not in ("retired", "incremental"):
            costs["ctrl-grpo"].update(item["counts"])
    costs["steer-dpo"].update(costs["steer-sft"])
    for m in BASELINES:
        costs[m].update(initial["first875" if m == "rco" else "first1000"])
    gap = initial["gap_init"] + local + teacher
    costs["GapCrit"] = gap + grading["both", "full"]
    save(
        out,
        "rq3/variants.csv",
        [
            dict(mode=mode, **{k: (gap + extra)[k] for k in COST[:4]})
            for mode, extra in (
                ("full", grading["both", "full"]),
                ("conditional", grading["both", "conditional"]),
                ("skip_projection", Counter()),
            )
        ],
    )
    rows = []
    for name in ["ctrl-sft", "ctrl-grpo", "steer-sft", "steer-dpo", "cft", "rco", "GapCrit"]:
        c = costs[name]
        n = initial["gap_init"]["local_calls"] if name == "GapCrit" else (875 if name == "rco" else 1000)
        assert c["api_total"] == c["api_input"] + c["api_output"]
        rows.append(
            dict(
                name=name,
                **{k: c[k] for k in COST},
                initials=n,
                post_initial_calls=c["local_calls"] - n,
                updates=stages[name]["updates"],
                recorded_fit_hours=stages[name]["fit_h"],
                token_saving_pct=100 * (1 - stages["GapCrit"]["sequence"] / stages[name]["sequence"]),
            )
        )
    save(out, "rq3/offline.csv", rows)
    save(out, "rq3/training.csv", [dict(method=r["name"], **dict(stages[r["name"]])) for r in rows])
    save(
        out,
        "rq3/teacher.csv",
        [
            dict(
                **{
                    k: teacher[k]
                    for k in (
                        "api_calls",
                        "api_cached",
                        "api_input",
                        "api_output",
                        "api_total",
                        "missing_usage",
                    )
                },
                uncached=teacher["api_input"] - teacher["api_cached"],
                retries=teacher["api_calls"] - 345,
                collection_hours=read(COL / "EDP.json")["elapsed_seconds"] / 3600,
            )
        ],
    )
