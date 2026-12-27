"""Stratified APPS adaptation split, Appendix B.1."""
from typing import Dict, Any, Sequence, List, Mapping
from collections import defaultdict
import hashlib
import json
from pathlib import Path

PARTITIONS = ("adaptation_train", "adaptation_dev", "internal_validation", "internal_test")


def _category(record: Mapping[str, Any]) -> str:
    return "plus" if record.get("has_plus_tests") is True else "base_only"


def _stratum_key(record: Mapping[str, Any]) -> str:
    return "%s|%s" % (str(record.get("stratum", "unknown")), _category(record))


def _rank(seed: int, namespace: str, task_id: str) -> str:
    value = "paper-main-v2:%d:%s:%s" % (seed, namespace, task_id)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _target_sizes(total: int) -> Dict[str, int]:
    if total < 4:
        raise ValueError("need at least four canonical APPS training tasks")
    train = total * 70 // 100
    dev = total * 10 // 100
    validation = total * 10 // 100
    return {
        "adaptation_train": train,
        "adaptation_dev": dev,
        "internal_validation": validation,
        "internal_test": total - train - dev - validation,
    }


def _stratified_partition(
    records: Sequence[Mapping[str, Any]], targets: Mapping[str, int], seed: int
) -> Dict[str, List[str]]:
    total = len(records)
    if sum(targets.values()) != total:
        raise ValueError("partition targets must cover the input exactly")
    groups: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        groups[_stratum_key(record)].append(record)

    allocations: Dict[str, Dict[str, int]] = {}
    for key, grouped in sorted(groups.items()):
        raw = {partition: len(grouped) * targets[partition] / total for partition in PARTITIONS}
        allocation = {partition: int(raw[partition]) for partition in PARTITIONS}
        remaining = len(grouped) - sum(allocation.values())
        for partition in sorted(PARTITIONS, key=lambda item: (-(raw[item] - allocation[item]), item),)[
            :remaining
        ]:
            allocation[partition] += 1
        allocations[key] = allocation

    actual = {
        partition: sum(values[partition] for values in allocations.values()) for partition in PARTITIONS
    }
    # Largest remainder preserves strata first; deterministic transfers make the
    # global 70/10/10/10 targets exact without changing any stratum size.
    while actual != dict(targets):
        deficit = next(partition for partition in PARTITIONS if actual[partition] < targets[partition])
        surplus = next(partition for partition in PARTITIONS if actual[partition] > targets[partition])
        source_key = next(key for key in sorted(allocations) if allocations[key][surplus] > 0)
        allocations[source_key][surplus] -= 1
        allocations[source_key][deficit] += 1
        actual[surplus] -= 1
        actual[deficit] += 1

    result = {partition: [] for partition in PARTITIONS}
    for key, grouped in sorted(groups.items()):
        ordered = sorted(grouped, key=lambda record: _rank(seed, "full:%s" % key, str(record["task_id"])),)
        offset = 0
        for partition in PARTITIONS:
            size = allocations[key][partition]
            result[partition].extend(str(record["task_id"]) for record in ordered[offset : offset + size])
            offset += size
    for partition in PARTITIONS:
        result[partition].sort()
    return result


def _select(task_ids, records, count, seed, namespace):
    groups = defaultdict(list)
    for task_id in task_ids:
        groups[_stratum_key(records[task_id])].append(task_id)
    quotas = {key: len(ids) * count // len(task_ids) for key, ids in groups.items()}
    remaining = count - sum(quotas.values())
    order = sorted(groups, key=lambda key: (-(len(groups[key]) * count % len(task_ids)), key))
    for key in order[:remaining]:
        quotas[key] += 1
    return sorted(
        task_id
        for key, ids in groups.items()
        for task_id in sorted(ids, key=lambda item: _rank(seed, namespace + ":" + key, item))[: quotas[key]]
    )


def draws(bank, seed=0):
    pool = [r for r in bank if r["training_eligible"] and r["canonical_verified"]]
    records = {r["task_id"]: r for r in pool}
    assert len(records) == len(pool) == 3560
    parts = _stratified_partition(pool, _target_sizes(len(pool)), seed)
    return {
        name: _select(parts["adaptation_" + name], records, size, seed, "adaptation_" + name)
        for name, size in (("train", 875), ("dev", 125))
    }


def verify():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from magents_paircoder.apps_easyhard500 import select_ids

    data = Path(__file__).resolve().parents[1] / "data"
    split = draws(json.loads((data / "benchmarks/strata.json").read_bytes()))
    ref = json.loads((data / "collection/adaptation_split.json").read_bytes())
    for k, v in split.items():
        assert sorted(ref[k]) == v
    test = json.loads((data / "benchmarks/test_strata.json").read_bytes())
    panel = json.loads((data / "benchmarks/panel.json").read_bytes())
    assert len(test) == 5000
    assert panel["task_ids"] == ["APPS/test/" + i for i in select_ids(test)]
    print("Verified the 875/125 adaptation split and APPS500 membership")


if __name__ == "__main__":
    verify()
