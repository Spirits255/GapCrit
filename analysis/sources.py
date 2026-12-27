"""Published evaluation groups. Test labels follow the paper, dev IDs follow the search grid."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
SETS = {"humaneval": 164, "mbppplus": 378, "apps500": 500, "dev125": 125}
BASELINES = ["cft", "rco", "ctrl-sft", "ctrl-grpo", "steer-sft", "steer-dpo"]
GAP = ["W0", "W0-seed1", "W0-seed2"]
DROPS = ["no_strong", "no_helpful", "no_local", "no_residual"]
FIELDS = ["ep", "ed", "dp"]
DEV = ["W0", "W1", "W2", "W3", "W4", "W6", "W7", "W8"]


def methods(ds):
    if ds not in SETS:
        raise ValueError(f"Unknown dataset {ds}")
    if ds == "dev125":
        for w in DEV:
            for seed in range(3 if w in ("W0", "W3", "W6") else 1):
                yield f"dev-{w}-seed{seed}"
        return
    yield from GAP
    yield "untuned"
    yield "W1-seed0"
    if ds != "apps500":
        yield from ["W1-seed1", "W1-seed2", "W2-seed0", "W2-seed1", "W2-seed2", "output"]
    yield from ["W3", "W4"]
    yield from DROPS
    yield from FIELDS
    if ds == "apps500":
        yield from ["W0_rem", "no_local_rem"]
    yield from BASELINES
    for arm in ("baseline", "tuned"):
        for family in ("native-ed", "native-dp", "DS"):
            yield f"{family}-{arm}"
        if ds != "apps500":
            yield f"DS-format-{arm}"


def backbone(name):
    return "deepseek" if name.startswith("DS-") else "qwen"


TIERS = ["strong_causal_v7", "helpful", "reviewer_rescued_strong", "neutral_failure"]
