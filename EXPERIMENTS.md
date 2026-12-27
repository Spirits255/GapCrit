# Experiment index

Use the printed table numbers below, or filter the [run index](config/experiments.csv) by dataset and method. The [runner](scripts/experiment.py) trains and evaluates models on GPU. The [replay module](analysis/traces.py) derives decisions from archived model calls and tests. The [CPU audit](reproduce.py) checks and reconstructs tables from compact records. It verifies archived results and does not rerun the GPU experiments.

Table 1 is a literature survey. Tables 2–7 describe the protocol and data. The index links these definitions to the implementation and observations that use them. The remaining tables cover the reported results and appendix.

## Main text

| Table | Topic | Implementation | Records and results |
| --- | --- | --- | --- |
| 2 | Evidence (E), diagnosis (D), plan (P) and the generic control | [Feedback conditions](src/magents_paircoder/native_edp_k4.py) | [Success counts per branch](results/setup/branches.csv) |
| 3 | Four supervision tiers | [Classification](src/magents_paircoder/native_edp_k4.py), [grading](analysis/offline.py) | [Tier counts](results/setup/collection.csv), [labels](data/collection/EDP_train.json), [tier 3 detail](results/setup/tier3.csv) |
| 4 | Test sets and strict verification | [Sampling](scripts/splits.py), [HumanEval+](src/magents_paircoder/humaneval_review.py), [MBPP+](src/magents_paircoder/external_review.py), [APPS500](src/magents_paircoder/apps_easyhard500.py) | [Benchmarks](results/setup/benchmarks.csv), [APPS composition](results/setup/datasets.csv) |
| 5 | Screening, local repairs, teacher routing and retention | [Collection](scripts/collect_native_edp_k4.py), [accounting](analysis/offline.py) | [Routing](data/evidence/routing.jsonl.gz), [counts](results/setup/collection.csv), [diagnostics](results/setup/diagnostics.csv) |
| 6 | Six comparison methods | [Collection](src/magents_paircoder/ct_baselines/collection.py), [objectives](src/magents_paircoder/ct_baselines/training.py), [GRPO](src/magents_paircoder/ct_baselines/rollouts.py) | [Training runs](results/setup/training_runs.csv), [initial passes](results/setup/initial_pass.csv) |
| 7 | Training seeds and shared drafts | [Groups](analysis/sources.py), [pairing](analysis/metrics.py) | [Run index](config/experiments.csv), [draft fingerprints](data/decisions/) |
| 8 | RQ1, full protocol | [Main scores](analysis/metrics.py) | [Means and intervals, k = 1 and 5](results/rq1/main.csv), [individual runs](results/scores.csv) |
| 9 | RQ2a, utility, equal and shuffled weights | [Weights](src/magents_paircoder/native_edp_weights.py), [supervision](analysis/supervision.py) | [Seed means](results/rq2/weights_mean.csv), [seed 0](results/rq2/seed0.csv), [equal-weight intervals](results/rq2/equal_intervals.csv) |
| 10 | RQ2b, local anchors and format reminders | [Reminder](scripts/reminder.py), [anchor analysis](analysis/metrics.py) | [Format and scores](results/rq2/format.csv), [intervals](results/rq2/format_intervals.csv), [common parsed subset](results/rq2/parsed.csv) |
| 11 | RQ3, trained baselines under the full protocol | [Comparisons](analysis/metrics.py) | [Strict scores](results/rq3/comparison.csv), [paired differences](results/rq3/paired.csv) |
| 12 | RQ3, offline resource use | [Cost accounting](analysis/offline.py) | [Total](results/rq3/offline.csv), [training](results/rq3/training.csv), [teacher calls](results/rq3/teacher.csv), [grading](results/rq3/grading.csv), [estimates](results/rq3/variants.csv) |
| 13 | RQ4, first-repair recovery | [Stage selection](analysis/traces.py), [conditional rates](analysis/metrics.py) | [Detected errors and common parsed subset](results/rq4/recovery.csv) |
| 14 | RQ4, at most one coder revision | [Comparisons](analysis/metrics.py) | [Strict scores](results/rq4/comparison.csv), [intervals](results/rq4/paired.csv), [Steer-SFT on APPS500](results/rq4/steer.csv) |

## Appendix

| Table | Topic | Implementation | Records and results |
| --- | --- | --- | --- |
| 15 | APPS training task 1321 | [Branch grading](analysis/offline.py) | [Example](results/setup/examples.csv), [training row 103](data/collection/EDP_train.json) |
| 16 | pass@1 and pass@5 by training seed | [Evaluation](analysis/metrics.py) | [Scores](results/scores.csv) for W0, W0-seed1 and W0-seed2 |
| 17 | pass@2 through pass@4 | [Estimator](analysis/metrics.py) | [Intermediate budgets](results/rq1/main.csv) |
| 18 | APPS500 by difficulty | [Stratification](analysis/metrics.py) | [Difficulty groups](results/rq1/difficulty.csv) |
| 19 | Paired baseline intervals | [Comparisons](analysis/metrics.py) | [Full protocol](results/rq3/paired.csv) |
| 20 | Local anchors and opportunities to revise | [Ablations](analysis/metrics.py) | [Revision subsets](results/rq2/opportunities.csv) |
| 21 | Wins, losses and changes before terminal submission | [Main scores](analysis/metrics.py) | [Recovery by seed](results/rq1/recovery.csv) |
| 22 | RQ2b–c, tier removal, matched fields and auxiliary prediction | [Supervision](analysis/supervision.py), [field controller](src/magents_paircoder/native_edp_matched_fields_online.py), [prediction controller](src/magents_paircoder/native_edp_output_online.py) | [Seed 0 differences](results/rq2/seed0.csv) |
| 23 | Exposure at a fixed number of updates | [Variants](analysis/offline.py) | [Counts, weights and effective epochs](results/rq2/exposure.csv) |
| 24 | Independently collected ED and DP | [Collection](scripts/collect_native_feedback_k4.py), [protocol](src/magents_paircoder/native_feedback_k4.py) | [Collection and updates](results/appendix/native_collection.csv), [scores](results/appendix/native.csv) |
| 25 | APPS development weight sensitivity | [Development analysis](analysis/metrics.py), [selection rule](src/magents_paircoder/native_edp_weights.py) | [14 evaluations](results/appendix/dev125.csv), [confirmation](results/appendix/dev_selection.csv), [decision record](data/collection/dev_selection.json) |
| 26 | Quantization, training configuration and volume | [Training](scripts/experiment.py), [masking](src/magents_paircoder/encoding.py), [weighted loss](src/magents_paircoder/weighted_sft.py) | [Main fit](data/fits/W0-seed0.json), [training runs](results/setup/training_runs.csv) |
| 27 | Initial drafts, subsequent generation and training tokens | [Cost accounting](analysis/offline.py) | [Drafts](results/rq3/initial.csv), [generation](results/rq3/offline.csv), [training](results/rq3/training.csv) |
| 28 | Calls and tokens per trajectory | [Resource aggregation](analysis/metrics.py) | [Full protocol](results/rq3/online.csv), [stopping points](results/rq4/usage.csv) |
| 29 | Baseline training settings | [Configuration](src/magents_paircoder/ct_baselines/config.py), [training](scripts/experiment.py) | [Examples, learning rates and updates](results/setup/training_runs.csv) |
| 30 | DeepSeek transfer and shared format reminder | [44-case pilot](scripts/reminder.py), [evaluation](scripts/experiment.py) | [Pilot](results/appendix/reminder_selection.csv), [transfer](results/appendix/transfer.csv), [fit](data/fits/deepseek.json) |

## Figures

Figures 1–3 illustrate examples, routing and the controller. Figures 4–7 use the numeric outputs linked below. The links point to the analysis or implementation and underlying data.

| Figure | Topic | Implementation | Data |
| --- | --- | --- | --- |
| 1 | APPS 1477 and 1321 | [Grading](analysis/offline.py) | [Example branch counts](results/setup/examples.csv) |
| 2 | Offline routing and tiers | [Collection](src/magents_paircoder/native_edp_k4.py) | [Counts](results/setup/collection.csv) |
| 3 | Online repair protocol | [Controller](src/magents_paircoder/native_edp_k4_full_online.py), [terminal submission](src/magents_paircoder/submission.py) | [Prompts](docs/prompts.md), [decisions](data/decisions/) |
| 4 | Detected errors and strict recovery | [Main scores](analysis/metrics.py) | [Numerators and denominators](results/rq1/recovery.csv) |
| 5 | Tier, field, reminder and prediction ablations | [Ablations](analysis/metrics.py) | [Seed 0](results/rq2/seed0.csv), [format](results/rq2/format.csv) |
| 6 | Training tokens and strict scores | [Training costs](analysis/offline.py), [comparisons](analysis/metrics.py) | [Tokens](results/rq3/training.csv), [scores](results/rq3/comparison.csv) |
| 7 | Mean calls and scores at three stopping points | [Resources](analysis/metrics.py) | [Budget differences](results/rq4/budget.csv), [usage](results/rq4/usage.csv), [per-run scores](results/scores.csv) |

## Reading method identifiers

Test files use the paper names. The development records and [weight grid](config/weights.json) preserve the original search identifiers. The four weights follow the order T1, T2a, T2b and T3.

| Paper | Search or source | Meaning |
| --- | --- | --- |
| W0 | W6 | GapCrit, 1.50 / 1 / 1 / 0.50 |
| W1 | W0 | 1 / 1 / 1 / 0.25 |
| W2 | W9 | 1.50 / 1 / 1 / 0.25 |
| W3 | W4 | Equal weights |
| W4 | shuffled_W6 | W0 weights shuffled across training rows with seed 20261118 |
| output | W6 + output | Binary coder-support prediction appended to the target |
| no_strong, no_helpful, no_local, no_residual | T1, T2a, T2b, T3 | Remove the indicated tier and keep 2,368 updates |
| ep, ed, dp | Matched projections | Remove one field from the same EDP examples |
| native-ed, native-dp | Independent collections | Collect, grade and fit each schema separately |

The development confirmation rule retained search W0 (paper W1). Paper W0 denotes search W6. In per-run scores plain W0 is seed 0. The suffix `_rem` identifies the Qwen reminder condition and `DS-format` identifies the DeepSeek reminder. Empty cells mark metrics outside the reported scope. See the [data guide](docs/data.md) for pairing, estimators and stopping points.
