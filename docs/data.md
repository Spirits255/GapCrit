# Data and evaluation conventions

## What is included

The [run index](../config/experiments.csv) contains one row per evaluated configuration. There are 34 groups on HumanEval+, 34 on MBPP+, 28 on APPS500 and 14 on the APPS development set. Each group has five draws per task. The 36 distinct [training records](../data/fits/) include the parent models used by multi-stage methods.

| Directory or file | Contents |
| --- | --- |
| [config/](../config/) | Experiment matrix, original weight identifiers and archive checksums |
| [data/benchmarks/](../data/benchmarks/) | Sampling metadata and selected task identifiers |
| [data/collection/](../data/collection/) | Adaptation split, retained labels, collection counts and development decisions |
| [data/evidence/](../data/evidence/) | Compressed JSON Lines for task fingerprints, draft checks, branch outcomes, token lengths and reminder diagnostics |
| [data/decisions/](../data/decisions/) | One compressed CSV per evaluation group, with 170,890 rows overall |
| [data/costs/](../data/costs/) | Baseline usage records and GRPO token lengths |
| [results/](../results/) | Reference CSVs for setup, RQ1–4 and appendix analyses |
| [tests/reference.csv](../tests/reference.csv) | Separately exported counts and strict scores used for cross-checking |

The [checksums](../SHA256SUMS) cover the released data, results, configuration and reference CSV. Historical `source_sha256` and `state_sha256` values identify source records before projection or path cleanup. Use the [archive manifest](../config/assets.json) to check distributed bytes. Local paths in diagnostic messages were replaced with neutral paths. Request and collection fingerprints were updated where their input text changed. Replaying these records preserves the saved decisions.

Paths starting with `artifacts/` in the run index refer to optional archives. `gapcrit-inputs.zip` provides 77 files, including 27 training-data directories and one shared initial-program file per dataset and backbone. `gapcrit-traces.zip` provides 110 compressed JSON Lines files with model generations and recorded tests. See [installation instructions](reproduction.md). The archives contain third-party benchmark material and model-generated code. Check the [third-party notices](../THIRD_PARTY.md) before redistribution.

## Splits and pairing

[Sampling](../scripts/splits.py) starts from 5,000 APPS training metadata records. Of these, 3,560 meet the eligibility and verification criteria. The adaptation subset has 875 training and 125 development tasks. APPS500 is drawn from the separate 5,000-task test split with 100 introductory, 300 interview and 100 competition tasks. The offline collection uses four initial candidates per adaptation task. Evaluation uses five draws per task.

In the decision CSVs, `task` and `draw` identify a sample. The SHA-256 fingerprint `draft`, initial visible failure flag `visible` and strict initial outcome `initial` must agree across paired conditions. Pairing is checked separately by dataset and backbone.

- `round1` records strict success after at most one coder revision. `before` records success before terminal reviewer submission. `full` records strict success under the entire protocol. Stage-specific columns exist only for the corresponding analyses.
- `base` is the final visible check. `rounds` counts coder revisions. `invalid` and `capped` describe the first review. Suffixes `_calls`, `_input_tokens` and `_output_tokens` count cumulative use through that stage.
- HumanEval+ and MBPP+ require both the base and enhanced tests. APPS500 uses the full official tests for strict scores. Four APPS500 tasks lack visible examples and receive only a visible syntax check.

## Estimators

With c successes among five draws, pass@k equals 1 − C(5 − c, k) / C(5, k). The [analysis](../analysis/metrics.py) averages over tasks first, then reports training-seed means and sample standard deviations where applicable. Scores are percentages and differences are percentage points. Use the [method lookup](../EXPERIMENTS.md) to translate between search and paper identifiers.

Paired bootstrap intervals resample tasks together with all five draws. RQ1 and equal-weight comparisons use 10,000 resamples. Reminder, baseline and budget analyses use 20,000. Development confirmation uses 10,000. Conditional recovery rates recompute the denominator within each sample.

## Historical limitations

- **CTRL-GRPO.** Its completed two-stage run uses the original CTRL-SFT parent, recorded as `ctrl-grpo-parent`. The separately reported CTRL-SFT result comes from a later fit. Each cost includes the parent actually used.
- **Baseline inputs.** An audit found different execution error types between the historical candidates and training inputs in 6 of 874 RCO groups and 1 of 67 Steer-DPO pairs. The APPS training IDs are 0736, 1073, 1265, 2343, 2376 and 2560. Steer-DPO involves 0736 and uses historical preferences with the later Steer-SFT initialization. The archive preserves the reported inputs and results. The effect on scores is unknown.
- **Cost estimates.** Two CFT-inspired retries lack separate usage data, so the reported API token count is a lower bound. Training durations are recorded times. Conditional grading and skipped-grading costs are replay estimates. Collection ran all four branches.
- **Verification.** Replay uses saved test outcomes. MBPPPlus/392 and MBPPPlus/599 remain in the benchmark despite reference-execution limitations. Where needed, intermediate APPS500 checks were recovered from the original audit records. Fresh execution can differ.
