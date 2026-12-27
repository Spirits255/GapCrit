# GapCrit

**Capability-Gap Routing and Execution-Grounded Utility Weighting for Offline Code Critic Training**

[中文说明](README.zh-CN.md) · [Experiment index](EXPERIMENTS.md) · [Reproduction guide](docs/reproduction.md) · [Data guide](docs/data.md) · [Prompts](docs/prompts.md)

GapCrit trains a code reviewer to give feedback that a fixed coder can use. During data collection, a local reviewer first tries to help the coder repair a failing draft. Difficult cases go to a teacher. Execution outcomes from different feedback conditions determine how much weight each example receives during training.

This repository contains the implementation and reported results, including ablations, six training baselines, development runs, and transfer to DeepSeek-Coder. The [run index](config/experiments.csv) links 110 evaluation groups to their inputs, training records, decisions, and scores.

## Full experiment rerun on GPU

The CPU command below is an audit of the archived results. It checks that the checked-in tables are consistent with the saved records. It does not train models or make fresh evaluation calls.

To rerun the training and evaluation matrix, you need Linux with CUDA, separate training and inference environments, local Qwen2.5-Coder-7B-Instruct and DeepSeek-Coder-6.7B-Instruct snapshots, and the separately distributed `gapcrit-inputs.zip` archive. The inference loader requires at least 24,000 MiB of free GPU memory. Follow the pinned setup and safety instructions in the [full reproduction guide](docs/reproduction.md) before running model-generated code.

After downloading the input archive separately and following the guide to install it and configure the model paths and Python interpreters, inspect and run the full matrix:

```bash
python3 -B scripts/assets.py install /path/to/gapcrit-inputs.zip
python3 -B scripts/matrix.py plan --work work/full
python3 -B scripts/matrix.py run --work work/full \
  --train-python "$TRAIN_PYTHON" --inference-python "$INFERENCE_PYTHON"
```

This schedules 36 fits, a 44-case DeepSeek prompt pilot, and 110 evaluation groups. It retrains and reevaluates from the frozen historical inputs. It does not recollect the original training data. Model snapshots and the input archive are not stored in this repository. The [asset manifest](config/assets.json) records archive sizes and checksums.

## Audit archived result tables on CPU

This audit checks the published tables against the compact records and an independent reference export. It is useful for checking result-file integrity and analysis code, but it is not a rerun of the GPU experiments. From the repository root, with Python 3.11 and a fresh virtual environment, run

```bash
python3 -m pip install -r requirements.txt
python3 -B reproduce.py --check
```

The check verifies the recorded data and splits, rebuilds 42 CSV tables in a temporary directory, and compares them with [results/](results/). It also checks 390 counts and strict scores against a [separate reference export](tests/reference.csv). It works offline after installation, requires no model weights or API credentials, and never executes generated solutions. Keep Python assertions enabled.

To save fresh tables under `work/results/`, run `python3 -B reproduce.py`. To inspect the training and evaluation commands without running them, use `python3 -B scripts/matrix.py plan`.

## Main results

Strict pass@k in percent, with five sampled trajectories per task. GapCrit scores are means over three training seeds. The untuned reviewer uses the same initial programs and repair protocol.

| Benchmark | Tasks | Untuned pass@1 | GapCrit pass@1 | Untuned pass@5 | GapCrit pass@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HumanEval+ | 164 | 85.73 | 87.36 | 91.46 | 92.48 |
| MBPP+ | 378 | 74.71 | 75.57 | 80.16 | 80.69 |
| APPS500 | 500 | 22.44 | 23.68 | 34.80 | 36.87 |

See [all k values and paired intervals](results/rq1/main.csv), [per-run scores](results/scores.csv), [ablations](results/rq2/seed0.csv), [baseline comparisons](results/rq3/comparison.csv), [resource use](results/rq3/offline.csv), and [first-repair results](results/rq4/comparison.csv). The [data guide](docs/data.md) explains the historical baseline inputs, verifier limitations, and cost estimates.

## From records to fresh experiments

| Goal | Required files | Start here |
| --- | --- | --- |
| Audit the results or inspect paired decisions | Repository only | [Analysis](analysis/) and [per-draw decisions](data/decisions/) |
| Regenerate training samples and token counts | `gapcrit-inputs.zip` | [Supervision](analysis/supervision.py) and [evidence](analysis/evidence.py) |
| Replay all 170,890 saved trajectories | Both optional archives | [Replay code](analysis/traces.py) |
| Train and evaluate with fresh model calls | Inputs archive, local model snapshots and GPU environments | [Reproduction guide](docs/reproduction.md) and [experiment runner](scripts/experiment.py) |

The text archives are distributed separately when available. The [manifest](config/assets.json) records their filenames and checksums. No archive download is triggered by the code. Fresh evaluation and collection execute generated Python. Use an isolated execution environment and review the [safety and setup instructions](docs/reproduction.md) first.

## Citation and license

The [citation metadata](CITATION.cff) uses the anonymous author entry from the manuscript. The license for the original implementation is pending. See [third-party notices](THIRD_PARTY.md) for external code and data. For verification and contribution guidelines, see [CONTRIBUTING.md](CONTRIBUTING.md).
