# Reproducing GapCrit

Run all commands from the repository root on Linux. Python 3.11 is recommended for analysis. Use ordinary Python with assertions enabled. The compact audit needs only NumPy. The two optional archives contain text and code and are kept outside version control.

## 1. Audit the archived result tables on CPU

This verifies that the published CSV tables agree with the compact recorded observations and an independent reference export. It does not rerun model training or generate fresh evaluation samples. Use section 3 for the GPU training and evaluation rerun.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -B reproduce.py --check
python3 -B reproduce.py --output work/audit
```

The first run verifies [checksums](../SHA256SUMS), experiment membership, training dependencies, sample pairing, scores and offline statistics. The final line should read `Verified all 42 result tables`. The second writes CSV files to `work/audit/results/`. Without `--output`, the destination is `work/results/`. The [experiment index](../EXPERIMENTS.md) maps these filenames to the paper.

## 2. Verify text inputs and replay saved model responses

Obtain the optional archives from the maintainers if available. The distribution includes no automatic remote downloader. Use `list` to inspect the expected byte counts and SHA-256 digests. Replace the example paths with the files on your machine.

```bash
python3 -m pip install -r requirements/replay.txt
python3 -B scripts/assets.py list
python3 -B scripts/assets.py install /path/to/gapcrit-inputs.zip
python3 -B scripts/initials.py
python3 -B reproduce.py --check --verify-inputs
python3 -B reproduce.py --export-training
```

The installer verifies the ZIP and each file before installation under `artifacts/`. It refuses to overwrite different content. The inputs archive supplies the benchmark texts, APPS candidate pool, collection states, training files, frozen evaluation drafts and Qwen tokenizer. Verification replays 3,000 collection records across the EDP, ED and DP schemas, rebuilds the compact observations, checks the supervised examples against the archived text and recounts tokens. Export writes reconstructed GapCrit, ablation, native-format and transfer data to `work/training/`. Baseline fits use the archived baseline inputs directly.

For a full controller replay, add the second archive.

```bash
python3 -B scripts/assets.py install /path/to/gapcrit-traces.zip
python3 -B scripts/assets.py check inputs traces
python3 -B scripts/experiment.py check
python3 -B reproduce.py --check --verify-inputs --from-traces
```

The experiment check loads task sets, initializes verifiers, tests representative trajectories and checks training counts. Full replay uses four CPU workers. It reconstructs every controller decision with saved generations and verifier outcomes, compares all 110 decision files after decompression, then recomputes the result tables. Missing recorded outcomes stop replay. These checks make no API calls and do not execute generated solutions. Omit `--check` to retain regenerated decisions under `work/replay_decisions/`.

## 3. Rerun training and evaluation on GPU

**Execution safety.** Fresh evaluation, candidate generation, collection and GRPO can execute untrusted Python programs. Run them in a disposable, resource-limited environment. Isolate the verifier from external networks, credentials and personal files. The built-in timeouts and process limits alone do not provide a security boundary. Use only trusted model snapshots.

Install the inputs archive from step 2. Training and inference use separate Python environments because the archived Transformers and PyTorch versions differ. You also need a CUDA GPU and matching drivers. The inference loader checks for at least 24,000 MiB of free device memory. Actual peak usage depends on the model and batch.

```bash
python3 -m venv .venv-train
python3 -m venv .venv-inference
export TRAIN_PYTHON="$PWD/.venv-train/bin/python"
export INFERENCE_PYTHON="$PWD/.venv-inference/bin/python"
"$TRAIN_PYTHON" -m pip install -r requirements/train.txt
"$INFERENCE_PYTHON" -m pip install -r requirements/inference.txt
"$INFERENCE_PYTHON" -m pip install flash-attn==2.8.3 --no-build-isolation
```

Use a FlashAttention build compatible with the installed PyTorch and CUDA toolkit. Set these paths to local snapshots and the interpreter used for verification. The final path component of each model snapshot is its revision. Model weights and trained adapters are separate from the data archives.

```bash
export GAPCRIT_CPU_PYTHON=/path/to/verifier/bin/python
export GAPCRIT_QWEN=/path/to/Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242
export GAPCRIT_DEEPSEEK=/path/to/deepseek-coder-6.7b-instruct/snapshots/e5d64addd26a6a1db0f9b863abf6ee3141936807
```

To run the main method at training seed 0 and evaluate on HumanEval+, use

```bash
"$TRAIN_PYTHON" -B scripts/experiment.py --work work/example train W0-seed0
"$INFERENCE_PYTHON" -B scripts/experiment.py --work work/example evaluate humaneval W0
```

For the complete study, review the plan before running it.

```bash
python3 -B scripts/matrix.py plan --work work/study
python3 -B scripts/matrix.py run --work work/study \
  --train-python "$TRAIN_PYTHON" --inference-python "$INFERENCE_PYTHON"
```

The full plan schedules 36 fits in dependency order, the 44-case DeepSeek prompt pilot and 110 evaluations. This reruns training and evaluation using the frozen historical inputs and initial drafts from the inputs archive. It does not recollect the original training data. Completed stages have markers and are skipped on a subsequent run. Use a fresh working directory for a new run or after an incomplete stage. Keep the original directory if you need its logs.

Evaluation starts from the shared frozen draft and its recorded initial tests. Subsequent calls and tests are fresh. Untuned conditions disable the corresponding reviewer adapter. The runner writes fits, evaluations, decisions and evaluation tables under the selected working directory. The offline costs in the repository describe the historical runs. Sampling, hardware, software and model-service changes can alter new results.

## 4. Optional fresh collection

The training workflow above uses the frozen records. To inspect collection settings without contacting a model, run the following with the inputs archive installed.

```bash
python3 -B scripts/collect_native_edp_k4.py --preflight-only
for mode in ed dp; do
  python3 -B scripts/collect_native_feedback_k4.py --format "$mode" --preflight-only
done
for method in cft ctrl-sft steer-sft steer-dpo rco; do
  python3 -B scripts/collect_ct_baseline.py --method "$method" --preflight-only
done
```

To resample the 4,000 APPS drafts, use `"$TRAIN_PYTHON" -B scripts/initials.py --generate work/new_pool`. The native collection scripts support `--source` for an alternative pool and check the model revision and initial pass counts. Newly sampled records can differ from the frozen protocol.

For collection, invoke the applicable script with the inference interpreter, omit `--preflight-only`, and specify a new `--run-dir`. Teacher-dependent collection sends task material and model outputs to MiniMax-M2.7 and can incur charges. Pass `--secret-file` with a path outside the checkout and keep credentials inaccessible to candidate programs. Steer-DPO collection additionally requires `--adapter-path work/study/fits/steer-sft/adapter`. CTRL-GRPO obtains its rollouts during training.

Fresh collection writes to its own directory. The [run index](../config/experiments.csv) continues to reference the verified historical inputs. The [data guide](data.md) describes the historical baselines and cost caveats.
