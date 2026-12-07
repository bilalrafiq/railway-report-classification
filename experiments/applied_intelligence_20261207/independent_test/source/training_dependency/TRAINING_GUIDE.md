# Independent binary-task comparison

Prepared 7 December 2026, China time, for the Applied Intelligence revision.

The accepted clothing split is fixed. This package runs 30 fresh neural fits: text only, concatenation, vector-gated VCF, ungated residual, scalar-gated residual, and the controlled published-attention adaptation, each at seeds 65–69. It also fits the prespecified structured-only logistic baseline and a training-majority baseline. It computes validation metrics only. A test-scoring program is not included.

## Accepted data and inputs

| Partition | Reviews | Not recommended / recommended | Components |
|---|---:|---:|---:|
| Training | 15,850 | 2,871 / 12,979 | 823 |
| Validation | 3,396 | 615 / 2,781 | 175 |
| Test | 3,396 | 615 / 2,781 | 176 |

The target is the recorded `Recommended IND`. Inputs are Title + Review Text, Age, Division Name, Department Name and Class Name. Rating and Positive Feedback Count remain excluded. Product and source/group identifiers serve identity and grouping only. The processor uses the accepted training-only numeric statistics and category vocabularies. Unknown category ID is 0 and missing is 1. One validation review has an unseen nonmissing Class Name; its unknown mapping is intentional.

Before importing model packages, the runner authenticates the exact successful split metadata and all five private artifact files, repeats the pinned raw-data audit, reconstructs the split and processor in a disposable directory, and requires the reconstructed private bytes to match. Test JSONL bytes are hashed and reconstructed for structural identity. They are never loaded into a model loader or used to compute performance in this package. This distinction is recorded in the protocol.

Keep the original successful audit and split folders intact:

- `results/independent_data_audit_ai_20261206_234851_669672222`
- `results/independent_split_ai_20261207_103556_241488226`

The package expects the verified scientific checkout at commit `2eb0c9a7363c7889ef74ad90409f761f6ca79321`, on clean `main`, and the existing exact RoBERTa backbone in `pretrained_models/roberta-base-v10`. It reads the checkout but writes only its new result directory. No trained railway checkpoint is loaded.

## Fixed model and training plan

The structured encoder receives one numerical and three categorical feature tokens. The original source is preserved. Each fit first constructs the full legacy model, then replaces the three-output final layer with a fresh two-output head under isolated seed `3000000 + fit_seed`. All modes share the same new binary head, common modules and pre-training RNG state within each seed. Scalar and published-attention heads use their separately recorded isolated seeds. Customization restores the global RNG streams. This is a new task version, so its initializers are compared within this task rather than against the railway three-class initializer.

The planned equations and inactive-branch freezing are recorded in the protocol and tested before fitting. The published comparator is explicitly a controlled two-stream adaptation of Gu and Budhkar (2021), not an unmodified toolkit or score reproduction.

All neural fits use batch 8, maximum 256 tokens, dynamic batch padding, AdamW learning rate `1e-4`, weight decay `0.01`, betas `(0.9, 0.999)`, epsilon `1e-8`, unweighted cross entropy, gradient clipping 1.0, and no scheduler. Only backbone encoder layers 10 and 11 are trainable. The complete backbone stays in training mode for dropout. Precision/backend policies match the recorded environment.

Selection uses strict maximum validation macro-F1, earliest exact ties, maximum 20 epochs, minimum five completed epochs and patience three. An earlier epoch may be selected even when stopping requires five completed epochs. A cap-limited fit remains a recorded outcome; this package does not extend the budget. Data-loader order uses a private per-seed training generator. Validation has a separate private generator. Checkpoints preserve both, Python/NumPy/CPU/all-CUDA RNG streams, model, optimizer, history and stopping state.

The two deterministic CPU baselines do not use model selection. Structured logistic uses train-standardized Age and one-hot categories from the frozen training vocabulary, L2 penalty, C=1, no class weights, lbfgs, maximum 2,000 iterations, random state 173, intercept, tolerance `1e-4` and one CPU job. Nonconvergence stops the run without a search or retry. The majority class is selected using training counts, with the smaller index on ties.

## Mandatory launch checks and resources

Use the existing `zyrailway` interpreter: Python 3.8.20, Unicode 12.1.0, torch 2.0.0+cu118, transformers 4.46.3, NumPy 1.24.4, scikit-learn 1.3.2 and tokenizers 0.20.3. The required device is one visible RTX 4090. Do not upgrade this environment during the run.

Allow **100 GiB free disk at a fresh launch**, **20 GiB reserve plus the next checkpoint's estimated bytes at checkpoint writes**, and **3 GiB free GPU memory at launch**. The runner shares the existing experiment lock, so a second experiment driver cannot use it concurrently. It does not alter unrelated processes.

Before fitting, the server must pass:

1. Exact input/source/environment identity and reconstruction checks.
2. Tiny binary-model equation, shape, shared-initializer, RNG and gradient-wiring checks, including the real four-token structured encoder.
3. Tiny serialization/restart checks covering both loader generators, model, AdamW, sample order, losses and global RNG traces.
4. A bounded resource diagnostic of all six full models: first eight accepted training rows padded to 256 tokens, five warmup and ten measured temporary training updates each. These weights are discarded. This diagnostic uses no validation/test scores and does not change training settings.

Those checks are executed on the lab server. PyTorch, the actual clothing CSV and the GPU are unavailable in the preparation workspace. The included local tests cover pure records, integrity, synthetic CPU baselines and export behavior. They do not constitute actual neural execution. See `LOCAL_CHECKS.json` for the exact completed scope.

There are at most 600 neural training epochs across the 30 fits. Actual duration depends on stopping and current server load. The resource diagnostic records memory/timing but is not a controlled efficiency comparison or a reliable full-study runtime projection. The ordinary remote `nohup` job can continue after your PC sleeps or an SSH session disconnects, provided the lab server remains running.

## Lab commands in small chunks

Upload the ZIP to `/home/lab2439/Work/bilal/railway_revision`. Paste one block at a time.

**1. Extract**

```bash
cd /home/lab2439/Work/bilal/railway_revision
unzip -n Railway_Independent_Training_20261207.zip
```

**2. Interpreter and accepted split**

```bash
py=/home/lab2439/anaconda3/envs/zyrailway/bin/python
split="$PWD/results/independent_split_ai_20261207_103556_241488226"
```

**3. Original audit and a fresh output**

```bash
audit_out="$PWD/results/independent_data_audit_ai_20261206_234851_669672222"
train_out="$PWD/results/independent_task_ai_$(date +%Y%m%d_%H%M%S_%N)"
```

**4. Training script**

```bash
script=Railway_Independent_Training_20261207/railway_train_independent_20261207.py
```

**5. Launch**

```bash
nohup "$py" -I -B -u "$script" \
  --split "$split" --audit "$audit_out" --out "$train_out" > "$train_out.log" 2>&1 &
echo "Output folder: $train_out"
```

**6. Monitor**

```bash
tail -n 35 "$train_out.log"
```

Save the printed output directory. Success progresses through input reconstruction, binary runtime tests, restart/resource checks, two CPU baselines, and 30 neural fits. The final marker is `INDEPENDENT_TASK_TRAINING_COMPLETE`. If it prints `STOPPED`, preserve the output and send the full log. Do not change hashes, seeds, settings or package files to force a pass.

**7. Export after the completion marker**

```bash
exporter=Railway_Independent_Training_20261207/railway_export_independent_20261207.py
"$py" -I -B "$exporter" --study "$train_out"
```

Send the ZIP printed after `EXPORT_ZIP=`. The exporter checks every committed epoch, all 30 selected-checkpoint replays, shared initialization and sample-order records, CPU baselines, mandatory checks, retained checkpoint byte identities and pruning journals. It exports validation predictions/identifiers and code, without raw text, training/test datasets, neural weights or the logistic model bundle. Do not run the exporter while fitting is active.

## Retention and restarting

Each new fit keeps its full checkpoint generations until selected-checkpoint replay succeeds. Journaled pruning then removes only registered superseded generations inside that owned new fit, retaining best, last, previous recovery and its best. It preserves all epoch metrics and predictions. Existing railway studies and the accepted clothing data are never pruned. The final checkpoints remain available for later test evaluation.

After reconnecting, reset `py`, `split`, `audit_out` and `script` from the blocks above. Set `train_out` to the exact original directory printed when you launched, without generating another timestamp. Confirm that the old process ended:

```bash
pgrep -af '[r]ailway_train_independent_20261207.py'
```

Resume the original output with:

```bash
nohup "$py" -I -B -u "$script" \
  --split "$split" --audit "$audit_out" --out "$train_out" --resume >> "$train_out.log" 2>&1 &
```

Resume authenticates unchanged code, inputs, environment and recorded metadata, skips complete verified fits, and restores the last committed epoch state. It does not reset patience. An interrupted epoch is repeated from its last committed boundary; uncommitted artifacts are preserved and accounted for. A completed study does not need resuming.

## Scientific limits and next evaluation

The historical railway 2021–2025 results were already examined. Those railway comparisons remain post-test development. This independently grouped clothing task has not supplied model performance yet. It has no timestamps and does not test future railway performance.

Keep the clothing test unscored until all planned fits, validation selections and integrity checks finish. A separate recorded evaluation stage will evaluate all prespecified selected checkpoints and both baselines together. The protocol records macro-F1 as primary, the five VCF-versus-comparator contrasts, component-level paired resampling and descriptive seed variation. It does not authorize selecting architectures, seeds, budgets or new settings from test outcomes. The planned bootstrap uncertainty is conditional on this split and these fitted seeds, with nominal multiplicity handling; it is not a general population guarantee.

Report all outcomes, including cap-limited fits and results unfavorable to VCF. Adding this task does not by itself establish a methodological contribution or publication readiness. Exact normalized-body grouping leaves possible near duplicates and paraphrases unresolved. Retain snapshot provenance, anonymous commercial source and dataset-license limitations.
