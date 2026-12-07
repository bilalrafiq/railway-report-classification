# Frozen independent test evaluation

Prepared 7 December 2026, China time, for the Applied Intelligence revision.

All 30 independent-task training fits have completed and passed validation-record checks. This package evaluates their already selected checkpoints and the two fixed CPU baselines on the accepted held-out clothing partition. It performs no training, threshold tuning, seed selection, architecture selection or epoch extension.

## What stays fixed

The neural conditions are text only, concatenation, vector-gated VCF, ungated residual, scalar-gated residual and the controlled published-attention adaptation, each at seeds 65–69. Every checkpoint is the one selected by the completed training protocol. The CPU predictors are the existing training-majority rule and fitted structured-logistic bundle. All 32 predictors are evaluated together.

The training protocol digest is `d4a1ab2b37d2ace89888469f1ae8645758a071eeec371358a04efaafb6ab05d5`. The accepted test JSONL digest is `3f6f4c85a37801ec5a82fdaedc466e0e9196c8c72e55f0f68b394a107bae9f00`. The test contains 3,396 reviews, class supports 615 / 2,781 and 176 frozen connected components. Its train-fitted processor, input exclusions and product/body grouping remain unchanged.

Keep the existing folders and every retained checkpoint:

- `results/independent_task_ai_20261207_112138_585357212`
- `results/independent_split_ai_20261207_103556_241488226`
- `results/independent_data_audit_ai_20261206_234851_669672222`
- `pretrained_models/roberta-base-v10`

The package contains the exact original training source as an authenticated dependency. The evaluation driver uses its input, model-construction, collation and checkpoint-loading functions. It never calls the training loop or constructs an optimizer. Fresh model objects exist only to load the frozen selected states.

## Checks before test inference

The server must authenticate the original source, environment, 732 accepted training artifacts, retained weight-byte receipts, selections and fixed baseline bundle. It reconstructs the original raw audit, grouped split and processor and matches all five private artifact hashes. This structural reconstruction reads test bytes but computes no test model outputs.

It then replays **all 30 selected neural checkpoints and both CPU baselines on the known validation partition**. Probabilities must match the archived predictions within absolute tolerance `1e-6` and relative tolerance `1e-5`, with zero changed classes. Baseline validation and test inference use the identical frozen transform. Only after all 32 validation checks pass does the runner commit test exposure and load test records for modeling.

The same recorded Python 3.8.20, Unicode 12.1.0, NumPy 1.24.4, scikit-learn 1.3.2, tokenizers 0.20.3, torch 2.0.0+cu118, transformers 4.46.3, RTX 4090 and backend settings are required. Use the existing `zyrailway` interpreter. Require 5 GiB free disk for a fresh evaluation, 1 GiB reserve and 3 GiB free GPU memory. No new checkpoint weights are saved. Related experiment locks prevent concurrent training/evaluation drivers.

No actual clothing test data, PyTorch or GPU is available in the preparation workspace. Local tests use synthetic predictions, placeholder weights and CPU transform fixtures. Actual model loading, validation replay and test inference occur on your server. See `LOCAL_CHECKS.json` for completed checks.

## Test analysis recorded before scoring

The primary neural score is mean macro-F1 across the five fixed fitted seeds, with sample SD shown separately. Each CPU baseline has one fixed fit. Do not pool five predictions of a review as five independent test examples or ensemble their probabilities.

The prespecified contrasts are VCF minus ungated, scalar, concatenation, text only and adapted attention. The analysis makes 20,000 paired bootstrap draws at seed 20261207 using NumPy PCG64. Each draw samples 176 whole connected components with replacement and retains their reviews with multiplicity. The same draw is used across all 32 predictors. Macro-F1 is computed separately for each seed before averaging five scores.

The five contrasts receive nominal 99% percentile intervals, under the recorded Bonferroni nominal-familywise-95% framing. They are approximate and conditional on this split and these fitted seeds. They do not provide an exact population-wide guarantee or training-seed population uncertainty. Accuracy, confusion matrices and classwise values are descriptive secondary outputs. No new hypothesis tests or decision thresholds are selected from test results.

## Lab commands in small chunks

Upload the new ZIP to your existing working directory. Paste each block separately.

**1. Extract**

```bash
cd /home/lab2439/Work/bilal/railway_revision
unzip -n Railway_Independent_Test_20261207.zip
```

**2. Interpreter and completed training folder**

```bash
py=/home/lab2439/anaconda3/envs/zyrailway/bin/python
train="$PWD/results/independent_task_ai_20261207_112138_585357212"
```

**3. Accepted split and audit**

```bash
split="$PWD/results/independent_split_ai_20261207_103556_241488226"
audit_out="$PWD/results/independent_data_audit_ai_20261206_234851_669672222"
```

**4. New output and evaluation script**

```bash
test_out="$PWD/results/independent_test_ai_$(date +%Y%m%d_%H%M%S_%N)"
script=Railway_Independent_Test_20261207/railway_evaluate_independent_20261207.py
```

**5. Launch**

```bash
nohup "$py" -I -B -u "$script" \
  --training "$train" --split "$split" --audit "$audit_out" \
  --out "$test_out" > "$test_out.log" 2>&1 &
echo "Output folder: $test_out"
```

**6. Monitor**

```bash
tail -n 35 "$test_out.log"
```

Save the exact output directory. Expect complete training/input authentication, 30 neural and two CPU validation replays, the test-exposure commit, all 32 frozen test predictions, then component-bootstrap analysis. The final marker is `INDEPENDENT_TEST_EVALUATION_COMPLETE`. Review results together after that marker.

**7. Export after completion**

```bash
exporter=Railway_Independent_Test_20261207/railway_export_test_20261207.py
"$py" -I -B "$exporter" --study "$test_out"
```

Send the ZIP printed after `EXPORT_ZIP=`. It includes validation-replay and test predictions, metrics, analysis, frozen source and byte-check receipts. It excludes raw text, prepared datasets, neural checkpoint weights and the logistic model bundle. The exporter performs verification and analysis only; it does not rerun model inference.

## Exposure record and interrupted runs

Before the first test model-record load, the runner writes an immutable registry in `work/results` keyed by the full test-artifact hash and a matching exposure record in its new output. The registry binds this test snapshot to one evaluation output and protocol. A fresh timestamp after exposure is rejected and points you to the original output. Preserve these records.

Each predictor uses a new immutable prediction generation followed by an atomic completion pointer. Resume verifies and reuses completed predictions and can repeat only an incomplete inference pass from the identical frozen model. Partial files remain preserved; they are reported and excluded from the committed review export. The registry can recover a missing local exposure mirror after an interruption. An exposed output without its registry stops for diagnosis.

If the script prints `STOPPED` or the exporter prints `STOP`, preserve the original output and complete log. Do not change the source, hashes, selected checkpoints or test allocation. Do not create a fresh evaluation to replace an exposed run.

To resume, reset `py`, `train`, `split`, `audit_out` and `script` above. Set `test_out` to the exact original printed directory, without creating a new timestamp. Confirm the old process has ended:

```bash
pgrep -af '[r]ailway_evaluate_independent_20261207.py'
```

Then run:

```bash
nohup "$py" -I -B -u "$script" \
  --training "$train" --split "$split" --audit "$audit_out" \
  --out "$test_out" --resume >> "$test_out.log" 2>&1 &
```

The lab server must stay running. An ordinary SSH disconnect or your PC sleeping can leave the remote `nohup` evaluation running.

## Reporting

Retain every result, including outcomes unfavorable to VCF. The completed independent validation did not establish a vector-gating advantage. This held-out stage supplies evidence for the fixed comparison; it does not automatically establish methodological novelty, publication readiness or prospective railway performance. The clothing task has no timestamps and classifies recorded recommendation labels. Historical railway test results had already been examined. Preserve the original data-provenance, exact-grouping and target-definition limitations.
