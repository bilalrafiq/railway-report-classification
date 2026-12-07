# Railway gate ablations: ten fresh training runs

Prepared 6 December 2026, China time, for the Applied Intelligence revision.

This package trains two alternatives to the existing VCF model: **ungated residual correction** and **scalar-gated residual correction**. Each uses seeds 65, 66, 67, 68, and 69. It creates ten fresh fits and performs no test scoring. The earlier fitted-correction-off diagnostic was an inference intervention; these new runs train the alternatives from scratch.

## Fixed experiment

| Setting | Value |
|---|---|
| Conditions | `ungated`, `scalar` |
| Seeds | 65-69, paired across conditions |
| Maximum epochs | 20, with no extension |
| Minimum epochs / patience | 5 / 3 non-improving validation epochs |
| Selection | Strict maximum validation macro-F1; earliest tied maximum retained |
| Training / validation | Original verified 99,784 records / 6,188 records |
| Years | Training 1982-2017; validation 2018-2020 |
| Batch / token limit | 8 / 256 |
| Optimizer | AdamW, learning rate 0.0001, weight decay 0.01, betas (0.9,0.999), epsilon 1e-8, no scheduler |
| Loss / clipping | Unweighted cross entropy / gradient L2 norm 1.0 |
| Backbone | Verified local RoBERTa; only layers 10 and 11 trainable |
| Dropout / precision | Same training/dropout policy and recorded FP32/TF32 backend as the core study |

`ungated` computes `LayerNorm(anchor + delta)`. It retains cross-attention and the projected increment. Its original vector gate is frozen and inactive.

`scalar` computes `LayerNorm(anchor + scalar_gate(anchor) * delta)`. The scalar MLP has dimensions 256 -> 128 -> 1, GELU and sigmoid, and output bias -3. Its first layer copies the fresh legacy gate's first layer. Its output layer uses recorded isolated seed `1000000 + fit_seed`. The factory restores Python, NumPy, Torch CPU, and CUDA random states after customization. It freezes the unused legacy vector gate.

Both conditions first construct the entire legacy model. Its fresh parameter fingerprint must match the accepted original initialization for that seed. Common parameters and initial training random states must match across both ablations. The projected increment remains zero-initialized. Training order is checked against recorded reference epochs and across the two new conditions. The new modes differ in active gate parameters, which are recorded separately.

This is post-test development. The historical 2021-2025 test results were already examined. Keep the cap-15 comparison as primary and report the separate cap-20 sensitivity reference. Do not pool versions as new independent seeds. A `CAP_REACHED` outcome at epoch 20 is reported as such; it does not authorize another extension.

## Required server state

Use the existing interpreter `/home/lab2439/anaconda3/envs/zyrailway/bin/python`, the clean scientific checkout at `/home/lab2439/railway-upload-VOJogJ`, commit `2eb0c9a7363c7889ef74ad90409f761f6ca79321`, and the verified data, processor, and local backbone already present.

The runner checks all 473 accepted original-study artifacts and all 83 accepted sensitivity-study artifacts. It reads their metadata and prediction histories; it does not initialize from trained historical checkpoints. The reviewed dataset helper is pinned separately from the historical trainer identity. The necessary helper sources are bundled, so the earlier source-package folders need not be supplied as arguments.

Keep these two completed result directories:

- `results/core_comparison_ai_20261204_092720_008870733`
- `results/next_stage_ai_20261205_230600_976643657`

Allow **80 GiB free disk for a fresh launch**, **20 GiB reserve for resume and checkpoint writes**, and at least **3 GiB free GPU memory at launch**. With the recently measured roughly 4-6 minute training epochs, allow an overnight run, approximately **8-20 hours**, conditional on early stopping and server load. This new pair of modes has not been profiled on the lab GPU; runtime can exceed that estimate.

Run one driver at a time. The driver holds read locks on the reference studies, an exclusive lock on its output, and the same job lock used by the previous next-stage runner. Avoid unrelated concurrent GPU training.

## Run in small terminal chunks

Upload `Railway_Gate_Ablations_20261206.zip` into `/home/lab2439/Work/bilal/railway_revision`. Paste each block separately.

**1. Extract**

```bash
cd /home/lab2439/Work/bilal/railway_revision
unzip -n Railway_Gate_Ablations_20261206.zip
```

**2. Reference paths**

```bash
core="$PWD/results/core_comparison_ai_20261204_092720_008870733"
sens="$PWD/results/next_stage_ai_20261205_230600_976643657"
```

**3. Interpreter, output, and script**

```bash
py=/home/lab2439/anaconda3/envs/zyrailway/bin/python
abl_out="$PWD/results/ablation20_ai_$(date +%Y%m%d_%H%M%S_%N)"
script=Railway_Gate_Ablations_20261206/railway_train_ablations_20261206.py
```

**4. Launch**

```bash
nohup "$py" -I -B -u "$script" \
  --core "$core" --sensitivity "$sens" --out "$abl_out" > "$abl_out.log" 2>&1 &
echo "Output folder: $abl_out"
```

Keep the printed output folder. `nohup` permits the remote process to continue when SSH disconnects or your own PC sleeps; the lab server itself must remain running.

**5. Monitor**

```bash
tail -n 35 "$abl_out.log"
```

Before fitting, the runner performs the source/input/environment checks, the existing tiny full-state resume self-test, and a new tiny architecture test covering common initialization, preserved random streams, exact fusion equations, scalar broadcasting, and gradient activity. Each real fit also verifies its fresh initializer against the accepted original seed and performs an epoch-zero checkpoint round-trip before its first training update.

Completion prints `ABLATIONS_COMPLETE` and `RESULTS=...`. An early-stopped fit is normal. If the log prints `STOPPED`, preserve the folder and send the complete log. Do not bypass a hash, replay, or runtime-test guard.

## Resume after interruption

Set the same `py`, `core`, `sens`, and `script` paths. Set `abl_out` to the exact previously printed directory, not a new timestamp. First check whether the old driver is still active:

```bash
pgrep -af '[r]ailway_train_ablations_20261206.py'
```

When it has ended, resume:

```bash
nohup "$py" -I -B -u "$script" \
  --core "$core" --sensitivity "$sens" --out "$abl_out" --resume >> "$abl_out.log" 2>&1 &
echo "Resuming: $abl_out"
```

Resume requires unchanged code, design, inputs, and environment. It skips verified completed fits and restores a partial fit's latest committed model, optimizer, random states, and private training-loader state. It does not reset patience or restart from its selected best epoch. If startup failed before a protocol was written, send the log for diagnosis. Do not start duplicate drivers or edit package files during a run.

## Checkpoint retention

During a fit, all new full checkpoint states are retained. After successful selected-checkpoint validation replay, the runner applies the inherited owned-directory retention rule: keep the selected best, latest state, previous recovery state, and that state's best checkpoint. It journals hashes and paths before pruning only superseded generations created inside that new fit. Existing studies are never pruned. Interrupted saves can leave preserved unreferenced generations. Every epoch's prediction CSV and metrics remain available.

This retention policy bounds disk growth while retaining replay and resume artifacts. Do not manually remove checkpoints during a run.

## Export only after completion

```bash
exporter=Railway_Gate_Ablations_20261206/railway_export_ablations_20261206.py
"$py" -I -B "$exporter" --study "$abl_out"
```

The exporter checks all ten fit receipts, per-epoch metrics, within-seed sample orders, initialization records, selected replay probabilities, retained checkpoint bytes and pruning journals. It prints `ABLATION_REVIEW_EXPORT_COMPLETE`, `EXPORT_ZIP`, size, and SHA-256. Download that exact ZIP after export finishes and send it for review.

The review export excludes model weights, raw narratives, and training/test datasets. It includes validation predictions, all epoch metrics, metadata, and the package sources. Checkpoint bytes remain on the server.

## Preparation checks and limits

The package includes local pure selection/record/export tests, a Python 3.8 syntax check, source manifests, and a real comparison with all accepted parent/sensitivity metadata. The full ten-fit exporter is tested using synthetic prediction records and placeholder checkpoint bytes; this is an export/integrity test, not neural training.

PyTorch and a GPU are unavailable in the preparation workspace. New model construction, tiny Torch tests, actual optimizer/restoration behavior, and GPU training have not been executed here. The server performs mandatory runtime tests before fitting and selected-checkpoint replay before accepting each completed fit. Check the included `LOCAL_CHECKS.json` for the precise test coverage.

These experiments test the roles of gating and gate dimensionality. Their outcomes may favor either alternative. Broader novelty and generalization claims still require the separate published-comparator and independent-data work discussed in the review.
