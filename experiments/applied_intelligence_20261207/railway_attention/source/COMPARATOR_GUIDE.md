# Published attention comparator and independent-data audit

Prepared 6 December 2026, China time, for the Applied Intelligence revision.

This package advances two separate tasks:

1. Five fresh railway fits of a documented published-attention comparator, seeds 65-69, with fixed cap 20, minimum five epochs, patience three, strict validation macro-F1 selection, and no test scoring.
2. Acquisition and metadata-only feasibility audit of an independent text-plus-tabular classification dataset. This second script creates no splits, trains no model, and examines no model performance.

The completed core, sensitivity, and gate-ablation studies remain unchanged. The comparator is a new post-test development version. It does not replace the original primary results or create a fresh railway test set.

## What the comparator implements

Gu and Budhkar (2021), Table 1, describe attention-based fusion of text, categorical, and numerical representations. The authors' code was inspected at commit `a9df7291491b9fbcfd2c578eab73390a15868f75`. This package uses a **controlled two-stream adaptation** of that attention rule:

- Text input: the existing 128-dimensional CLS adapter representation.
- Structured input: the existing 128-dimensional structured-expert representation, which already combines numerical and categorical fields.
- Separate learned projections map both inputs to 256 dimensions.
- A learned attention vector scores the projected text/text and text/structured pairs, followed by LeakyReLU with slope 0.02 and softmax over the two streams.
- The weighted sum passes through the existing 256-dimensional LayerNorm and classifier.

This differs from the full published toolkit: it combines two learned encoders rather than three separate raw-feature streams, changes the fusion output dimension, and retains the existing normalization and classifier. Report these changes explicitly. Do not call it an unmodified reproduction of the paper's full system or published scores. The operative attention rule, initialization framing, and LeakyReLU slope follow the inspected implementation. No new toolkit installation is required.

The original cross-attention, projected correction, and vector-gate branches are retained in the state dictionary but frozen and unused. Common encoders and classifier are constructed with the exact original per-seed legacy initializer; the new attention head uses isolated seed `2000000 + fit_seed` and restores all global random streams. The new head's initial function is different from VCF's zero-correction initial function. Its initialization is recorded, not selected from validation outcomes.

All other verified railway settings remain fixed: batch eight, maximum 256 tokens, AdamW learning rate `1e-4`, weight decay `0.01`, betas `(0.9,0.999)`, epsilon `1e-8`, unweighted cross entropy, gradient clipping 1.0, no scheduler, and only backbone layers 10/11 trainable. The same recorded dropout and FP32/TF32 backend policies apply. Sample-order hashes are checked against overlapping historical epochs.

This is one foundational published-equation comparator. It does not complete a current state-of-the-art literature comparison or establish a new methodological contribution by itself.

## Server requirements

Use the existing `zyrailway` interpreter and the clean scientific checkout at commit `2eb0c9a7363c7889ef74ad90409f761f6ca79321`. The package uses the already verified local data, processor, original model source, and RoBERTa backbone.

The three reference result directories must remain available:

- `results/core_comparison_ai_20261204_092720_008870733`
- `results/next_stage_ai_20261205_230600_976643657`
- `results/ablation20_ai_20261206_083013_232076590`

The runner checks all 925 accepted reference artifacts. It reads metadata and histories; it does not initialize from trained historical checkpoints.

Allow **80 GiB free disk at fresh launch**, **20 GiB reserve at resume and checkpoint writes**, and **3 GiB free GPU memory**. There are at most 100 new training epochs across the five fits. Allow an overnight run; actual duration depends on stopping and server load. This comparator has not been profiled on the lab GPU.

Only one GPU experiment driver should run at a time. The runner holds read locks on all three references and an exclusive output/job lock shared with the preceding experiment drivers. The small independent-data audit does not use the GPU.

## Railway training: small terminal chunks

Upload `Railway_Published_Comparator_20261206.zip` to your working directory. Paste each block separately.

**1. Extract**

```bash
cd /home/lab2439/Work/bilal/railway_revision
unzip -n Railway_Published_Comparator_20261206.zip
```

**2. Set reference paths**

```bash
core="$PWD/results/core_comparison_ai_20261204_092720_008870733"
sens="$PWD/results/next_stage_ai_20261205_230600_976643657"
abl="$PWD/results/ablation20_ai_20261206_083013_232076590"
```

**3. Set interpreter, output, and script**

```bash
py=/home/lab2439/anaconda3/envs/zyrailway/bin/python
comp_out="$PWD/results/published_attention_ai_$(date +%Y%m%d_%H%M%S_%N)"
script=Railway_Published_Comparator_20261206/railway_train_comparator_20261206.py
```

**4. Launch**

```bash
nohup "$py" -I -B -u "$script" \
  --core "$core" --sensitivity "$sens" --ablations "$abl" \
  --out "$comp_out" > "$comp_out.log" 2>&1 &
echo "Output folder: $comp_out"
```

**5. Monitor**

```bash
tail -n 35 "$comp_out.log"
```

The runner verifies inputs, the legacy fresh initializer, a tiny resume test, a tiny attention/gradient/RNG test, and an epoch-zero checkpoint round-trip before training. Each completed fit must pass selected-checkpoint replay and independent record/retention checks. The final marker is `PUBLISHED_COMPARATOR_COMPLETE`.

If it prints `STOPPED`, keep the folder and send the complete log. Do not change hashes or edit the package during a run. `CAP_REACHED` at epoch 20 is a valid recorded stopping outcome and does not authorize another extension.

The remote `nohup` process survives an ordinary SSH disconnect or your own PC sleeping; the lab server itself must keep running.

## Independent dataset: run the audit

The candidate is Women's E-Commerce Clothing Reviews, for binary classification of the recorded `Recommended IND`. The primary uploader advertises CC0 and describes an anonymous commercial source. The script downloads a pinned CSV from the comparator authors' repository without Kaggle credentials, checks the Git blob identity and exact file size, and records SHA-256.

The proposed inputs are title, review body, age, and the three product-category fields. Rating and positive-feedback count are excluded as concurrent-outcome/post-review fields. Product ID and row index are reserved for grouping/provenance. This input policy differs from the published clothing experiment and is not an attempt to reproduce that published score.

Two candidate grouping graphs are audited: product ID plus exact normalized title/body duplicates, and product ID plus exact normalized review-body duplicates. The latter detects copied bodies with changed titles. Both report giant components and class support. Neither creates train/validation/test allocations. The dataset has no timestamp column, so its future evaluation would test independent product-grouped classification rather than temporal railway generalization.

Run this quick CPU/network audit separately; it can run while the comparator uses the GPU:

```bash
audit=Railway_Published_Comparator_20261206/railway_independent_data_audit_20261206.py
data_out="$PWD/results/independent_data_audit_ai_$(date +%Y%m%d_%H%M%S_%N)"
"$py" -I -B "$audit" --out "$data_out"
```

Success prints `DEVELOPMENT_DATASET_NOT_YET_TRAINED` and `EXPORT_ZIP=...`. Send that small ZIP for review. It contains counts, source identity, grouping feasibility, and the audit code, with no raw narratives or dataset rows. Keep `private_inputs/womens_clothing_reviews.csv` in its new audit folder for subsequent preparation.

The actual CSV has not been downloaded or audited in this preparation workspace. Its pinned repository metadata, header, blob identity, and size were checked. The server audit establishes the actual snapshot and data feasibility before independent-task training is prepared.

If the network download fails, preserve the failed output and send the error. The script also accepts `--csv /absolute/path/to/the/exact/pinned.csv` with a fresh output folder. It will reject a different snapshot. A similarly named `original_data.csv` in the source repository is not the accepted object. Do not disable TLS verification or remove the identity checks.

After this audit, the next independent-task protocol will record its actual snapshot hash, eligible cohort, grouping/split policy, training-only preprocessing, binary output head, and held-out evaluation plan before training. Structural feasibility decisions will use metadata rather than model scores. No decision about a preferred model will be made from this audit.

## Export the railway comparator after completion

```bash
exporter=Railway_Published_Comparator_20261206/railway_export_comparator_20261206.py
"$py" -I -B "$exporter" --study "$comp_out"
```

Send the ZIP printed after `EXPORT_ZIP=` when the export has finished downloading. This is separate from the independent-data audit ZIP. The exporter verifies all five fits, every epoch prediction/metric, selected replay probabilities, initialization records, and retained checkpoint-byte/pruning receipts. It includes source files and validation predictions but excludes weights, narratives, and training/test datasets.

Checkpoint retention is unchanged: during a fit all new full states are retained; after successful replay, owned-fit journals permit pruning superseded new generations while keeping best, last, previous recovery, and that recovery state's best. All epoch predictions and metrics remain. Existing studies are never pruned by this package.

## Resume instructions

Reconnect and set `py`, `core`, `sens`, `abl`, and `script` as above. Set `comp_out` to the exact original printed directory, not a new timestamp. Confirm the old process has ended:

```bash
pgrep -af '[r]ailway_train_comparator_20261206.py'
```

Then resume:

```bash
nohup "$py" -I -B -u "$script" \
  --core "$core" --sensitivity "$sens" --ablations "$abl" \
  --out "$comp_out" --resume >> "$comp_out.log" 2>&1 &
```

Resume requires unchanged code, protocol, inputs, and environment. It restores the latest committed full state without resetting patience and skips verified completed fits. If failure occurred before a run protocol was committed, send the log for diagnosis. A completed run does not require resuming. The independent-data audit has no resume mode; failed new folders are preserved.

## Preparation checks and sources

The bundle includes 24 local pure tests: ten comparator record/export/control tests and fourteen data-audit tests. Synthetic export tests cover five fits and 25 epochs with placeholder checkpoint bytes. All Python source is checked for Python 3.8 syntax. Actual reference checks cover 925 archived artifacts, five initializers, and 78 recorded seed/epoch order keys.

PyTorch and a GPU are unavailable in the preparation workspace. No new neural inference/training or actual independent-dataset audit was run here. The server performs mandatory tensor-runtime, optimizer/RNG, and checkpoint-replay checks. Full coverage is listed in `LOCAL_CHECKS.json`.

Primary paper: https://aclanthology.org/2021.maiworkshop-1.10.pdf

Pinned code repository: https://github.com/georgian-io/Multimodal-Toolkit/tree/a9df7291491b9fbcfd2c578eab73390a15868f75

Dataset primary metadata: https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews

The bundle preserves upstream Apache-2.0 software attribution and source snapshots for inspection. Dataset terms are recorded separately. The upstream dataset's commercial origin is anonymous, and the mirror has not been compared byte-for-byte with a separate Kaggle download. See the included source-review notes for these boundaries.
