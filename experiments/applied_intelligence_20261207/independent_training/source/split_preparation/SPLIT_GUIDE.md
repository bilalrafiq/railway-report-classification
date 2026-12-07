# Independent clothing split and preprocessing

Prepared 7 December 2026 for the Applied Intelligence railway revision.

This is a small CPU-only preparation step. It uses the successful clothing audit and its existing pinned CSV. It makes no network requests, imports no model packages, uses no GPU, and runs no training, inference or model performance scoring.

## Fixed decision

The accepted audit contains 23,486 raw rows and 22,642 rows with a nonblank title or review body. The latter have 4,101 negative and 18,541 positive recommendation labels. The snapshot is 8,483,448 bytes with SHA-256 `bd93cc515747ad1f87b8bc863c9e40da758509e6db6506a96d06976e61e36ee0`.

Use product IDs and exact normalized nonblank **review-body** duplicates as grouping edges. Take connected components, including transitive links. The audit found 1,174 components; the largest contains 987 rows. This body policy also catches identical bodies with changed titles. Title-only rows have product edges only. It does not detect near duplicates or paraphrases.

The split targets are 70% training, 15% validation and 15% test, with one fixed grouped allocation. Component order is descending size, with SHA-256 tie ordering at seed 173. A single greedy pass minimizes the recorded row/class allocation objective. There are no alternative seeds, restarts or model-score-based split choices. Each resulting row share and each class's allocation share must fall within three percentage points of its target. Both classes must appear in every split, all rows must appear exactly once, and product/body overlap must be zero. The script stops if any condition fails. Actual allocation feasibility has not yet been established on the real CSV in this workspace.

The script requires the exact accepted audit report, original CSV, Python 3.8.20 and Unicode database 12.1.0. It reruns the unchanged original metadata audit and compares every returned field. It checks the original report and CSV hashes again before recording success. A different snapshot or environment is rejected.

## Predictor policy

Text is title plus review body, with NFKC normalization and collapsed whitespace while preserving case. Nonblank fields are joined by a newline. Numerical input is Age. The categorical inputs are Division Name, Department Name and Class Name.

Rating and Positive Feedback Count are excluded. Clothing ID and original source index are reserved for grouping and identity. Source/group IDs are stored as metadata in prepared records and must never enter model predictors.

After allocation, the processor fits age median imputation, population mean/standard deviation and sorted categorical vocabularies on training rows only. Category ID 0 means unknown, 1 means missing and observed nonmissing training categories begin at 2. The preparation reports missing categories and unseen validation/test categories without exporting their values. Its two-class output definition is separate from the railway task's three-class head.

## Lab server commands

Upload the new ZIP into your existing railway working directory. Paste each block separately.

**1. Extract**

```bash
cd /home/lab2439/Work/bilal/railway_revision
unzip -n Railway_Independent_Split_20261207.zip
```

**2. Set the interpreter and successful audit folder**

```bash
py=/home/lab2439/anaconda3/envs/zyrailway/bin/python
audit_out="$PWD/results/independent_data_audit_ai_20261206_234851_669672222"
```

**3. Set a new output folder and script**

```bash
split_out="$PWD/results/independent_split_ai_$(date +%Y%m%d_%H%M%S_%N)"
script=Railway_Independent_Split_20261207/railway_prepare_independent_split_20261207.py
```

**4. Run the CPU-only preparation**

```bash
"$py" -I -B "$script" --audit "$audit_out" --out "$split_out"
```

No `nohup` is required for this small task. The script reads only local files, so the earlier proxy issue is irrelevant.

Success prints `INDEPENDENT_GROUPED_SPLIT_PREPARED_NO_MODELS`, all three split sizes and supports, and an `EXPORT_ZIP=` path. Send that review ZIP. The export contains counts, hashes, protocol and source code. It excludes raw CSV, review text, example/product IDs, split-manifest rows, processor category values, model weights and model performance metrics.

The prepared train/validation/test JSONL files, full split manifest and processor stay under the new server output's `private_data` directory. Keep the complete new folder and the original successful audit folder for the next stage.

If the script prints `STOPPED`, preserve the new output if one was created and send the full message. Do not change the seed, ratios, grouping or checks to force success. The script creates a new output only and never overwrites old experiment folders. It has no resume or training mode.

## What follows after split review

The recorded next-model plan contains text-only, concatenation, VCF, ungated correction, scalar-gated correction and the published-attention adaptation. It uses seeds 65–69, cap 20, minimum five epochs, patience three and strict maximum validation macro-F1 with earliest exact ties. These are plans, not completed clothing experiments. The implementation, binary output head, exact training protocol and resource checks remain to be prepared and validated in a separate package. Railway-trained checkpoints will not initialize the clothing task.

A fixed structured-only logistic baseline is also recorded before any model performance is examined: L2 logistic regression with C=1, no class weights, lbfgs, max_iter=2000 and random_state=173, using train-only standardized Age and one-hot categorical inputs. This preparation does not fit it.

Test labels are used only for the frozen stratified group allocation. No test predictions or model metrics are computed. The planned test stage runs after all prespecified fits, validation selection and checkpoint replay are complete, evaluating every prespecified selected checkpoint under one recorded evaluation stage. It must not be used to choose a seed or architecture.

This dataset has no timestamps. It tests product-grouped recommendation classification in an independent domain. It does not establish future railway performance or a new methodological contribution. Historical railway test results have already been examined; that history must remain explicit in the manuscript.

## Preparation checks

The package includes synthetic tests of grouping, allocation, train-only processing, input/source identity guards and export scope. The actual CSV is not present in the preparation workspace. Real split creation and its acceptance checks run on your lab server. No local neural runtime or performance check is claimed.

The included original audit script and accepted metadata report retain the pinned snapshot provenance, mirror limitations and uploader-advertised CC0 dataset terms. The original commercial source is anonymous. Software and dataset terms remain separate.
