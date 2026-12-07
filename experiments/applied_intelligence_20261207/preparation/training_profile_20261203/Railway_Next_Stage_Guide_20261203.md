# Railway revision: validation replay and the next training stage

Prepared 3 December 2026 for the Applied Intelligence revision.

## What has been established

The lab input audit matched all nine historical neural checkpoints and the recorded processors, model source, source partitions, split manifest, backbone/tokenizer files and raw snapshot. The subsequent validation replay reported:

```text
VALIDATION_REPLAY_COMPLETE: all nine archived validation runs matched.
```

Replay location:

```text
/home/lab2439/Work/bilal/railway_revision/results/validation_replay_ai_20261203_225026_811885990
```

This establishes checkpoint validation replay in the recorded lab environment for 6,188 incidents, under the helper's fixed identity, class, metric and probability checks. It does not establish fresh training reproduction, convergence or independent-dataset performance. The new profiler checks the saved replay receipts and summarizes all nine comparisons before using the result as a stage prerequisite.

The RoBERTa message about newly initialized pooler weights concerns construction from the base language model. The full saved state is strictly loaded afterward, and the classifier uses `last_hidden_state`, not the pooler output. It is not a reason to retrain an already replay-matched checkpoint. `TypedStorage` is a framework deprecation notice.

## The actual learning curves

All nine archived training-loss sequences decline through five epochs. Seven selected checkpoints are at epoch five. However, the validation trends differ:

| Configuration | Mean validation F1 at epoch 4 | Mean at epoch 5 | Change, percentage points | Mean selected-checkpoint F1 |
|---|---:|---:|---:|---:|
| Text only | 0.819357685 | 0.823161397 | +0.380371 | 0.823161397 |
| Concatenation | 0.818452602 | 0.820637162 | +0.218456 | 0.821648405 |
| VCF | 0.821377154 | 0.821288475 | −0.008868 | 0.822515351 |

The seed-64 concatenation and VCF runs select epoch four and decline at epoch five. Longer training is a fair optimization check for the three configurations, not evidence that VCF will improve. The final-epoch mean and the mean of independently selected checkpoints are different summaries and must remain separate.

The seed-62 concatenation curve temporarily declines below its epoch-two best at epochs three and four, then reaches a new best at epoch five. This supports allowing a reasonable patience interval rather than stopping at the first decrease. A convergence pilot should use the same declared rules for all three configurations.

## Profiler repair, version 2

The first profile stopped before model construction or optimizer updates. It incorrectly checked the current repository helper against the older training-run file hash. The actual file at commit `2eb0c9a` changes only the missing-RoBERTa error message; `Reports`, `numeric`, `NUM` and `CAT` match the historical source and syntax tree exactly.

Version 2 retains the historical hash in run provenance and separately pins the reviewed current helper at `cc6a32385c3be0099bd062c5b6dbc1c0387da8882ffca56c9117040f671ca027`. All model, backbone, processor, data and replay checks remain. The training loop and 35-update bound are unchanged. Keep the old helper and failed output folder; save the corrected file with the `_v2.py` name and use a new profile folder.

## Next action: short training-throughput profile

Save `railway_training_profile_20261203_v2.py` in `/home/lab2439/Work/bilal/railway_revision/`.

The profiler uses the first 280 records of the hash-verified historical training file in fixed order. For each of text, concatenation and VCF, it initializes a fresh model from the same base/seed and performs five warmup plus thirty measured optimizer updates. All profiling weights are discarded. This is 105 temporary training updates in total, not a completed scientific comparison.

Settings retain batch size eight, the original trainable-layer policy, active dropout during training, unweighted cross-entropy, AdamW at `1e-4`, weight decay `0.01`, and gradient clipping at one. The profiler records padded sequence lengths, seconds per training step, GPU memory and conditional epoch-budget projections. Inference replay time alone cannot measure the cost of backward passes and optimizer updates.

No validation or test performance is selected or evaluated during profiling. The measured sample is short; projections are conditional on its throughput and exclude costs identified in the output. They are planning estimates, not a published efficiency comparison.

Chunk 1:

```bash
cd /home/lab2439/Work/bilal/railway_revision
ls -lh railway_training_profile_20261203_v2.py
```

Chunk 2:

```bash
py=/home/lab2439/anaconda3/envs/zyrailway/bin/python
replay="$PWD/results/validation_replay_ai_20261203_225026_811885990"
prof="$PWD/results/training_profile_ai_$(date +%Y%m%d_%H%M%S_%N)"
```

Chunk 3, launch once:

```bash
nohup "$py" -I -B -u railway_training_profile_20261203_v2.py --replay "$replay" --out "$prof" > "$prof.log" 2>&1 &
echo "Profile folder: $prof"
```

Chunk 4, repeat to inspect progress:

```bash
tail -n 40 "$prof.log"
```

Keep the printed folder path. Shell variables belong to the current terminal; after reconnecting, use that path to locate the log. Send the final summary or any failure log.

## Proposed convergence pilot after the resource check

The pilot will compare the three core configurations from fresh initializations at one common seed, rather than attempting exact continuation from old best weights without their optimizer/random states. It is post-test development because the historical test results have already been examined.

The candidate stopping policy is a minimum of five epochs, maximum of ten, patience of three consecutive nonimproving validation epochs, and selection by maximum full-precision validation macro-F1 with the earliest exact tie. A proposed single extension raises the common cap to fifteen if a cap-limited condition selects epoch nine or ten. Already early-stopped conditions remain stopped. Exact continuation requires last-epoch model, optimizer, Python/NumPy/PyTorch/CUDA random and data-loader generator states.

Resource measurements will determine whether this bounded pilot is feasible before its final protocol is frozen and training is launched. Its purpose is to resolve the budget question, not select a favorable test result. A one-seed pilot does not support an architecture ranking; the later controlled comparison needs common seeds, matched selection opportunities and the planned gate/attention/capacity controls.

The archived 2021–2025 test set remains exposed. Fresh confirmatory evaluation and any independent benchmark require a separately recorded protocol. The current task remains retrospective classification of an adapted research index, with no added regulatory or operational-validity claim.

## Verification boundary

The profiler is reviewed against the archived scientific implementation and checked for Python 3.8 compatibility. The assistant's runtime lacks PyTorch/Transformers, so actual GPU throughput, memory use and the success of temporary training updates must be established on the lab server. No full convergence pilot or new performance comparison has yet been completed.
