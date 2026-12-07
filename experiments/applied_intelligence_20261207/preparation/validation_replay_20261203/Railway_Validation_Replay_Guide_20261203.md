# Railway checkpoint validation replay

Prepared 3 December 2026 for the Applied Intelligence revision.

The server input audit has confirmed the nine checkpoint hashes, saved processors and run metadata, original model source, model-ready train/validation files, split manifest, local RoBERTa files and raw snapshot. This step checks whether those checkpoints reproduce their saved **validation** predictions. It performs no training, checkpoint selection or historical test scoring.

Save `railway_validation_replay_20261203.py` in `/home/lab2439/Work/bilal/railway_revision/`. Keep the existing `zyrailway` environment. The script requires the recorded scientific package versions and uses local model files with offline loading.

## Run in short chunks

Chunk 1:

```bash
cd /home/lab2439/Work/bilal/railway_revision
ls -lh railway_validation_replay_20261203.py
```

Chunk 2:

```bash
py=/home/lab2439/anaconda3/envs/zyrailway/bin/python
out="$PWD/results/validation_replay_ai_$(date +%Y%m%d_%H%M%S_%N)"
```

Chunk 3, run once:

```bash
nohup "$py" -I -B -u railway_validation_replay_20261203.py --out "$out" > "$out.log" 2>&1 &
echo "Output folder: $out"
```

Chunk 4, repeat to inspect progress:

```bash
tail -n 30 "$out.log"
```

The background process can continue if the terminal disconnects. Keep the printed output-folder path. The shell variables above belong to the current terminal; after reconnecting, use the printed path to locate the log. Completion time is not estimated before measured throughput is available. Each neural run has 774 validation batches at batch size eight.

## Comparison rules fixed before inference

- Exactly 6,188 unique validation incidents from 2018–2020, with class supports `[2556, 2511, 1121]`.
- Same incident order, true labels and predicted classes as the archived validation CSV for each seed/configuration. The script checks the CSV against its own saved metrics before loading any checkpoint.
- Saved numeric statistics and category maps, original feature order and text, the verified tokenizer, 256-token truncation, dynamic padding, batch size eight, no shuffle and no data-loader workers.
- Separate historical forward paths: text uses `LN([0; v_t])`, concatenation uses `LN([v_s; v_t])`, and gated fusion uses the full VCF path. A shared full-model forward call for all configurations would be incorrect.
- Float32 evaluation with `model.eval()` and `torch.no_grad()`. No mixed precision, optimizer or gradient updates.
- Finite probabilities in `[0,1]`, with row sums within absolute `1e-5` of one. Replayed versus saved probabilities use `atol=1e-6, rtol=1e-5` with saved values as reference.
- Exact predicted classes and confusion matrices; macro-F1 and accuracy within absolute `1e-12`. A small numerical probability difference cannot excuse a changed predicted class.
- The archived `training_loss` is not a validation loss and is not replayed.

A successful tolerance-based replay does not establish bitwise reproducibility or fresh training reproduction.

## Output and interpretation

The helper creates a new `validation_replay_ai_...` directory and refuses an existing output directory. It records input identities, environment/device information, fixed comparison settings, each replayed prediction file and each comparison. The historical repository and result directories are read without editing them.

Success ends with:

```text
VALIDATION_REPLAY_COMPLETE: all nine archived validation runs matched.
RESULTS=...
```

Only then is `completion.json` written with `status: VALIDATION_REPLAY_COMPLETE`. The archived protocol's original `validation_replay: false` is preserved; the new receipt records this later replay event separately.

If a hash, runtime version, class, probability, identifier or metric check fails, the process stops with a nonzero exit code and records diagnostics in the new folder. Preserve that folder and send the log. Do not change tolerances or overwrite results to obtain a pass. A missing saved validation CSV or metrics file in a local training-run directory is reported rather than silently replaced; the comparison references come from the verified Git archive.

The reported inference time and memory are diagnostics for this replay, including tokenization/copies and excluding model loading. They are not a controlled efficiency comparison for publication.

## Local verification boundary

The helper passed Python 3.8 syntax checking, static review against the archived training forward paths, and comparison tests on all nine archived validation CSV/metric pairs. Tests also checked probability-tolerance failures, changed classes, changed order and small accepted numerical differences. PyTorch and Transformers are unavailable in the assistant's current runtime, so GPU execution and successful numerical replay remain to be established on the lab server.

The restricted `weights_only=True` load argument is present in the PyTorch 2.0.0 primary source: https://github.com/pytorch/pytorch/blob/v2.0.0/torch/serialization.py . Checkpoint hashes are verified before that load; tensor keys, dimensions and dtypes are checked before strict state loading.
