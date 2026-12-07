# Bounded training-throughput profiler

The standalone Python 3.8 helper verifies the completed nine-model validation replay through its completion receipt, comparison checksum, protocol checksum, all six checks per run, and zero disagreement counts. It prints the largest saved probability error without reading or scoring prediction CSVs.

Before model construction it verifies the clean expected Git commit, the seed-62 saved metadata against the repository archive, the full training-file hash, the source protocol, the separately hash-pinned current repository helper, both model source files, and every archived backbone-file hash. It imports only the saved `Reports` transform from the verified historical trainer. Importing that source does not call its guarded training entry point.

Each of text, concatenation, and VCF starts from the same seed-62 pretrained-base/random-head initialization. Fresh CPU state fingerprints must agree across all three modes. The helper preserves the archived forward paths, saved numeric/categorical transforms, trainable RoBERTa layers 10 and 11, mode-specific freezing, and `model.train()`, including dropout in frozen pretrained layers. It uses the first 280 training records in file order, batch size eight, FP32, AdamW learning rate 0.0001 and weight decay 0.01, unweighted cross entropy, the archived finite-loss/finite-gradient checks, and norm-one gradient clipping.

There are exactly five warmup and thirty measured optimizer updates per mode. Timing includes tokenization, transfer, forward/backward computation, finite checks, clipping, updates, and diagnostic overhead. CUDA is synchronized around the measured interval. Initial optimizer-state allocation occurs during warmup. Receipts report peak allocated/reserved memory, loss diagnostics, and padded-length distributions. All profiling weights are discarded; no historical best checkpoint is loaded or saved.

Conditional projections use 12,473 training steps per epoch plus the matching recorded seed-62 validation-replay duration. Ten- and fifteen-epoch caps are reported per mode and summed across the three seed-62 conditions. The projection excludes initialization, checkpoint I/O, failures, tuning, and queue time, and assumes the short fixed-order sample represents a full epoch. It is a resource diagnostic, not an efficiency claim, prediction-quality result, full pilot, or promised completion time.

The only filesystem writes are exclusive new receipts under the fresh `--out` directory. Offline process flags and disabled bytecode writes prevent network use and source-directory cache writes. Output paths inside the checkout or preserved replay are rejected. Failures retain diagnostics in the new output directory.

Local checks passed: Python-3.8 AST parsing; `--help` and module import without loading PyTorch/Transformers; fixed profile bounds; conditional projection arithmetic; padded-length summaries; a complete nine-run receipt fixture; rejection of changed receipt content; and rejection of an unsuccessful comparison. Float arithmetic checks use numerical closeness rather than exact decimal equality.

The local environment lacks PyTorch and Transformers. GPU execution and actual throughput have not been tested here. The first server run must establish runtime compatibility and actual timing; local checks do not establish either.

## Version 2 source-identity repair

The old profiler incorrectly required the current `src/neural_run.py` to have the historical training-file SHA-256. Current commit `2eb0c9a` differs only in its missing-backbone error string. The imported `Reports` class, `numeric` function and field-order constants are source/AST-identical. Version 2 preserves the historical protocol check and separately verifies the reviewed current helper. No model or training computation was changed. Source equivalence and regression checks are recorded in the package repair files.
