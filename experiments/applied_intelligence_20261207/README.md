# Applied Intelligence experiment record, 7 December 2026

This directory publishes the supplied experiment source, protocols, epoch histories, prediction exports and verification outputs from 3–7 December 2026. Original exported files retain their bytes and relative layout within each stage. `ARCHIVE_IDENTITIES.json` identifies the nine input exports; `PUBLICATION_MANIFEST.json` hashes the published payload.

## Experiment stages

| Directory | Evidence and role |
|---|---|
| `preparation/` | Checkpoint/input audit, archived validation-replay and resource-profile scripts. Full server output directories were not supplied for publication; see the recorded terminal observations below. |
| `railway_pilot/` | Separate seed-62 convergence pilot, three configurations, selected validation predictions and all 30 epoch records. |
| `railway_core/` | Fifteen fits, text/concatenation/VCF at seeds 65–69, initial cap 15. Post-test railway development. |
| `railway_sensitivity/` | Separate fixed cap-20 sensitivity and gate diagnostics. Fourteen fits carried forward unchanged; only seed-68 VCF continued. This is not fifteen additional independent fits. |
| `railway_gate_ablations/` | Ten fresh ungated/scalar-gated fits, five seeds each, cap 20. |
| `railway_attention/` | Five fits of a controlled adaptation of a published attention operator, cap 20. This does not reproduce the full published system or its reported scores. |
| `independent_data_audit/` | Pinned Women's E-Commerce Clothing Reviews snapshot audit and grouping feasibility, without raw review text. |
| `independent_split/` | Frozen product/duplicate-component split acceptance and preparation source. |
| `independent_training/` | Thirty neural fits, six configurations at five seeds, two fixed CPU baselines, validation selection and all exported epoch predictions. |
| `independent_test/` | Frozen evaluation of all thirty selected neural states and two baselines, pretest validation replays, test predictions and exposure chronology. |
| `verification/` | Independent numerical/provenance auditors, verified JSON, complete per-fit tables and figures. |

The later railway table has thirty seed/configuration cells. Its reused validation period and already-examined historical test make it post-test development. Keep the pilot, original cap-15 core and cap-20 sensitivity roles separate. The independent task's frozen held-out stage was evaluated after validation selection. Both test settings are now examined data for future method development. Do not pool tasks or continued versions as independent seeds.

## Independent held-out results

Test: 3,396 reviews in 176 connected components, with 615 not-recommended and 2,781 recommended reviews. Neural results are mean ± sample SD across seeds 65–69.

| Configuration | Test macro-F1 (%) |
|---|---:|
| Text only | 88.842 ± 0.492 |
| Concatenation | 88.942 ± 0.580 |
| VCF | 88.410 ± 0.421 |
| Ungated residual | 88.932 ± 0.467 |
| Scalar-gated residual | 88.785 ± 0.511 |
| Published attention, adapted | 89.158 ± 0.294 |

Both fixed CPU baselines have 45.022% macro-F1 and 81.890% accuracy, predicting the majority class throughout. This does not establish that structured information has no value.

| Planned contrast | Mean difference (percentage points) | Nominal 99% component-bootstrap interval |
|---|---:|---:|
| VCF minus ungated | -0.522 | [-1.001, +0.042] |
| VCF minus scalar | -0.376 | [-1.130, +0.356] |
| VCF minus concatenation | -0.533 | [-1.259, -0.016] |
| VCF minus text | -0.433 | [-1.151, +0.087] |
| VCF minus adapted attention | -0.748 | [-1.369, -0.043] |

The frozen analysis uses 20,000 paired whole-component draws, PCG64 seed 20261207, and percentile quantiles 0.005/0.995 for five nominal 99% intervals. Coverage is approximate and conditional on this split and these five fitted seeds; training seeds are not resampled. The two negative intervals favor concatenation/attention under this protocol, with upper limits close to zero. The other intervals include zero and do not establish equivalence. These results do not demonstrate a general vector-gating advantage or universal model ordering.

## CPU verification

From the repository root, in a separate environment with NumPy installed:

```bash
python experiments/applied_intelligence_20261207/verify_publication.py
python experiments/applied_intelligence_20261207/verify_publication.py --recompute-heldout
```

The first command checks every publication payload hash. The second also recomputes all 64 held-out-stage prediction CSV metrics, verifies validation replay identity, and reproduces the full frozen component-bootstrap analysis in a temporary working directory. It does not load checkpoints or train models. Archival auditors retain their original paths; use the wrapper for the published layout. The original historical verifier remains `python scripts/verify_results.py` with its separate dependencies.

Local review used NumPy 2.3.5; the recorded lab runs used Python 3.8.20, NumPy 1.24.4, PyTorch 2.0.0+cu118 and Transformers 4.46.3. The frozen draw digest and intervals matched. These are environment records, not a complete cross-platform lockfile or bitwise training-reproducibility claim.

## Preliminary server checks reported in terminal output

The supplied 3 December terminal records reported all nine archived checkpoint hashes and relevant inputs matched, followed by all nine archived **validation** runs replaying with zero probability error and zero changed classes. This does not establish independent historical test replay or bitwise retraining. The v1 profiler stopped on a trainer-hash mismatch before profiling; v2 distinguished the committed helper from the archived trainer and completed 35 temporary updates per mode without validation/test scoring. Its roughly 2.194/3.291-hour totals were conditional ten/fifteen-epoch projections, not measured full training totals or controlled efficiency comparisons. Only the available source/check files are included here; the full server audit/replay/profile output directories remain unavailable in this publication.

## Reproduction and availability limits

Training drivers preserve their recorded lab paths and exact-input hash checks. Do not run a new training job merely to verify these exports. Fresh execution requires the specified datasets, pretrained backbone, matching historical helpers and the documented stage dependency layout. Configure and audit a separate new run rather than weakening identity checks or overwriting archives.

Weights, optimizer states, raw narratives/reviews and private prepared training/test datasets are excluded from this addition. Checkpoint byte identity and neural execution are supported by exported server receipts and matching source; local numerical verification recomputes saved prediction metrics and uncertainty. The source-data and third-party permission limits in the root README still apply. The independent audit records its upstream snapshot URL/hash; the project's MIT license does not grant third-party data or pretrained-model rights. Internal manuscript drafts and correspondence are not part of this experiment publication. Existing author notices are preserved.
