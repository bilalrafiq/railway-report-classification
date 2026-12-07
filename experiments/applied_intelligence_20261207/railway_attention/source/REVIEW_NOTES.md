# Comparator package review

Reviewed 6 December 2026. No blocking source issue remains in the inspected comparator runner, fitting loop, modality-attention implementation, export helper, or independent-data audit.

## Checks completed

- All package Python sources parse under a Python 3.8 syntax target.
- The runner's reference verification was independently exercised against the retained actual evidence: 473 original-core artifacts, 83 sensitivity artifacts, and 369 ablation artifacts. All five accepted initialization receipts and 78 recorded seed/epoch data-order keys were accepted.
- Fourteen independent-data audit tests and ten comparator selection/record/export tests pass. The synthetic complete-study export covers five fits and 25 fabricated epochs, verifies checkpoint receipts, and excludes tensor files.
- The fit context uses `fusion_model` consistently. Its forward wrapper changes only the comparator forward path while the original profiler remains available for legacy initializer and field-order checks.
- The fresh legacy model fingerprint is compared with the accepted seed before the epoch-zero checkpoint. The fit retains full-state checkpoint round-trip, random-state restoration, optimizer-setting guards, active-parameter checks, selected-checkpoint replay, owned checkpoint retention, and independent completed-record verification.
- The maximum-20, minimum-five, patience-three rule and absence of a scheduler match the declared development protocol. Existing studies are read-locked and remain unchanged.

## Comparator interpretation

The operative published source uses LeakyReLU slope 0.02 in its forward function; the declared but unused 0.2 attribute is correctly ignored. Text-keyed modality scoring, modality softmax, projected feature weighting, and the reference Glorot initialization are represented in the new head.

This is a controlled two-stream adaptation of a published attention equation. It is not an unmodified reproduction of the toolkit or the original paper's experiments. The existing learned structured encoder combines categorical and numerical fields, projection output is 256, and the railway LayerNorm/classifier are retained. These adaptations are recorded and should appear in the manuscript.

The comparator's common-state hash excludes every fusion child except LayerNorm. That definition differs from the earlier ablation common-state hash, which retained the original cross-attention and projected increment. Do not compare these two common-hash values directly. Matching the full fresh legacy fingerprint and the explicitly checked preservation of common modules provide the relevant initializer evidence.

## Independent-data audit interpretation

The audit acquires only a size- and Git-blob-pinned CSV, records SHA-256, and keeps the source copy in a new output directory. Its review export contains metadata and code, not the dataset or raw narratives. It excludes rating and post-review feedback from proposed predictors, treats product identifiers as grouping metadata, and creates no split or model scores.

Both combined-title/body and review-body-only duplicate components are now assessed. Generic repeated short reviews can join otherwise distinct product groups into a large connected component; the audit reports that obstruction rather than treating a split as feasible. The 70/15/15 size comparison is a feasibility reference, not a frozen allocation. No independent-task training is authorized by a successful audit status alone.

This dataset can supply independent-domain classification evidence after a separate frozen protocol. It has no timestamps and cannot establish future railway temporal generalization.

## Remaining runtime limits

No PyTorch/GPU execution or real comparator training was available during preparation. The mandatory tiny Torch operator/initialization/gradient tests must pass on the lab server before fitting. Final source-manifest generation and bootstrap verification must be performed after all package files are finalized. Favorable comparator or independent-task results are not presumed, and neither establishes journal suitability by itself.
