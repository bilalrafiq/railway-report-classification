# Published comparator source review

Checked 6 December 2026 against the primary paper and the authors' public repository.

## Primary sources and pin

- Paper: Ken Gu and Akshay Budhkar (2021), *A Package for Learning on Tabular and Text Data with Transformers*, MAI Workshop, pages 69-73. DOI: 10.18653/v1/2021.maiworkshop-1.10. https://aclanthology.org/2021.maiworkshop-1.10.pdf
- Authors' repository: https://github.com/georgian-io/Multimodal-Toolkit
- Pinned repository commit: `a9df7291491b9fbcfd2c578eab73390a15868f75`, dated 30 October 2024. This is the inspected later implementation version, not a claim that this exact snapshot produced the 2021 paper results.
- Main source: https://github.com/georgian-io/Multimodal-Toolkit/blob/a9df7291491b9fbcfd2c578eab73390a15868f75/multimodal_transformers/model/tabular_combiner.py
- Configuration: https://github.com/georgian-io/Multimodal-Toolkit/blob/a9df7291491b9fbcfd2c578eab73390a15868f75/multimodal_transformers/model/tabular_config.py
- License: Apache-2.0. A complete copy is retained beside the unmodified source snapshots. Git blob identities are verified in `SOURCE_METADATA.json`.

## Selected method

Table 1 defines text-keyed modality attention. Project each input stream to a common dimension. For text projection `u_t` and a projected candidate modality `u_j`, compute `e_j = LeakyReLU(a^T [u_t || u_j])`. Normalize the scores over modalities with softmax, then return their attention-weighted sum.

The official source includes raw categorical and numerical feature streams, with the text stream included among the attention candidates. It also supports a missing categorical or numerical stream. The source's output dimension equals its configured text-feature dimension.

The forward implementation uses a negative slope of **0.02**. A separate attribute declares 0.2 but is unused. The forward also ignores its allocated bias parameters. The adaptation follows the operative slope 0.02, uses no unused bias parameters, and applies the reference Glorot-uniform matrix initialization. There is no attention-branch dropout or normalization inside the selected official forward branch.

## Declared railway adaptation

Use two learned streams already available in the verified railway model: 128-dimensional text and 128-dimensional structured vectors. Project both to 256 dimensions, score the two candidates with a 512-dimensional attention vector, and return the weighted 256-dimensional sum. Apply the existing 256-dimensional LayerNorm and classifier afterward.

This preserves the railway text/structured encoders and classifier while changing the fusion operator. It is a **shared-encoder adaptation of the published modality-attention method**, not a reproduction of the authors' complete toolkit pipeline. Specifically:

- The categorical and numerical fields enter the existing structured encoder together rather than the toolkit's separate raw streams.
- Projection output is 256 to retain the existing classifier interface; the toolkit class couples this dimension to text-feature width.
- The existing post-fusion LayerNorm and classifier are retained; they are railway-pipeline choices.
- Training uses the recorded railway temporal split and fixed cap-20 protocol, rather than the paper's dataset/backbone/training setup.
- The original token-level cross-attention, projected residual increment, and vector gate are frozen and inactive in this comparator. They remain stored for legacy initializer identity.

The new attention uses modality-level vectors, with text as its query. VCF instead uses a structured query over text-token states to produce a projected increment, then adds a dimension-wise gated increment to a concatenated anchor. They are distinct fusion mechanisms.

## Initialization and runtime tests

Construct the full legacy model first and verify its exact per-seed fresh-state fingerprint against the accepted parent. Preserve all common parameters. Initialize the new fusion head under isolated seed `2000000 + fit_seed`, restoring Python, NumPy, Torch CPU and CUDA random streams afterward. The common-state hash excludes all fusion children except the retained LayerNorm, and this definition is recorded in each initializer receipt.

`published_attention.py` provides `build_model(ctx, seed, mode)`, `forward_for_mode(...)`, and `runtime_self_test(ctx, out)`. The only mode is `published_attention`. It relies on the unchanged `ablation_model.py` helper functions for random-state preservation and state hashing. The standalone runtime test needs only Torch and NumPy and reads no actual dataset or backbone.

No Torch or GPU execution was available in the preparation workspace. Python 3.8 syntax checks passed. Mandatory server tests cover algebra, attention normalization, uniform-weight behavior, projection-zero behavior, repeated initialization, random-state preservation, inactive-branch freezing, and gradient activity.

## Alternative source method examined but not selected

The toolkit also implements `gating_on_cat_and_num_feats_then_sum`, based on Rahman et al. (2020). It uses text-dependent ReLU gates, dropout 0.1, and `beta=0.2` by default. Its residual scale is norm-limited relative to text features, unlike VCF's unbounded projected increment. It does not use a sigmoid gate by default. The official norm division has no epsilon, so a zero residual can create an undefined ratio; a robust adaptation would need an explicitly documented numerical convention. This method is a possible future comparator, but it is not silently substituted for the selected attention operator.

No results have been obtained for the new published-attention comparator. Its inclusion provides a documented learned-fusion reference; it does not by itself establish novelty, resolve independent-data gaps, or guarantee journal suitability.
