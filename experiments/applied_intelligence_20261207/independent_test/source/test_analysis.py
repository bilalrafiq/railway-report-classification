"""Frozen paired component-bootstrap analysis for the complete independent test.

This module imports no model packages and chooses no model or checkpoint.  The
production entry point requires all thirty prespecified neural predictors and
both fixed CPU baselines.  Components, rather than individual reviews, are the
resampling units.  Each neural condition is the mean of five separately fitted
seed scores, not a probability ensemble or a pooled five-times-larger sample.
"""
import hashlib
import json
import statistics

import numpy as np

MODES = ("text", "concat", "gated", "ungated", "scalar", "published_attention")
SEEDS = (65, 66, 67, 68, 69)
BASELINES = ("majority", "structured_logistic")
PREDICTOR_KEYS = tuple("seed_{}/{}".format(seed, mode) for seed in SEEDS for mode in MODES) + tuple(
    "baseline/" + mode for mode in BASELINES)
CONTRAST_MODES = ("ungated", "scalar", "concat", "text", "published_attention")
CONTRAST_KEYS = tuple("gated_minus_" + mode for mode in CONTRAST_MODES)
REPLICATES = 20000
BOOTSTRAP_SEED = 20261207
CHUNK_SIZE = 256
TEST_ROWS = 3396
TEST_COMPONENTS = 176
TEST_CLASS_SUPPORT = (615, 2781)
ANALYSIS_VERSION = "independent_clothing_component_bootstrap_v1_20261207"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def _canonical_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def _hex64(value):
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def macro_f1_from_confusions(confusions):
    """Vectorized binary macro-F1, with both labels fixed even for empty classes."""
    cm = np.asarray(confusions, dtype=np.float64)
    need(cm.ndim >= 2 and cm.shape[-2:] == (2, 2)
         and np.isfinite(cm).all() and (cm >= 0).all(), "Invalid binary confusion matrices")
    true_support = cm.sum(axis=-1)
    predicted_support = cm.sum(axis=-2)
    true_positives = np.stack([cm[..., 0, 0], cm[..., 1, 1]], axis=-1)
    denominator = true_support + predicted_support
    class_f1 = np.divide(2.0 * true_positives, denominator,
                         out=np.zeros_like(true_positives), where=denominator > 0)
    return class_f1.mean(axis=-1)


def metrics_from_confusion(confusion):
    cm = np.asarray(confusion)
    need(cm.shape == (2, 2) and cm.dtype.kind in "iu"
         and (cm >= 0).all() and cm.sum() > 0, "Invalid point confusion matrix")
    classwise = []
    for label in (0, 1):
        support = int(cm[label].sum())
        positives = int(cm[:, label].sum())
        tp = int(cm[label, label])
        classwise.append({"label": label, "support": support,
            "precision": tp / positives if positives else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (support + positives) if support + positives else 0.0})
    return {"macro_f1": sum(row["f1"] for row in classwise) / 2,
            "accuracy": float(np.trace(cm) / cm.sum()),
            "confusion_matrix": [[int(value) for value in row] for row in cm],
            "classwise": classwise}


def _validate_one(prediction):
    need(isinstance(prediction, dict) and {"identities", "truth", "predicted", "probabilities"}
         <= set(prediction), "A parsed prediction object is incomplete")
    identities = prediction["identities"]
    need(len(identities) == TEST_ROWS, "Frozen independent test row count differs")
    seen, groups, lookup = set(), set(), {}
    for i, identity in enumerate(identities):
        need(isinstance(identity, (tuple, list)) and len(identity) == 2,
             "Invalid independent-test identity pair")
        example, group = identity
        need(isinstance(example, str) and example and all(c in "0123456789" for c in example)
             and example not in seen and _hex64(group), "Invalid or repeated independent-test identity")
        seen.add(example)
        groups.add(group)
        lookup[example] = (group, i)
    need(len(groups) == TEST_COMPONENTS, "Frozen independent test component count differs")
    truth, predicted = np.asarray(prediction["truth"]), np.asarray(prediction["predicted"])
    probability = np.asarray(prediction["probabilities"], dtype=np.float64)
    need(truth.shape == predicted.shape == (TEST_ROWS,) and truth.dtype.kind in "iu"
         and predicted.dtype.kind in "iu" and np.isin(truth, (0, 1)).all()
         and np.isin(predicted, (0, 1)).all(), "Independent-test classes must be integer zero/one")
    truth = truth.astype(np.int64, copy=False)
    predicted = predicted.astype(np.int64, copy=False)
    need(np.array_equal(np.bincount(truth, minlength=2), TEST_CLASS_SUPPORT),
         "Frozen independent-test class support differs")
    need(probability.shape == (TEST_ROWS, 2) and np.isfinite(probability).all()
         and (probability >= 0).all() and (probability <= 1).all()
         and np.all(np.abs(probability.sum(axis=1) - 1.0) <= 1e-5)
         and np.array_equal(probability.argmax(axis=1), predicted),
         "Invalid independent-test probabilities or argmax")
    return lookup, truth, predicted


def component_confusions(predictions):
    """Authenticate the complete paired cohort and return [predictor,group,2,2]."""
    need(isinstance(predictions, dict) and set(predictions) == set(PREDICTOR_KEYS),
         "All thirty prespecified neural predictors and both baselines are required")
    base_lookup, base_truth, unused_predicted = _validate_one(predictions[PREDICTOR_KEYS[0]])
    examples = sorted(base_lookup, key=lambda value: (int(value), value))
    groups = sorted({base_lookup[example][0] for example in examples})
    group_to_index = {group: i for i, group in enumerate(groups)}
    group_index = np.asarray([group_to_index[base_lookup[example][0]] for example in examples], dtype=np.int64)
    truth = np.asarray([base_truth[base_lookup[example][1]] for example in examples], dtype=np.int64)
    counts = np.zeros((len(PREDICTOR_KEYS), len(groups), 2, 2), dtype=np.int64)
    for model_index, key in enumerate(PREDICTOR_KEYS):
        lookup, observed_truth, predicted = _validate_one(predictions[key])
        need(set(lookup) == set(examples), "Predictors use different independent-test examples")
        order = [lookup[example][1] for example in examples]
        need(all(lookup[example][0] == base_lookup[example][0] for example in examples)
             and np.array_equal(observed_truth[order], truth),
             "Predictors disagree on the test group assignment or labels")
        np.add.at(counts[model_index], (group_index, truth, predicted[order]), 1)
    identities = [[example, base_lookup[example][0], int(label)] for example, label in zip(examples, truth)]
    metadata = {"test_records": TEST_ROWS, "test_components": TEST_COMPONENTS,
                "class_support": {str(k): TEST_CLASS_SUPPORT[k] for k in (0, 1)},
                "evaluation_identity_sha256": hashlib.sha256(_canonical_bytes(identities)).hexdigest(),
                "component_order_sha256": hashlib.sha256(_canonical_bytes(groups)).hexdigest()}
    return counts, metadata


def weighted_component_macro_f1(counts, weights):
    """Macro-F1 for explicit shared component multiplicities, used by the bootstrap."""
    counts = np.asarray(counts)
    weights = np.asarray(weights)
    need(counts.ndim == 4 and counts.shape[-2:] == (2, 2) and counts.dtype.kind in "iu"
         and (counts >= 0).all(), "Invalid per-component confusion counts")
    need(weights.ndim == 2 and weights.shape[1] == counts.shape[1] and weights.dtype.kind in "iu"
         and (weights >= 0).all(), "Invalid component multiplicities")
    # All feasible counts here are small integers, exactly representable in
    # float64. Using a shared matrix product keeps the predictors paired.
    flat = counts.transpose(1, 0, 2, 3).reshape(counts.shape[1], -1).astype(np.float64)
    sampled = (weights.astype(np.float64) @ flat).reshape(weights.shape[0], counts.shape[0], 2, 2)
    return macro_f1_from_confusions(sampled)


def bootstrap_component_metrics(counts, replicates=REPLICATES, seed=BOOTSTRAP_SEED, chunk_size=CHUNK_SIZE):
    """Draw paired whole-component resamples; configurable sizes are for unit tests.

    Production analyze/summarize_predictions expose no overrides and always use
    the frozen 20,000 replicates and seed. The flattened draw stream is identical
    for different chunk sizes; its canonical little-endian SHA is recorded.
    """
    counts = np.asarray(counts)
    need(counts.ndim == 4 and counts.shape[-2:] == (2, 2) and counts.dtype.kind in "iu"
         and counts.shape[0] > 0 and counts.shape[1] > 0 and (counts >= 0).all(),
         "Invalid component confusion-count tensor")
    need(type(replicates) is int and replicates > 0 and type(seed) is int and seed >= 0
         and type(chunk_size) is int and 1 <= chunk_size <= 512,
         "Invalid component-bootstrap specification")
    rng = np.random.default_rng(seed)
    need(type(rng.bit_generator).__name__ == "PCG64", "Unexpected NumPy bootstrap generator")
    groups, predictors = counts.shape[1], counts.shape[0]
    sampled_scores = np.empty((replicates, predictors), dtype=np.float64)
    draw_digest = hashlib.sha256()
    for start in range(0, replicates, chunk_size):
        n = min(chunk_size, replicates - start)
        draws = rng.integers(0, groups, size=(n, groups), dtype=np.int64)
        draw_digest.update(draws.astype("<i8", copy=False).tobytes(order="C"))
        weights = np.zeros((n, groups), dtype=np.int64)
        np.add.at(weights, (np.repeat(np.arange(n), groups), draws.reshape(-1)), 1)
        sampled_scores[start:start + n] = weighted_component_macro_f1(counts, weights)
    need(np.isfinite(sampled_scores).all(), "Bootstrap produced a nonfinite score")
    return sampled_scores, {"replicates": replicates, "seed": seed,
        "rng": "numpy.random.default_rng / PCG64", "draws_per_replicate": groups,
        "computation_chunk_size": chunk_size, "draw_stream_independent_of_chunk_size": True,
        "component_draws_sha256_little_endian_int64": draw_digest.hexdigest(),
        "replicates_dropped": 0}


def _description(values):
    values = [float(value) for value in values]
    return {"values": values, "mean": statistics.mean(values),
            "sample_standard_deviation": statistics.stdev(values)}


def summarize_predictions(predictions):
    """Analyze exactly the frozen complete comparison; no adjustable test choices."""
    counts, cohort = component_confusions(predictions)
    per_predictor = {key: metrics_from_confusion(counts[i].sum(axis=0))
                     for i, key in enumerate(PREDICTOR_KEYS)}
    key_to_index = {key: i for i, key in enumerate(PREDICTOR_KEYS)}
    conditions = {}
    for mode in MODES:
        keys = ["seed_{}/{}".format(seed, mode) for seed in SEEDS]
        rows = [per_predictor[key] for key in keys]
        classwise = [{"label": label, "support": TEST_CLASS_SUPPORT[label],
            **{metric: statistics.mean(row["classwise"][label][metric] for row in rows)
               for metric in ("precision", "recall", "f1")}} for label in (0, 1)]
        conditions[mode] = {"seed_order": list(SEEDS), **_description([r["macro_f1"] for r in rows]),
            "accuracy": _description([r["accuracy"] for r in rows]), "mean_classwise": classwise,
            "predictors": keys}
    baselines = {mode: per_predictor["baseline/" + mode] for mode in BASELINES}
    samples, bootstrap = bootstrap_component_metrics(counts)
    sampled_means = {mode: samples[:, [key_to_index["seed_{}/{}".format(seed, mode)] for seed in SEEDS]].mean(axis=1)
                     for mode in MODES}
    contrasts = {}
    for mode, contrast in zip(CONTRAST_MODES, CONTRAST_KEYS):
        differences = [per_predictor["seed_{}/gated".format(seed)]["macro_f1"]
                       - per_predictor["seed_{}/{}".format(seed, mode)]["macro_f1"] for seed in SEEDS]
        point = statistics.mean(differences)
        sampled_difference = sampled_means["gated"] - sampled_means[mode]
        lower, upper = np.quantile(sampled_difference, [.005, .995], method="linear")
        contrasts[contrast] = {"seed_order": list(SEEDS), "paired_seed_differences": differences,
            "mean_difference": point, "mean_difference_percentage_points": 100 * point,
            "positive_seed_differences": sum(value > 0 for value in differences),
            "negative_seed_differences": sum(value < 0 for value in differences),
            "zero_seed_differences": sum(value == 0 for value in differences),
            "bootstrap_interval_nominal_99": {"lower": float(lower), "upper": float(upper),
                "lower_percentage_points": 100 * float(lower), "upper_percentage_points": 100 * float(upper)}}
    bootstrap.update({"resampling_unit": "frozen connected component",
        "component_order": "lexicographic group_id", "component_order_sha256": cohort["component_order_sha256"],
        "all_rows_in_drawn_components_retained_with_multiplicity": True,
        "replicate_row_count_policy": "May vary with sampled component sizes; no row-count normalization, truncation or padding",
        "same_component_draws_for_all_32_predictors": True,
        "neural_condition_statistic": "mean of five separately computed seed macro-F1 values, without pooling cases or probability ensembling",
        "percentile_quantiles": [.005, .995], "quantile_method": "linear",
        "nominal_contrast_interval_confidence": .99, "primary_contrasts": list(CONTRAST_KEYS),
        "nominal_familywise_confidence": .95,
        "multiplicity": "Five prespecified contrasts; 99% intervals use nominal Bonferroni 95% familywise framing. Bootstrap coverage is approximate, not a finite-sample guarantee.",
        "empty_class_policy": "Two fixed classes; zero precision/recall/F1 denominators yield zero; no resample filtering",
        "scope": "Conditional on this frozen test split and these fitted models/seeds; no resampling of training seeds or claim of population-wide uncertainty"})
    result = {"analysis_version": ANALYSIS_VERSION, "metric": "Held-out test macro-F1",
        "predictors_complete": 32, **cohort, "conditions": conditions, "baselines": baselines,
        "per_predictor": per_predictor, "primary_contrasts": contrasts, "bootstrap": bootstrap,
        "test_evaluated": True, "analysis_selects_no_model": True,
        "limitations": ["Five neural seeds are separately fitted predictors, not five independent test populations.",
            "Component bootstrap is conditional on the frozen corpus split and fitted seeds; percentile coverage is approximate.",
            "Exact normalized-body/product grouping does not detect all near duplicates or paraphrases.",
            "This product-grouped task has no timestamps and does not establish future railway performance or methodological novelty."]}
    # Fail before output if a NumPy scalar, nonfinite value or unsupported object
    # slipped into the deterministic JSON result.
    json.dumps(result, allow_nan=False)
    return result


def analyze(predictions):
    return summarize_predictions(predictions)
