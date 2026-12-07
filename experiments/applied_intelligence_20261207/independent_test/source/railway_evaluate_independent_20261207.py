#!/usr/bin/env python3
"""Evaluate every frozen selected clothing model. No training, tuning or selection."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import time
from types import SimpleNamespace
import uuid

HERE = Path(__file__).resolve().parent
DEPENDENCY = HERE / "training_dependency"
TRAINING_PROTOCOL_SHA = "d4a1ab2b37d2ace89888469f1ae8645758a071eeec371358a04efaafb6ab05d5"
TEST_SHA = "3f6f4c85a37801ec5a82fdaedc466e0e9196c8c72e55f0f68b394a107bae9f00"
MODES = ("text", "concat", "gated", "ungated", "scalar", "published_attention")
SEEDS = (65, 66, 67, 68, 69)
NEURAL_KEYS = tuple("seed_{}/{}".format(seed, mode) for seed in SEEDS for mode in MODES)
BASELINE_KEYS = ("baseline/majority", "baseline/structured_logistic")
MODEL_KEYS = NEURAL_KEYS + BASELINE_KEYS
CONTRASTS = ["gated_minus_ungated", "gated_minus_scalar", "gated_minus_concat",
             "gated_minus_text", "gated_minus_published_attention"]


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b""):
            value.update(block)
    return value.hexdigest()


def safe_file(root, relative):
    need(isinstance(relative, str), "Invalid file reference")
    q = PurePosixPath(relative)
    need(q.parts and not q.is_absolute() and ".." not in q.parts and "\\" not in relative,
         "File path escapes its owner")
    result = Path(root)
    for part in q.parts:
        result = result / part
        need(not result.is_symlink(), "Symlinked input or artifact is not allowed")
    need(result.is_file(), "Missing required file: " + relative)
    return result


def owned_directory(root, relative):
    """Create only directories below this new output, rejecting symlink ancestors."""
    q = PurePosixPath(relative)
    need(q.parts and not q.is_absolute() and ".." not in q.parts and "\\" not in relative,
         "Output directory escapes this evaluation")
    current = Path(root)
    need(current.is_dir() and not current.is_symlink(), "Invalid evaluation output root")
    for part in q.parts:
        current = current / part
        need(not current.is_symlink(), "Output directory is symlinked")
        current.mkdir(exist_ok=True)
        need(current.is_dir(), "Output component is not a directory")
    return current


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_design(design, old_protocol):
    need(design["accepted_training_protocol_sha256"] == TRAINING_PROTOCOL_SHA
         and design["frozen_training_plan"] == old_protocol["design"]["planned_later_evaluation"],
         "The test stage differs from the plan frozen before training")
    need(design["seeds"] == list(SEEDS) and design["modes"] == list(MODES)
         and design["neural_checkpoints"] == 30
         and design["classical_baselines"] == ["majority", "structured_logistic"],
         "Frozen predictor inventory differs")
    need(design["test_records"] == 3396 and design["test_class_support"] == [615, 2781]
         and design["test_connected_components"] == 176
         and design["test_artifact_sha256"] == TEST_SHA
         and design["validation_records"] == 3396 and design["validation_connected_components"] == 175,
         "Frozen partition identity differs")
    need(design["batch_size"] == 8 and design["maximum_tokens"] == 256
         and design["validation_private_generator_seed_offset"] == 5000000
         and design["test_private_generator_seed_offset"] == 6000000
         and design["replay_atol"] == 1e-6 and design["replay_rtol"] == 1e-5
         and design["changed_classes_allowed"] == 0,
         "Frozen inference or replay policy differs")
    analysis = design["analysis"]
    need(analysis["bootstrap_replicates"] == 20000 and analysis["bootstrap_seed"] == 20261207
         and analysis["primary_contrasts"] == CONTRASTS
         and analysis["percentile_quantiles"] == [.005, .995]
         and analysis["quantile_method"] == "linear"
         and analysis["binary_classes"] == [0, 1] and analysis["zero_division"] == 0
         and analysis["components_per_replicate"] == 176,
         "Frozen paired component analysis differs")
    need(design["resources"] == {"fresh_free_disk_gib": 5, "reserve_free_disk_gib": 1,
                                "free_gpu_gib": 3}, "Inference resource policy differs")


def verify_package(root=HERE):
    manifest = read(safe_file(root, "SOURCE_MANIFEST.json"))
    need(manifest["format_version"] == 1 and manifest["self_excluded"] == "SOURCE_MANIFEST.json",
         "Invalid evaluation source manifest")
    required = {"railway_evaluate_independent_20261207.py", "test_records.py", "test_analysis.py",
                "TEST_EVALUATION_PROTOCOL.json", "ACCEPTED_TRAINING_EXPORT.json"}
    need(required <= set(manifest["files"]), "Evaluation package is incomplete")
    for name, item in manifest["files"].items():
        path = safe_file(root, name)
        need(sha(path) == item["sha256"] and path.stat().st_size == item["size_bytes"],
             "Evaluation source identity differs: " + name)
    design = read(root / "TEST_EVALUATION_PROTOCOL.json")
    old_protocol = read(root / "accepted_training/run_protocol.json")
    need(sha(root / "accepted_training/run_protocol.json") == TRAINING_PROTOCOL_SHA,
         "Accepted training protocol differs")
    validate_design(design, old_protocol)
    need(sha(root / "ACCEPTED_TRAINING_EXPORT.json") == design["accepted_training_export_sha256"],
         "Accepted training export proof differs")
    need(sha(root / "accepted_training/completion.json") == design["accepted_training_completion_sha256"]
         and sha(root / "accepted_training/validation_summary.json") == design["accepted_validation_summary_sha256"],
         "Accepted training completion or summary differs")
    return manifest, design


def authenticate_training(training, package_root, old_exporter):
    """Check the complete accepted history and every retained server weight byte."""
    proof = read(package_root / "ACCEPTED_TRAINING_EXPORT.json")
    need(proof["fits"] == 30 and proof["test_data_scored"] is False,
         "Accepted training proof has unexpected scope")
    identities = {}
    for name, item in proof["source_files"].items():
        path = safe_file(training, name)
        need(sha(path) == item["sha256"] and path.stat().st_size == item["size_bytes"],
             "Accepted training artifact changed: " + name)
        identities[str(path)] = item["sha256"]
    for name in ("run_protocol.json", "completion.json", "validation_summary.json",
                 "classical_baselines/completion.json"):
        need(safe_file(training, name).read_bytes()
             == safe_file(package_root / "accepted_training", name).read_bytes(),
             "Accepted training metadata changed: " + name)
    need(sha(training / "run_protocol.json") == TRAINING_PROTOCOL_SHA,
         "Training protocol identity differs")
    checked = old_exporter.verify_completed_study(training,
        package_root=package_root / "training_dependency", check_checkpoints=True)
    need(checked["files"] == proof["source_files"]
         and checked["checkpoints"] == proof["checkpoint_bytes_verified"],
         "Complete training inventory differs from the accepted export")
    for name, item in proof["checkpoint_bytes_verified"].items():
        path = safe_file(training, name)
        need(sha(path) == item["sha256"] and path.stat().st_size == item["size_bytes"],
             "Retained training checkpoint bytes differ: " + name)
        identities[str(path)] = item["sha256"]
    summary = read(training / "validation_summary.json")
    baseline = read(training / "classical_baselines/completion.json")
    bundle = checked["core"].checked_ref(training, baseline["model_bundle"])
    identities[str(bundle)] = baseline["model_bundle"]["sha256"]
    return summary, baseline, identities, checked


def frozen_selections(training, summary, baseline, records):
    neural = {}
    for seed in SEEDS:
        for mode in MODES:
            key = "seed_{}/{}".format(seed, mode)
            done = summary["results"][str(seed)][mode]
            neural[key] = {"seed": seed, "mode": mode, "best_epoch": done["best_epoch"],
                "checkpoint": done["best_checkpoint"],
                "training_completion": records.ref(training, training / key / "completion.json"),
                "initialization": done["initialization"],
                "selected_validation_predictions": done["best_validation_predictions"]}
    classical = {"majority": {"model_reference": records.ref(training,
                    training / "classical_baselines/completion.json"),
                    "class": baseline["majority_class_from_training"],
                    "selected_validation_predictions": baseline["results"]["majority"]["predictions"]},
        "structured_logistic": {"model_reference": baseline["model_bundle"],
                    "selected_validation_predictions": baseline["results"]["structured_logistic"]["predictions"]}}
    need(set(neural) == set(NEURAL_KEYS) and classical["majority"]["class"] == 1,
         "Frozen model selections differ")
    return neural, classical


def model_reference(key, protocol):
    if key in NEURAL_KEYS:
        return protocol["selected_models"][key]["checkpoint"]
    need(key in BASELINE_KEYS, "Unknown frozen predictor")
    return protocol["selected_baselines"][key.split("/")[1]]["model_reference"]


def validation_reference(key, protocol):
    if key in NEURAL_KEYS:
        return protocol["selected_models"][key]["selected_validation_predictions"]
    need(key in BASELINE_KEYS, "Unknown frozen predictor")
    return protocol["selected_baselines"][key.split("/")[1]]["selected_validation_predictions"]


def verify_replay_receipt(out, training, key, protocol, protocol_sha, records, np):
    path = safe_file(out, "pretest_validation/" + key + "/completion.json")
    done = read(path)
    need(done["status"] == "PRETEST_VALIDATION_REPLAY_PASSED"
         and done["run_protocol_sha256"] == protocol_sha and done["model_key"] == key
         and done["frozen_model"] == model_reference(key, protocol)
         and done["saved_validation_predictions"] == validation_reference(key, protocol),
         "Pretest validation replay identity differs: " + key)
    actual = records.saved_predictions(records.checked_ref(out, done["predictions"]), split="validation")
    archived = records.saved_predictions(records.checked_ref(training,
        done["saved_validation_predictions"]), split="validation")
    need(actual["identities"] == archived["identities"] and actual["truth"] == archived["truth"],
         "Pretest validation identities or labels differ")
    error = float(np.max(np.abs(np.asarray(actual["probabilities"]) - archived["probabilities"])))
    changed = int(np.count_nonzero(np.asarray(actual["predicted"]) != archived["predicted"]))
    need(changed == 0 and done["changed_classes"] == 0
         and np.allclose(actual["probabilities"], archived["probabilities"], atol=1e-6, rtol=1e-5)
         and abs(error - done["maximum_probability_absolute_error"]) <= 1e-12
         and done["atol"] == 1e-6 and done["rtol"] == 1e-5,
         "Pretest validation probabilities differ: " + key)
    records.check_scores(actual, done["metrics"])
    records.close(read(records.checked_ref(out, done["metrics_artifact"])), done["metrics"])
    if key in NEURAL_KEYS:
        need(done["checkpoint"] == model_reference(key, protocol), "Pretest checkpoint pointer differs")
    return done


def verify_test_receipt(out, key, protocol, protocol_sha, records, expected_ids=None, truth=None):
    done = read(safe_file(out, "test_predictions/" + key + "/completion.json"))
    need(done["status"] == "FROZEN_TEST_PREDICTIONS_COMPLETE"
         and done["run_protocol_sha256"] == protocol_sha and done["model_key"] == key
         and done["frozen_model"] == model_reference(key, protocol)
         and done["test_evaluated"] is True, "Frozen test prediction identity differs: " + key)
    saved = records.saved_predictions(records.checked_ref(out, done["predictions"]), split="test")
    if expected_ids is not None:
        need(saved["identities"] == expected_ids and saved["truth"] == truth,
             "Completed test identities/labels differ: " + key)
    records.check_scores(saved, done["metrics"])
    records.close(read(records.checked_ref(out, done["metrics_artifact"])), done["metrics"])
    return done, saved


def reserve_disk(out):
    need(shutil.disk_usage(out).free >= 1024 ** 3, "Less than 1 GiB reserve remains; preserve this output")


def fresh_selected_model(ctx, key, selection, training, training_proto_sha, old_fit, records):
    model, init = ctx.model_ops.build_model(ctx, selection["seed"], selection["mode"])
    recorded = read(records.checked_ref(training, selection["initialization"]))
    need({k: recorded[k] for k in init} == init,
         "Fresh binary initializer differs from the selected trained model: " + key)
    checkpoint = records.checked_ref(training, selection["checkpoint"])
    snapshot = ctx.io.load_checkpoint(checkpoint, selection["checkpoint"]["sha256"], ctx.torch)
    need(snapshot["mode"] == selection["mode"] and snapshot["seed"] == selection["seed"]
         and snapshot["run_protocol_sha256"] == training_proto_sha
         and snapshot["control"]["last_epoch"] == selection["best_epoch"],
         "Selected checkpoint payload identity differs: " + key)
    old_fit.load_model_checked(model, snapshot["model"], ctx.torch)
    del snapshot
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.eval()
    need(not any(module.training for module in model.modules()), "An inference module remains in training mode")
    return model


def infer(ctx, model, mode, dataset, identities, truth, seed, split):
    """Forward-only inference, with labels used solely for identity/metric checks."""
    from torch.utils.data import DataLoader
    offset = 5000000 if split == "validation" else 6000000
    generator = ctx.torch.Generator().manual_seed(offset + seed)
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0,
        collate_fn=ctx.collate, generator=generator)
    probability, observed_ids, observed_truth = [], [], []
    ctx.torch.cuda.synchronize(ctx.device)
    start = time.perf_counter()
    model.eval()
    with ctx.torch.no_grad():
        for batch in loader:
            nums, cats, ids, mask = [value.to(ctx.device) for value in batch[:4]]
            logits = ctx.model_ops.forward_for_mode(model, mode, nums, cats, ids, mask, ctx.torch)
            need(tuple(logits.shape) == (len(batch[4]), 2) and bool(ctx.torch.isfinite(logits).all()),
                 "Invalid frozen-model logits")
            probability.append(logits.softmax(-1).cpu().numpy())
            observed_ids.extend(zip(batch[5], batch[6]))
            observed_truth.extend(batch[4].tolist())
    ctx.torch.cuda.synchronize(ctx.device)
    need(observed_ids == identities and observed_truth == truth, "Inference identity/order/labels changed")
    return ctx.np.concatenate(probability).astype(ctx.np.float64), time.perf_counter() - start


def load_baseline_bundle(training, reference, processor, records):
    import joblib
    path = records.checked_ref(training, reference)
    # The payload is a locally fitted, hash-authenticated artifact from the
    # accepted run. No downloaded or unverified model object is deserialized.
    bundle = joblib.load(path)
    need(set(bundle) == {"estimator", "encoder", "processor", "predictor_policy", "classes"}
         and bundle["processor"] == processor and bundle["classes"] == [0, 1]
         and bundle["estimator"].classes_.tolist() == [0, 1],
         "Frozen structured baseline bundle differs")
    return bundle


def predict_baseline(key, rows, protocol, bundle, np):
    """The identical transformer is used for baseline validation replay and test."""
    need(key in BASELINE_KEYS, "Unknown frozen classical predictor")
    if key == "baseline/majority":
        majority = protocol["selected_baselines"]["majority"]["class"]
        need(majority == 1, "Recorded majority class differs")
        return np.asarray([[float(k == majority) for k in (0, 1)] for _ in rows], dtype=np.float64)
    from scipy.sparse import csr_matrix, hstack
    cats = np.asarray([row["categorical"] for row in rows], dtype=np.int64)
    numeric = csr_matrix(np.asarray([row["numeric"] for row in rows], dtype=np.float64))
    encoded = bundle["encoder"].transform(cats)
    features = hstack([numeric, encoded], format="csr")
    need(features.shape[1] == bundle["estimator"].n_features_in_, "Baseline feature order/dimensions differ")
    probability = bundle["estimator"].predict_proba(features)
    need(probability.shape == (len(rows), 2) and np.isfinite(probability).all(),
         "Frozen baseline probability shape/value differs")
    return probability


def commit_predictions(out, prefix, key, identities, truth, probability, records, io, split):
    reserve_disk(out)
    folder = owned_directory(out, prefix + "/" + key)
    tag = "generation_" + uuid.uuid4().hex[:12]
    csv_path, metric_path = folder / (tag + "_predictions.csv"), folder / (tag + "_metrics.json")
    records.write_predictions(csv_path, identities, truth, probability, split=split)
    computed = records.metrics(truth, probability)
    io.atomic_json(metric_path, computed)
    return folder, records.ref(out, csv_path), records.ref(out, metric_path), computed


def commit_replay(out, training, key, probability, identities, truth, seconds, protocol,
                  protocol_sha, records, io, np):
    archived_ref = validation_reference(key, protocol)
    archived = records.saved_predictions(records.checked_ref(training, archived_ref), split="validation")
    need(archived["identities"] == identities and archived["truth"] == truth,
         "Archived selected-validation identity differs")
    changed = int(np.count_nonzero(probability.argmax(1) != archived["predicted"]))
    error = float(np.max(np.abs(probability - archived["probabilities"])))
    need(changed == 0 and np.allclose(probability, archived["probabilities"], atol=1e-6, rtol=1e-5),
         "Selected validation replay failed before any test scoring: " + key)
    folder, prediction, sidecar, scores = commit_predictions(out, "pretest_validation", key,
        identities, truth, probability, records, io, "validation")
    done = {"status": "PRETEST_VALIDATION_REPLAY_PASSED", "model_key": key,
        "run_protocol_sha256": protocol_sha, "frozen_model": model_reference(key, protocol),
        "saved_validation_predictions": archived_ref, "predictions": prediction,
        "metrics_artifact": sidecar, "metrics": scores,
        "changed_classes": changed, "maximum_probability_absolute_error": error,
        "atol": 1e-6, "rtol": 1e-5, "inference_seconds": seconds,
        "test_evaluated": False, "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    if key in NEURAL_KEYS:
        done["checkpoint"] = model_reference(key, protocol)
    io.atomic_json(folder / "completion.json", done)
    verify_replay_receipt(out, training, key, protocol, protocol_sha, records, np)
    return done


def validation_barrier(ctx, out, training, protocol, protocol_sha, old_fit, records,
                       val_data, validation_rows, baseline_bundle):
    identities = [(row["example_id"], row["group_id"]) for row in validation_rows]
    truth = [row["label"] for row in validation_rows]
    committed_barrier = (out / "pretest_validation/completion.json").exists()
    for key in NEURAL_KEYS:
        receipt = out / "pretest_validation" / key / "completion.json"
        need(not receipt.is_symlink(), "Pretest completion pointer is symlinked")
        if receipt.exists():
            verify_replay_receipt(out, training, key, protocol, protocol_sha, records, ctx.np)
            continue
        need(not committed_barrier, "A committed pretest barrier has a missing neural replay; preserve the output")
        selection = protocol["selected_models"][key]
        print("PRETEST VALIDATION REPLAY " + key, flush=True)
        model = fresh_selected_model(ctx, key, selection, training, TRAINING_PROTOCOL_SHA, old_fit, records)
        probability, seconds = infer(ctx, model, selection["mode"], val_data,
            identities, truth, selection["seed"], "validation")
        commit_replay(out, training, key, probability, identities, truth, seconds,
                      protocol, protocol_sha, records, ctx.io, ctx.np)
        del model, probability
        gc.collect(); ctx.torch.cuda.empty_cache()
    for key in BASELINE_KEYS:
        need(not (out / "pretest_validation" / key / "completion.json").is_symlink(),
             "CPU pretest completion pointer is symlinked")
        if (out / "pretest_validation" / key / "completion.json").exists():
            verify_replay_receipt(out, training, key, protocol, protocol_sha, records, ctx.np)
            continue
        need(not committed_barrier, "A committed pretest barrier has a missing CPU replay; preserve the output")
        start = time.perf_counter()
        probability = predict_baseline(key, validation_rows, protocol, baseline_bundle, ctx.np)
        commit_replay(out, training, key, probability, identities, truth, time.perf_counter() - start,
                      protocol, protocol_sha, records, ctx.io, ctx.np)
    neural, baselines = {}, {}
    for key in MODEL_KEYS:
        verify_replay_receipt(out, training, key, protocol, protocol_sha, records, ctx.np)
        reference = records.ref(out, out / "pretest_validation" / key / "completion.json")
        (neural if key in NEURAL_KEYS else baselines)[key] = reference
    path = out / "pretest_validation/completion.json"
    need(not path.is_symlink(), "Pretest barrier pointer is symlinked")
    stable = {"status": "ALL_THIRTY_PRETEST_VALIDATION_REPLAYS_PASSED",
        "run_protocol_sha256": protocol_sha, "replays_completed": 30,
        "baseline_replays_completed": 2, "receipts": neural, "baseline_receipts": baselines,
        "test_evaluated": False}
    if path.exists():
        done = read(path)
        need({k: done[k] for k in stable} == stable, "Committed pretest barrier changed")
    else:
        done = dict(stable, completed_at_utc=datetime.now(timezone.utc).isoformat())
        ctx.io.atomic_json(path, done)
    print("ALL THIRTY NEURAL AND TWO CLASSICAL VALIDATION REPLAYS PASSED; TEST BARRIER COMPLETE.", flush=True)
    return records.ref(out, path)


def guard_exposure_registry(registry_path, out, protocol_sha=None):
    """A held-out snapshot can belong to only one immutable evaluation stage."""
    registry_path, out = Path(registry_path), Path(out)
    need(not registry_path.is_symlink(), "Held-out exposure registry is symlinked")
    if not registry_path.exists():
        return None
    need(registry_path.is_file(), "Held-out exposure registry is not a file")
    recorded = read(registry_path)
    original = recorded.get("output_folder", "unknown original output")
    need(recorded.get("status") == "FROZEN_TEST_EXPOSURE_REGISTERED"
         and recorded.get("format_version") == 1
         and recorded.get("test_artifact_sha256") == TEST_SHA
         and recorded.get("training_protocol_sha256") == TRAINING_PROTOCOL_SHA
         and recorded.get("output_folder") == str(out),
         "This held-out snapshot is already registered. Resume the original output: " + str(original))
    if protocol_sha is not None:
        need(recorded.get("evaluation_protocol_sha256") == protocol_sha,
             "The held-out snapshot belongs to a different evaluation protocol. Resume the original output: " + str(original))
    else:
        protocol_path = out / "run_protocol.json"
        need(protocol_path.is_file() and not protocol_path.is_symlink()
             and sha(protocol_path) == recorded.get("evaluation_protocol_sha256"),
             "Registered evaluation protocol is missing or changed. Preserve and resume the original output: " + str(original))
    return recorded


def commit_exposure_registry(registry_path, record):
    """Atomically install a complete new registry without replacing any existing file."""
    registry_path = Path(registry_path)
    temporary = registry_path.parent / ("." + registry_path.name + "." + uuid.uuid4().hex + ".tmp")
    data = (json.dumps(record, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    try:
        with temporary.open("xb") as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        # Hard-link installation is exclusive, including under an unexpected
        # external race. No existing exposure registry can be overwritten.
        os.link(str(temporary), str(registry_path))
        descriptor = os.open(str(registry_path.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()


def mark_test_exposure(out, protocol_sha, barrier, io, records, registry_path):
    """Commit conservative exposure before opening test records or making predictions."""
    accepted = read(records.checked_ref(out, barrier))
    need(accepted["status"] == "ALL_THIRTY_PRETEST_VALIDATION_REPLAYS_PASSED"
         and accepted["run_protocol_sha256"] == protocol_sha
         and accepted["replays_completed"] == 30 and accepted["baseline_replays_completed"] == 2
         and set(accepted["receipts"]) == set(NEURAL_KEYS)
         and set(accepted["baseline_receipts"]) == set(BASELINE_KEYS),
         "The complete pretest barrier is required before exposure")
    registry_path = Path(registry_path)
    need(not (out / "TEST_EXPOSURE.json").is_symlink(), "Test exposure pointer is symlinked")
    registry = guard_exposure_registry(registry_path, out, protocol_sha)
    if registry is None:
        need(not (out / "TEST_EXPOSURE.json").exists() and not (out / "test_predictions").exists()
             and not (out / "test_predictions").is_symlink(),
             "The held-out registry is missing for existing exposure/predictions. Preserve the original output and registry; do not start another stage")
        registry = {"status": "FROZEN_TEST_EXPOSURE_REGISTERED", "format_version": 1,
            "test_artifact_sha256": TEST_SHA, "training_protocol_sha256": TRAINING_PROTOCOL_SHA,
            "evaluation_protocol_sha256": protocol_sha, "output_folder": str(out),
            "started_at_utc": datetime.now(timezone.utc).isoformat()}
        commit_exposure_registry(registry_path, registry)
        need(read(registry_path) == registry, "New held-out registry did not commit completely")
    path = out / "TEST_EXPOSURE.json"
    stable = {"status": "TEST_SCORING_STARTED", "run_protocol_sha256": protocol_sha,
        "pretest_validation": barrier, "frozen_model_count": 32,
        "no_training_or_reselection": True,
        "registry_path": str(registry_path), "registry_sha256": sha(registry_path),
        "registry_record": registry,
        "first_scoring_started_at_utc": registry["started_at_utc"]}
    if path.exists():
        done = read(path)
        need({k: done[k] for k in stable} == stable, "Existing exposure record differs")
    else:
        done = dict(stable)
        io.atomic_json(path, done)
    need(accepted["completed_at_utc"] <= done["first_scoring_started_at_utc"],
         "Pretest barrier/exposure chronology differs")
    return records.ref(out, path)


def evaluate_all(ctx, out, training, protocol, protocol_sha, test_rows, test_data,
                 old_fit, records, baseline_bundle):
    identities = [(row["example_id"], row["group_id"]) for row in test_rows]
    truth = [row["label"] for row in test_rows]
    outputs, receipts = {}, {}
    for key in MODEL_KEYS:
        path = out / "test_predictions" / key / "completion.json"
        need(not path.is_symlink(), "Test completion pointer is symlinked")
        if path.exists():
            done, saved = verify_test_receipt(out, key, protocol, protocol_sha, records, identities, truth)
        else:
            print("FROZEN TEST INFERENCE " + key, flush=True)
            if key in NEURAL_KEYS:
                selected = protocol["selected_models"][key]
                model = fresh_selected_model(ctx, key, selected, training, TRAINING_PROTOCOL_SHA, old_fit, records)
                probability, seconds = infer(ctx, model, selected["mode"], test_data,
                    identities, truth, selected["seed"], "test")
                del model
                gc.collect(); ctx.torch.cuda.empty_cache()
            else:
                start = time.perf_counter()
                probability = predict_baseline(key, test_rows, protocol, baseline_bundle, ctx.np)
                seconds = time.perf_counter() - start
            folder, prediction, sidecar, scores = commit_predictions(out, "test_predictions", key,
                identities, truth, probability, records, ctx.io, "test")
            done = {"status": "FROZEN_TEST_PREDICTIONS_COMPLETE", "model_key": key,
                "run_protocol_sha256": protocol_sha, "frozen_model": model_reference(key, protocol),
                "predictions": prediction, "metrics_artifact": sidecar, "metrics": scores,
                "inference_seconds": seconds, "test_evaluated": True,
                "training_performed": False, "completed_at_utc": datetime.now(timezone.utc).isoformat()}
            ctx.io.atomic_json(folder / "completion.json", done)
            done, saved = verify_test_receipt(out, key, protocol, protocol_sha, records, identities, truth)
            del probability
        outputs[key] = saved
        receipts[key] = records.ref(out, path)
    need(set(outputs) == set(MODEL_KEYS), "Not all frozen test predictions are complete")
    return outputs, receipts


def main_run(args):
    sys.dont_write_bytecode = True
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "2"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    manifest, design = verify_package()
    work, repo, training, split, audit = (path.resolve(strict=True)
        for path in (args.work, args.repo, args.training, args.split, args.audit))
    out = args.out.parent.resolve(strict=True) / args.out.name
    need(out.parent == (work / "results").resolve() and out.name.startswith("independent_test_ai_")
         and not args.out.is_symlink() and out not in (training, split, audit)
         and all(path not in out.parents for path in (training, split, audit)),
         "Use a separate independent_test_ai_* output under work/results")
    need(out.is_dir() if args.resume else not out.exists(), "Fresh output exists or resume output is absent")
    need(shutil.disk_usage(out.parent).free >= (1 if args.resume else 5) * 1024 ** 3,
         "Insufficient disk: require 5 GiB for fresh launch or 1 GiB for resume")
    old_main = load(DEPENDENCY / "railway_train_independent_20261207.py", "_frozen_training_main")
    old_main.verify_package(DEPENDENCY)
    packages, fixed_inputs = old_main.environment_guards(repo,
        work / "pretrained_models/roberta-base-v10", root=DEPENDENCY)
    records = load(HERE / "test_records.py", "_frozen_test_records")
    need(tuple(records.MODEL_KEYS) == MODEL_KEYS, "Prediction helper inventory differs")
    io = load(DEPENDENCY / "dependencies/pilot_support.py", "_frozen_test_io")
    old_exporter = load(DEPENDENCY / "railway_export_independent_20261207.py", "_frozen_training_exporter")
    old_data = load(DEPENDENCY / "clothing_data.py", "_frozen_test_data")
    with ExitStack() as locks:
        global_lock = locks.enter_context((out.parent / "railway_next_stage_active.lock").open("a"))
        source_lock = locks.enter_context(safe_file(training, "clothing.lock").open("rb"))
        try:
            fcntl.flock(global_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(source_lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("A related experiment or the accepted training driver is still active")
        registry_path = out.parent / ("independent_clothing_holdout_" + TEST_SHA + ".json")
        # Catch accidental fresh-timestamp re-evaluation before any pretest
        # inference. A matching registered stage may only resume its protocol.
        guard_exposure_registry(registry_path, out)
        if not args.resume:
            out.mkdir(exist_ok=False)
        need(not (out / "test.lock").is_symlink(), "Evaluation lock is symlinked")
        run_lock = locks.enter_context((out / "test.lock").open("a"))
        fcntl.flock(run_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("OUTPUT=" + str(out), flush=True)
        print("Frozen evaluation of thirty selected neural checkpoints and two CPU baselines; no training or model selection.", flush=True)
        summary, baseline, training_inputs, checked = authenticate_training(training, HERE, old_exporter)
        verified = old_data.verify_and_load(split, audit, DEPENDENCY)
        import numpy as np
        import torch
        from transformers import AutoTokenizer
        environment = old_main.tensor_environment(torch, packages)
        environment["free_disk_bytes"] = shutil.disk_usage(out).free
        selected, classical = frozen_selections(training, summary, baseline, records)
        test_path = safe_file(split, "private_data/test.jsonl")
        need(sha(test_path) == TEST_SHA, "Frozen test artifact differs")
        inputs = {**fixed_inputs, **training_inputs}
        inputs.update(verified["input_identities"])
        code_hashes = {name: item["sha256"] for name, item in manifest["files"].items()}
        stable = {"study_version": design["study_version"], "design": design,
            "design_sha256": sha(HERE / "TEST_EVALUATION_PROTOCOL.json"),
            "source_manifest_sha256": sha(HERE / "SOURCE_MANIFEST.json"), "code_sha256": code_hashes,
            "training_folder": str(training), "split_folder": str(split), "audit_folder": str(audit),
            "training_protocol_sha256": TRAINING_PROTOCOL_SHA,
            "registry_path": str(registry_path),
            "training_completion": records.ref(training, training / "completion.json"),
            "selected_models": selected, "selected_baselines": classical,
            "test_artifact": {"path": str(test_path), "sha256": TEST_SHA, "size_bytes": test_path.stat().st_size},
            "input_sha256": inputs, "python": sys.version, "packages": packages,
            "backend": environment["backend"], "torch_threads": 2,
            "test_integrity_reconstruction": True, "test_model_loader_before_barrier": False,
            "test_models_frozen_before_exposure": True, "training_performed": False,
            "prior_historical_railway_test_access": True}
        protocol_path = out / "run_protocol.json"
        need(not protocol_path.is_symlink(), "Frozen run protocol is symlinked")
        if protocol_path.exists():
            need(args.resume, "Run protocol already exists; use the exact original output with --resume")
            protocol = read(protocol_path)
            need({key: protocol[key] for key in stable} == stable,
                 "Frozen evaluation code, data, environment or selected models differ")
        else:
            need(not (out / "TEST_EXPOSURE.json").exists() and not (out / "test_predictions").exists(),
                 "Test exposure exists without a committed protocol; preserve this output for diagnosis")
            protocol = dict(stable, created_at_utc=datetime.now(timezone.utc).isoformat())
            io.atomic_json(protocol_path, protocol)
        old_main.commit_preflight_metadata(out, environment, verified["verification"], io)
        protocol_sha = sha(protocol_path)
        guard_exposure_registry(registry_path, out, protocol_sha)
        load(DEPENDENCY / "dependencies/model_zoo.py", "model_zoo")
        original_model = load(DEPENDENCY / "dependencies/model.py", "_frozen_original_model")
        model_ops = load(DEPENDENCY / "clothing_model.py", "_frozen_binary_model")
        old_fit = load(DEPENDENCY / "clothing_fit.py", "_frozen_checkpoint_loader")
        ctx = SimpleNamespace(torch=torch, np=np, io=io, records=records, device=torch.device("cuda:0"),
            backbone=work / "pretrained_models/roberta-base-v10", original=DEPENDENCY / "dependencies",
            model_module=original_model, model_ops=model_ops, processor=verified["processor"],
            tokenizer=AutoTokenizer.from_pretrained(str(work / "pretrained_models/roberta-base-v10"),
                local_files_only=True))
        ctx.collate = old_data.make_collate(ctx)
        validation_rows = verified["validation_records"]
        validation_data = old_data.make_dataset(ctx, validation_rows)
        baseline_bundle = load_baseline_bundle(training,
            classical["structured_logistic"]["model_reference"], ctx.processor, records)
        barrier = validation_barrier(ctx, out, training, protocol, protocol_sha, old_fit,
            records, validation_data, validation_rows, baseline_bundle)
        exposure = mark_test_exposure(out, protocol_sha, barrier, io, records, registry_path)
        # This is the first test model-record load. The complete barrier,
        # analysis and every model choice were committed beforehand.
        need(sha(test_path) == TEST_SHA, "Test artifact changed before model-record loading")
        test_rows = old_data._read_model_records(test_path)
        test_ids, test_groups = old_data.validate_model_records(test_rows, ctx.processor,
                                                               *old_data.PARTITIONS["test"])
        need(not test_ids & {row["example_id"] for row in verified["train_records"] + validation_rows}
             and not test_groups & {row["group_id"] for row in verified["train_records"] + validation_rows},
             "Frozen test identity/group overlap")
        test_data = old_data.make_dataset(ctx, test_rows)
        outputs, prediction_receipts = evaluate_all(ctx, out, training, protocol, protocol_sha,
            test_rows, test_data, old_fit, records, baseline_bundle)
        analysis = load(HERE / "test_analysis.py", "_frozen_cluster_analysis")
        print("ANALYZING FROZEN TEST: 20000 paired connected-component bootstrap replicates.", flush=True)
        result = dict(analysis.analyze(outputs), run_protocol_sha256=protocol_sha,
                      result_receipts=prediction_receipts)
        result_path = out / "test_summary.json"
        need(not result_path.is_symlink(), "Frozen result summary is symlinked")
        if result_path.exists():
            records.close(read(result_path), result, "Existing frozen test summary differs")
        else:
            io.atomic_json(result_path, result)
        verify_package()
        for path, expected in inputs.items():
            need(sha(Path(path)) == expected, "An accepted input changed during frozen evaluation: " + path)
        stable_done = {"status": "INDEPENDENT_TEST_EVALUATION_COMPLETE", "run_protocol_sha256": protocol_sha,
            "test_predictions_completed": 32, "test_summary": records.ref(out, result_path),
            "pretest_validation": barrier, "test_exposure": exposure,
            "result_receipts": prediction_receipts, "test_evaluated": True,
            "training_performed": False, "prior_historical_railway_test_access": True,
            "models_or_hyperparameters_selected_from_test": False}
        done_path = out / "completion.json"
        need(not done_path.is_symlink(), "Final evaluation pointer is symlinked")
        if done_path.exists():
            done = read(done_path)
            need({key: done[key] for key in stable_done} == stable_done, "Existing final evaluation receipt differs")
        else:
            done = dict(stable_done, completed_at_utc=datetime.now(timezone.utc).isoformat())
            io.atomic_json(done_path, done)
        print("INDEPENDENT_TEST_EVALUATION_COMPLETE", flush=True)
        print("RESULTS=" + str(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("/home/lab2439/Work/bilal/railway_revision"))
    parser.add_argument("--repo", type=Path, default=Path("/home/lab2439/railway-upload-VOJogJ"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        main_run(args)
        return 0
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print("STOPPED: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        print("Preserve this new output and the complete log. Accepted training and data files were not written.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
