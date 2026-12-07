#!/usr/bin/env python3
"""Verify/export the frozen independent test stage; never imports a model package."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import sys
import uuid

import zipfile

HERE = Path(__file__).resolve().parent


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe_file(root, relative):
    need(isinstance(relative, str), "Invalid artifact path")
    q = PurePosixPath(relative)
    need(q.parts and not q.is_absolute() and ".." not in q.parts and "\\" not in relative,
         "Unsafe artifact path")
    path = Path(root)
    for part in q.parts:
        path = path / part
        need(not path.is_symlink(), "Symlinked artifact")
    need(path.is_file() and Path(root).resolve() in path.resolve().parents, "Missing artifact: " + relative)
    return path


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def verify_package(protocol, package_root):
    path = safe_file(package_root, "SOURCE_MANIFEST.json")
    need(sha(path) == protocol["source_manifest_sha256"], "Source manifest differs from test protocol")
    manifest = read(path)
    need(set(manifest["files"]) == set(protocol["code_sha256"]), "Test source inventory differs")
    for name, expected in protocol["code_sha256"].items():
        actual = safe_file(package_root, name)
        need(sha(actual) == expected == manifest["files"][name]["sha256"]
             and actual.stat().st_size == manifest["files"][name]["size_bytes"],
             "Test source differs: " + name)
    need({"test_records.py", "test_analysis.py", "TEST_EVALUATION_PROTOCOL.json",
          "railway_export_test_20261207.py", "ACCEPTED_TRAINING_EXPORT.json"}
         <= set(protocol["code_sha256"]), "Missing test-stage verification source")
    need(protocol["design"] == read(package_root / "TEST_EVALUATION_PROTOCOL.json")
         and protocol["design_sha256"] == sha(package_root / "TEST_EVALUATION_PROTOCOL.json"),
         "Frozen test analysis design differs")
    need(protocol["test_artifact"]["sha256"] == protocol["design"]["test_artifact_sha256"],
         "Test artifact differs from the frozen design")
    return manifest


def utc_time(value):
    need(isinstance(value, str), "Missing stage timestamp")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    need(result.tzinfo is not None, "Stage timestamp must include a timezone")
    return result


def _training_selection(protocol, package_root, records, check_model_bytes=True):
    """Authenticate prior exported records and freeze exactly their selected models."""
    training = Path(protocol["training_folder"])
    need(training.is_absolute() and training.is_dir(), "Original completed training folder is required")
    accepted = read(package_root / "ACCEPTED_TRAINING_EXPORT.json")
    need(accepted["status"] == "INDEPENDENT_TASK_REVIEW_EXPORT_COMPLETE" and accepted["fits"] == 30
         and accepted["test_data_scored"] is False
         and sha(training / "run_protocol.json") == protocol["training_protocol_sha256"]
         == accepted["run_protocol_sha256"], "Accepted training identity differs")
    for name, item in accepted["source_files"].items():
        path = records.safe_file(training, name)
        need(sha(path) == item["sha256"] and path.stat().st_size == item["size_bytes"],
             "Accepted training artifact differs: " + name)
    for name in ("run_protocol.json", "completion.json", "validation_summary.json",
                 "classical_baselines/completion.json"):
        need((package_root / "accepted_training" / name).read_bytes()
             == records.safe_file(training, name).read_bytes(), "Accepted training metadata copy differs")
    train_protocol = read(training / "run_protocol.json")
    need(protocol["test_artifact"]["sha256"] in train_protocol["input_sha256"].values(),
         "Test artifact is absent from the accepted training input identities")
    for name, expected in train_protocol["code_sha256"].items():
        need(sha(records.safe_file(package_root / "training_dependency", name)) == expected,
             "Prior training dependency differs: " + name)
    need(sha(package_root / "training_dependency/SOURCE_MANIFEST.json")
         == train_protocol["source_manifest_sha256"], "Prior source manifest differs")
    done = read(training / "completion.json")
    baseline = read(training / "classical_baselines/completion.json")
    need(done["status"] == "INDEPENDENT_TASK_TRAINING_COMPLETE" and done["fits_completed"] == 30
         and done["test_evaluated"] is False and baseline["status"] == "CLASSICAL_BASELINES_COMPLETE"
         and baseline["test_evaluated"] is False, "Original training or baselines incomplete")
    need(set(protocol["selected_models"]) == set(records.NEURAL_KEYS), "Frozen neural model set differs")
    expected, selected_bytes = {}, {}
    for key in records.NEURAL_KEYS:
        seed_text, mode = key.split("/")
        seed = int(seed_text[5:])
        receipt_ref = done["fit_receipts"][str(seed)][mode]
        receipt = records.read(records.checked_ref(training, receipt_ref))
        need(receipt["status"] == "CLOTHING_FIT_COMPLETE" and receipt["seed"] == seed
             and receipt["mode"] == mode and receipt["run_protocol_sha256"] == protocol["training_protocol_sha256"]
             and receipt["test_evaluated"] is False, "Original selected fit identity differs")
        choice = {"seed": seed, "mode": mode, "checkpoint": receipt["best_checkpoint"],
                  "training_completion": receipt_ref, "initialization": receipt["initialization"],
                  "selected_validation_predictions": receipt["best_validation_predictions"],
                  "best_epoch": receipt["best_epoch"]}
        need(protocol["selected_models"][key] == choice, "Frozen checkpoint selection differs: " + key)
        records.checked_ref(training, choice["initialization"])
        expected[key] = receipt
        reference = choice["checkpoint"]
        need(reference["path"] in accepted["checkpoint_bytes_verified"]
             and accepted["checkpoint_bytes_verified"][reference["path"]]["sha256"] == reference["sha256"],
             "Selected checkpoint is absent from accepted byte receipts")
        if check_model_bytes:
            path = records.checked_ref(training, reference)
            selected_bytes[reference["path"]] = {"sha256": reference["sha256"], "size_bytes": path.stat().st_size}
    frozen_baselines = {
        "majority": {"model_reference": done["classical_baselines"], "class": baseline["majority_class_from_training"],
                     "selected_validation_predictions": baseline["results"]["majority"]["predictions"]},
        "structured_logistic": {"model_reference": baseline["model_bundle"],
                     "selected_validation_predictions": baseline["results"]["structured_logistic"]["predictions"]}}
    need(protocol["selected_baselines"] == frozen_baselines and frozen_baselines["majority"]["class"] == 1,
         "Frozen CPU baseline selection differs")
    if check_model_bytes:
        path = records.checked_ref(training, baseline["model_bundle"])
        selected_bytes[baseline["model_bundle"]["path"]] = {"sha256": sha(path), "size_bytes": path.stat().st_size}
    return training, expected, baseline, selected_bytes


def _generation_artifacts(folder, receipt, prefix, split, records, committed):
    predictions = records.checked_ref(folder, receipt["predictions"])
    metric_path = records.checked_ref(folder, receipt["metrics_artifact"])
    need(predictions.parent == folder / prefix and metric_path.parent == folder / prefix,
         "Prediction generation is outside its owned model directory")
    tag = predictions.name
    need(tag.startswith("generation_") and tag.endswith("_predictions.csv")
         and metric_path.name == tag.replace("_predictions.csv", "_metrics.json"),
         "Prediction/metric generation names differ")
    generation = tag[len("generation_"):-len("_predictions.csv")]
    need(len(generation) == 12 and all(c in "0123456789abcdef" for c in generation),
         "Invalid immutable prediction generation")
    parsed = records.saved_predictions(predictions, split=split)
    records.check_scores(parsed, receipt["metrics"])
    records.close(records.read(metric_path), receipt["metrics"], "Metric sidecar differs")
    committed.update([receipt["predictions"]["path"], receipt["metrics_artifact"]["path"]])
    return parsed


def _check_replay(parsed, old, receipt, records):
    need(parsed["identities"] == old["identities"] and parsed["truth"] == old["truth"],
         "Pretest validation identities or labels differ")
    changed = sum(a != b for a, b in zip(parsed["predicted"], old["predicted"]))
    maximum = max(abs(a - b) for first, second in zip(parsed["probabilities"], old["probabilities"])
                  for a, b in zip(first, second))
    need(changed == receipt["changed_classes"] == 0 and receipt["atol"] == 1e-6
         and receipt["rtol"] == 1e-5 and abs(maximum - receipt["maximum_probability_absolute_error"]) <= 1e-12,
         "Pretest validation replay error record differs")
    need(all(abs(a - b) <= 1e-6 + 1e-5 * abs(b)
             for first, second in zip(parsed["probabilities"], old["probabilities"])
             for a, b in zip(first, second)), "Pretest validation replay probabilities differ")


def _allowed(relative, records):
    if relative in {"run_protocol.json", "environment.json", "input_verification.json", "TEST_EXPOSURE.json",
                    "test_summary.json", "completion.json", "pretest_validation/completion.json"}:
        return True
    q = PurePosixPath(relative)
    if len(q.parts) == 4 and q.parts[0] in ("pretest_validation", "test_predictions"):
        key = "/".join(q.parts[1:3])
        if key not in records.MODEL_KEYS:
            return False
        return q.name == "completion.json" or (q.name.startswith("generation_") and
            (q.name.endswith("_predictions.csv") or q.name.endswith("_metrics.json")))
    return False


def verify_exposure_registry(protocol, exposure, protocol_sha, folder, check_bytes=True):
    """Authenticate the immutable once-stage registry and its embedded review copy."""
    artifact = protocol["test_artifact"]
    path = Path(protocol["registry_path"])
    expected_path = folder.parent / ("independent_clothing_holdout_" + artifact["sha256"] + ".json")
    need(path.is_absolute() and path == expected_path and exposure["registry_path"] == str(path),
         "Test exposure registry path differs")
    registry = exposure["registry_record"]
    need(set(registry) == {"status", "format_version", "test_artifact_sha256", "training_protocol_sha256",
         "evaluation_protocol_sha256", "output_folder", "started_at_utc"}
         and registry["status"] == "FROZEN_TEST_EXPOSURE_REGISTERED" and registry["format_version"] == 1
         and registry["test_artifact_sha256"] == artifact["sha256"]
         and registry["training_protocol_sha256"] == protocol["training_protocol_sha256"]
         and registry["evaluation_protocol_sha256"] == protocol_sha
         and registry["output_folder"] == str(folder.resolve())
         and registry["started_at_utc"] == exposure["first_scoring_started_at_utc"],
         "Test exposure registry identity differs")
    data = (json.dumps(registry, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    need(hashlib.sha256(data).hexdigest() == exposure["registry_sha256"],
         "Embedded test exposure registry hash differs")
    if check_bytes:
        need(path.is_file() and not path.is_symlink() and path.read_bytes() == data,
             "Original immutable test exposure registry differs")
    return registry


def verify_completed_study(folder, package_root=HERE, check_model_bytes=True, check_input_bytes=True):
    folder, package_root = Path(folder), Path(package_root)
    protocol = read(safe_file(folder, "run_protocol.json"))
    protocol_sha = sha(folder / "run_protocol.json")
    manifest = verify_package(protocol, package_root)
    records = load(package_root / "test_records.py", "_frozen_test_export_records")
    analysis = load(package_root / "test_analysis.py", "_frozen_test_export_analysis")
    training, selected, baselines, selected_bytes = _training_selection(protocol, package_root, records, check_model_bytes)
    done = read(safe_file(folder, "completion.json"))
    need(done["status"] == "INDEPENDENT_TEST_EVALUATION_COMPLETE" and done["test_predictions_completed"] == 32
         and done["run_protocol_sha256"] == protocol_sha and done["test_evaluated"] is True
         and done["training_performed"] is False, "Test stage is incomplete or contains training")
    barrier_path = records.checked_ref(folder, done["pretest_validation"])
    need(barrier_path == folder / "pretest_validation/completion.json", "Validation barrier path differs")
    barrier = records.read(barrier_path)
    need(barrier["status"] == "ALL_THIRTY_PRETEST_VALIDATION_REPLAYS_PASSED"
         and barrier["run_protocol_sha256"] == protocol_sha and barrier["replays_completed"] == 30
         and barrier["baseline_replays_completed"] == 2 and set(barrier["receipts"]) == set(records.NEURAL_KEYS)
         and set(barrier["baseline_receipts"]) == set(records.BASELINE_KEYS), "Pretest validation barrier is incomplete")
    exposure_path = records.checked_ref(folder, done["test_exposure"])
    need(exposure_path == folder / "TEST_EXPOSURE.json", "Test exposure path differs")
    exposure = records.read(exposure_path)
    need(exposure["status"] == "TEST_SCORING_STARTED" and exposure["run_protocol_sha256"] == protocol_sha
         and exposure["pretest_validation"] == done["pretest_validation"] and exposure["frozen_model_count"] == 32
         and exposure["no_training_or_reselection"] is True, "Test exposure record differs")
    verify_exposure_registry(protocol, exposure, protocol_sha, folder, check_bytes=check_input_bytes)
    barrier_time = utc_time(barrier["completed_at_utc"])
    exposure_time = utc_time(exposure["first_scoring_started_at_utc"])
    completed_time = utc_time(done["completed_at_utc"])
    need(barrier_time <= exposure_time <= completed_time, "Pretest/test stage timestamps disagree")
    committed = {"run_protocol.json", "environment.json", "input_verification.json", "TEST_EXPOSURE.json",
                 "pretest_validation/completion.json", "test_summary.json", "completion.json"}
    replay_receipts = dict(barrier["receipts"], **barrier["baseline_receipts"])
    validation_ids, validation_groups = None, None
    for key in records.MODEL_KEYS:
        reference = replay_receipts[key]
        path = records.checked_ref(folder, reference)
        prefix = "pretest_validation/" + key
        need(path == folder / prefix / "completion.json", "Pretest receipt path differs")
        receipt = records.read(path)
        need(receipt["status"] == "PRETEST_VALIDATION_REPLAY_PASSED"
             and receipt["run_protocol_sha256"] == protocol_sha and receipt["model_key"] == key
             and utc_time(receipt["completed_at_utc"]) <= barrier_time,
             "Pretest replay identity or timestamp differs")
        if key in records.NEURAL_KEYS:
            expected = selected[key]
            need(receipt["checkpoint"] == protocol["selected_models"][key]["checkpoint"]
                 and receipt["frozen_model"] == receipt["checkpoint"], "Pretest checkpoint changed")
            old_reference = expected["best_validation_predictions"]
        else:
            name = key.split("/")[1]
            need(receipt["frozen_model"] == protocol["selected_baselines"][name]["model_reference"],
                 "Pretest CPU model changed")
            old_reference = baselines["results"][name]["predictions"]
        need(receipt["saved_validation_predictions"] == old_reference, "Archived validation selection differs")
        parsed = _generation_artifacts(folder, receipt, prefix, "validation", records, committed)
        old = records.saved_predictions(records.checked_ref(training, old_reference), split="validation")
        _check_replay(parsed, old, receipt, records)
        if validation_ids is None:
            validation_ids = {identity[0] for identity in parsed["identities"]}
            validation_groups = {identity[1] for identity in parsed["identities"]}
        need({identity[0] for identity in parsed["identities"]} == validation_ids
             and {identity[1] for identity in parsed["identities"]} == validation_groups,
             "Pretest validation cohorts differ between models")
        committed.add(reference["path"])
    summary_path = records.checked_ref(folder, done["test_summary"])
    need(summary_path == folder / "test_summary.json", "Test summary path differs")
    summary = records.read(summary_path)
    need(summary["run_protocol_sha256"] == protocol_sha and set(summary["result_receipts"]) == set(records.MODEL_KEYS),
         "Test summary model set differs")
    if "result_receipts" in done:
        need(done["result_receipts"] == summary["result_receipts"], "Final prediction receipt map differs")
    parsed_results, common_ids, common_truth = {}, None, None
    for key in records.MODEL_KEYS:
        reference = summary["result_receipts"][key]
        path = records.checked_ref(folder, reference)
        prefix = "test_predictions/" + key
        need(path == folder / prefix / "completion.json", "Test prediction receipt path differs")
        receipt = records.read(path)
        need(receipt["status"] == "FROZEN_TEST_PREDICTIONS_COMPLETE" and receipt["run_protocol_sha256"] == protocol_sha
             and receipt["model_key"] == key and receipt["test_evaluated"] is True
             and exposure_time <= utc_time(receipt["completed_at_utc"]) <= completed_time,
             "Test receipt identity or timestamp differs")
        expected_model = (protocol["selected_models"][key]["checkpoint"] if key in records.NEURAL_KEYS
                          else protocol["selected_baselines"][key.split("/")[1]]["model_reference"])
        need(receipt["frozen_model"] == expected_model, "Test model differs from frozen selection")
        parsed = _generation_artifacts(folder, receipt, prefix, "test", records, committed)
        if common_ids is None:
            common_ids, common_truth = parsed["identities"], parsed["truth"]
        need(parsed["identities"] == common_ids and parsed["truth"] == common_truth,
             "Test predictions are not paired on the exact same ordered cases")
        need(not {identity[0] for identity in parsed["identities"]} & validation_ids
             and not {identity[1] for identity in parsed["identities"]} & validation_groups,
             "Test and validation prediction cohorts overlap")
        if key == "baseline/majority":
            need(all(row == [0.0, 1.0] for row in parsed["probabilities"]), "Test majority baseline differs")
        parsed_results[key] = parsed
        committed.add(reference["path"])
    recomputed = analysis.analyze(parsed_results)
    need(set(summary) == set(recomputed) | {"run_protocol_sha256", "result_receipts"}, "Unexpected test summary fields")
    records.close({key: summary[key] for key in recomputed}, recomputed, "Recomputed frozen test analysis differs")
    if check_input_bytes:
        for name, expected in protocol["input_sha256"].items():
            path = Path(name)
            need(path.is_absolute() and path.is_file() and not path.is_symlink() and sha(path) == expected,
                 "Test-stage input identity differs: " + name)
        artifact = protocol["test_artifact"]
        path = Path(artifact["path"])
        need(path.is_absolute() and path.is_file() and not path.is_symlink()
             and path.stat().st_size == artifact["size_bytes"] and sha(path) == artifact["sha256"],
             "Frozen test artifact bytes differ")
    files, uncommitted = {}, {}
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".csv"):
            name = path.relative_to(folder).as_posix()
            need(_allowed(name, records), "Unexpected artifact; preserve and inspect: " + name)
            records.safe_file(folder, name)
            item = {"sha256": sha(path), "size_bytes": path.stat().st_size}
            need(item["size_bytes"] <= 20 * 1024 ** 2, "Unexpectedly large test review artifact")
            if name in committed:
                files[name] = item
            else:
                uncommitted[name] = item
    need(set(files) == committed, "A committed test review artifact is absent")
    return {"protocol": protocol, "protocol_sha": protocol_sha, "manifest": manifest,
            "files": files, "uncommitted": uncommitted, "selected_model_bytes": selected_bytes,
            "model_bytes_rehashed": check_model_bytes, "input_bytes_rehashed": check_input_bytes,
            "analysis": recomputed, "test_predictors": 32, "pretest_replays": 32}


def export(folder, output, package_root=HERE):
    checked = verify_completed_study(folder, package_root)
    need(output.suffix == ".zip" and output.parent.is_dir() and folder not in output.parents
         and not output.exists() and not output.is_symlink(), "Use a new ZIP outside the completed test study")
    report = {"status": "INDEPENDENT_TEST_REVIEW_EXPORT_COMPLETE", "test_predictors": 32,
        "neural_selected_checkpoints": 30, "cpu_baselines": 2, "pretest_validation_replays": 32,
        "run_protocol_sha256": checked["protocol_sha"], "source_files": checked["files"],
        "source_code_sha256": checked["protocol"]["code_sha256"],
        "selected_model_bytes_verified": checked["selected_model_bytes"],
        "frozen_analysis_recomputed": True, "bootstrap_replicates": 20000,
        "uncommitted_records_excluded": checked["uncommitted"],
        "test_data_scored_by_exporter": False, "new_training": False,
        "checkpoint_deserialization": False, "checkpoint_bytes_included": False,
        "raw_narratives_included": False, "test_dataset_included": False,
        "test_and_validation_identifiers_labels_predictions_included": True,
        "exporter_sha256": sha(Path(__file__)), "created_at_utc": datetime.now(timezone.utc).isoformat()}
    temporary = output.parent / ("." + output.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for name, item in sorted(checked["files"].items()):
                    path = safe_file(folder, name)
                    data = path.read_bytes()
                    need(hashlib.sha256(data).hexdigest() == item["sha256"], "Test record changed during export")
                    archive.writestr("study/" + name, data)
                for name, expected in sorted(checked["protocol"]["code_sha256"].items()):
                    data = safe_file(package_root, name).read_bytes()
                    need(hashlib.sha256(data).hexdigest() == expected, "Test source changed during export")
                    archive.writestr("source/" + name, data)
                archive.writestr("source/SOURCE_MANIFEST.json", safe_file(package_root, "SOURCE_MANIFEST.json").read_bytes())
                archive.writestr("EXPORT_REPORT.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
            stream.flush(); os.fsync(stream.fileno())
        with zipfile.ZipFile(temporary) as archive:
            need(archive.testzip() is None and not any(name.endswith((".pt", ".joblib", ".jsonl"))
                 for name in archive.namelist()), "Test review ZIP integrity or scope differs")
        os.link(str(temporary), str(output))
    finally:
        if temporary.exists():
            temporary.unlink()
    print("INDEPENDENT_TEST_REVIEW_EXPORT_COMPLETE", flush=True)
    print("EXPORT_ZIP=" + str(output), flush=True)
    print("ZIP_SIZE_MIB={:.2f}".format(output.stat().st_size / 1024 ** 2), flush=True)
    print("ZIP_SHA256=" + sha(output), flush=True)


def main():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "2")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    folder = args.study.resolve()
    output = args.out.parent.resolve() / args.out.name if args.out else folder.parent / (
        folder.name + "_review_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8] + ".zip")
    try:
        with (folder / "test.lock").open("rb") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            export(folder, output)
        return 0
    except Exception as exc:
        print("STOP: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        print("The study was not changed. Preserve it and send the complete error.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
