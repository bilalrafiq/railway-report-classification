#!/usr/bin/env python3
"""Verify/export the complete binary-task development study; no tensor loading or scoring."""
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
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe_file(root, relative):
    need(isinstance(relative, str), "Unsafe artifact path")
    p = PurePosixPath(relative)
    need("\\" not in relative and p.parts
         and not p.is_absolute() and ".." not in p.parts, "Unsafe artifact path")
    path = Path(root)
    for part in p.parts:
        path = path / part
        need(not path.is_symlink(), "Symlinked artifact")
    need(path.is_file() and Path(root).resolve() in path.resolve().parents, "Missing artifact: " + relative)
    return path


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_package(protocol, package_root):
    manifest_path = safe_file(package_root, "SOURCE_MANIFEST.json")
    need(sha(manifest_path) == protocol["source_manifest_sha256"], "Source manifest differs from run protocol")
    manifest = read(manifest_path)
    need(set(manifest["files"]) == set(protocol["code_sha256"]), "Source inventory differs")
    for name, expected in protocol["code_sha256"].items():
        path = safe_file(package_root, name)
        need(sha(path) == expected == manifest["files"][name]["sha256"]
             and path.stat().st_size == manifest["files"][name]["size_bytes"], "Recorded source differs: " + name)
    need({"clothing_records.py", "dependencies/pilot_support.py",
          "railway_export_independent_20261207.py"} <= set(protocol["code_sha256"]), "Missing verification code")
    return manifest


def verify_baselines(folder, protocol_sha, core, expected_ids, expected_truth):
    done_path = core.safe_file(folder, "classical_baselines/completion.json")
    done = core.read(done_path)
    need(done["status"] == "CLASSICAL_BASELINES_COMPLETE"
         and done["run_protocol_sha256"] == protocol_sha and done["test_evaluated"] is False
         and done["train_records"] == 15850 and done["validation_records"] == 3396
         and set(done["results"]) == {"majority", "structured_logistic"}, "Classical baselines are incomplete")
    generation = done["selected_generation"]
    need(isinstance(generation, str) and generation.startswith("generation_")
         and len(generation) == 23 and all(character in "0123456789abcdef" for character in generation[11:]),
         "Invalid baseline generation")
    prefix = "classical_baselines/" + generation + "/"
    need(done["logistic_settings"] == {"C": 1.0, "penalty": "l2", "class_weight": None,
         "solver": "lbfgs", "max_iter": 2000, "random_state": 173,
         "fit_intercept": True, "tol": 1e-4, "n_jobs": 1}
         and done["logistic_converged"] is True and 0 < done["logistic_iterations"] < 2000
         and done["hyperparameter_search_or_retry"] is False
         and done["majority_class_from_training"] == 1, "Fixed classical baseline settings differ")
    for mode in ("majority", "structured_logistic"):
        item = done["results"][mode]
        path = core.checked_ref(folder, item["predictions"])
        need(path.relative_to(folder).as_posix() == prefix + mode + "_predictions.csv",
             "Baseline prediction path differs")
        values = core.saved_predictions(path)
        need(values["identities"] == expected_ids and values["truth"] == expected_truth,
             "Baseline validation identities/truth differ")
        core.check_prediction_scores(values, item["metrics"])
        need(item["metrics"]["classwise"] == values["classwise"], "Baseline classwise values differ")
        if mode == "majority":
            need(all(row == [0.0, 1.0] for row in values["probabilities"]), "Majority prediction differs")
    model_path = core.checked_ref(folder, done["model_bundle"])
    need(model_path.relative_to(folder).as_posix() == prefix + "structured_logistic_bundle.joblib",
         "Baseline model path differs")
    return done


def _review_artifact_allowed(relative):
    """Allow validation/control records only; reject any unexpected CSV/JSON object."""
    p = PurePosixPath(relative)
    if relative in {"run_protocol.json", "environment.json", "completion.json", "validation_summary.json",
                    "model_runtime_self_test.json", "resource_check.json", "input_verification.json"}:
        return True
    if relative == "resume_self_test/result.json":
        return True
    if relative == "classical_baselines/completion.json":
        return True
    if len(p.parts) == 3 and p.parts[0] == "classical_baselines" and p.parts[1].startswith("generation_"):
        return p.name in {"majority_predictions.csv", "structured_logistic_predictions.csv"}
    if len(p.parts) >= 2 and p.parts[0] in {"seed_" + str(seed) for seed in range(65, 70)}:
        if len(p.parts) == 2:
            return p.name == "shared_initialization.json"
        if p.parts[1] not in ("text", "concat", "gated", "ungated", "scalar", "published_attention"):
            return False
        if len(p.parts) == 3:
            return p.name in {"checkpoint_index.json", "completion.json", "history.json", "initialization.json",
                              "owner.json", "parameter_audit.json", "previous_state.json", "state.json"}
        if len(p.parts) == 4 and p.parts[2] == "epochs":
            return p.name.startswith("epoch_") and (p.name.endswith("_predictions.csv") or p.name.endswith("_metrics.json"))
        if len(p.parts) == 4 and p.parts[2] == "verification":
            return p.name.startswith("best_replay_") and (p.name.endswith(".json") or p.name.endswith("_predictions.csv"))
        if len(p.parts) == 4 and p.parts[2] == "pruning":
            return p.name.startswith("prune_") and p.suffix == ".json"
    return False


def verify_completed_study(folder, package_root=HERE, check_checkpoints=True):
    folder, package_root = Path(folder), Path(package_root)
    protocol = read(safe_file(folder, "run_protocol.json"))
    protocol_sha = sha(folder / "run_protocol.json")
    manifest = verify_package(protocol, package_root)
    core = load(package_root / "clothing_records.py", "_clothing_export_records")
    support = load(package_root / "dependencies/pilot_support.py", "_clothing_export_atomic")
    done = core.read(core.safe_file(folder, "completion.json"))
    need(done["status"] == "INDEPENDENT_TASK_TRAINING_COMPLETE" and done["fits_completed"] == 30
         and done["test_evaluated"] is False and done["run_protocol_sha256"] == protocol_sha
         and done["seeds"] == list(core.SEEDS) and done["modes"] == list(core.MODES),
         "Independent-task study is incomplete")
    need(protocol["seeds"] == list(core.SEEDS) and protocol["modes"] == list(core.MODES), "Recorded design differs")
    summary = core.read(core.checked_ref(folder, done["validation_summary"]))
    first = summary["results"]["65"]["text"]
    expected = core.saved_predictions(core.checked_ref(folder, first["best_validation_predictions"]))
    expected_ids, expected_truth = expected["identities"], expected["truth"]
    orders, results, checkpoints, epochs, initializations = {}, {}, {}, 0, {}
    committed = {"run_protocol.json", "environment.json", "completion.json", "validation_summary.json",
                 "model_runtime_self_test.json", "resume_self_test/result.json", "resource_check.json",
                 "classical_baselines/completion.json"}
    if (folder / "input_verification.json").exists():
        committed.add("input_verification.json")
    for seed in core.SEEDS:
        results[str(seed)] = {}
        for mode in core.MODES:
            fit_folder = folder / ("seed_" + str(seed)) / mode
            state = core.read(core.safe_file(folder, fit_folder.relative_to(folder).as_posix() + "/state.json"))
            result = core.verify_fit_records(folder, fit_folder, state, mode, seed, protocol_sha,
                support.advance_selection, expected_ids, expected_truth, orders, check_checkpoints)
            reference = done["fit_receipts"][str(seed)][mode]
            need(reference["path"] == (fit_folder / "completion.json").relative_to(folder).as_posix()
                 and core.read(core.checked_ref(folder, reference)) == result
                 and result == summary["results"][str(seed)][mode], "Fit receipt/summary mismatch")
            init = core.read(core.checked_ref(folder, result["initialization"]))
            common = {key: init[key] for key in ("full_fresh_legacy_model_state_sha256",
                      "full_fresh_binary_base_state_sha256", "shared_parameters_sha256",
                      "rng_after_gate_customization_sha256")}
            need(initializations.setdefault(seed, common) == common, "Common initialization differs within seed")
            checkpoints.update(core.verify_checkpoint_inventory(folder, fit_folder, state, protocol_sha, check_checkpoints))
            prefix = fit_folder.relative_to(folder).as_posix() + "/"
            committed.update(prefix + name for name in ("state.json", "completion.json", "history.json",
                "initialization.json", "owner.json", "checkpoint_index.json", "parameter_audit.json"))
            if (fit_folder / "previous_state.json").exists():
                committed.add(prefix + "previous_state.json")
            committed.add((fit_folder.parent / "shared_initialization.json").relative_to(folder).as_posix())
            for entry in core.read(core.checked_ref(folder, result["history"]))["epochs"]:
                name = entry["validation_predictions"]["path"]
                committed.add(name)
                committed.add(name.replace("_predictions.csv", "_metrics.json"))
            replay = core.read(core.checked_ref(folder, result["best_checkpoint_replay"]))
            committed.add(result["best_checkpoint_replay"]["path"])
            committed.add(replay["replayed_predictions"]["path"])
            committed.update(path.relative_to(folder).as_posix() for path in (fit_folder / "pruning").glob("*.json"))
            results[str(seed)][mode] = result
            epochs += result["last_epoch"]
            print("PASS seed={} {}: {} epochs".format(seed, mode, result["last_epoch"]), flush=True)
    aggregate = core.aggregate(results)
    for key, value in aggregate.items():
        need(summary[key] == value, "Recomputed summary differs: " + key)
    baselines = verify_baselines(folder, protocol_sha, core, expected_ids, expected_truth)
    committed.update(item["predictions"]["path"] for item in baselines["results"].values())
    for relative in ("model_runtime_self_test.json", "resume_self_test/result.json", "resource_check.json"):
        record = core.read(core.safe_file(folder, relative))
        need(record["passed"] is True and isinstance(record.get("checks"), dict)
             and record["checks"] and all(value is True for value in record["checks"].values())
             and record["run_protocol_sha256"] == protocol_sha,
             "Mandatory runtime check failed or absent: " + relative)
    files, uncommitted = {}, {}
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".csv"):
            relative = path.relative_to(folder).as_posix()
            need(_review_artifact_allowed(relative), "Unexpected review artifact; preserve and inspect: " + relative)
            core.safe_file(folder, relative)
            need(path.stat().st_size <= 16 * 1024**2, "Unexpectedly large review artifact")
            item = {"sha256": core.sha(path), "size_bytes": path.stat().st_size}
            if relative in committed:
                files[relative] = item
            else:
                # A crash may leave an incomplete/unreferenced epoch or replay
                # generation. Preserve it on the server; do not treat it as a
                # committed experiment or ship a possibly partial CSV.
                uncommitted[relative] = item
    need(set(files) == committed, "Committed review artifact is missing")
    for required in ("run_protocol.json", "environment.json", "completion.json", "validation_summary.json"):
        need(required in files, "Missing study metadata: " + required)
    return {"protocol": protocol, "protocol_sha": protocol_sha, "manifest": manifest, "files": files,
            "checkpoints": checkpoints, "epochs": epochs, "core": core, "conditions": aggregate["conditions"],
            "baseline_results": baselines["results"], "uncommitted_records_excluded": uncommitted}


def export(folder, output, package_root=HERE):
    checked = verify_completed_study(folder, package_root)
    files, protocol = checked["files"], checked["protocol"]
    need(output.suffix == ".zip" and output.parent.is_dir() and folder not in output.parents
         and not output.exists() and not output.is_symlink(), "Use a new ZIP outside the study folder")
    report = {"status": "INDEPENDENT_TASK_REVIEW_EXPORT_COMPLETE", "fits": 30,
        "epochs_metrics_recomputed": checked["epochs"], "checkpoint_bytes_verified": checked["checkpoints"],
        "run_protocol_sha256": checked["protocol_sha"], "source_files": files,
        "source_code_sha256": protocol["code_sha256"], "test_data_scored": False, "new_training": False,
        "uncommitted_records_excluded": checked["uncommitted_records_excluded"],
        "checkpoint_deserialization": False, "checkpoint_bytes_included": False,
        "baseline_model_bytes_included": False, "raw_narratives_included": False,
        "validation_identifiers_and_labels_included": True,
        "exporter_sha256": sha(Path(__file__).resolve()),
        "created_at_utc": datetime.now(timezone.utc).isoformat()}
    temporary = output.parent / ("." + output.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for relative, item in sorted(files.items()):
                    data = checked["core"].safe_file(folder, relative).read_bytes()
                    need(hashlib.sha256(data).hexdigest() == item["sha256"], "Artifact changed during export")
                    archive.writestr("study/" + relative, data)
                for relative, expected in sorted(protocol["code_sha256"].items()):
                    data = safe_file(package_root, relative).read_bytes()
                    need(hashlib.sha256(data).hexdigest() == expected, "Source changed during export")
                    archive.writestr("source/" + relative, data)
                archive.writestr("source/SOURCE_MANIFEST.json", safe_file(package_root, "SOURCE_MANIFEST.json").read_bytes())
                archive.writestr("EXPORT_REPORT.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
            stream.flush(); os.fsync(stream.fileno())
        with zipfile.ZipFile(temporary) as archive:
            need(archive.testzip() is None, "ZIP CRC check failed")
            need(not any(name.endswith((".pt", ".joblib", ".jsonl")) for name in archive.namelist()), "Unexpected model/data export")
        os.link(str(temporary), str(output))
    finally:
        if temporary.exists():
            temporary.unlink()
    print("INDEPENDENT_TASK_REVIEW_EXPORT_COMPLETE", flush=True)
    print("EXPORT_ZIP=" + str(output), flush=True)
    print("ZIP_SIZE_MIB={:.2f}".format(output.stat().st_size / 1024**2), flush=True)
    print("ZIP_SHA256=" + sha(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    folder = args.study.resolve()
    output = args.out.parent.resolve() / args.out.name if args.out else folder.parent / (
        folder.name + "_review_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8] + ".zip")
    try:
        with (folder / "clothing.lock").open("rb") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            export(folder, output)
        return 0
    except Exception as exc:
        print("STOP: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        print("Study files were not changed. Preserve them and send this error.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
