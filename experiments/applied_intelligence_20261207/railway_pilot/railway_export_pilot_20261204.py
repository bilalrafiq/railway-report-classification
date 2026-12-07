#!/usr/bin/env python3
"""Read-only review export of the completed 20261203 railway pilot.

Standard library only. Checks saved receipts, prediction metrics, stopping
decisions and referenced checkpoint bytes. Never imports model code, loads
checkpoints, runs inference, or reads training/test data. Creates one NEW ZIP
outside the pilot. Checkpoint files and report narratives are not exported.
"""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
import uuid
import zipfile


MODES = ("text", "concat", "gated")
CODE = {
    "railway_convergence_pilot_20261203.py": "c5bd172265fff14dd85d13e01ed014db7e93f661ca4d7bcbf2fb6404a46a2f64",
    "pilot_support.py": "86bb2c72a6b7b1079a07bb31fc8bd21134ddb66e31d4b3f447b7d2df503be853",
    "PILOT_PROTOCOL.json": "f20febf4ed485343ad91aaebc98f8ef751923e91047b2738aed3818b51bc07a2",
    "railway_training_profile_20261203_v2.py": "e08691bc2cc13813d32a9f911b4069cdfeaf5f00d0a1db8eebab76a40598aeb3",
}
LIMIT = 16 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key: " + key)
        result[key] = value
    return result


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def close(a, b, name):
    require(type(a) in (int, float) and type(b) in (int, float)
            and math.isfinite(a) and math.isfinite(b)
            and math.isclose(a, b, abs_tol=1e-12, rel_tol=0),
            "Numeric mismatch: " + name)


def relative_file(root, relative):
    require(isinstance(relative, str) and "\\" not in relative, "Invalid relative path")
    parts = PurePosixPath(relative)
    require(not parts.is_absolute() and parts.parts and ".." not in parts.parts,
            "Path is outside the selected folder: " + relative)
    path = root
    for part in parts.parts:
        path = path / part
        require(not path.is_symlink(), "Symlink is not an audit input: " + str(path))
    require(path.is_file() and root in path.resolve().parents, "Missing or unsafe file: " + str(path))
    return path


class Audit:
    def __init__(self, pilot):
        self.pilot = pilot
        self.files = {}
        self.checkpoints = {}
        self.identities = None
        self.orders = {}
        self.epochs_checked = 0

    def read(self, relative):
        path = relative_file(self.pilot, relative)
        require(path.stat().st_size <= LIMIT, "Review input exceeds 16 MiB: " + relative)
        data = path.read_bytes()
        old = self.files.setdefault(relative, data)
        require(old == data, "Artifact changed while auditing: " + relative)
        return data

    def read_json(self, relative):
        return json.loads(self.read(relative).decode("utf-8"), object_pairs_hook=no_duplicates,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON: " + value)))

    def reference(self, reference, checkpoint=False):
        require(isinstance(reference, dict) and set(reference) == {"path", "sha256"},
                "Unexpected artifact reference")
        relative, expected = reference["path"], reference["sha256"]
        require(isinstance(expected, str) and len(expected) == 64
                and all(c in "0123456789abcdef" for c in expected), "Invalid SHA-256")
        path = relative_file(self.pilot, relative)
        if checkpoint:
            require(path.suffix == ".pt", "Checkpoint reference has unexpected suffix")
            if relative not in self.checkpoints:
                actual = file_sha(path)
                require(actual == expected, "Checkpoint SHA-256 mismatch: " + relative)
                self.checkpoints[relative] = {"sha256": actual, "size_bytes": path.stat().st_size}
                print("CHECKPOINT BYTES MATCH " + relative, flush=True)
            require(self.checkpoints[relative]["sha256"] == expected, "Conflicting checkpoint reference")
        else:
            require(sha(self.read(relative)) == expected, "Artifact SHA-256 mismatch: " + relative)
        return relative

    def predictions(self, reference):
        relative = self.reference(reference)
        rows = csv.DictReader(io.StringIO(self.files[relative].decode("utf-8"), newline=""))
        require(rows.fieldnames == ["incident_id", "date", "true", "predicted", "p0", "p1", "p2"],
                "Unexpected prediction columns: " + relative)
        identities, seen, matrix = [], set(), [[0] * 3 for _ in range(3)]
        for row in rows:
            require(None not in row and None not in row.values(), "Malformed prediction row")
            identity, date = row["incident_id"], row["date"]
            require(identity and identity not in seen and 2018 <= int(date[:4]) <= 2020,
                    "Unexpected validation identity or date")
            seen.add(identity)
            truth, pred = int(row["true"]), int(row["predicted"])
            prob = [float(row["p" + str(k)]) for k in range(3)]
            require(truth in (0, 1, 2) and pred in (0, 1, 2)
                    and all(math.isfinite(p) and 0 <= p <= 1 for p in prob)
                    and abs(sum(prob) - 1) <= 1e-5
                    and pred == max(range(3), key=lambda k: prob[k]), "Invalid validation prediction")
            matrix[truth][pred] += 1
            identities.append((identity, date, truth))
        require(len(identities) == 6188 and [sum(r) for r in matrix] == [2556, 2511, 1121],
                "Wrong validation count or class support")
        if self.identities is None:
            self.identities = identities
        require(identities == self.identities, "Validation identifiers/order/truth differ across epochs")
        f1 = []
        for k in range(3):
            tp = matrix[k][k]
            denominator = sum(matrix[k]) + sum(matrix[j][k] for j in range(3))
            f1.append(2 * tp / denominator if denominator else 0.0)
        return {"macro_f1": sum(f1) / 3,
                "accuracy": sum(matrix[k][k] for k in range(3)) / 6188,
                "confusion_matrix": matrix}

    def mode(self, mode, done, protocol_sha, base):
        state = self.read_json(mode + "/state.json")
        history = self.read_json(mode + "/history.json")
        result = done["results"][mode]
        for receipt in (base, state):
            require(receipt["mode"] == mode and receipt["seed"] == 62
                    and receipt["run_protocol_sha256"] == protocol_sha, "Mode receipt identity differs")
            self.reference(receipt["checkpoint"], checkpoint=True)
            self.reference(receipt["best_checkpoint"], checkpoint=True)
        require(state["checkpoint"] == result["last_checkpoint"]
                and state["best_checkpoint"] == result["best_checkpoint"]
                and history["source_checkpoint_sha256"] == state["checkpoint"]["sha256"],
                "Final checkpoint pointers disagree")
        epochs = history["epochs"]
        require(5 <= len(epochs) <= done["common_cap"] and len(epochs) == result["last_epoch"],
                "Unexpected epoch history length")
        previous = {"last_epoch": 0, "best_epoch": None, "best_f1": None,
                    "stale": 0, "stop_reason": None, "improved": False}
        for epoch, entry in enumerate(epochs, 1):
            require(entry["epoch"] == epoch and entry["training_records"] == 99784
                    and entry["training_minibatches"] == 12473, "Incomplete training history")
            scores = self.predictions(entry["validation_predictions"])
            for metric in ("macro_f1", "accuracy"):
                close(scores[metric], entry[metric], mode + " " + metric)
            require(scores["confusion_matrix"] == entry["confusion_matrix"], "Confusion matrix differs")
            prediction_name = entry["validation_predictions"]["path"]
            require(prediction_name.endswith("_predictions.csv") and prediction_name.startswith(mode + "/epochs/"),
                    "Prediction artifact has unexpected path")
            metric_name = prediction_name[:-len("_predictions.csv")] + "_metrics.json"
            require(self.read_json(metric_name) == entry, "Epoch metric file disagrees with history")
            # The original pilot's first phase has cap ten; only eligible modes continue to fifteen.
            cap = 10 if epoch <= 10 else 15
            require(previous["stop_reason"] != "EARLY_STOPPED", "History continued after early stopping")
            improved = previous["best_f1"] is None or entry["macro_f1"] > previous["best_f1"]
            best_epoch = epoch if improved else previous["best_epoch"]
            best_f1 = entry["macro_f1"] if improved else previous["best_f1"]
            stale = 0 if improved else previous["stale"] + 1
            reason = "EARLY_STOPPED" if epoch >= 5 and stale >= 3 else ("CAP_REACHED" if epoch == cap else None)
            expected = {"last_epoch": epoch, "best_epoch": best_epoch, "best_f1": best_f1,
                        "stale": stale, "stop_reason": reason, "improved": improved}
            require(entry["control"] == expected, "Stopping/selection history differs at " + mode + str(epoch))
            previous = expected
            order = entry["training_order_sha256"]
            require(isinstance(order, str) and len(order) == 64, "Invalid training-order digest")
            require(self.orders.setdefault(epoch, order) == order, "Training orders differ across conditions")
            for metric in ("training_loss", "train_seconds", "validation_seconds"):
                require(type(entry[metric]) in (float, int) and math.isfinite(entry[metric])
                        and entry[metric] >= 0, "Invalid timing/loss")
            self.epochs_checked += 1
        require(state["control"] == previous and previous["stop_reason"] in ("EARLY_STOPPED", "CAP_REACHED"),
                "Mode is not complete")
        base_epoch = base["control"]["last_epoch"]
        require(5 <= base_epoch <= 10 and base_epoch <= len(epochs)
                and base["control"] == epochs[base_epoch - 1]["control"]
                and base["cap_when_saved"] == 10, "Base-stage lineage differs")
        if len(epochs) > 10:
            require(mode in done["extension_decision"]["eligible_modes"]
                    and base_epoch == 10 and base["control"]["stop_reason"] == "CAP_REACHED"
                    and state["cap_when_saved"] == 15, "Invalid extension")
        else:
            require(state == base, "Unexpected state change after the base stage")
        best = epochs[previous["best_epoch"] - 1]
        require(result["best_epoch"] == previous["best_epoch"]
                and result["stale"] == previous["stale"]
                and result["stop_reason"] == previous["stop_reason"]
                and result["best_validation_predictions"] == best["validation_predictions"]
                and state["latest_validation_predictions"] == epochs[-1]["validation_predictions"],
                "Completion summary disagrees with history")
        close(result["best_validation_macro_f1"], best["macro_f1"], "best macro-F1")
        close(result["best_validation_accuracy"], best["accuracy"], "best accuracy")
        for key, field in (("training_seconds", "train_seconds"), ("validation_seconds", "validation_seconds")):
            close(result[key], sum(e[field] for e in epochs), key)
        print("PASS {}: {} epochs, selected epoch {}, macro-F1={:.12f}".format(
            mode, len(epochs), result["best_epoch"], result["best_validation_macro_f1"]), flush=True)


def audit_and_export(pilot, bundle, output):
    require(pilot.is_dir() and bundle.is_dir(), "Pilot or source bundle directory is missing")
    require(output.suffix == ".zip" and output.parent.is_dir() and pilot not in output.parents
            and output != pilot and not output.exists() and not output.is_symlink(),
            "Output must be a NEW ZIP outside the pilot, in an existing directory")
    audit = Audit(pilot)
    done = audit.read_json("completion.json")
    require(done["status"] == "CONVERGENCE_PILOT_COMPLETE" and done["seed"] == 62
            and done["models"] == 3 and set(done["results"]) == set(MODES)
            and done["test_evaluated"] is False and done["prior_historical_test_access"] is True
            and done["fresh_training_performed"] is True
            and done["architecture_superiority_established"] is False, "Unexpected pilot completion")
    protocol = audit.read_json("run_protocol.json")
    protocol_sha = sha(audit.files["run_protocol.json"])
    require(protocol_sha == done["run_protocol_sha256"] and protocol["code_sha256"] == CODE
            and done["code_sha256"] == CODE and protocol["test_read_by_this_run"] is False
            and protocol["prior_historical_test_access"] is True
            and protocol["training_records"] == 99784 and protocol["validation_records"] == 6188,
            "Protocol identity differs")
    bundle_files = {}
    for name, expected in CODE.items():
        path = relative_file(bundle, name)
        data = path.read_bytes()
        require(sha(data) == expected, "Source bundle hash mismatch: " + name)
        bundle_files[name] = data
    require(protocol["design_sha256"] == CODE["PILOT_PROTOCOL.json"]
            and protocol["design"] == json.loads(bundle_files["PILOT_PROTOCOL.json"].decode("utf-8")),
            "Frozen pilot design differs")
    audit.read_json("environment.json")
    decision = audit.read_json("cap_decision.json")
    require(sha(audit.files["cap_decision.json"]) == done["cap_decision_sha256"]
            and decision["run_protocol_sha256"] == protocol_sha, "Cap decision receipt differs")
    bases = {}
    triggers, eligible = [], []
    for mode in MODES:
        reference = decision["base_stage_receipts"][mode]
        require(reference["path"] == mode + "/base_stage.json", "Unexpected base-stage path")
        bases[mode] = audit.read_json(audit.reference(reference))
        control = bases[mode]["control"]
        if control["stop_reason"] == "CAP_REACHED":
            require(control["last_epoch"] == 10, "Wrong base cap")
            eligible.append(mode)
            if control["best_epoch"] in (9, 10):
                triggers.append(mode)
        else:
            require(control["stop_reason"] == "EARLY_STOPPED", "Unfinished base stage")
    expected = {"common_cap": 15 if triggers else 10, "trigger_modes": triggers,
                "eligible_modes": eligible if triggers else []}
    require(decision["decision"] == expected and done["extension_decision"] == expected
            and done["common_cap"] == expected["common_cap"], "Common-cap decision differs")
    for mode in MODES:
        audit.mode(mode, done, protocol_sha, bases[mode])
    report = {
        "status": "PILOT_REVIEW_EXPORT_COMPLETE", "seed": 62,
        "validation_rows_per_epoch": 6188, "epochs_metrics_recomputed": audit.epochs_checked,
        "pilot_folder": str(pilot), "checkpoint_bytes_verified": audit.checkpoints,
        "model_checkpoint_deserialization": False, "model_inference": False,
        "new_training": False, "test_data_read": False,
        "validation_csv_metrics_recomputed": True,
        "checkpoints_in_zip": False, "raw_narratives_in_zip": False,
        "source_files": {name: {"sha256": sha(data), "size_bytes": len(data)}
                         for name, data in audit.files.items()},
        "bundle_code_sha256": CODE, "export_script_sha256": file_sha(Path(__file__).resolve()),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "limits": "Checks consistency of saved bytes and receipts; does not independently rerun training, "
                  "deserialize checkpoint contents, prove data provenance, or establish architectural superiority.",
    }
    temporary = output.parent / ("." + output.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for name, data in sorted(audit.files.items()):
                    archive.writestr("pilot/" + name, data)
                for name, data in sorted(bundle_files.items()):
                    archive.writestr("source/" + name, data)
                archive.writestr("EXPORT_REPORT.json", json_bytes(report))
                archive.writestr("railway_export_pilot_20261204.py", Path(__file__).read_bytes())
            stream.flush()
            os.fsync(stream.fileno())
        with zipfile.ZipFile(temporary) as archive:
            require(archive.testzip() is None, "ZIP verification failed")
        # A hard link publishes without overwriting any existing output path.
        os.link(str(temporary), str(output))
    finally:
        if temporary.exists():
            temporary.unlink()
    print("PILOT_REVIEW_EXPORT_COMPLETE", flush=True)
    print("EXPORT_ZIP=" + str(output), flush=True)
    print("ZIP_SIZE_MIB={:.2f}".format(output.stat().st_size / 1024**2), flush=True)
    print("No model files, raw narratives, or training/test datasets are included.", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True, type=Path)
    parser.add_argument("--bundle", type=Path,
                        default=Path(__file__).resolve().parent / "Railway_Convergence_Pilot_20261203")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    pilot, bundle = args.pilot.resolve(), args.bundle.resolve()
    output = (args.out.parent.resolve() / args.out.name) if args.out else pilot.parent / (
        pilot.name + "_review_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_" + uuid.uuid4().hex[:8] + ".zip")
    try:
        # The training driver holds an exclusive flock on this exact file.
        with relative_file(pilot, "pilot.lock").open("rb") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("Pilot still has an active driver; export only after it exits")
            audit_and_export(pilot, bundle, output)
        return 0
    except Exception as exc:
        print("STOP: {}: {}".format(type(exc).__name__, exc), file=sys.stderr, flush=True)
        print("Pilot files were not modified. Preserve them and send this error.", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
