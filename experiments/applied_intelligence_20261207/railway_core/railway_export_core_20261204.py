#!/usr/bin/env python3
"""Export a completed 15-fit core study without model files or raw narratives."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import uuid
import zipfile


HERE = Path(__file__).resolve().parent


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(filename, expected):
    path = HERE / filename
    need(sha(path) == expected, "Code hash mismatch: " + filename)
    spec = importlib.util.spec_from_file_location("_core_export_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export(folder, output):
    protocol_path = folder / "run_protocol.json"
    protocol, completion = read(protocol_path), read(folder / "completion.json")
    protocol_sha = sha(protocol_path)
    need(completion["status"] == "CORE_COMPARISON_COMPLETE" and completion["fits_completed"] == 15
         and completion["test_evaluated"] is False and completion["pilot_included"] is False
         and completion["run_protocol_sha256"] == protocol_sha, "Study is not complete")
    need(protocol["seeds"] == [65, 66, 67, 68, 69] and protocol["modes"] == ["text", "concat", "gated"]
         and protocol["test_read_by_this_run"] is False, "Unexpected study design")
    for name, expected in protocol["code_sha256"].items():
        need(Path(name).name == name and sha(HERE / name) == expected, "Study source differs: " + name)
    core = load("core_support.py", protocol["code_sha256"]["core_support.py"])
    support = load("pilot_support.py", protocol["code_sha256"]["pilot_support.py"])
    driver_name = "railway_core_comparison_20261204.py"
    driver = load(driver_name, protocol["code_sha256"][driver_name])
    need(output.suffix == ".zip" and output.parent.is_dir() and folder not in output.parents
         and not output.exists() and not output.is_symlink(), "Export requires a new ZIP outside study")
    files = {}

    def add(path):
        path = core.safe_file(folder, path.relative_to(folder).as_posix())
        need(path.stat().st_size <= 16 * 1024**2, "Unexpectedly large review artifact")
        relative = path.relative_to(folder).as_posix()
        need(not path.name.endswith(".pt"), "Checkpoint bytes cannot be included")
        files[relative] = {"sha256": sha(path), "size_bytes": path.stat().st_size}

    for name in ("run_protocol.json", "completion.json", "environment.json", "validation_summary.json"):
        add(folder / name)
    summary = read(core.checked_ref(folder, completion["validation_summary"]))
    first = summary["results"]["65"]["text"]
    first_predictions = core.saved_predictions(core.checked_ref(folder, first["best_validation_predictions"]))
    expected_ids, expected_truth = first_predictions["identities"], first_predictions["truth"]
    orders, results, checkpoint_checks, epochs = {}, {}, {}, 0
    for seed in core.SEEDS:
        results[str(seed)] = {}
        for mode in core.MODES:
            at = folder / ("seed_" + str(seed)) / mode
            state = driver.verify_state(folder, at, mode, seed, protocol_sha, core)
            need(state is not None, "Missing completed fit")
            done = driver.verify_fit_completion(folder, at, state, mode, seed, protocol_sha, core, support,
                                                expected_ids, expected_truth, orders)
            need(done is not None and done == summary["results"][str(seed)][mode], "Summary fit differs")
            core.checked_ref(folder, completion["fit_receipts"][str(seed)][mode])
            need(completion["fit_receipts"][str(seed)][mode]["path"] == at.relative_to(folder).as_posix() + "/completion.json",
                 "Fit receipt pointer differs")
            results[str(seed)][mode] = done
            history = read(core.checked_ref(folder, done["history"]))["epochs"]
            epochs += len(history)
            for item in (state["checkpoint"], state["best_checkpoint"]):
                path = core.checked_ref(folder, item)
                checkpoint_checks[item["path"]] = {"sha256": item["sha256"], "size_bytes": path.stat().st_size}
            for path in at.rglob("*.json"):
                add(path)
            add(folder / ("seed_" + str(seed)) / "initialization.json")
            for entry in history:
                add(core.checked_ref(folder, entry["validation_predictions"]))
            replay = read(core.checked_ref(folder, done["best_checkpoint_replay"]))
            add(core.checked_ref(folder, replay["replayed_predictions"]))
            print("PASS seed={} {}: {} epochs".format(seed, mode, len(history)), flush=True)
    aggregate = core.aggregate(results)
    for key, value in aggregate.items():
        need(summary[key] == value, "Aggregated summary differs: " + key)
    report = {"status": "CORE_REVIEW_EXPORT_COMPLETE", "fits": 15,
              "epochs_metrics_recomputed": epochs, "checkpoint_bytes_verified": checkpoint_checks,
              "test_data_read": False, "new_training": False, "checkpoint_deserialization": False,
              "checkpoint_bytes_included": False, "source_files": files,
              "run_protocol_sha256": protocol_sha, "export_script_sha256": sha(Path(__file__).resolve()),
              "created_at_utc": datetime.now(timezone.utc).isoformat()}
    temporary = output.parent / ("." + output.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for relative, item in sorted(files.items()):
                    data = core.safe_file(folder, relative).read_bytes()
                    need(hashlib.sha256(data).hexdigest() == item["sha256"], "Artifact changed during export")
                    archive.writestr("study/" + relative, data)
                for name, expected in protocol["code_sha256"].items():
                    data = (HERE / name).read_bytes()
                    need(hashlib.sha256(data).hexdigest() == expected, "Source changed during export")
                    archive.writestr("source/" + name, data)
                archive.writestr("EXPORT_REPORT.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
                archive.writestr(Path(__file__).name, Path(__file__).read_bytes())
            stream.flush(); os.fsync(stream.fileno())
        with zipfile.ZipFile(temporary) as archive:
            need(archive.testzip() is None, "Export ZIP validation failed")
        os.link(str(temporary), str(output))
    finally:
        if temporary.exists():
            temporary.unlink()
    print("CORE_REVIEW_EXPORT_COMPLETE", flush=True)
    print("EXPORT_ZIP=" + str(output), flush=True)
    print("ZIP_SIZE_MIB={:.2f}".format(output.stat().st_size / 1024**2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    folder = args.study.resolve()
    output = (args.out.parent.resolve() / args.out.name) if args.out else folder.parent / (
        folder.name + "_review_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_" + uuid.uuid4().hex[:8] + ".zip")
    try:
        with (folder / "core.lock").open("rb") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("Study still has an active driver; wait until it exits")
            export(folder, output)
        return 0
    except Exception as exc:
        print("STOP: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        print("Study artifacts were not modified. Preserve them and send the error.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
