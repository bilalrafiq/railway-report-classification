"""Pure control, artifact checks, and bounded checkpoint retention for the ablation study.

No model packages are imported. Only newly registered checkpoint generations
inside this study's owned fit directories can be pruned.
"""
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import uuid


MODES = ("ungated", "scalar")
SEEDS = (65, 66, 67, 68, 69)


def require(ok, message):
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
    require(isinstance(relative, str) and "\\" not in relative, "Invalid artifact path")
    p = PurePosixPath(relative)
    require(p.parts and not p.is_absolute() and ".." not in p.parts, "Artifact path escapes study")
    path = root
    for part in p.parts:
        path = path / part
        require(not path.is_symlink(), "Artifact symlink is not allowed: " + str(path))
    require(path.is_file() and root.resolve() in path.resolve().parents, "Missing artifact: " + str(path))
    return path


def ref(root, path):
    require(root.resolve() in path.resolve().parents, "Artifact outside study")
    return {"path": path.relative_to(root).as_posix(), "sha256": sha(path)}


def checked_ref(root, reference):
    require(isinstance(reference, dict) and set(reference) == {"path", "sha256"}, "Invalid reference")
    path = safe_file(root, reference["path"])
    require(sha(path) == reference["sha256"], "Artifact SHA-256 mismatch: " + str(path))
    return path


def initial_control():
    return {"last_epoch": 0, "best_epoch": None, "best_f1": None,
            "stale": 0, "stop_reason": None, "improved": False}


def validate_history(history, control, advance):
    require(isinstance(history, list) and len(history) == control["last_epoch"], "History length differs")
    previous = initial_control()
    for epoch, entry in enumerate(history, 1):
        require(entry["epoch"] == epoch and entry["training_records"] == 99784
                and entry["training_minibatches"] == 12473, "Incomplete core training epoch")
        previous = advance(previous, epoch, entry["macro_f1"], 20, min_epochs=5, patience=3)
        require(entry["control"] == previous, "Selection history disagrees with recorded rule")
    require(previous == control, "Final selection control differs from history")


def validate_snapshot(snapshot, state, mode, seed, protocol_sha, advance):
    require(snapshot.get("format_version") == 2 and snapshot.get("mode") == mode
            and snapshot.get("seed") == seed and snapshot.get("run_protocol_sha256") == protocol_sha
            and snapshot.get("cap_when_saved") == 20 and snapshot.get("control") == state["control"],
            "Checkpoint identity/control differs")
    validate_history(snapshot["history"], state["control"], advance)


def saved_predictions(path):
    identities, truth, predicted, probabilities = [], [], [], []
    seen = set()
    matrix = [[0] * 3 for _ in range(3)]
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == ["incident_id", "date", "true", "predicted", "p0", "p1", "p2"],
                "Unexpected validation columns")
        for row in reader:
            require(None not in row and None not in row.values(), "Malformed prediction row")
            gid, date = row["incident_id"], row["date"]
            y, p = int(row["true"]), int(row["predicted"])
            probs = [float(row["p" + str(k)]) for k in range(3)]
            require(gid and gid not in seen and 2018 <= int(date[:4]) <= 2020,
                    "Validation identifier/date is invalid")
            require(y in (0, 1, 2) and p in (0, 1, 2)
                    and all(math.isfinite(q) and 0 <= q <= 1 for q in probs)
                    and abs(sum(probs) - 1) <= 1e-5
                    and p == max(range(3), key=lambda k: probs[k]), "Invalid validation probabilities")
            seen.add(gid); identities.append((gid, date)); truth.append(y); predicted.append(p)
            probabilities.append(probs); matrix[y][p] += 1
    require(len(truth) == 6188 and [sum(row) for row in matrix] == [2556, 2511, 1121],
            "Validation support differs")
    f1 = []
    classwise = []
    for k in range(3):
        support = sum(matrix[k]); positives = sum(matrix[j][k] for j in range(3)); tp = matrix[k][k]
        score = 2 * tp / (support + positives)
        f1.append(score)
        classwise.append({"label": k, "support": support, "precision": tp / positives if positives else 0.0,
                          "recall": tp / support, "f1": score})
    return {"identities": identities, "truth": truth, "predicted": predicted,
            "probabilities": probabilities, "macro_f1": sum(f1) / 3,
            "accuracy": sum(matrix[k][k] for k in range(3)) / len(truth),
            "confusion_matrix": matrix, "classwise": classwise}


def check_prediction_scores(saved, entry):
    for metric in ("macro_f1", "accuracy"):
        require(math.isclose(saved[metric], entry[metric], abs_tol=1e-12, rel_tol=0),
                "Saved validation metric differs: " + metric)
    require(saved["confusion_matrix"] == entry["confusion_matrix"], "Saved confusion matrix differs")


def register_checkpoint(out, folder, reference, atomic_json):
    path = checked_ref(out, reference)
    require(path.parent.resolve() == (folder / "checkpoints").resolve(), "Checkpoint is outside this fit")
    index_path = folder / "checkpoint_index.json"
    index = read(index_path) if index_path.exists() else {"format_version": 1, "created": []}
    require(reference["path"] not in {item["path"] for item in index["created"]}, "Duplicate checkpoint registration")
    index["created"].append(dict(reference, size_bytes=path.stat().st_size))
    atomic_json(index_path, index)


def prune_after_fit(out, folder, state, protocol_sha, atomic_json):
    """Only after a complete fit, preserve current/best and previous recovery pointers.

    Record the exact planned deletions before unlinking anything. Check the
    ownership receipt, directory, filename and registered hash of every target.
    Missing superseded files from an interrupted prune remain recorded; all
    protected generations must still exist with their recorded hashes.
    """
    require(state["control"]["stop_reason"] in ("EARLY_STOPPED", "CAP_REACHED"),
            "Refuse to prune an unfinished fit")
    owner = read(folder / "owner.json")
    require(owner == {"run_protocol_sha256": protocol_sha,
                      "relative_folder": folder.relative_to(out).as_posix()}, "Fit ownership differs")
    keep = [state["checkpoint"], state["best_checkpoint"]]
    previous_path = folder / "previous_state.json"
    if previous_path.exists():
        previous = read(previous_path)
        require(previous["run_protocol_sha256"] == protocol_sha
                and previous["mode"] == state["mode"] and previous["seed"] == state["seed"]
                and previous["control"]["last_epoch"] == state["control"]["last_epoch"] - 1,
                "Previous recovery receipt differs")
        keep.extend([previous["checkpoint"], previous["best_checkpoint"]])
    keep_paths = set()
    for item in keep:
        path = checked_ref(out, item)
        require(path.parent.resolve() == (folder / "checkpoints").resolve(), "Protected checkpoint outside fit")
        keep_paths.add(item["path"])
    index = read(folder / "checkpoint_index.json")
    require(index["format_version"] == 1 and isinstance(index["created"], list), "Invalid checkpoint index")
    candidates = []
    for item in index["created"]:
        require(set(item) == {"path", "sha256", "size_bytes"}, "Invalid checkpoint index entry")
        relative = item["path"]
        require(isinstance(relative, str) and "\\" not in relative, "Invalid registered path")
        p = PurePosixPath(relative)
        require(not p.is_absolute() and ".." not in p.parts, "Registered checkpoint escapes fit")
        path = out.joinpath(*p.parts)
        require(path.parent.resolve() == (folder / "checkpoints").resolve()
                and path.name.startswith("epoch_") and path.suffix == ".pt"
                and not path.is_symlink(), "Refuse to prune a path outside this fit")
        if relative not in keep_paths and path.exists():
            require(path.is_file() and path.stat().st_size == item["size_bytes"] and sha(path) == item["sha256"],
                    "Superseded checkpoint changed; preserve and inspect")
            candidates.append(item)
    if not candidates:
        return {"newly_pruned": 0, "retained_checkpoint_paths": sorted(keep_paths)}
    journal_dir = folder / "pruning"
    journal_dir.mkdir(exist_ok=True)
    journal_path = journal_dir / ("prune_" + uuid.uuid4().hex + ".json")
    journal = {"run_protocol_sha256": protocol_sha, "status": "PLANNED",
               "keep": sorted(keep_paths), "targets": candidates}
    atomic_json(journal_path, journal)
    for item in candidates:
        path = checked_ref(out, {"path": item["path"], "sha256": item["sha256"]})
        path.unlink()
    journal["status"] = "COMPLETE"
    atomic_json(journal_path, journal)
    return {"newly_pruned": len(candidates), "retained_checkpoint_paths": sorted(keep_paths),
            "journal": ref(out, journal_path)}


def aggregate(results):
    require(set(results) == {str(s) for s in SEEDS}, "Not all designated seeds completed")
    for seed in SEEDS:
        require(set(results[str(seed)]) == set(MODES), "Missing condition for designated seed")
    summary = {}
    for mode in MODES:
        values = [results[str(seed)][mode]["best_validation_macro_f1"] for seed in SEEDS]
        summary[mode] = {"seed_order": list(SEEDS), "values": values,
                         "mean": statistics.mean(values), "sample_standard_deviation": statistics.stdev(values)}
    contrasts = {}
    for left, right in (("scalar", "ungated"),):
        values = [results[str(seed)][left]["best_validation_macro_f1"]
                  - results[str(seed)][right]["best_validation_macro_f1"] for seed in SEEDS]
        contrasts[left + "_minus_" + right] = {"values": values, "mean": statistics.mean(values),
                                               "sample_standard_deviation": statistics.stdev(values)}
    return {"metric": "Selected validation macro-F1", "conditions": summary,
            "paired_seed_contrasts": contrasts, "test_evaluated": False,
            "prior_historical_test_access": True, "pilot_included": False,
            "architectural_superiority_established_by_this_summary": False}


def checkpoint_metadata(out, folder, reference, check_bytes=True):
    """Validate a fit-owned checkpoint; optional bytes check is for synthetic records."""
    require(set(reference) == {"path", "sha256"}, "Invalid checkpoint reference")
    relative = PurePosixPath(reference["path"])
    require(not relative.is_absolute() and ".." not in relative.parts and "\\" not in reference["path"],
            "Invalid checkpoint path")
    path = out.joinpath(*relative.parts)
    require(path.parent.resolve() == (folder / "checkpoints").resolve()
            and path.name.startswith("epoch_") and path.suffix == ".pt" and not path.is_symlink(),
            "Checkpoint is outside its owned fit")
    require(isinstance(reference["sha256"], str) and len(reference["sha256"]) == 64,
            "Invalid checkpoint digest")
    if check_bytes:
        checked_ref(out, reference)
    return path


def verify_checkpoint_inventory(out, folder, state, protocol_sha, check_bytes=True):
    """Check retained generations and prove any missing registered generation was pruned."""
    require(read(folder / "owner.json") == {"run_protocol_sha256": protocol_sha,
        "relative_folder": folder.relative_to(out).as_posix()}, "Checkpoint ownership differs")
    index = read(folder / "checkpoint_index.json")
    require(index["format_version"] == 1 and isinstance(index["created"], list), "Checkpoint index format")
    registered = {}
    for item in index["created"]:
        require(set(item) == {"path", "sha256", "size_bytes"}, "Checkpoint index entry format")
        checkpoint_metadata(out, folder, {k:item[k] for k in ("path", "sha256")}, False)
        require(item["path"] not in registered and type(item["size_bytes"]) is int and item["size_bytes"] > 0,
                "Duplicate or invalid checkpoint index entry")
        registered[item["path"]] = item
    pruned = set()
    for path in (folder / "pruning").glob("*.json"):
        require(not path.is_symlink(), "Pruning receipt is a symlink")
        journal = read(path)
        require(journal["run_protocol_sha256"] == protocol_sha
                and journal["status"] in ("PLANNED", "COMPLETE"), "Pruning receipt identity")
        for item in journal["targets"]:
            require(item["path"] in registered and item == registered[item["path"]]
                    and item["path"] not in journal["keep"], "Pruning target differs from registered generation")
            pruned.add(item["path"])
    protected = [state["checkpoint"], state["best_checkpoint"]]
    previous_path = folder / "previous_state.json"
    if previous_path.exists():
        previous = read(previous_path)
        require(previous["run_protocol_sha256"] == protocol_sha and previous["seed"] == state["seed"]
                and previous["mode"] == state["mode"]
                and previous["control"]["last_epoch"] == state["control"]["last_epoch"]-1,
                "Previous recovery state identity")
        protected.extend([previous["checkpoint"], previous["best_checkpoint"]])
    for item in protected:
        checkpoint_metadata(out, folder, item, check_bytes)
        require(item["path"] in registered and registered[item["path"]]["sha256"] == item["sha256"],
                "Protected checkpoint is not registered")
    receipts = {}
    for relative, item in registered.items():
        path = out / relative
        if path.exists():
            if check_bytes:
                require(path.stat().st_size == item["size_bytes"] and sha(path) == item["sha256"],
                        "Registered checkpoint bytes differ")
            receipts[relative] = {"sha256":item["sha256"], "size_bytes":item["size_bytes"], "registered":True}
        else:
            require(relative in pruned, "Registered checkpoint is missing without a pruning receipt")
    # Interrupted saves can leave an unregistered generation. Preserve and report
    # it; do not silently delete it or use it as a committed recovery pointer.
    if check_bytes:
        for path in (folder / "checkpoints").glob("*.pt"):
            relative = path.relative_to(out).as_posix()
            require(not path.is_symlink() and path.is_file(), "Unexpected checkpoint object")
            if relative not in registered:
                receipts[relative] = {"sha256":sha(path), "size_bytes":path.stat().st_size, "registered":False}
    return receipts


def verify_fit_records(out, folder, state, mode, seed, protocol_sha, advance,
                       expected_ids, expected_truth, orders, check_checkpoints=True):
    """Pure, independent completed-record checks; loads no model package/tensors."""
    require(state["seed"] == seed and state["mode"] == mode and mode in MODES and seed in SEEDS
            and state["run_protocol_sha256"] == protocol_sha and state["cap_when_saved"] == 20,
            "Completed fit state identity")
    for item in (state["checkpoint"], state["best_checkpoint"]):
        checkpoint_metadata(out, folder, item, check_checkpoints)
    done = read(folder / "completion.json")
    require(done["status"] == "CORE_FIT_COMPLETE" and done["seed"] == seed and done["mode"] == mode
            and done["run_protocol_sha256"] == protocol_sha and done["test_evaluated"] is False
            and done["last_checkpoint"] == state["checkpoint"]
            and done["best_checkpoint"] == state["best_checkpoint"], "Completed fit receipt identity")
    history = read(checked_ref(out, done["history"]))
    require(history["source_checkpoint_sha256"] == state["checkpoint"]["sha256"], "History checkpoint anchor")
    validate_history(history["epochs"], state["control"], advance)
    require(state["control"]["stop_reason"] in ("EARLY_STOPPED", "CAP_REACHED"), "Unfinished fit")
    for entry in history["epochs"]:
        prediction_path = checked_ref(out, entry["validation_predictions"])
        require(prediction_path.parent.resolve() == (folder / "epochs").resolve(), "Epoch predictions outside fit")
        saved = saved_predictions(prediction_path)
        require(saved["identities"] == expected_ids and saved["truth"] == expected_truth, "Epoch prediction identities/truth")
        check_prediction_scores(saved, entry)
        metric_path = prediction_path.with_name(prediction_path.name.replace("_predictions.csv", "_metrics.json"))
        require(read(metric_path) == entry, "Epoch metric record differs from checkpoint history")
        order_key = (seed, entry["epoch"])
        require(orders.setdefault(order_key, entry["training_order_sha256"]) == entry["training_order_sha256"],
                "Within-seed sample orders differ across ablations")
    control = state["control"]
    best = history["epochs"][control["best_epoch"]-1]
    require(done["best_epoch"] == control["best_epoch"] and done["last_epoch"] == control["last_epoch"]
            and done["stop_reason"] == control["stop_reason"]
            and done["best_validation_predictions"] == best["validation_predictions"], "Completed fit selection differs")
    selected = saved_predictions(checked_ref(out, done["best_validation_predictions"]))
    check_prediction_scores(selected, {"macro_f1":done["best_validation_macro_f1"],
        "accuracy":done["best_validation_accuracy"], "confusion_matrix":done["confusion_matrix"]})
    require(done["classwise"] == selected["classwise"], "Selected classwise summary")
    for total, field in (("training_seconds", "train_seconds"), ("validation_seconds", "validation_seconds")):
        require(abs(done[total]-sum(entry[field] for entry in history["epochs"])) <= 1e-9, "Completed timing differs")
    replay = read(checked_ref(out, done["best_checkpoint_replay"]))
    require(replay["status"] == "BEST_CHECKPOINT_VALIDATION_REPLAY_PASSED"
            and replay["checkpoint"] == state["best_checkpoint"]
            and replay["saved_selected_predictions"] == best["validation_predictions"], "Selected replay checkpoint anchor")
    repeated = saved_predictions(checked_ref(out, replay["replayed_predictions"]))
    require(repeated["identities"] == expected_ids and repeated["truth"] == expected_truth
            and repeated["predicted"] == selected["predicted"] and replay["changed_classes"] == 0,
            "Selected replay identity/classes differ")
    maximum_error = 0.0
    for old, new in zip(selected["probabilities"], repeated["probabilities"]):
        for a,b in zip(old,new):
            maximum_error = max(maximum_error, abs(a-b))
            require(abs(a-b) <= 1e-6+1e-5*abs(a), "Selected replay probability tolerance")
    require(abs(maximum_error-replay["maximum_probability_absolute_error"]) <= 1e-12
            and replay["atol"] == 1e-6 and replay["rtol"] == 1e-5
            and replay["test_evaluated"] is False, "Selected replay error/tolerance differs")
    parameter_audit = read(checked_ref(out, done["parameter_audit"]))
    require(parameter_audit["mode"] == mode and parameter_audit["optimizer_parameters"] > 0
            and parameter_audit["optimizer_parameters"] == parameter_audit["parameters_with_gradient"]
            and parameter_audit["optimizer_names_without_gradient"] == [], "Optimizer parameter activity differs")
    initialization = read(checked_ref(out, done["initialization"]))
    require(initialization["seed"] == seed and initialization["mode"] == mode
            and initialization["run_protocol_sha256"] == protocol_sha,
            "Initialization receipt identity")
    for field in ("full_fresh_legacy_model_state_sha256", "shared_parameters_sha256"):
        require(isinstance(initialization[field],str) and len(initialization[field]) == 64,
                "Shared initialization fingerprint missing")
    require(initialization["gate_customization_preserves_all_global_rngs"] is True
            and initialization["rng_before_gate_customization_sha256"]
                == initialization["rng_after_gate_customization_sha256"],
            "Gate construction changed the recorded training RNG streams")
    return done
