"""Pure selection, lineage and file helpers for a bounded sensitivity stage."""
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import uuid

SEEDS = (65, 66, 67, 68, 69)
MODES = ("text", "concat", "gated")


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


def file_at(root, relative):
    need(isinstance(relative, str) and "\\" not in relative, "Invalid relative path")
    parts = PurePosixPath(relative)
    need(parts.parts and not parts.is_absolute() and ".." not in parts.parts, "Path escapes stage")
    path = root
    for part in parts.parts:
        path = path / part
        need(not path.is_symlink(), "Symlink is not an input: " + str(path))
    need(path.is_file() and root.resolve() in path.resolve().parents, "Missing file: " + str(path))
    return path


def ref(root, path):
    need(root.resolve() in path.resolve().parents, "Reference outside stage")
    return {"path": path.relative_to(root).as_posix(), "sha256": sha(path)}


def checked(root, reference):
    need(set(reference) == {"path", "sha256"}, "Unexpected file reference")
    path = file_at(root, reference["path"])
    need(sha(path) == reference["sha256"], "SHA-256 mismatch: " + str(path))
    return path


def scoped(reference, parent, out, proof):
    need(set(reference) == {"scope", "path", "sha256"}
         and reference["scope"] in ("parent", "stage"), "Invalid scoped checkpoint reference")
    if reference["scope"] == "parent":
        expected = proof["checkpoint_bytes"].get(reference["path"])
        need(expected is not None and expected["sha256"] == reference["sha256"],
             "Parent checkpoint is not in the accepted byte-check record")
    root = parent if reference["scope"] == "parent" else out
    return checked(root, {key: reference[key] for key in ("path", "sha256")})


def select_eligible(results):
    need(set(results) == {str(seed) for seed in SEEDS}, "Missing designated parent seeds")
    eligible = []
    for seed in SEEDS:
        need(set(results[str(seed)]) == set(MODES), "Missing parent condition")
        for mode in MODES:
            item = results[str(seed)][mode]
            last, best = item["last_epoch"], item["best_epoch"]
            need(type(last) is int and type(best) is int and 1 <= best <= last <= 15,
                 "Invalid parent epoch selection")
            if item["stop_reason"] == "CAP_REACHED":
                need(last == 15 and last - best < 3, "Inconsistent cap-limited parent fit")
                eligible.append({"seed": seed, "mode": mode})
            else:
                need(item["stop_reason"] == "EARLY_STOPPED" and last >= 5 and last - best >= 3,
                     "Parent fit has no valid terminal condition")
    return eligible


def validate_continuation(parent_history, history, control, advance):
    need(len(parent_history) == 15 and len(history) >= 15 and len(history) <= 20
         and history[:15] == parent_history, "Parent history was changed or continuation is out of bounds")
    previous = parent_history[-1]["control"]
    need(previous["last_epoch"] == 15 and previous["stop_reason"] == "CAP_REACHED",
         "Only a cap-limited parent boundary can continue")
    for epoch, entry in enumerate(history[15:], 16):
        need(entry["epoch"] == epoch and entry["training_records"] == 99784
             and entry["training_minibatches"] == 12473, "Incomplete sensitivity epoch")
        previous = advance(previous, epoch, entry["macro_f1"], 20, min_epochs=5, patience=3)
        need(entry["control"] == previous, "Continuation selection/stale counter differs")
    need(previous == control, "Continuation final control differs")


def terminal(control):
    return control["stop_reason"] == "EARLY_STOPPED" or control["last_epoch"] == 20


def copy_exact(source, destination, expected_sha):
    need(sha(source) == expected_sha, "Source changed before copying")
    destination.parent.mkdir(parents=True, exist_ok=True)
    need(not destination.is_symlink(), "Copy target is a symlink")
    if destination.exists():
        need(destination.is_file() and sha(destination) == expected_sha, "Existing copied artifact differs")
        return
    temporary = destination.parent / ("." + destination.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with source.open("rb") as src, temporary.open("xb") as dst:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                dst.write(block)
            dst.flush(); os.fsync(dst.fileno())
        need(sha(temporary) == expected_sha, "Copied artifact hash differs")
        os.link(str(temporary), str(destination))
    finally:
        if temporary.exists():
            temporary.unlink()


def quantiles(values, np):
    array = np.asarray(values, dtype=np.float64)
    need(array.size and np.isfinite(array).all(), "Invalid diagnostic values")
    fractions = [.01, .05, .25, .5, .75, .95, .99]
    return {"count": int(array.size), "mean": float(array.mean()), "minimum": float(array.min()),
            "maximum": float(array.max()),
            "quantiles": {str(q): float(np.quantile(array, q)) for q in fractions}}


def residual_rows(anchor, delta, gate, np):
    need(anchor.shape == delta.shape == gate.shape and anchor.ndim == 2
         and np.isfinite(anchor).all() and np.isfinite(delta).all() and np.isfinite(gate).all()
         and ((gate >= 0) & (gate <= 1)).all(), "Invalid gate/latent diagnostic arrays")
    a = np.linalg.norm(anchor.astype(np.float64), axis=1)
    d = np.linalg.norm(delta.astype(np.float64), axis=1)
    correction = np.linalg.norm((gate * delta).astype(np.float64), axis=1)
    return a, d, correction, correction / (a + 1e-12)
