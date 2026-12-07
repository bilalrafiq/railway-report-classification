"""Atomic pilot artifacts, safe RNG snapshots and the declared stopping policy.

Only standard-library modules are imported here. Torch and NumPy are supplied
explicitly by the driver after its environment and source guards have passed.
"""

import hashlib
import json
import math
import numbers
import os
from pathlib import Path
import random
import uuid


MODES = ("text", "concat", "gated")


def require(condition, message="Requirement failed"):
    if not condition:
        raise RuntimeError(message)


def _file_sha(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return _file_sha(stream)


def _fsync_directory(directory):
    descriptor = os.open(str(directory), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write(path, writer, must_be_new=False):
    path = Path(path)
    require(path.parent.is_dir(), "Artifact parent directory does not exist: %s" % path.parent)
    if must_be_new:
        require(not path.exists() and not path.is_symlink(), "Checkpoint already exists: %s" % path)
    temporary = path.parent / (".%s.%s.tmp" % (path.name, uuid.uuid4().hex))
    try:
        descriptor = os.open(str(temporary), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        if must_be_new:
            require(not path.exists() and not path.is_symlink(), "Checkpoint target appeared during save: %s" % path)
        os.replace(str(temporary), str(path))
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_json(path, obj):
    # Serialize before opening a temporary file. NaN, infinity and cycles fail
    # without replacing an already committed pointer or receipt.
    data = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write(path, lambda stream: stream.write(data))


def save_checkpoint(path, payload, torch):
    """Save a new, uniquely named state. Existing checkpoints are never replaced."""
    _atomic_write(path, lambda stream: torch.save(payload, stream), must_be_new=True)
    return sha(path)


def load_checkpoint(path, expected_sha, torch):
    require(isinstance(expected_sha, str) and len(expected_sha) == 64
            and all(character in "0123456789abcdef" for character in expected_sha),
            "Expected checkpoint SHA-256 must be 64 lowercase hexadecimal characters")
    # Hash and load the same descriptor. Replacing the pathname between these
    # operations cannot substitute another inode for the verified file.
    with Path(path).open("rb") as stream:
        actual_sha = _file_sha(stream)
        require(actual_sha == expected_sha, "Checkpoint SHA-256 mismatch: %s" % path)
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True)


def capture_rng(torch, np, train_generator):
    """Return only Python primitives, tuples, lists and Torch tensors.

    NumPy's uint32 key array is represented by a CPU int64 tensor so the
    complete snapshot can be restored through weights_only=True loading.
    """
    numpy_state = np.random.get_state()
    require(len(numpy_state) == 5 and numpy_state[0] == "MT19937",
            "Unexpected global NumPy RNG format")
    keys = [int(value) for value in numpy_state[1]]
    require(len(keys) == 624 and all(0 <= value < 2 ** 32 for value in keys),
            "Unexpected NumPy MT19937 keys")
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": str(numpy_state[0]),
            "keys": torch.tensor(keys, dtype=torch.int64, device="cpu"),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda_all": [state.clone() for state in cuda_states],
        "cuda_device_count": len(cuda_states),
        "train_generator": train_generator.get_state().clone(),
    }


def restore_rng(snapshot, torch, np, generator):
    """Call after all constructors and state loads, before creating any iterator."""
    require(isinstance(snapshot, dict), "RNG snapshot must be a dictionary")
    needed = {"python", "numpy", "torch_cpu", "torch_cuda_all", "cuda_device_count", "train_generator"}
    require(needed.issubset(snapshot), "Incomplete RNG snapshot")
    numpy_state = snapshot["numpy"]
    require(isinstance(numpy_state, dict), "Invalid NumPy RNG snapshot")
    require(numpy_state.get("bit_generator") == "MT19937", "Unexpected NumPy bit generator")
    keys_tensor = numpy_state.get("keys")
    require(isinstance(keys_tensor, torch.Tensor) and keys_tensor.dtype == torch.int64,
            "NumPy RNG keys must be a Torch int64 tensor")
    require(keys_tensor.ndim == 1, "NumPy RNG keys must be one dimensional")
    keys = keys_tensor.tolist()
    require(len(keys) == 624 and all(type(value) is int and 0 <= value < 2 ** 32 for value in keys),
            "Invalid NumPy MT19937 key values")
    position = numpy_state.get("position")
    has_gauss = numpy_state.get("has_gauss")
    cached = numpy_state.get("cached_gaussian")
    require(type(position) is int and 0 <= position <= 624, "Invalid NumPy RNG position")
    require(type(has_gauss) is int and has_gauss in (0, 1), "Invalid NumPy Gaussian-cache flag")
    require(isinstance(cached, numbers.Real) and not isinstance(cached, bool)
            and math.isfinite(float(cached)), "Invalid NumPy cached Gaussian value")
    cuda_states = snapshot["torch_cuda_all"]
    require(isinstance(cuda_states, list), "CUDA RNG states must be a list")
    saved_count = snapshot["cuda_device_count"]
    require(type(saved_count) is int and saved_count >= 0 and saved_count == len(cuda_states),
            "Inconsistent saved CUDA device count")
    current_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    require(current_count == saved_count, "CUDA device count changed since the saved state")
    for name, state in [("CPU", snapshot["torch_cpu"]), ("training generator", snapshot["train_generator"])]:
        require(isinstance(state, torch.Tensor) and state.dtype == torch.uint8,
                "Invalid %s RNG tensor" % name)
    require(all(isinstance(state, torch.Tensor) and state.dtype == torch.uint8 for state in cuda_states),
            "Invalid CUDA RNG tensor")
    # CUDA initialization, if any, occurs before restoring the CPU and Python
    # streams. The driver must already have constructed its CUDA model.
    if cuda_states:
        torch.cuda.set_rng_state_all(cuda_states)
    torch.set_rng_state(snapshot["torch_cpu"])
    generator.set_state(snapshot["train_generator"])
    np.random.set_state(("MT19937", np.asarray(keys, dtype=np.uint32), position, has_gauss, float(cached)))
    random.setstate(snapshot["python"])


def _integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum, "%s must be an integer >= %d" % (name, minimum))


def _control(previous):
    require(isinstance(previous, dict), "Selection control must be a dictionary")
    require({"last_epoch", "best_epoch", "best_f1", "stale"}.issubset(previous), "Incomplete selection control")
    last = previous["last_epoch"]
    best_epoch = previous["best_epoch"]
    best_f1 = previous["best_f1"]
    stale = previous["stale"]
    _integer(last, "last_epoch")
    _integer(stale, "stale")
    if last == 0:
        require(best_epoch is None and best_f1 is None and stale == 0,
                "Epoch-zero control must have no best and zero stale epochs")
        require(previous.get("stop_reason") is None, "Epoch-zero control cannot be terminal")
    else:
        _integer(best_epoch, "best_epoch", 1)
        require(best_epoch <= last, "Best epoch exceeds the last completed epoch")
        require(isinstance(best_f1, numbers.Real) and not isinstance(best_f1, bool)
                and math.isfinite(float(best_f1)), "Best score must be finite")
        require(stale == last - best_epoch, "Stale counter disagrees with the best epoch")
    require(previous.get("stop_reason") in (None, "EARLY_STOPPED", "CAP_REACHED"), "Unknown stop reason")
    return last, best_epoch, best_f1, stale


def advance_selection(previous, epoch, score, cap, min_epochs=5, patience=3):
    """Commit one completed validation epoch under strict maximum selection."""
    _integer(min_epochs, "min_epochs", 1)
    _integer(patience, "patience", 1)
    _integer(cap, "cap", min_epochs)
    _integer(epoch, "epoch", 1)
    last, best_epoch, best_f1, stale = _control(previous)
    require(epoch == last + 1 and epoch <= cap, "Epoch must be sequential and within the active cap")
    require(previous.get("stop_reason") != "EARLY_STOPPED", "An early-stopped mode cannot resume")
    require(not (last >= min_epochs and stale >= patience), "Selection control already met early stopping")
    if previous.get("stop_reason") == "CAP_REACHED":
        require(last < cap, "A cap-limited mode requires an increased active cap")
    require(isinstance(score, numbers.Real) and not isinstance(score, bool)
            and math.isfinite(float(score)), "Validation score must be finite")
    score = float(score)
    improved = best_f1 is None or score > float(best_f1)
    if improved:
        best_epoch, best_f1, stale = epoch, score, 0
    else:
        stale += 1
    stop_reason = None
    if epoch >= min_epochs and stale >= patience:
        stop_reason = "EARLY_STOPPED"
    elif epoch == cap:
        stop_reason = "CAP_REACHED"
    return {"last_epoch": epoch, "best_epoch": best_epoch, "best_f1": float(best_f1),
            "stale": stale, "stop_reason": stop_reason, "improved": improved}


def choose_extension(states):
    """Decide once from the three immutable, completed cap-ten receipts."""
    require(isinstance(states, dict) and set(states) == set(MODES),
            "Phase one requires exactly text, concat and gated controls")
    cap_modes = []
    trigger_modes = []
    for mode in MODES:
        state = states[mode]
        last, best_epoch, _, stale = _control(state)
        require(5 <= last <= 10, "%s has not finished the initial phase" % mode)
        expected_reason = "EARLY_STOPPED" if stale >= 3 else ("CAP_REACHED" if last == 10 else None)
        require(expected_reason is not None and state.get("stop_reason") == expected_reason,
                "%s has an unfinished or inconsistent phase-one stop reason" % mode)
        if expected_reason == "EARLY_STOPPED":
            require(last == 5 or stale == 3, "%s continued past its first permitted early stop" % mode)
        else:
            cap_modes.append(mode)
            if best_epoch in (9, 10):
                trigger_modes.append(mode)
    return {"common_cap": 15 if trigger_modes else 10,
            "trigger_modes": trigger_modes,
            "eligible_modes": cap_modes if trigger_modes else []}
