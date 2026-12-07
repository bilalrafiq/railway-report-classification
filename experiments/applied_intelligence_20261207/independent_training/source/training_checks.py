"""Mandatory bounded binary-task runtime checks; Torch is provided by the runner.

The restart check uses synthetic CPU data/model and separate private train and
validation generators, plus CUDA random traces.  The resource check makes 15
throw-away updates per condition on one fixed training-only batch padded to
256 tokens.  Neither check scores real validation/test data or saves fitted
weights for subsequent training.
"""
from contextlib import contextmanager
import copy
import gc
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import random
import time
import uuid

MODES = ("text", "concat", "gated", "ungated", "scalar", "published_attention")
WARMUP_UPDATES = 5
MEASURED_UPDATES = 10
BATCH_SIZE = 8
MAXIMUM_TOKENS = 256
RESOURCE_SEED = 65
MINIMUM_FREE_GPU_BYTES = 3 * 1024 ** 3
RESUME_STATUS = "INDEPENDENT_RESUME_SELF_TEST_PASSED"
RESOURCE_STATUS = "INDEPENDENT_RESOURCE_CHECK_COMPLETE"
RESOURCE_CHECKS = ("all_six_conditions_completed", "all_optimizer_parameters_receive_gradients",
                   "all_updates_and_adamw_states_finite", "same_legacy_initialization",
                   "same_binary_base_initialization", "same_common_initialization",
                   "temporary_weights_discarded", "caller_global_rng_preserved",
                   "no_validation_or_test_scoring", "padded_length_256_batch_8")
RESUME_CHECKS = ("training_sample_order", "validation_sample_order", "loss_and_random_trace",
                 "model", "optimizer", "all_global_rng_states", "training_generator_state",
                 "validation_generator_state", "validation_generator_was_consumed")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _protocol(ctx):
    value = getattr(ctx, "protocol_sha", getattr(ctx, "protocol_sha256", None))
    need(_hex(value), "Runtime checks require the committed run-protocol SHA-256")
    return value


def _same(a, b, torch):
    if torch.is_tensor(a):
        return (torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape
                and torch.equal(a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(_same(a[k], b[k], torch) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y, torch) for x, y in zip(a, b))
    return a == b


def capture_loader_rng(ctx, train_generator, validation_generator):
    """Both private loader states plus Python, NumPy, CPU and every CUDA RNG."""
    snapshot = ctx.io.capture_rng(ctx.torch, ctx.np, train_generator)
    snapshot["validation_generator"] = validation_generator.get_state().clone()
    return snapshot


def restore_loader_rng(snapshot, ctx, train_generator, validation_generator):
    state = snapshot.get("validation_generator")
    need(ctx.torch.is_tensor(state) and state.dtype == ctx.torch.uint8 and state.ndim == 1,
         "Missing or invalid private validation-generator state")
    ctx.io.restore_rng(snapshot, ctx.torch, ctx.np, train_generator)
    validation_generator.set_state(state)


@contextmanager
def preserved_global_rng(ctx):
    """Protect caller RNG streams even when a bounded diagnostic fails."""
    train = ctx.torch.Generator().manual_seed(0)
    validation = ctx.torch.Generator().manual_seed(1)
    before = capture_loader_rng(ctx, train, validation)
    try:
        yield
    finally:
        restore_loader_rng(before, ctx, train, validation)
        need(_same(before, capture_loader_rng(ctx, train, validation), ctx.torch),
             "Runtime diagnostic failed to restore caller RNG streams")


def _check_resume_receipt(result, protocol_sha):
    need(result.get("status") == RESUME_STATUS and result.get("run_protocol_sha256") == protocol_sha
         and result.get("passed") is True, "Resume self-test receipt identity/status differs")
    checks = result.get("checks")
    need(isinstance(checks, dict) and set(checks) == set(RESUME_CHECKS)
         and all(value is True for value in checks.values()), "Binary resume checks are incomplete")
    checkpoint = result.get("checkpoint")
    need(isinstance(checkpoint, dict) and set(checkpoint) == {"path", "sha256"}
         and _hex(checkpoint["sha256"]), "Resume self-test checkpoint receipt differs")
    relative = PurePosixPath(checkpoint["path"])
    need(not relative.is_absolute() and ".." not in relative.parts and "\\" not in checkpoint["path"]
         and relative.parent == PurePosixPath("resume_self_test") and relative.suffix == ".pt",
         "Resume self-test checkpoint is outside the owned check folder")
    need(result.get("output_classes") == 2 and result.get("private_loader_generators") == 2
         and result.get("global_rng_preserved") is True
         and result.get("actual_dataset_used") is False
         and result.get("model_performance_scoring") is False,
         "Resume self-test scope differs")


def _check_resource_receipt(result, protocol_sha):
    need(result.get("status") == RESOURCE_STATUS and result.get("run_protocol_sha256") == protocol_sha
         and result.get("passed") is True, "Resource-check identity/status differs")
    checks = result.get("checks")
    need(isinstance(checks, dict) and set(checks) == set(RESOURCE_CHECKS)
         and all(value is True for value in checks.values()), "Resource-check pass flags are incomplete")
    need(result.get("seed") == RESOURCE_SEED and result.get("batch_size") == BATCH_SIZE
         and result.get("maximum_tokens") == MAXIMUM_TOKENS
         and result.get("warmup_updates_per_condition") == WARMUP_UPDATES
         and result.get("measured_updates_per_condition") == MEASURED_UPDATES
         and result.get("global_rng_preserved") is True
         and result.get("temporary_weights_discarded") is True
         and result.get("validation_scored") is False and result.get("test_scored") is False
         and result.get("train_batch_source") == "first_eight_accepted_training_records",
         "Resource-check scope differs")
    conditions = result.get("conditions")
    need(isinstance(conditions, dict) and set(conditions) == set(MODES), "Not all six resource conditions passed")
    shared, binary, legacy = set(), set(), set()
    for mode, row in conditions.items():
        need(row.get("mode") == mode and row.get("updates_completed") == WARMUP_UPDATES + MEASURED_UPDATES
             and row.get("all_updates_finite") is True and row.get("weights_discarded") is True,
             "Resource updates are incomplete: " + mode)
        need(row.get("optimizer_parameters") == row.get("parameters_with_gradient")
             and type(row.get("optimizer_parameters")) is int and row["optimizer_parameters"] > 0
             and row.get("optimizer_names_without_gradient") == []
             and row.get("gradient_presence_includes_zero_gradients") is True,
             "Resource optimizer/gradient receipt differs: " + mode)
        need(type(row.get("optimizer_state_parameter_tensors")) is int
             and row["optimizer_state_parameter_tensors"] > 0,
             "AdamW states were not allocated: " + mode)
        for field in ("measured_seconds", "seconds_per_measured_update"):
            value = row.get(field)
            need(isinstance(value, (int, float)) and not isinstance(value, bool)
                 and math.isfinite(value) and value > 0, "Invalid resource timing: " + mode)
        need(math.isclose(row["seconds_per_measured_update"] * MEASURED_UPDATES,
                          row["measured_seconds"], rel_tol=1e-12, abs_tol=1e-12),
             "Resource timing count differs: " + mode)
        need(type(row.get("peak_allocated_bytes")) is int and row["peak_allocated_bytes"] > 0
             and type(row.get("peak_reserved_bytes")) is int
             and row["peak_reserved_bytes"] >= row["peak_allocated_bytes"],
             "Invalid resource peak memory: " + mode)
        for field, collection in (("shared_parameters_sha256", shared),
                                  ("full_fresh_binary_base_state_sha256", binary),
                                  ("full_fresh_legacy_model_state_sha256", legacy)):
            need(_hex(row.get(field)), "Missing resource initializer fingerprint: " + mode)
            collection.add(row[field])
    need(len(shared) == len(binary) == len(legacy) == 1,
         "Resource conditions did not share their prescribed fresh initializer")
    need(result.get("common_initialization_matches_all_six") is True,
         "Resource common-initialization receipt is missing")


def verify_checks(out, protocolsha, check_checkpoint_bytes=True):
    """Read committed runtime-check receipts; optionally rehash tiny server checkpoint.

    Export-only metadata review may explicitly pass False because weights are
    omitted. A server runner should retain the default True.
    """
    out = Path(out)
    need(_hex(protocolsha), "Invalid run-protocol SHA-256 for runtime checks")
    resume_path = out / "resume_self_test/result.json"
    resource_path = out / "resource_check.json"
    need(resume_path.is_file() and not resume_path.is_symlink()
         and resource_path.is_file() and not resource_path.is_symlink(), "Missing runtime-check receipts")
    resume, resource = read(resume_path), read(resource_path)
    _check_resume_receipt(resume, protocolsha)
    _check_resource_receipt(resource, protocolsha)
    if check_checkpoint_bytes:
        checkpoint = out.joinpath(*PurePosixPath(resume["checkpoint"]["path"]).parts)
        need(checkpoint.is_file() and not checkpoint.is_symlink()
             and sha(checkpoint) == resume["checkpoint"]["sha256"],
             "Tiny restart checkpoint bytes differ")
    return {"resume_self_test": {"path": "resume_self_test/result.json", "sha256": sha(resume_path)},
            "resource_check": {"path": "resource_check.json", "sha256": sha(resource_path)}}


def resume_self_test(ctx, out):
    """Tiny binary CPU dropout/AdamW restart test with two private loader RNGs."""
    out, protocol_sha = Path(out), _protocol(ctx)
    folder = out / "resume_self_test"
    result_path = folder / "result.json"
    if result_path.exists():
        need(not result_path.is_symlink(), "Committed runtime-check receipt is symlinked")
        result = read(result_path)
        _check_resume_receipt(result, protocol_sha)
        path = out.joinpath(*PurePosixPath(result["checkpoint"]["path"]).parts)
        need(path.is_file() and not path.is_symlink() and sha(path) == result["checkpoint"]["sha256"],
             "Existing tiny restart checkpoint bytes differ")
        return result
    torch, np = ctx.torch, ctx.np
    need(torch.cuda.is_available(), "CUDA is required for the all-stream restart check")
    from torch.utils.data import DataLoader, TensorDataset
    folder.mkdir(exist_ok=True)
    need(not folder.is_symlink(), "Runtime-check folder is symlinked")

    def setup():
        random.seed(812)
        np.random.seed(812)
        torch.manual_seed(812)
        torch.cuda.manual_seed_all(812)
        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(.2), torch.nn.Linear(8, 2))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        train_generator = torch.Generator().manual_seed(421)
        validation_generator = torch.Generator().manual_seed(422)
        data = TensorDataset(torch.arange(80, dtype=torch.float32).reshape(20, 4) / 80,
                             torch.arange(20) % 2, torch.arange(20))
        train_loader = DataLoader(data, batch_size=4, shuffle=True, generator=train_generator, num_workers=0)
        validation_loader = DataLoader(data, batch_size=4, shuffle=False,
                                      generator=validation_generator, num_workers=0)
        return model, optimizer, train_generator, validation_generator, train_loader, validation_loader

    def epoch(model, optimizer, train_loader, validation_loader):
        model.train()
        order, trace = [], []
        for x, y, ids in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            order.extend(ids.tolist())
            trace.append([float(loss.item()), random.random(), float(np.random.rand()),
                          torch.rand(3).tolist(), torch.rand(3, device=ctx.device).cpu().tolist()])
        model.eval()
        validation_order = []
        with torch.no_grad():
            for x, _, ids in validation_loader:
                model(x)
                validation_order.extend(ids.tolist())
        return order, validation_order, trace

    with preserved_global_rng(ctx):
        model, optimizer, train_gen, val_gen, train_loader, val_loader = setup()
        val_initial_state = val_gen.get_state().clone()
        epoch(model, optimizer, train_loader, val_loader)
        # Retain incomplete earlier attempts after interruption, instead of
        # overwriting their checkpoints. Only result.json commits acceptance.
        checkpoint_path = folder / "tinyboundary.pt"
        if checkpoint_path.exists():
            checkpoint_path = folder / ("tinyboundary_retry_" + uuid.uuid4().hex[:12] + ".pt")
        snapshot = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "rng": capture_loader_rng(ctx, train_gen, val_gen), "output_classes": 2,
                    "run_protocol_sha256": protocol_sha}
        checkpoint_sha = ctx.io.save_checkpoint(checkpoint_path, snapshot, torch)
        expected_order, expected_validation_order, expected_trace = epoch(model, optimizer, train_loader, val_loader)
        expected_model = {k: value.detach().clone() for k, value in model.state_dict().items()}
        expected_optimizer = copy.deepcopy(optimizer.state_dict())
        expected_rng = capture_loader_rng(ctx, train_gen, val_gen)
        restored, restored_optimizer, restored_train, restored_val, loader, validation = setup()
        checkpoint = ctx.io.load_checkpoint(checkpoint_path, checkpoint_sha, torch)
        need(checkpoint["output_classes"] == 2 and checkpoint["run_protocol_sha256"] == protocol_sha,
             "Tiny binary checkpoint identity differs")
        restored.load_state_dict(checkpoint["model"], strict=True)
        restored_optimizer.load_state_dict(checkpoint["optimizer"])
        restore_loader_rng(checkpoint["rng"], ctx, restored_train, restored_val)
        order, validation_order, trace = epoch(restored, restored_optimizer, loader, validation)
        actual_rng = capture_loader_rng(ctx, restored_train, restored_val)
        global_keys = set(expected_rng) - {"train_generator", "validation_generator"}
        checks = {"training_sample_order": order == expected_order,
                  "validation_sample_order": validation_order == expected_validation_order,
                  "loss_and_random_trace": trace == expected_trace,
                  "model": _same(expected_model, restored.state_dict(), torch),
                  "optimizer": _same(expected_optimizer, restored_optimizer.state_dict(), torch),
                  "all_global_rng_states": _same({k:expected_rng[k] for k in global_keys},
                                                  {k:actual_rng[k] for k in global_keys}, torch),
                  "training_generator_state": _same(expected_rng["train_generator"], actual_rng["train_generator"], torch),
                  "validation_generator_state": _same(expected_rng["validation_generator"], actual_rng["validation_generator"], torch),
                  "validation_generator_was_consumed": not torch.equal(val_initial_state, expected_rng["validation_generator"])}
        need(all(checks.values()), "Binary checkpoint/restart self-test failed: " + str(checks))
    result = {"status": RESUME_STATUS, "run_protocol_sha256": protocol_sha, "checks": checks,
              "passed": True, "checkpoint": {"path": checkpoint_path.relative_to(out).as_posix(),
                                               "sha256": checkpoint_sha},
              "output_classes": 2, "private_loader_generators": 2, "global_rng_preserved": True,
              "actual_dataset_used": False, "model_performance_scoring": False,
              "scope": "Small CPU binary dropout/AdamW serialization/restart check with both loader generators and all global RNGs; not full-training bitwise reproducibility."}
    _check_resume_receipt(result, protocol_sha)
    ctx.io.atomic_json(result_path, result)
    print("INDEPENDENT RESUME SELF-TEST PASSED: binary model, AdamW, both loader generators, sample orders, losses and all RNG streams.", flush=True)
    return result


def _resource_batch(ctx):
    torch = ctx.torch
    need(len(ctx.train_records) >= BATCH_SIZE, "At least eight accepted training records are required")
    rows = ctx.train_records[:BATCH_SIZE]
    need(all(isinstance(r.get("text"), str) and r["text"] and len(r.get("numeric", [])) == 1
             and len(r.get("categorical", [])) == 3 and r.get("label") in (0, 1) for r in rows),
         "Resource inputs are not the accepted binary training schema")
    encoded = ctx.tokenizer([r["text"] for r in rows], padding="max_length", truncation=True,
                            max_length=MAXIMUM_TOKENS, return_tensors="pt")
    input_ids = encoded["input_ids"].to(ctx.device)
    attention_mask = encoded["attention_mask"].to(ctx.device)
    need(tuple(input_ids.shape) == (BATCH_SIZE, MAXIMUM_TOKENS)
         and tuple(attention_mask.shape) == tuple(input_ids.shape), "Worst-padded resource batch differs")
    nums = torch.tensor([r["numeric"] for r in rows], dtype=torch.float32, device=ctx.device)
    cats = torch.tensor([r["categorical"] for r in rows], dtype=torch.long, device=ctx.device)
    labels = torch.tensor([r["label"] for r in rows], dtype=torch.long, device=ctx.device)
    return nums, cats, input_ids, attention_mask, labels


def _update(ctx, model, mode, optimizer, parameters, active_names, batch):
    torch = ctx.torch
    nums, cats, ids, mask, labels = batch
    optimizer.zero_grad(set_to_none=True)
    logits = ctx.model_ops.forward_for_mode(model, mode, nums, cats, ids, mask, torch)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    need(bool(torch.isfinite(logits).all().item()) and bool(torch.isfinite(loss).item()),
         "Nonfinite logits/loss during resource check: " + mode)
    loss.backward()
    missing = [name for name, parameter in zip(active_names, parameters) if parameter.grad is None]
    need(not missing, "Active optimizer parameters lack gradients: " + str(missing))
    need(bool(torch.stack([torch.isfinite(parameter.grad).all() for parameter in parameters]).all().item()),
         "Nonfinite gradient during resource check: " + mode)
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    need(bool(torch.isfinite(norm).item()), "Nonfinite gradient norm during resource check: " + mode)
    optimizer.step()


def resource_check(ctx, out):
    """Bounded maximum-padded-length feasibility check on one training-only batch."""
    out, protocol_sha = Path(out), _protocol(ctx)
    result_path = out / "resource_check.json"
    if result_path.exists():
        need(not result_path.is_symlink(), "Committed runtime-check receipt is symlinked")
        result = read(result_path)
        _check_resource_receipt(result, protocol_sha)
        return result
    torch = ctx.torch
    need(torch.cuda.is_available() and str(ctx.device).startswith("cuda"), "Resource check requires the recorded CUDA device")
    need(tuple(ctx.model_ops.MODES) == MODES, "Resource and training condition sets differ")
    torch.cuda.empty_cache()
    free_before, total_bytes = torch.cuda.mem_get_info(ctx.device)
    need(free_before >= MINIMUM_FREE_GPU_BYTES, "Less than 3 GiB GPU memory is free before the bounded check")
    conditions = {}
    with preserved_global_rng(ctx):
        batch = _resource_batch(ctx)
        try:
            for mode in MODES:
                model = optimizer = parameters = None
                try:
                    print("RESOURCE {}: {} warmup + {} measured temporary updates, batch8,padded256,seed65.".format(
                          mode, WARMUP_UPDATES, MEASURED_UPDATES), flush=True)
                    model, initialization = ctx.model_ops.build_model(ctx, RESOURCE_SEED, mode)
                    model.train()
                    named = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
                    active_names = [name for name, _ in named]
                    parameters = [value for _, value in named]
                    need(active_names == initialization["active_parameter_names"]
                         and sum(value.numel() for value in parameters) == initialization["optimizer_parameters"],
                         "Resource model active parameter receipt differs: " + mode)
                    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=.01,
                                                  betas=(.9, .999), eps=1e-8, amsgrad=False)
                    need({id(v) for group in optimizer.param_groups for v in group["params"]}
                         == {id(v) for v in parameters}, "Resource optimizer omits active parameters")
                    for _ in range(WARMUP_UPDATES):
                        _update(ctx, model, mode, optimizer, parameters, active_names, batch)
                    torch.cuda.synchronize(ctx.device)
                    torch.cuda.reset_peak_memory_stats(ctx.device)
                    started = time.perf_counter()
                    for _ in range(MEASURED_UPDATES):
                        _update(ctx, model, mode, optimizer, parameters, active_names, batch)
                    torch.cuda.synchronize(ctx.device)
                    seconds = time.perf_counter() - started
                    need(len(optimizer.state) == len(parameters), "AdamW state missing after resource updates")
                    need(bool(torch.stack([torch.isfinite(value).all() for value in parameters]).all().item()),
                         "Nonfinite active weight after resource updates")
                    state_tensors = [value for state in optimizer.state.values() for value in state.values() if torch.is_tensor(value)]
                    need(state_tensors and all(bool(torch.isfinite(value).all().item()) for value in state_tensors),
                         "Nonfinite AdamW state after resource updates")
                    row = {"mode": mode, "updates_completed": WARMUP_UPDATES + MEASURED_UPDATES,
                           "all_updates_finite": True, "optimizer_parameters": initialization["optimizer_parameters"],
                           "parameters_with_gradient": sum(value.numel() for value in parameters if value.grad is not None),
                           "optimizer_names_without_gradient": [name for name, value in named if value.grad is None],
                           "gradient_presence_includes_zero_gradients": True,
                           "optimizer_state_parameter_tensors": len(optimizer.state),
                           "measured_seconds": seconds, "seconds_per_measured_update": seconds / MEASURED_UPDATES,
                           "peak_allocated_bytes": torch.cuda.max_memory_allocated(ctx.device),
                           "peak_reserved_bytes": torch.cuda.max_memory_reserved(ctx.device),
                           "shared_parameters_sha256": initialization["shared_parameters_sha256"],
                           "full_fresh_binary_base_state_sha256": initialization["full_fresh_binary_base_state_sha256"],
                           "full_fresh_legacy_model_state_sha256": initialization["full_fresh_legacy_model_state_sha256"],
                           "weights_discarded": True}
                    conditions[mode] = row
                    print("RESOURCE {} PASSED: {:.6f}s/update, peak allocated {:.3f} GiB.".format(
                          mode, row["seconds_per_measured_update"], row["peak_allocated_bytes"] / 1024 ** 3), flush=True)
                finally:
                    # named/state_tensors also hold references to model/state
                    # tensors. Drop them before measuring cleanup or proceeding.
                    if "named" in locals():
                        del named
                    if "state_tensors" in locals():
                        del state_tensors
                    del model, optimizer, parameters
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize(ctx.device)
                free_after, _ = torch.cuda.mem_get_info(ctx.device)
                need(free_after >= MINIMUM_FREE_GPU_BYTES,
                     "Less than 3 GiB GPU memory is free after temporary-state cleanup")
                conditions[mode]["free_gpu_bytes_after_model_cleanup"] = free_after
        finally:
            del batch
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(ctx.device)
    result = {"status": RESOURCE_STATUS, "run_protocol_sha256": protocol_sha,
              "passed": True, "checks": {name: True for name in RESOURCE_CHECKS},
              "seed": RESOURCE_SEED, "batch_size": BATCH_SIZE, "maximum_tokens": MAXIMUM_TOKENS,
              "warmup_updates_per_condition": WARMUP_UPDATES,
              "measured_updates_per_condition": MEASURED_UPDATES,
              "train_batch_source": "first_eight_accepted_training_records",
              "device": str(ctx.device), "device_name": torch.cuda.get_device_name(ctx.device),
              "free_gpu_bytes_before": free_before, "total_gpu_bytes": total_bytes,
              "conditions": conditions, "common_initialization_matches_all_six": True,
              "global_rng_preserved": True, "temporary_weights_discarded": True,
              "validation_scored": False, "test_scored": False,
              "timing_scope": "Pre-tokenized batch; includes forward/backward, finite checks, clipping and AdamW update; excludes model construction and tokenization.",
              "scope": "Bounded maximum-padded-length temporary training feasibility check; no full-epoch pilot, runtime projection, comparative efficiency claim or model performance scoring."}
    _check_resource_receipt(result, protocol_sha)
    ctx.io.atomic_json(result_path, result)
    print("INDEPENDENT_RESOURCE_CHECK_COMPLETE; all temporary weights discarded, no validation/test scoring.", flush=True)
    return result
