"""Fresh binary-task fits with private loader RNGs and full-state resume."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
import uuid

CAP, MIN_EPOCHS, PATIENCE = 20, 5, 3
TRAIN_CASES = 15850
CHECKPOINT_RESERVE_BYTES = 20 * 1024**3

def need(ok,message):
    if not ok:
        raise ValueError(message)

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def verify_state(out, folder, mode, seed, protocol_sha, core):
    path = folder / "state.json"
    if not path.exists():
        return None
    state = read(path)
    need(state["mode"] == mode and state["seed"] == seed
         and state["run_protocol_sha256"] == protocol_sha and state["cap_when_saved"] == CAP,
         "Fit state identity differs")
    core.checked_ref(out, state["checkpoint"])
    if state["best_checkpoint"] is not None:
        core.checked_ref(out, state["best_checkpoint"])
    for reference in (state["checkpoint"], state["best_checkpoint"]):
        if reference is not None:
            need((out / reference["path"]).parent.resolve() == (folder / "checkpoints").resolve(),
                 "Fit checkpoint pointer is outside its own directory")
    return state


def evaluate(model, mode, loader, expected_ids, truth, device, model_ops, records, torch, np):
    model.eval()
    probabilities, ids, observed_truth = [], [], []
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            nums, cats, input_ids, mask, labels = [item.to(device) for item in batch[:5]]
            logits = model_ops.forward_for_mode(model, mode, nums, cats, input_ids, mask, torch)
            probabilities.append(logits.softmax(-1).cpu().numpy())
            need(logits.ndim == 2 and logits.shape == (len(labels), 2), "Expected two-class logits")
            need(bool(torch.isfinite(logits).all()), "Nonfinite validation logits")
            ids.extend(zip(batch[5], batch[6])); observed_truth.extend(labels.cpu().tolist())
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    need(ids == expected_ids and np.array_equal(np.asarray(observed_truth), truth),
         "Validation identity/order/truth changed")
    prob = np.concatenate(probabilities).astype(np.float64)
    return prob, records.metrics(truth, prob), seconds


def verify_epoch_artifacts(out, history, expected_ids, expected_truth, core):
    for entry in history:
        prediction_path = core.checked_ref(out, entry["validation_predictions"])
        saved = core.saved_predictions(prediction_path)
        core.check_prediction_scores(saved, entry)
        need(saved["identities"] == expected_ids and saved["truth"] == expected_truth,
             "Saved epoch validation identity/order/truth differs")


def verify_fit_completion(out, folder, state, mode, seed, protocol_sha, core, support,
                          expected_ids, expected_truth, orders):
    if not (folder / "completion.json").exists():
        return None
    return core.verify_fit_records(out, folder, state, mode, seed, protocol_sha,
        support.advance_selection, expected_ids, expected_truth, orders,
        check_checkpoints=True)


def equal_nested(first, second, torch):
    """Exact state equality, comparing tensors on CPU independent of device."""
    if isinstance(first, torch.Tensor):
        return (isinstance(second, torch.Tensor) and first.dtype == second.dtype
                and first.shape == second.shape
                and torch.equal(first.detach().cpu(), second.detach().cpu()))
    if isinstance(first, dict):
        return (isinstance(second, dict) and set(first) == set(second)
                and all(equal_nested(first[k], second[k], torch) for k in first))
    if isinstance(first, (list, tuple)):
        return (type(first) is type(second) and len(first) == len(second)
                and all(equal_nested(a, b, torch) for a, b in zip(first, second)))
    return type(first) is type(second) and first == second


def load_model_checked(model, state, torch):
    current = model.state_dict()
    need(set(current) == set(state), "Checkpoint model keys differ")
    for name, expected in current.items():
        actual = state[name]
        need(isinstance(actual, torch.Tensor) and actual.shape == expected.shape
             and actual.dtype == expected.dtype, "Checkpoint tensor identity differs: " + name)
        need(not actual.is_floating_point() or bool(torch.isfinite(actual).all()),
             "Nonfinite checkpoint tensor: " + name)
    model.load_state_dict(state, strict=True)
    need(equal_nested(model.state_dict(), state, torch), "Checkpoint model load differs")


def restore_validation_generator(snapshot, generator, torch):
    state = snapshot.get("validation_generator_state")
    need(isinstance(state, torch.Tensor) and state.dtype == torch.uint8 and state.ndim == 1,
         "Invalid private validation-loader RNG state")
    generator.set_state(state)
    need(equal_nested(state, generator.get_state(), torch), "Validation-loader RNG restoration differs")


def tensor_payload_bytes(value, torch):
    """Conservative serialization size guard; shared tensors may be counted twice."""
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_payload_bytes(item, torch) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_payload_bytes(item, torch) for item in value)
    return 0


def fit(seed, mode, out, protocol_sha, context, orders):
    """Fit one prespecified condition while the driver holds its output/job locks."""
    core, support, model_ops = [context[k] for k in ("records", "io", "model_ops")]
    torch, np = context["torch"], context["np"]
    from torch.utils.data import DataLoader
    need(seed in core.SEEDS and mode in core.MODES and out.is_dir() and not out.is_symlink(),
         "Invalid prespecified fit or output directory")
    folder = out
    for name in ("seed_" + str(seed), mode):
        folder = folder / name
        need(not folder.is_symlink() and (not folder.exists() or folder.is_dir()),
             "Fit directory is not a safe owned directory")
        folder.mkdir(exist_ok=True)
    for name in ("checkpoints", "epochs"):
        directory = folder / name
        need(not directory.is_symlink() and (not directory.exists() or directory.is_dir()),
             "Fit artifact directory is not a safe directory")
        directory.mkdir(exist_ok=True)
    owner = {"run_protocol_sha256": protocol_sha, "relative_folder": folder.relative_to(out).as_posix()}
    if (folder / "owner.json").exists():
        need(read(folder / "owner.json") == owner, "Fit folder belongs to another protocol")
    else:
        need(not any((folder / "checkpoints").iterdir()), "Unowned checkpoint directory is not empty")
        support.atomic_json(folder / "owner.json", owner)
    state = verify_state(out, folder, mode, seed, protocol_sha, core)
    if (folder / "completion.json").exists():
        need(state is not None, "Missing state for completed fit")
        done = verify_fit_completion(out, folder, state, mode, seed, protocol_sha, core, support,
                                     context["expected_ids"], context["truth"].tolist(), orders)
        core.prune_after_fit(out, folder, state, protocol_sha, support.atomic_json)
        print("ALREADY COMPLETE seed={} mode={}".format(seed, mode), flush=True)
        return done

    ctx = context["runtime_context"]
    model, details = model_ops.build_model(ctx, seed, mode)
    init_path = folder / "initialization.json"
    need(state is None or init_path.is_file(), "Missing initialization receipt for an existing fit")
    init_record = {"seed": seed, "mode": mode, "run_protocol_sha256": protocol_sha, **details}
    if init_path.exists():
        need(read(init_path) == init_record, "Fresh initialization differs on resume")
    else:
        support.atomic_json(init_path, init_record)
    shared = {"seed": seed, "run_protocol_sha256": protocol_sha,
              "legacy_sha256": details["full_fresh_legacy_model_state_sha256"],
              "binary_base_sha256": details["full_fresh_binary_base_state_sha256"],
              "shared_parameters_sha256": details["shared_parameters_sha256"],
              "rng_after_gate_customization_sha256": details["rng_after_gate_customization_sha256"]}
    shared_path = folder.parent / "shared_initialization.json"
    if shared_path.exists():
        need(read(shared_path) == shared, "Common initialization or training RNG differs across conditions")
    else:
        support.atomic_json(shared_path, shared)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=1e-4, weight_decay=.01, betas=(.9, .999), eps=1e-8, amsgrad=False)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(context["train_data"], batch_size=8, shuffle=True, num_workers=0,
                              collate_fn=context["collate"], generator=generator)
    validation_generator = torch.Generator().manual_seed(4000000 + seed)
    val_loader = DataLoader(context["val_data"], batch_size=8, shuffle=False, num_workers=0,
                            collate_fn=context["collate"], generator=validation_generator)
    need(len(context["train_data"]) == TRAIN_CASES and len(context["val_data"]) == 3396
         and len(train_loader) == 1982 and len(val_loader) == 425, "Unexpected epoch/pass size")
    parameter_audit_path = folder / "parameter_audit.json"

    def commit(control, history, previous, prediction_ref=None):
        tag = "epoch_{:03d}_{}".format(control["last_epoch"], uuid.uuid4().hex[:12])
        path = folder / "checkpoints" / (tag + ".pt")
        snapshot = {"format_version": 2, "mode": mode, "seed": seed,
                    "run_protocol_sha256": protocol_sha, "control": dict(control),
                    "history": history, "cap_when_saved": CAP, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "rng": support.capture_rng(torch, np, generator),
                    "validation_generator_state": validation_generator.get_state().clone()}
        estimate = tensor_payload_bytes(snapshot, torch) + 16 * 1024**2
        need(shutil.disk_usage(out).free >= CHECKPOINT_RESERVE_BYTES + estimate,
             "Insufficient disk for a new full checkpoint plus the 20 GiB reserve")
        checkpoint_sha = support.save_checkpoint(path, snapshot, torch)
        current = {"path": path.relative_to(out).as_posix(), "sha256": checkpoint_sha}
        core.register_checkpoint(out, folder, current, support.atomic_json)
        best = current if control["improved"] else (previous["best_checkpoint"] if previous else None)
        new = {"mode": mode, "seed": seed, "run_protocol_sha256": protocol_sha,
               "control": dict(control), "cap_when_saved": CAP, "checkpoint": current,
               "best_checkpoint": best, "latest_validation_predictions": prediction_ref,
               "committed_at_utc": datetime.now(timezone.utc).isoformat()}
        if previous:
            support.atomic_json(folder / "previous_state.json", previous)
        support.atomic_json(folder / "state.json", new)
        support.atomic_json(folder / "history.json", {"source_checkpoint_sha256": checkpoint_sha,
                                                       "epochs": history})
        return new

    if state is not None:
        snapshot = support.load_checkpoint(core.checked_ref(out, state["checkpoint"]), state["checkpoint"]["sha256"], torch)
        core.validate_snapshot(snapshot, state, mode, seed, protocol_sha, support.advance_selection)
        load_model_checked(model, snapshot["model"], torch)
        optimizer.load_state_dict(snapshot["optimizer"])
        need(equal_nested(snapshot["optimizer"], optimizer.state_dict(), torch),
             "Resumed optimizer state differs")
        history, control = snapshot["history"], snapshot["control"]
        verify_epoch_artifacts(out, history, context["expected_ids"], context["truth"].tolist(), core)
        # Restore RNGs only after model/optimizer/loader construction and all checks.
        support.restore_rng(snapshot["rng"], torch, np, generator)
        restore_validation_generator(snapshot, validation_generator, torch)
        need(equal_nested(snapshot["rng"], support.capture_rng(torch,np,generator), torch)
             and equal_nested(snapshot["validation_generator_state"], validation_generator.get_state(), torch),
             "Resumed RNG state differs")
        del snapshot
        print("RESUMED seed={} {} after epoch {}".format(seed, mode, control["last_epoch"]), flush=True)
    else:
        history, control = [], core.initial_control()
        state = commit(control, history, None)
        snapshot = support.load_checkpoint(core.checked_ref(out, state["checkpoint"]), state["checkpoint"]["sha256"], torch)
        core.validate_snapshot(snapshot, state, mode, seed, protocol_sha, support.advance_selection)
        need(equal_nested(model.state_dict(), snapshot["model"], torch)
             and equal_nested(optimizer.state_dict(), snapshot["optimizer"], torch)
             and equal_nested(support.capture_rng(torch, np, generator), snapshot["rng"], torch)
             and equal_nested(validation_generator.get_state(), snapshot["validation_generator_state"], torch),
             "Initial checkpoint serialization changed the fresh full state")
        load_model_checked(model, snapshot["model"], torch)
        optimizer.load_state_dict(snapshot["optimizer"])
        need(equal_nested(snapshot["optimizer"], optimizer.state_dict(), torch),
             "Initial optimizer round-trip differs")
        support.restore_rng(snapshot["rng"], torch, np, generator)
        restore_validation_generator(snapshot, validation_generator, torch)
        need(equal_nested(snapshot["rng"], support.capture_rng(torch,np,generator), torch)
             and equal_nested(snapshot["validation_generator_state"], validation_generator.get_state(), torch),
             "Initial checkpoint round-trip RNG state differs")
        del snapshot
        print("INITIAL CHECKPOINT ROUND-TRIP PASSED seed={} {}".format(seed, mode), flush=True)
    for group in optimizer.param_groups:
        need(group["lr"] == 1e-4 and group["weight_decay"] == .01
             and tuple(group["betas"]) == (.9,.999) and group["eps"] == 1e-8 and group["amsgrad"] is False,
             "Restored optimizer settings differ")
    for entry in history:
        at = (seed, entry["epoch"])
        need(orders.setdefault(at, entry["training_order_sha256"]) == entry["training_order_sha256"],
             "Training orders differ within seed")

    for epoch in range(control["last_epoch"] + 1, CAP + 1):
        if control["stop_reason"] is not None:
            break
        model.train()
        need(model.plm.training, "Frozen backbone dropout was unexpectedly disabled")
        torch.cuda.reset_peak_memory_stats(context["device"])
        torch.cuda.synchronize(context["device"])
        started = time.perf_counter()
        loss_sum, seen, padded_tokens, nonpadding_tokens = 0.0, 0, 0, 0
        minimum_length, maximum_length = 257, 0
        order_hash = hashlib.sha256()
        print("TRAIN seed={} {} epoch {}/{}: {} minibatches".format(seed, mode, epoch, CAP, len(train_loader)), flush=True)
        for batch_no, batch in enumerate(train_loader, 1):
            nums, cats, input_ids, mask, labels = [item.to(context["device"]) for item in batch[:5]]
            for gid, group_id in zip(batch[5], batch[6]):
                order_hash.update(gid.encode("utf-8") + b"\0" + group_id.encode("ascii") + b"\n")
            length = int(input_ids.shape[1])
            minimum_length = min(minimum_length, length); maximum_length = max(maximum_length, length)
            padded_tokens += int(input_ids.numel()); nonpadding_tokens += int(mask.sum().item())
            optimizer.zero_grad(set_to_none=True)
            logits = model_ops.forward_for_mode(model, mode, nums, cats, input_ids, mask, torch)
            need(logits.ndim == 2 and logits.shape == (len(labels), 2)
                 and bool(torch.isfinite(logits).all()), "Invalid binary training logits")
            loss = torch.nn.functional.cross_entropy(logits, labels)
            need(bool(torch.isfinite(loss)), "Nonfinite training loss")
            loss.backward()
            need(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None),
                 "Nonfinite training gradient")
            if batch_no == 1:
                audit = {"mode": mode, "total_stored_parameters": sum(p.numel() for p in model.parameters()),
                         "optimizer_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                         "parameters_with_gradient": sum(p.numel() for p in model.parameters() if p.grad is not None),
                         "optimizer_names_without_gradient": [n for n, p in model.named_parameters()
                                                               if p.requires_grad and p.grad is None],
                         "total_includes_inactive_branches": True,
                         "gradient_presence_includes_zero_gradients": True}
                need(audit["optimizer_names_without_gradient"] == []
                     and audit["optimizer_parameters"] == audit["parameters_with_gradient"]
                     and audit["optimizer_parameters"] == init_record["optimizer_parameters"]
                     and all(p.grad is None for p in model.parameters() if not p.requires_grad),
                     "Parameter activity differs from the declared optimizer")
                if parameter_audit_path.exists():
                    need(read(parameter_audit_path) == audit, "Mode parameter activity differs")
                else:
                    support.atomic_json(parameter_audit_path, audit)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.item()) * len(labels); seen += len(labels)
            if batch_no % 1000 == 0 or batch_no == len(train_loader):
                print("  seed={} {} E{} train {}/{} loss={:.6f}".format(
                    seed, mode, epoch, batch_no, len(train_loader), loss_sum / seen), flush=True)
        torch.cuda.synchronize(context["device"])
        train_seconds = time.perf_counter() - started
        need(seen == TRAIN_CASES, "Incomplete training epoch")
        peak_train = int(torch.cuda.max_memory_allocated(context["device"]))
        order = order_hash.hexdigest()
        at = (seed, epoch)
        need(orders.setdefault(at, order) == order, "Training sample orders differ within seed")
        prob, scores, validation_seconds = evaluate(model, mode, val_loader, context["expected_ids"], context["truth"],
                          context["device"], model_ops, core, torch, np)
        control = support.advance_selection(control, epoch, scores["macro_f1"], CAP,
                                             min_epochs=MIN_EPOCHS, patience=PATIENCE)
        tag = "epoch_{:03d}_{}".format(epoch, uuid.uuid4().hex[:12])
        prediction_path = folder / "epochs" / (tag + "_predictions.csv")
        core.write_predictions(prediction_path, context["expected_ids"], context["truth"], prob)
        prediction_ref = core.ref(out, prediction_path)
        entry = {"epoch": epoch, "training_loss": loss_sum / seen, **scores,
                 "train_seconds": train_seconds, "validation_seconds": validation_seconds,
                 "training_records": seen, "training_minibatches": len(train_loader),
                 "training_order_sha256": order, "padded_length_min": minimum_length,
                 "padded_length_max": maximum_length, "padded_length_mean": padded_tokens / seen,
                 "nonpadding_tokens": nonpadding_tokens, "padded_tokens": padded_tokens,
                 "peak_training_gpu_allocated_bytes": peak_train,
                 "validation_predictions": prediction_ref, "control": dict(control)}
        history = history + [entry]
        support.atomic_json(folder / "epochs" / (tag + "_metrics.json"), entry)
        save_started = time.perf_counter()
        state = commit(control, history, state, prediction_ref)
        print("EPOCH seed={} {} {} val_f1={:.9f} best={:.9f}@{} stale={} train={:.1f}s val={:.1f}s save={:.1f}s stop={}".format(
            seed, mode, epoch, scores["macro_f1"], control["best_f1"], control["best_epoch"], control["stale"],
            train_seconds, validation_seconds, time.perf_counter() - save_started, control["stop_reason"]), flush=True)
        del logits, loss, nums, cats, input_ids, mask, labels, batch, prob

    need(control["stop_reason"] in ("EARLY_STOPPED", "CAP_REACHED"), "Fit did not reach its stopping boundary")
    core.validate_history(history, control, support.advance_selection)
    verify_epoch_artifacts(out, history, context["expected_ids"], context["truth"].tolist(), core)
    # Rebuild convenience history from the authoritative last full checkpoint on resume.
    support.atomic_json(folder / "history.json", {"source_checkpoint_sha256": state["checkpoint"]["sha256"],
                                                  "epochs": history})
    best = history[control["best_epoch"] - 1]
    snapshot = support.load_checkpoint(core.checked_ref(out, state["best_checkpoint"]), state["best_checkpoint"]["sha256"], torch)
    need(snapshot["mode"] == mode and snapshot["seed"] == seed and snapshot["run_protocol_sha256"] == protocol_sha
         and snapshot["control"]["last_epoch"] == control["best_epoch"], "Selected checkpoint identity differs")
    load_model_checked(model, snapshot["model"], torch)
    del snapshot
    saved = core.saved_predictions(core.checked_ref(out, best["validation_predictions"]))
    replay_prob, replay_scores, replay_seconds = evaluate(model, mode, val_loader, context["expected_ids"], context["truth"],
                       context["device"], model_ops, core, torch, np)
    expected_prob = np.asarray(saved["probabilities"], dtype=np.float64)
    changed = int(np.count_nonzero(replay_prob.argmax(1) != np.asarray(saved["predicted"])))
    maximum_error = float(np.max(np.abs(replay_prob - expected_prob)))
    need(changed == 0 and np.allclose(replay_prob, expected_prob, atol=1e-6, rtol=1e-5),
         "Selected checkpoint validation replay differs")
    core.check_prediction_scores(replay_scores, best)
    replay_dir = folder / "verification"
    replay_dir.mkdir(exist_ok=True)
    replay_path = replay_dir / ("best_replay_" + uuid.uuid4().hex[:12] + "_predictions.csv")
    core.write_predictions(replay_path, context["expected_ids"], context["truth"], replay_prob)
    replay_report_path = replay_dir / ("best_replay_" + uuid.uuid4().hex[:12] + ".json")
    support.atomic_json(replay_report_path, {"status": "BEST_CHECKPOINT_VALIDATION_REPLAY_PASSED",
        "checkpoint": state["best_checkpoint"], "saved_selected_predictions": best["validation_predictions"],
        "replayed_predictions": core.ref(out, replay_path), "changed_classes": changed,
        "maximum_probability_absolute_error": maximum_error, "atol": 1e-6, "rtol": 1e-5,
        "validation_seconds": replay_seconds, "test_evaluated": False})
    done = {"status": "CLOTHING_FIT_COMPLETE", "seed": seed, "mode": mode,
            "run_protocol_sha256": protocol_sha, "best_epoch": control["best_epoch"],
            "last_epoch": control["last_epoch"], "stop_reason": control["stop_reason"],
            "best_validation_macro_f1": control["best_f1"], "best_validation_accuracy": best["accuracy"],
            "classwise": saved["classwise"], "confusion_matrix": best["confusion_matrix"],
            "training_seconds": sum(e["train_seconds"] for e in history),
            "validation_seconds": sum(e["validation_seconds"] for e in history),
            "best_checkpoint": state["best_checkpoint"], "last_checkpoint": state["checkpoint"],
            "best_validation_predictions": best["validation_predictions"],
            "history": core.ref(out, folder / "history.json"),
            "initialization": core.ref(out, init_path),
            "parameter_audit": core.ref(out, parameter_audit_path),
            "best_checkpoint_replay": core.ref(out, replay_report_path), "test_evaluated": False,
            "prior_historical_railway_test_access": True, "clothing_test_evaluated": False,
            "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    support.atomic_json(folder / "completion.json", done)
    verify_fit_completion(out, folder, state, mode, seed, protocol_sha, core, support,
                          context["expected_ids"], context["truth"].tolist(), orders)
    pruned = core.prune_after_fit(out, folder, state, protocol_sha, support.atomic_json)
    print("FIT COMPLETE seed={} {} best={:.9f}@{}; replay passed; {} superseded generations pruned".format(
        seed, mode, control["best_f1"], control["best_epoch"], pruned["newly_pruned"]), flush=True)
    del optimizer, model, train_loader, val_loader, replay_prob
    torch.cuda.empty_cache()
    return done

