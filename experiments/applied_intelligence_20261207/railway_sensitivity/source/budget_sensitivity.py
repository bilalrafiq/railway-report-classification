"""Continue only accepted cap-limited fits, with a common cap of twenty."""
from datetime import datetime, timezone
import hashlib
import shutil
import time
import uuid


def validate_snapshot(snapshot, state, parent_history, parent_reference, protocol_sha, ctx):
    ns = ctx.m.ns
    ns.need(snapshot["format_version"] == 3 and snapshot["run_protocol_sha256"] == protocol_sha
            and snapshot["seed"] == state["seed"] and snapshot["mode"] == state["mode"]
            and snapshot["active_cap"] == 20 and snapshot["parent_checkpoint"] == parent_reference
            and snapshot["control"] == state["control"], "Sensitivity checkpoint identity differs")
    ns.validate_continuation(parent_history, snapshot["history"], snapshot["control"],
                             ctx.m.support.advance_selection)


def verify_done(parent, out, folder, state, record, protocol_sha, ctx):
    ns, core = ctx.m.ns, ctx.m.core
    ns.need(record["status"] == "BUDGET_SENSITIVITY_FIT_COMPLETE"
            and record["run_protocol_sha256"] == protocol_sha
            and record["seed"] == state["seed"] and record["mode"] == state["mode"]
            and record["best_checkpoint"] == state["best_checkpoint"]
            and record["last_checkpoint"] == state["checkpoint"]
            and record["best_epoch"] == state["control"]["best_epoch"]
            and record["last_epoch"] == state["control"]["last_epoch"]
            and record["stop_reason"] == state["control"]["stop_reason"]
            and record["additional_training_epochs"] == record["last_epoch"] - 15
            and ns.terminal(state["control"]) and record["test_evaluated"] is False,
            "Completed sensitivity receipt differs")
    for reference in (state["checkpoint"], state["best_checkpoint"]):
        ns.scoped(reference, parent, out, ctx.m.proof)
    history_record = ns.read(ns.checked(out, record["history"]))
    ns.need(history_record["source_checkpoint"] == state["checkpoint"], "History checkpoint anchor differs")
    history = history_record["epochs"]
    parent_history = ns.read(parent / ("seed_" + str(state["seed"])) / state["mode"] / "history.json")["epochs"]
    ns.validate_continuation(parent_history, history, state["control"], ctx.m.support.advance_selection)
    ctx.m.driver.verify_epoch_artifacts(out, history, ctx.expected_ids, ctx.truth.tolist(), core)
    selected = core.saved_predictions(ns.checked(out, record["best_validation_predictions"]))
    ns.need(record["best_validation_predictions"] == history[record["best_epoch"] - 1]["validation_predictions"]
            and record["classwise"] == selected["classwise"], "Selected prediction/classwise summary differs")
    core.check_prediction_scores(selected, {"macro_f1": record["best_validation_macro_f1"],
        "accuracy": record["best_validation_accuracy"], "confusion_matrix": record["confusion_matrix"]})
    replay = ns.read(ns.checked(out, record["best_checkpoint_replay"]))
    repeated = core.saved_predictions(ns.checked(out, replay["replayed_predictions"]))
    ns.need(replay["checkpoint"] == state["best_checkpoint"] and replay["changed_classes"] == 0
            and selected["predicted"] == repeated["predicted"]
            and ctx.np.allclose(selected["probabilities"], repeated["probabilities"], atol=1e-6, rtol=1e-5),
            "Sensitivity selected-checkpoint replay differs")
    actual_error = float(ctx.np.max(ctx.np.abs(ctx.np.asarray(selected["probabilities"])
                                               - ctx.np.asarray(repeated["probabilities"]))))
    ns.need(abs(actual_error - replay["maximum_probability_error"]) <= 1e-12,
            "Sensitivity replay error report differs")
    return record


def continue_fit(seed, mode, parent, out, protocol_sha, parent_summary, ctx):
    ns, support, core, pilot, profiler = [getattr(ctx.m, k) for k in ("ns", "support", "core", "pilot", "profiler")]
    torch, np = ctx.torch, ctx.np
    parent_folder = parent / ("seed_" + str(seed)) / mode
    old = parent_summary["results"][str(seed)][mode]
    ns.need(old["stop_reason"] == "CAP_REACHED" and old["last_epoch"] == 15, "Fit is not eligible")
    old_state = ns.read(parent_folder / "state.json")
    parent_history = ns.read(parent_folder / "history.json")["epochs"]
    parent_ref = dict(old["last_checkpoint"], scope="parent")
    parent_best = dict(old["best_checkpoint"], scope="parent")
    folder = out / ("seed_" + str(seed)) / mode
    (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
    (folder / "epochs").mkdir(exist_ok=True)
    for entry in parent_history:
        relative = entry["validation_predictions"]["path"]
        for copied in (relative, relative.replace("_predictions.csv", "_metrics.json")):
            expected = ctx.m.proof["files"][copied]["sha256"]
            ns.copy_exact(ns.file_at(parent, copied), out / copied, expected)
    state_path = folder / "state.json"
    state = ns.read(state_path) if state_path.exists() else None
    if state:
        ns.need(state["run_protocol_sha256"] == protocol_sha and state["seed"] == seed
                and state["mode"] == mode and state["parent_checkpoint"] == parent_ref,
                "Existing sensitivity state belongs to a different lineage")
        if (folder / "extension_completion.json").exists():
            return verify_done(parent, out, folder, state, ns.read(folder / "extension_completion.json"),
                               protocol_sha, ctx)
    model = ctx.m.common.new_model(ctx, seed, mode)
    ns.need(sum(p.numel() for p in model.parameters() if p.requires_grad)
            == ns.read(parent_folder / "parameter_audit.json")["optimizer_parameters"],
            "Trainable parameter set differs")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=1e-4, weight_decay=.01, betas=(.9, .999), eps=1e-8, amsgrad=False)
    train_loader, val_loader, generator = ctx.m.common.loaders(ctx, seed)

    def commit(control, history, previous):
        ns.need(shutil.disk_usage(out).free >= 8 * 1024**3, "Less than 8 GiB reserve before checkpoint write")
        path = folder / "checkpoints" / ("epoch_{:03d}_{}.pt".format(control["last_epoch"], uuid.uuid4().hex[:12]))
        payload = {"format_version": 3, "run_protocol_sha256": protocol_sha,
                   "parent_checkpoint": parent_ref, "parent_cap": 15, "active_cap": 20,
                   "seed": seed, "mode": mode, "control": dict(control), "history": history,
                   "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "rng": support.capture_rng(torch, np, generator)}
        digest = support.save_checkpoint(path, payload, torch)
        current = {"scope": "stage", "path": path.relative_to(out).as_posix(), "sha256": digest}
        index_path = folder / "checkpoint_index.json"
        index = ns.read(index_path) if index_path.exists() else {"created": []}
        index["created"].append(dict(current, size_bytes=path.stat().st_size))
        support.atomic_json(index_path, index)
        best = current if control["improved"] and control["last_epoch"] > 15 else (
            previous["best_checkpoint"] if previous else parent_best)
        result = {"run_protocol_sha256": protocol_sha, "parent_checkpoint": parent_ref,
                  "seed": seed, "mode": mode, "control": dict(control), "active_cap": 20,
                  "phase": "PARENT_BOUNDARY" if control["last_epoch"] == 15 else
                           ("TERMINAL" if ns.terminal(control) else "CONTINUING"),
                  "checkpoint": current, "best_checkpoint": best,
                  "committed_at_utc": datetime.now(timezone.utc).isoformat()}
        if previous:
            support.atomic_json(folder / "previous_state.json", previous)
        support.atomic_json(state_path, result)
        support.atomic_json(folder / "history.json", {"source_checkpoint": current, "epochs": history})
        return result

    if state:
        payload = support.load_checkpoint(ns.scoped(state["checkpoint"], parent, out, ctx.m.proof),
                                          state["checkpoint"]["sha256"], torch)
        validate_snapshot(payload, state, parent_history, parent_ref, protocol_sha, ctx)
        pilot.check_checkpoint_model(model, payload["model"], torch)
        optimizer.load_state_dict(payload["optimizer"])
        history, control = payload["history"], payload["control"]
        ctx.m.driver.verify_epoch_artifacts(out, history, ctx.expected_ids, ctx.truth.tolist(), core)
        support.restore_rng(payload["rng"], torch, np, generator)
        ns.need(ctx.m.common.equal_nested(payload["rng"], support.capture_rng(torch, np, generator), torch),
                "Resumed RNG states differ")
        del payload
        print("SENSITIVITY RESUMED after epoch {}".format(control["last_epoch"]), flush=True)
    else:
        payload = support.load_checkpoint(ns.scoped(parent_ref, parent, out, ctx.m.proof), parent_ref["sha256"], torch)
        core.validate_snapshot(payload, old_state, mode, seed, ctx.m.proof["parent_run_protocol_sha256"],
                                support.advance_selection)
        ns.need(payload["history"] == parent_history, "Parent checkpoint history differs from accepted records")
        pilot.check_checkpoint_model(model, payload["model"], torch)
        optimizer.load_state_dict(payload["optimizer"])
        history, control = payload["history"], payload["control"]
        probability, scores, seconds = ctx.m.driver.evaluate(model, mode, val_loader, ctx.val_ids, ctx.truth,
                                                    ctx.device, profiler, pilot, torch, np)
        last = core.saved_predictions(ns.checked(out, parent_history[-1]["validation_predictions"]))
        error = float(np.max(np.abs(probability - np.asarray(last["probabilities"]))))
        changes = int(np.count_nonzero(probability.argmax(1) != np.asarray(last["predicted"])))
        ns.need(changes == 0 and np.allclose(probability, last["probabilities"], atol=1e-6, rtol=1e-5),
                "Parent LAST checkpoint does not reproduce its epoch-15 predictions")
        core.check_prediction_scores(scores, parent_history[-1])
        replay_path = folder / ("boundary_replay_" + uuid.uuid4().hex[:12] + "_predictions.csv")
        pilot.save_predictions(replay_path, ctx.validation, probability)
        support.restore_rng(payload["rng"], torch, np, generator)
        ns.need(ctx.m.common.equal_nested(payload["rng"], support.capture_rng(torch, np, generator), torch),
                "Parent RNG restoration differs after boundary validation")
        support.atomic_json(folder / "boundary_replay.json", {
            "parent_checkpoint": parent_ref, "replayed_predictions": ns.ref(out, replay_path),
            "changed_classes": changes, "maximum_probability_error": error,
            "validation_seconds": seconds, "all_rng_states_restored_after_validation": True})
        state = commit(control, history, None)
        boundary = support.load_checkpoint(ns.scoped(state["checkpoint"], parent, out, ctx.m.proof),
                                           state["checkpoint"]["sha256"], torch)
        validate_snapshot(boundary, state, parent_history, parent_ref, protocol_sha, ctx)
        pilot.check_checkpoint_model(model, boundary["model"], torch)
        optimizer.load_state_dict(boundary["optimizer"])
        support.restore_rng(boundary["rng"], torch, np, generator)
        ns.need(ctx.m.common.equal_nested(payload["rng"], support.capture_rng(torch, np, generator), torch),
                "Boundary checkpoint round-trip changed RNG states")
        del payload, boundary, probability
        print("PARENT LAST REPLAY AND FULL-STATE ROUND-TRIP PASSED; stale counter preserved.", flush=True)
    for group in optimizer.param_groups:
        ns.need(group["lr"] == 1e-4 and group["weight_decay"] == .01
                and tuple(group["betas"]) == (.9, .999) and group["eps"] == 1e-8,
                "Restored optimizer settings differ")

    for epoch in range(control["last_epoch"] + 1, 21):
        if ns.terminal(control):
            break
        model.train()
        ns.need(model.plm.training, "Backbone training/dropout policy changed")
        torch.cuda.reset_peak_memory_stats(ctx.device); torch.cuda.synchronize(ctx.device)
        started = time.perf_counter(); loss_sum, seen = 0.0, 0
        padded_tokens, nonpadding_tokens, minimum_length, maximum_length = 0, 0, 257, 0
        order = hashlib.sha256()
        print("TRAIN SENSITIVITY seed={} {} epoch {}/20: 12473 minibatches".format(seed, mode, epoch), flush=True)
        for batch_no, batch in enumerate(train_loader, 1):
            nums, cats, ids, mask, labels = [item.to(ctx.device) for item in batch[:5]]
            for gid in batch[5]:
                order.update(gid.encode("utf-8") + b"\n")
            length = int(ids.shape[1]); minimum_length = min(minimum_length, length); maximum_length = max(maximum_length, length)
            padded_tokens += int(ids.numel()); nonpadding_tokens += int(mask.sum().item())
            optimizer.zero_grad(set_to_none=True)
            logits = profiler.forward_for_mode(model, mode, nums, cats, ids, mask, torch)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            ns.need(bool(torch.isfinite(loss)), "Nonfinite sensitivity loss")
            loss.backward()
            ns.need(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None),
                    "Nonfinite sensitivity gradient")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(labels); seen += len(labels)
            if batch_no % 1000 == 0 or batch_no == len(train_loader):
                print("  E{} train {}/12473 loss={:.6f}".format(epoch, batch_no, loss_sum / seen), flush=True)
        torch.cuda.synchronize(ctx.device); train_seconds = time.perf_counter() - started
        ns.need(seen == 99784, "Incomplete sensitivity epoch")
        peak = int(torch.cuda.max_memory_allocated(ctx.device))
        probability, scores, val_seconds = ctx.m.driver.evaluate(model, mode, val_loader, ctx.val_ids, ctx.truth,
                                                    ctx.device, profiler, pilot, torch, np)
        control = support.advance_selection(control, epoch, scores["macro_f1"], 20, min_epochs=5, patience=3)
        tag = "epoch_{:03d}_{}".format(epoch, uuid.uuid4().hex[:12])
        prediction_path = folder / "epochs" / (tag + "_predictions.csv")
        pilot.save_predictions(prediction_path, ctx.validation, probability)
        entry = {"epoch": epoch, "training_loss": loss_sum / seen, **scores,
                 "train_seconds": train_seconds, "validation_seconds": val_seconds,
                 "training_records": seen, "training_minibatches": len(train_loader),
                 "training_order_sha256": order.hexdigest(), "padded_length_min": minimum_length,
                 "padded_length_max": maximum_length, "padded_length_mean": padded_tokens / seen,
                 "padded_tokens": padded_tokens, "nonpadding_tokens": nonpadding_tokens,
                 "peak_training_gpu_allocated_bytes": peak, "validation_predictions": ns.ref(out, prediction_path),
                 "control": dict(control)}
        history = history + [entry]
        support.atomic_json(folder / "epochs" / (tag + "_metrics.json"), entry)
        state = commit(control, history, state)
        print("SENSITIVITY EPOCH {} F1={:.9f} best={:.9f}@{} stale={} stop={}".format(
            epoch, scores["macro_f1"], control["best_f1"], control["best_epoch"], control["stale"], control["stop_reason"]), flush=True)
        del probability, logits, loss, nums, cats, ids, mask, labels, batch
    ns.need(ns.terminal(control), "Sensitivity did not finish by the fixed cap")
    ns.validate_continuation(parent_history, history, control, support.advance_selection)
    ctx.m.driver.verify_epoch_artifacts(out, history, ctx.expected_ids, ctx.truth.tolist(), core)
    support.atomic_json(folder / "history.json", {"source_checkpoint": state["checkpoint"], "epochs": history})
    best = history[control["best_epoch"] - 1]
    reference = state["best_checkpoint"]
    payload = support.load_checkpoint(ns.scoped(reference, parent, out, ctx.m.proof), reference["sha256"], torch)
    expected_protocol = ctx.m.proof["parent_run_protocol_sha256"] if reference["scope"] == "parent" else protocol_sha
    ns.need(payload["seed"] == seed and payload["mode"] == mode
            and payload["run_protocol_sha256"] == expected_protocol
            and payload["control"]["last_epoch"] == control["best_epoch"], "Selected sensitivity checkpoint differs")
    pilot.check_checkpoint_model(model, payload["model"], torch); del payload
    probability, scores, seconds = ctx.m.driver.evaluate(model, mode, val_loader, ctx.val_ids, ctx.truth,
                                                ctx.device, profiler, pilot, torch, np)
    saved = core.saved_predictions(ns.checked(out, best["validation_predictions"]))
    changed = int(np.count_nonzero(probability.argmax(1) != np.asarray(saved["predicted"])))
    error = float(np.max(np.abs(probability - np.asarray(saved["probabilities"]))))
    ns.need(changed == 0 and np.allclose(probability, saved["probabilities"], atol=1e-6, rtol=1e-5),
            "Selected sensitivity checkpoint replay differs")
    core.check_prediction_scores(scores, best)
    replay_path = folder / ("selected_replay_" + uuid.uuid4().hex[:12] + "_predictions.csv")
    pilot.save_predictions(replay_path, ctx.validation, probability)
    replay_report = folder / "selected_replay.json"
    support.atomic_json(replay_report, {"checkpoint": reference, "replayed_predictions": ns.ref(out, replay_path),
        "changed_classes": changed, "maximum_probability_error": error, "validation_seconds": seconds})
    result = {"status": "BUDGET_SENSITIVITY_FIT_COMPLETE", "run_protocol_sha256": protocol_sha,
        "seed": seed, "mode": mode, "best_epoch": control["best_epoch"], "last_epoch": control["last_epoch"],
        "stop_reason": control["stop_reason"], "best_validation_macro_f1": control["best_f1"],
        "best_validation_accuracy": best["accuracy"], "confusion_matrix": best["confusion_matrix"],
        "classwise": saved["classwise"], "best_checkpoint": state["best_checkpoint"],
        "last_checkpoint": state["checkpoint"], "best_validation_predictions": best["validation_predictions"],
        "history": ns.ref(out, folder / "history.json"), "best_checkpoint_replay": ns.ref(out, replay_report),
        "additional_training_epochs": control["last_epoch"] - 15, "test_evaluated": False}
    support.atomic_json(folder / "extension_completion.json", result)
    verify_done(parent, out, folder, state, result, protocol_sha, ctx)
    del optimizer, model, train_loader, val_loader, probability
    torch.cuda.empty_cache()
    print("BUDGET SENSITIVITY COMPLETE: " + str(result["best_validation_macro_f1"]), flush=True)
    return result
