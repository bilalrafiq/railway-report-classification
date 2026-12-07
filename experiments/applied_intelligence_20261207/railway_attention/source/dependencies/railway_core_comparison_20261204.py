#!/usr/bin/env python3
"""Fifteen fresh training/validation fits, seeds 65--69; no test data access.

All conditions use minimum 5 / maximum 15 epochs and patience 3. The recorded
seed-62 pilot determines the budget but is excluded from the new seed summary.
No architecture, field, optimizer, or backbone changes are made here.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback
from types import SimpleNamespace
import uuid


HERE = Path(__file__).resolve().parent
DESIGN_SHA = "3b7a4f31b93496530812765de8ae3dbfb127baf0e3f9938a425ec9f488903960"
ACCEPTANCE_SHA = "d73a763af1a263db34a1f20c61f568aff2c24a9d7f3163a7a1b916a1335b7a7d"
CORE_SUPPORT_SHA = "faee18f7f0f4093338cd22cdb2a23a98cae66a485226e5bc6cf908034bc31c1a"
DEPENDENCIES = {
    "pilot_support.py": "86bb2c72a6b7b1079a07bb31fc8bd21134ddb66e31d4b3f447b7d2df503be853",
    "railway_training_profile_20261203_v2.py": "e08691bc2cc13813d32a9f911b4069cdfeaf5f00d0a1db8eebab76a40598aeb3",
    "railway_convergence_pilot_20261203.py": "c5bd172265fff14dd85d13e01ed014db7e93f661ca4d7bcbf2fb6404a46a2f64",
    "PILOT_PROTOCOL.json": "f20febf4ed485343ad91aaebc98f8ef751923e91047b2738aed3818b51bc07a2",
}
MODES = ("text", "concat", "gated")
SEEDS = (65, 66, 67, 68, 69)
TRAIN_CASES, VAL_CASES, BATCH_SIZE = 99784, 6188, 8
CAP, MIN_EPOCHS, PATIENCE = 15, 5, 3
LAUNCH_FREE_BYTES = 80 * 1024**3
CHECKPOINT_RESERVE_BYTES = 20 * 1024**3


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verified_import(name, filename, expected):
    path = HERE / filename
    need(path.is_file() and digest(path) == expected, "Bundle file hash mismatch: " + filename)
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, "Cannot import " + filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def study_lock(out):
    with (out / "core.lock").open("a") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("This study already has an active driver; do not launch a second one")
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def verify_pilot(folder, acceptance, core):
    need(folder.is_dir(), "Completed pilot directory is missing")
    # The pilot driver takes an exclusive lock on this file.
    with core.safe_file(folder, "pilot.lock").open("rb") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Pilot still has an active driver")
        for relative, item in acceptance["files"].items():
            path = core.safe_file(folder, relative)
            need(path.stat().st_size == item["size_bytes"] and digest(path) == item["sha256"],
                 "Accepted pilot artifact differs: " + relative)
        for relative, item in acceptance["checkpoint_bytes_verified_on_server"].items():
            path = core.safe_file(folder, relative)
            need(path.stat().st_size == item["size_bytes"] and digest(path) == item["sha256"],
                 "Accepted pilot checkpoint differs: " + relative)
        done = read(folder / "completion.json")
        need(done["status"] == "CONVERGENCE_PILOT_COMPLETE" and done["seed"] == 62
             and done["models"] == 3 and done["test_evaluated"] is False,
             "Pilot is not the accepted completed run")
        protocol = read(folder / "run_protocol.json")
    print("ACCEPTED PILOT VERIFIED: 30 validation epochs and seven checkpoint byte hashes.", flush=True)
    return protocol, {"folder": str(folder), "completion_sha256": digest(folder / "completion.json"),
                      "run_protocol_sha256": digest(folder / "run_protocol.json"),
                      "acceptance_sha256": ACCEPTANCE_SHA, "pilot_seed_excluded_from_summary": True}


def check_design(design):
    need(design["seed_set"] == list(SEEDS) and design["conditions"] == list(MODES)
         and design["fits"] == 15 and design["pilot_results_included_in_new_seed_summary"] is False
         and design["prior_historical_test_access"] is True, "Design seed/condition/exposure differs")
    selection = design["selection"]
    need((selection["maximum_epochs"], selection["minimum_epochs"], selection["patience_epochs"])
         == (CAP, MIN_EPOCHS, PATIENCE), "Design stopping policy differs")
    need(design["batch_size"] == 8 and design["maximum_tokens"] == 256
         and design["optimizer"]["learning_rate"] == 1e-4
         and design["optimizer"]["weight_decay"] == .01
         and design["backbone_trainable_layers"] == [10, 11], "Design optimizer/model settings differ")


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


def evaluate(model, mode, loader, val_ids, truth, device, profiler, pilot, torch, np):
    model.eval()
    probabilities, ids, observed_truth = [], [], []
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            nums, cats, input_ids, mask, labels = [item.to(device) for item in batch[:5]]
            logits = profiler.forward_for_mode(model, mode, nums, cats, input_ids, mask, torch)
            probabilities.append(logits.softmax(-1).cpu().numpy())
            ids.extend(batch[5]); observed_truth.extend(labels.cpu().tolist())
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    need(ids == val_ids and np.array_equal(np.asarray(observed_truth), truth),
         "Validation identity/order/truth changed")
    prob = np.concatenate(probabilities).astype(np.float64)
    return prob, pilot.metrics(truth, prob), seconds


def verify_epoch_artifacts(out, history, expected_ids, expected_truth, core):
    for entry in history:
        prediction_path = core.checked_ref(out, entry["validation_predictions"])
        saved = core.saved_predictions(prediction_path)
        core.check_prediction_scores(saved, entry)
        need(saved["identities"] == expected_ids and saved["truth"] == expected_truth,
             "Saved epoch validation identity/order/truth differs")


def verify_fit_completion(out, folder, state, mode, seed, protocol_sha, core, support,
                          expected_ids, expected_truth, orders):
    done_path = folder / "completion.json"
    if not done_path.exists():
        return None
    done = read(done_path)
    need(done["status"] == "CORE_FIT_COMPLETE" and done["mode"] == mode and done["seed"] == seed
         and done["run_protocol_sha256"] == protocol_sha
         and done["last_checkpoint"] == state["checkpoint"]
         and done["best_checkpoint"] == state["best_checkpoint"]
         and done["test_evaluated"] is False, "Fit completion differs")
    history_path = core.checked_ref(out, done["history"])
    history = read(history_path)
    need(history["source_checkpoint_sha256"] == state["checkpoint"]["sha256"], "History anchor differs")
    core.validate_history(history["epochs"], state["control"], support.advance_selection)
    verify_epoch_artifacts(out, history["epochs"], expected_ids, expected_truth, core)
    for entry in history["epochs"]:
        at = (seed, entry["epoch"])
        need(orders.setdefault(at, entry["training_order_sha256"]) == entry["training_order_sha256"],
             "Sample orders differ across conditions")
    need(state["control"]["stop_reason"] in ("EARLY_STOPPED", "CAP_REACHED"), "Fit is unfinished")
    best = history["epochs"][state["control"]["best_epoch"] - 1]
    need(done["best_epoch"] == state["control"]["best_epoch"]
         and done["last_epoch"] == state["control"]["last_epoch"]
         and done["stop_reason"] == state["control"]["stop_reason"]
         and done["best_validation_predictions"] == best["validation_predictions"],
         "Fit summary selection differs")
    core.check_prediction_scores({"macro_f1": done["best_validation_macro_f1"],
                                  "accuracy": done["best_validation_accuracy"],
                                  "confusion_matrix": done["confusion_matrix"]}, best)
    selected = core.saved_predictions(core.checked_ref(out, best["validation_predictions"]))
    need(done["classwise"] == selected["classwise"], "Fit classwise summary differs")
    for total, field in (("training_seconds", "train_seconds"), ("validation_seconds", "validation_seconds")):
        need(abs(done[total] - sum(entry[field] for entry in history["epochs"])) <= 1e-9,
             "Fit summary timing differs")
    replay = read(core.checked_ref(out, done["best_checkpoint_replay"]))
    need(replay["status"] == "BEST_CHECKPOINT_VALIDATION_REPLAY_PASSED"
         and replay["checkpoint"] == state["best_checkpoint"]
         and replay["saved_selected_predictions"] == best["validation_predictions"]
         and replay["changed_classes"] == 0, "Missing best-checkpoint replay evidence")
    core.checked_ref(out, replay["replayed_predictions"])
    core.checked_ref(out, done["parameter_audit"])
    initialization = read(core.checked_ref(out, done["initialization"]))
    need(initialization["seed"] == seed and initialization["run_protocol_sha256"] == protocol_sha,
         "Missing shared initialization identity")
    return done


def fit(seed, mode, out, protocol_sha, context, orders):
    core, support, profiler, pilot = [context[k] for k in ("core", "support", "profiler", "pilot")]
    torch, np = context["torch"], context["np"]
    from torch.utils.data import DataLoader
    folder = out / ("seed_" + str(seed)) / mode
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "checkpoints").mkdir(exist_ok=True)
    (folder / "epochs").mkdir(exist_ok=True)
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

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    cfg = SimpleNamespace(D_MODEL=128, STRUCT_DROPOUT=.1, TRANSFORMER_LAYERS=2,
                          PLM_PATH=str(context["plm"]), GATE_BIAS=-3.0)
    model = context["model_module"].RailwayDualExpertModel(len(profiler.NUM),
                 {k: len(context["processor"]["maps"][k]) for k in profiler.CAT}, cfg)
    need(Path(sys.modules["model_zoo"].__file__).resolve() == (context["original"] / "model_zoo.py").resolve(),
         "Unexpected model_zoo import")
    initial_hash = profiler.initial_state_sha256(model, torch)
    init_path = folder.parent / "initialization.json"
    need(state is None or init_path.is_file(), "Missing initialization receipt for an existing fit")
    init_record = {"seed": seed, "run_protocol_sha256": protocol_sha,
                   "full_fresh_model_state_sha256": initial_hash,
                   "fresh_initialization_includes_inactive_branches": True}
    if init_path.exists():
        need(read(init_path) == init_record, "Shared fresh initialization differs within seed")
    else:
        support.atomic_json(init_path, init_record)
    profiler.freeze_for_mode(model, mode)
    model = model.to(context["device"])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=1e-4, weight_decay=.01, betas=(.9, .999), eps=1e-8, amsgrad=False)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(context["train_data"], batch_size=8, shuffle=True, num_workers=0,
                              collate_fn=context["collate"], generator=generator)
    val_loader = DataLoader(context["val_data"], batch_size=8, shuffle=False, num_workers=0,
                            collate_fn=context["collate"])
    need(len(train_loader) == 12473 and len(val_loader) == 774, "Unexpected epoch/pass size")
    parameter_audit_path = folder / "parameter_audit.json"

    def commit(control, history, previous, prediction_ref=None):
        need(shutil.disk_usage(out).free >= CHECKPOINT_RESERVE_BYTES,
             "Less than 20 GiB reserve; stop before writing checkpoint")
        tag = "epoch_{:03d}_{}".format(control["last_epoch"], uuid.uuid4().hex[:12])
        path = folder / "checkpoints" / (tag + ".pt")
        snapshot = {"format_version": 2, "mode": mode, "seed": seed,
                    "run_protocol_sha256": protocol_sha, "control": dict(control),
                    "history": history, "cap_when_saved": CAP, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "rng": support.capture_rng(torch, np, generator)}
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
        pilot.check_checkpoint_model(model, snapshot["model"], torch)
        optimizer.load_state_dict(snapshot["optimizer"])
        history, control = snapshot["history"], snapshot["control"]
        verify_epoch_artifacts(out, history, context["expected_ids"], context["truth"].tolist(), core)
        # Restore RNGs only after model/optimizer/loader construction and all checks.
        support.restore_rng(snapshot["rng"], torch, np, generator)
        del snapshot
        print("RESUMED seed={} {} after epoch {}".format(seed, mode, control["last_epoch"]), flush=True)
    else:
        history, control = [], core.initial_control()
        state = commit(control, history, None)
        snapshot = support.load_checkpoint(core.checked_ref(out, state["checkpoint"]), state["checkpoint"]["sha256"], torch)
        core.validate_snapshot(snapshot, state, mode, seed, protocol_sha, support.advance_selection)
        pilot.check_checkpoint_model(model, snapshot["model"], torch)
        optimizer.load_state_dict(snapshot["optimizer"])
        support.restore_rng(snapshot["rng"], torch, np, generator)
        del snapshot
        print("INITIAL CHECKPOINT ROUND-TRIP PASSED seed={} {}".format(seed, mode), flush=True)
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
            for gid in batch[5]:
                order_hash.update(gid.encode("utf-8") + b"\n")
            length = int(input_ids.shape[1])
            minimum_length = min(minimum_length, length); maximum_length = max(maximum_length, length)
            padded_tokens += int(input_ids.numel()); nonpadding_tokens += int(mask.sum().item())
            optimizer.zero_grad(set_to_none=True)
            logits = profiler.forward_for_mode(model, mode, nums, cats, input_ids, mask, torch)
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
                if parameter_audit_path.exists():
                    need(read(parameter_audit_path) == audit, "Mode parameter activity differs")
                else:
                    support.atomic_json(parameter_audit_path, audit)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
        prob, scores, validation_seconds = evaluate(model, mode, val_loader, context["val_ids"], context["truth"],
                          context["device"], profiler, pilot, torch, np)
        control = support.advance_selection(control, epoch, scores["macro_f1"], CAP,
                                             min_epochs=MIN_EPOCHS, patience=PATIENCE)
        tag = "epoch_{:03d}_{}".format(epoch, uuid.uuid4().hex[:12])
        prediction_path = folder / "epochs" / (tag + "_predictions.csv")
        pilot.save_predictions(prediction_path, context["validation"], prob)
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
    pilot.check_checkpoint_model(model, snapshot["model"], torch)
    del snapshot
    saved = core.saved_predictions(core.checked_ref(out, best["validation_predictions"]))
    replay_prob, replay_scores, replay_seconds = evaluate(model, mode, val_loader, context["val_ids"], context["truth"],
                       context["device"], profiler, pilot, torch, np)
    expected_prob = np.asarray(saved["probabilities"], dtype=np.float64)
    changed = int(np.count_nonzero(replay_prob.argmax(1) != np.asarray(saved["predicted"])))
    maximum_error = float(np.max(np.abs(replay_prob - expected_prob)))
    need(changed == 0 and np.allclose(replay_prob, expected_prob, atol=1e-6, rtol=1e-5),
         "Selected checkpoint validation replay differs")
    core.check_prediction_scores(replay_scores, best)
    replay_dir = folder / "verification"
    replay_dir.mkdir(exist_ok=True)
    replay_path = replay_dir / ("best_replay_" + uuid.uuid4().hex[:12] + "_predictions.csv")
    pilot.save_predictions(replay_path, context["validation"], replay_prob)
    replay_report_path = replay_dir / ("best_replay_" + uuid.uuid4().hex[:12] + ".json")
    support.atomic_json(replay_report_path, {"status": "BEST_CHECKPOINT_VALIDATION_REPLAY_PASSED",
        "checkpoint": state["best_checkpoint"], "saved_selected_predictions": best["validation_predictions"],
        "replayed_predictions": core.ref(out, replay_path), "changed_classes": changed,
        "maximum_probability_absolute_error": maximum_error, "atol": 1e-6, "rtol": 1e-5,
        "validation_seconds": replay_seconds, "test_evaluated": False})
    done = {"status": "CORE_FIT_COMPLETE", "seed": seed, "mode": mode,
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


def run(args, out, support, profiler, pilot, core, design, acceptance, code_hashes):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "2")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.dont_write_bytecode = True
    repo, work = args.repo.resolve(), args.work.resolve()
    need(profiler.git_read(repo, "rev-parse", "HEAD") == design["required_repository_commit"], "Unexpected Git commit")
    need(not profiler.git_read(repo, "status", "--porcelain=v1"), "Git checkout has local changes")
    pilot_protocol, pilot_identity = verify_pilot(args.pilot.resolve(), acceptance, core)
    profile = Path(pilot_protocol["profile_identity"]["folder"])
    pp, profiles, old_initial, identities, profile_identity = pilot.verify_profile(profile, profiler)
    _, processor, trainer_path, original, plm, subset = profiler.verify_source_inputs(repo, work, identities)
    source = work / "results/development_v10_20261115_132741_435856"
    for name, expected in design["source_sha256"].items():
        profiler.verified_hash(source / name, expected, identities)
    for path, value in identities.items():
        if path in pp["input_sha256"]:
            need(pp["input_sha256"][path] == value, "Input differs from successful profile: " + path)

    import numpy as np
    import torch
    import transformers
    import importlib.metadata
    from transformers import AutoTokenizer
    versions = {"torch": str(torch.__version__), "transformers": transformers.__version__,
                "numpy": np.__version__, "scikit-learn": importlib.metadata.version("scikit-learn"),
                "tokenizers": importlib.metadata.version("tokenizers")}
    need(versions == profiler.EXPECTED_VERSIONS, "Scientific package versions differ; no automatic upgrades")
    need(torch.cuda.is_available() and torch.get_default_dtype() == torch.float32, "CUDA/FP32 requirement failed")
    device = torch.device("cuda:0")
    backend = {"cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
               "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
               "cudnn_benchmark": torch.backends.cudnn.benchmark,
               "cudnn_deterministic": torch.backends.cudnn.deterministic,
               "cuda_device_count": torch.cuda.device_count(), "device_name": torch.cuda.get_device_name(device)}
    need(backend == pilot_protocol["backend"], "Backend differs from accepted pilot")
    need(shutil.disk_usage(out).free >= (CHECKPOINT_RESERVE_BYTES if args.resume else LAUNCH_FREE_BYTES),
         "Insufficient disk: need 80 GiB at fresh launch, 20 GiB reserve at resume")
    runtime = {"study_version": "core_comparison_20261204_v1", "design_sha256": DESIGN_SHA,
               "design": design, "code_sha256": code_hashes, "pilot_identity": pilot_identity,
               "profile_identity": profile_identity, "input_sha256": identities,
               "packages": versions, "backend": backend, "python": sys.version,
               "torch_threads": torch.get_num_threads(), "test_read_by_this_run": False,
               "prior_historical_test_access": True, "seeds": list(SEEDS), "modes": list(MODES),
               "fits": 15, "train_records": TRAIN_CASES, "validation_records": VAL_CASES,
               "checkpoint_retention": "Per completed fit: best, last, previous recovery state and its best; registered generations and explicit pruning journals. All epoch predictions/metrics preserved."}
    protocol_path = out / "run_protocol.json"
    if args.resume:
        need(protocol_path.is_file() and read(protocol_path) == runtime,
             "Resume protocol/code/input/environment differs; preserve existing run")
    else:
        support.atomic_json(protocol_path, runtime)
        support.atomic_json(out / "environment.json", {"python": sys.version, "packages": versions,
            "backend": backend, "cuda_runtime": torch.version.cuda, "torch_file": torch.__file__,
            "transformers_file": transformers.__file__, "free_disk_bytes_at_launch": shutil.disk_usage(out).free})
    protocol_sha = digest(protocol_path)
    pilot.resume_self_test(out, support, torch, np)
    train = pilot.load_rows(source / "train.jsonl", TRAIN_CASES, 1982, 2017, np)
    validation = pilot.load_rows(source / "validation.jsonl", VAL_CASES, 2018, 2020, np)
    val_ids = [row["incident_id"] for row in validation]
    need(not {row["incident_id"] for row in train}.intersection(val_ids), "Training/validation incident overlap")
    truth = np.asarray([row["label"] for row in validation], dtype=np.int64)
    need([int((truth == k).sum()) for k in (0, 1, 2)] == [2556, 2511, 1121], "Validation class support differs")
    tokenizer = AutoTokenizer.from_pretrained(str(plm), local_files_only=True)
    trainer = profiler.import_verified_trainer(trainer_path)
    need(trainer.NUM == profiler.NUM and trainer.CAT == profiler.CAT, "Dataset field order differs")
    sys.path.insert(0, str(original))
    model_module = importlib.import_module("model")
    need(Path(model_module.__file__).resolve() == (original / "model.py").resolve(), "Unexpected model import")
    train_data, val_data = trainer.Reports(train, processor), trainer.Reports(validation, processor)

    def collate(batch):
        nums, cats, texts, labels, ids = zip(*batch)
        encoded = tokenizer(list(texts), padding=True, truncation=True, max_length=256, return_tensors="pt")
        return (torch.stack(nums), torch.stack(cats), encoded["input_ids"], encoded["attention_mask"],
                torch.tensor(labels), list(ids))

    context = {"core": core, "support": support, "profiler": profiler, "pilot": pilot,
               "torch": torch, "np": np, "device": device, "plm": plm, "original": original,
               "processor": processor, "model_module": model_module, "train_data": train_data,
               "val_data": val_data, "collate": collate, "validation": validation,
               "val_ids": val_ids, "expected_ids": [(row["incident_id"], row["date"]) for row in validation],
               "truth": truth}
    results, orders = {}, {}
    for seed in SEEDS:
        results[str(seed)] = {}
        for mode in MODES:
            at = (seed - SEEDS[0]) * len(MODES) + MODES.index(mode) + 1
            print("FIT {}/15 seed={} mode={}".format(at, seed, mode), flush=True)
            done = fit(seed, mode, out, protocol_sha, context, orders)
            results[str(seed)][mode] = done
    aggregate = core.aggregate(results)
    summary_path = out / "validation_summary.json"
    support.atomic_json(summary_path, {"run_protocol_sha256": protocol_sha, **aggregate, "results": results})
    final = {"status": "CORE_COMPARISON_COMPLETE", "fits_completed": 15, "seeds": list(SEEDS),
             "modes": list(MODES), "run_protocol_sha256": protocol_sha,
             "validation_summary": core.ref(out, summary_path), "test_evaluated": False,
             "fresh_training_performed": True, "pilot_included": False,
             "prior_historical_test_access": True,
             "fit_receipts": {str(seed): {mode: core.ref(out, out / ("seed_" + str(seed)) / mode / "completion.json")
                                         for mode in MODES} for seed in SEEDS},
             "architecture_superiority_established": False,
             "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    support.atomic_json(out / "completion.json", final)
    print("CORE_COMPARISON_COMPLETE " + json.dumps(aggregate), flush=True)
    print("RESULTS=" + str(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--repo", type=Path, default=Path("/home/lab2439/railway-upload-VOJogJ"))
    parser.add_argument("--work", type=Path, default=Path("/home/lab2439/Work/bilal/railway_revision"))
    args = parser.parse_args()
    out, work = args.out.resolve(), args.work.resolve()
    need(out.name.startswith("core_comparison_ai_") and out.parent == (work / "results").resolve(),
         "Output must be a new core_comparison_ai_* directory directly under work/results")
    need(args.repo.resolve() not in out.parents and args.pilot.resolve() not in out.parents,
         "Output must be outside the scientific checkout and preserved pilot")
    if args.resume:
        need(out.is_dir(), "Resume study folder is missing")
    else:
        out.mkdir(parents=True, exist_ok=False)
    print("OUTPUT=" + str(out), flush=True)
    print("Fresh seeds 65--69, text/concat/VCF, fixed cap 15 and patience 3; no test scoring.", flush=True)
    with study_lock(out):
        try:
            for name, expected in DEPENDENCIES.items():
                need(digest(HERE / name) == expected, "Dependency hash mismatch: " + name)
            need(digest(HERE / "CORE_COMPARISON_DESIGN_20261204.json") == DESIGN_SHA, "Frozen core design changed")
            need(digest(HERE / "PILOT_ACCEPTANCE.json") == ACCEPTANCE_SHA, "Accepted pilot record changed")
            design = read(HERE / "CORE_COMPARISON_DESIGN_20261204.json")
            check_design(design)
            acceptance = read(HERE / "PILOT_ACCEPTANCE.json")
            support = verified_import("_railway_core_pilot_support", "pilot_support.py", DEPENDENCIES["pilot_support.py"])
            profiler = verified_import("_railway_core_profiler", "railway_training_profile_20261203_v2.py",
                                       DEPENDENCIES["railway_training_profile_20261203_v2.py"])
            pilot = verified_import("_railway_core_pilot_utilities", "railway_convergence_pilot_20261203.py",
                                    DEPENDENCIES["railway_convergence_pilot_20261203.py"])
            core = verified_import("_railway_core_support", "core_support.py", CORE_SUPPORT_SHA)
            code_hashes = dict(DEPENDENCIES, **{"CORE_COMPARISON_DESIGN_20261204.json": DESIGN_SHA,
                "PILOT_ACCEPTANCE.json": ACCEPTANCE_SHA, "core_support.py": CORE_SUPPORT_SHA,
                Path(__file__).name: digest(Path(__file__))})
            run(args, out, support, profiler, pilot, core, design, acceptance, code_hashes)
            return 0
        except BaseException as exc:
            failure = {"status": "CORE_COMPARISON_FAILED", "error_type": type(exc).__name__,
                       "message": str(exc), "test_evaluated": False,
                       "committed_epochs_preserved": True, "time_utc": datetime.now(timezone.utc).isoformat()}
            failure_path = out / ("failure_" + uuid.uuid4().hex + ".json")
            with failure_path.open("x", encoding="utf-8") as stream:
                json.dump(failure, stream, indent=2)
            traceback.print_exc()
            print("STOPPED; preserve this study and send its log: " + str(out), flush=True)
            return 2


if __name__ == "__main__":
    sys.exit(main())
