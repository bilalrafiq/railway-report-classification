"""Read-only diagnostics of selected VCF models; no optimization or test data."""
import csv
import math
import uuid


def verify_record(record, expected_prediction, parent, out, protocol_sha, ctx):
    ns, core, np = ctx.m.ns, ctx.m.core, ctx.np
    ns.need(record["status"] == "GATE_AUDIT_COMPLETE" and record["run_protocol_sha256"] == protocol_sha
            and record["training_performed"] is False and record["test_evaluated"] is False
            and record["selected_predictions_sha256"] == ns.sha(expected_prediction),
            "Gate-audit completion identity differs")
    ns.scoped(record["checkpoint"], parent, out, ctx.m.proof)
    for reference in record["artifacts"].values():
        ns.checked(out, reference)
    actual = core.saved_predictions(ns.checked(out, record["artifacts"]["actual_predictions"]))
    disabled = core.saved_predictions(ns.checked(out, record["artifacts"]["correction_disabled_predictions"]))
    expected = core.saved_predictions(expected_prediction)
    ns.need(actual["identities"] == disabled["identities"] == expected["identities"] == ctx.expected_ids
            and actual["truth"] == disabled["truth"] == expected["truth"] == ctx.truth.tolist(),
            "Diagnostic validation identities/truth differ")
    core.check_prediction_scores(actual, record["metrics"]["actual"])
    core.check_prediction_scores(disabled, record["metrics"]["correction_disabled"])
    error = float(np.max(np.abs(np.asarray(actual["probabilities"]) - np.asarray(expected["probabilities"]))))
    ns.need(actual["predicted"] == expected["predicted"] and record["replay_changed_classes"] == 0
            and np.allclose(actual["probabilities"], expected["probabilities"], atol=1e-6, rtol=1e-5)
            and abs(error - record["replay_maximum_probability_error"]) <= 1e-12,
            "Diagnostic selected-checkpoint replay differs")
    changed = sum(a != b for a, b in zip(actual["predicted"], disabled["predicted"]))
    ns.need(changed == record["metrics"]["predictions_changed_when_correction_disabled"]
            and abs(actual["macro_f1"] - disabled["macro_f1"]
                    - record["metrics"]["actual_minus_disabled_macro_f1"]) <= 1e-12,
            "Correction-disabled metric comparison differs")
    with ns.checked(out, record["artifacts"]["row_diagnostics"]).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ns.need(len(rows) == 6188, "Wrong number of diagnostic rows")
    ratios = []
    for i, row in enumerate(rows):
        ns.need(row["incident_id"] == actual["identities"][i][0] and int(row["true"]) == actual["truth"][i]
                and int(row["actual_predicted"]) == actual["predicted"][i]
                and int(row["correction_disabled_predicted"]) == disabled["predicted"][i],
                "Diagnostic per-row identity/prediction differs")
        anchor, delta, correction, ratio = [float(row[key]) for key in
            ("anchor_l2", "raw_delta_l2", "gated_delta_l2", "relative_correction_l2")]
        ns.need(all(math.isfinite(v) and v >= 0 for v in (anchor, delta, correction, ratio))
                and math.isclose(ratio, correction / (anchor + 1e-12), abs_tol=1e-12, rel_tol=1e-12),
                "Diagnostic correction ratio differs")
        ratios.append(ratio)
    details = ns.read(ns.checked(out, record["artifacts"]["diagnostic_summary"]))
    recalculated = ns.quantiles(np.asarray(ratios), np)
    ns.need(abs(recalculated["mean"] - details["relative_correction_l2"]["mean"]) <= 1e-12
            and all(abs(recalculated["quantiles"][key] - details["relative_correction_l2"]["quantiles"][key]) <= 1e-12
                    for key in recalculated["quantiles"]), "Diagnostic norm-ratio summary differs")
    ns.need(abs(record["median_relative_correction_l2"] - recalculated["quantiles"]["0.5"]) <= 1e-12
            and abs(record["gate_mean"] - details["gate_values"]["mean"]) <= 1e-12,
            "Diagnostic completion summary differs")
    return record


def audit_model(seed, label, reference, expected_prediction, expected_epoch, parent, out, protocol_sha, ctx):
    ns, core, support, pilot = [getattr(ctx.m, key) for key in ("ns", "core", "support", "pilot")]
    torch, np = ctx.torch, ctx.np
    folder = out / "gate_audit" / label
    folder.mkdir(parents=True, exist_ok=True)
    done_path = folder / "completion.json"
    if done_path.exists():
        result = ns.read(done_path)
        ns.need(result["status"] == "GATE_AUDIT_COMPLETE" and result["checkpoint"] == reference
                and result["run_protocol_sha256"] == protocol_sha and result["seed"] == seed
                and result["selected_epoch"] == expected_epoch and result["label"] == label,
                "Existing gate-audit receipt differs")
        return verify_record(result, expected_prediction, parent, out, protocol_sha, ctx)
    model = ctx.m.common.new_model(ctx, seed)
    payload = support.load_checkpoint(ns.scoped(reference, parent, out, ctx.m.proof), reference["sha256"], torch)
    expected_protocol = ctx.m.proof["parent_run_protocol_sha256"] if reference["scope"] == "parent" else protocol_sha
    ns.need(payload["seed"] == seed and payload["mode"] == "gated"
            and payload["run_protocol_sha256"] == expected_protocol
            and payload["control"]["last_epoch"] == expected_epoch,
            "Diagnostic checkpoint identity differs")
    pilot.check_checkpoint_model(model, payload["model"], torch); del payload
    model.eval()
    unused_train_loader, loader, unused_generator = ctx.m.common.loaders(ctx, seed)
    captures = {}

    def capture(name, tuple_index=None):
        def hook(module, inputs, output):
            value = output if tuple_index is None else output[tuple_index]
            captures[name] = value.detach()
        return hook

    handles = [model.text_adapter.register_forward_hook(capture("hidden")),
               model.struct_expert.register_forward_hook(capture("structured")),
               model.fusion.proj_delta.register_forward_hook(capture("delta")),
               model.fusion.register_forward_hook(capture("gate", 1))]
    full_probability, zero_probability, gates, row_records = [], [], [], []
    identities, observed_truth = [], []
    try:
        with torch.no_grad():
            for batch_no, batch in enumerate(loader, 1):
                captures.clear()
                nums, cats, ids, mask, truth = [item.to(ctx.device) for item in batch[:5]]
                logits = ctx.m.profiler.forward_for_mode(model, "gated", nums, cats, ids, mask, torch)
                ns.need(set(captures) == {"hidden", "structured", "delta", "gate"}, "Incomplete forward captures")
                anchor = torch.cat([captures["structured"], captures["hidden"][:, 0]], dim=-1)
                disabled_logits = model.classifier(model.fusion.norm(anchor))
                p = logits.softmax(-1).cpu().numpy().astype(np.float64)
                z = disabled_logits.softmax(-1).cpu().numpy().astype(np.float64)
                gate = captures["gate"].cpu().numpy()
                delta = captures["delta"].cpu().numpy()
                a, d, correction, ratio = ns.residual_rows(anchor.cpu().numpy(), delta, gate, np)
                labels = truth.cpu().tolist()
                full_probability.append(p); zero_probability.append(z); gates.append(gate)
                identities.extend(batch[5]); observed_truth.extend(labels)
                for i, gid in enumerate(batch[5]):
                    row_records.append({"incident_id": gid, "true": labels[i],
                        "actual_predicted": int(p[i].argmax()), "correction_disabled_predicted": int(z[i].argmax()),
                        "gate_mean": float(gate[i].mean()), "gate_minimum": float(gate[i].min()),
                        "gate_maximum": float(gate[i].max()), "anchor_l2": float(a[i]),
                        "raw_delta_l2": float(d[i]), "gated_delta_l2": float(correction[i]),
                        "relative_correction_l2": float(ratio[i])})
                if batch_no % 100 == 0 or batch_no == len(loader):
                    print("GATE AUDIT {} batch {}/774".format(label, batch_no), flush=True)
    finally:
        for handle in handles:
            handle.remove()
    ns.need(identities == ctx.val_ids and observed_truth == ctx.truth.tolist(), "Diagnostic validation rows differ")
    full = np.concatenate(full_probability); disabled = np.concatenate(zero_probability)
    gate_values = np.concatenate(gates).astype(np.float64)
    full_scores, disabled_scores = pilot.metrics(ctx.truth, full), pilot.metrics(ctx.truth, disabled)
    expected = core.saved_predictions(expected_prediction)
    ns.need(expected["identities"] == ctx.expected_ids and expected["truth"] == observed_truth,
            "Selected prediction identity differs")
    changed_replay = int(np.count_nonzero(full.argmax(1) != np.asarray(expected["predicted"])))
    max_error = float(np.max(np.abs(full - np.asarray(expected["probabilities"]))))
    ns.need(changed_replay == 0 and np.allclose(full, expected["probabilities"], atol=1e-6, rtol=1e-5),
            "Forward hooks/model did not reproduce selected predictions; do not interpret diagnostics")
    core.check_prediction_scores(full_scores, expected)
    tag = uuid.uuid4().hex[:12]
    actual_path = folder / (tag + "_actual_predictions.csv")
    disabled_path = folder / (tag + "_correction_disabled_predictions.csv")
    row_path = folder / (tag + "_gate_rows.csv")
    pilot.save_predictions(actual_path, ctx.validation, full)
    pilot.save_predictions(disabled_path, ctx.validation, disabled)
    with row_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row_records[0]))
        writer.writeheader(); writer.writerows(row_records)
    ratios = np.asarray([row["relative_correction_l2"] for row in row_records])
    metrics = {"actual": full_scores, "correction_disabled": disabled_scores,
               "actual_minus_disabled_macro_f1": full_scores["macro_f1"] - disabled_scores["macro_f1"],
               "predictions_changed_when_correction_disabled": int(np.count_nonzero(full.argmax(1) != disabled.argmax(1)))}
    details = {"gate_values": ns.quantiles(gate_values, np),
        "fraction_gate_below_0_01": float((gate_values < .01).mean()),
        "fraction_gate_above_0_5": float((gate_values > .5).mean()),
        "fraction_gate_above_0_9": float((gate_values > .9).mean()),
        "per_dimension_mean_over_cases": gate_values.mean(axis=0).tolist(),
        "per_dimension_sample_sd_over_cases": gate_values.std(axis=0, ddof=1).tolist(),
        "relative_correction_l2": ns.quantiles(ratios, np),
        "by_label": {str(k): {"gate_values": ns.quantiles(gate_values[ctx.truth == k], np),
                              "relative_correction_l2": ns.quantiles(ratios[ctx.truth == k], np)} for k in range(3)},
        "norm_definition": "L2(float32(gate*delta) restored to float64) / (L2(anchor restored to float64)+1e-12)",
        "interpretation": "Disabling a fitted correction is a diagnostic intervention, not a retrained concatenation baseline or evidence of architecture superiority."}
    details_path = folder / (tag + "_diagnostics.json")
    support.atomic_json(details_path, details)
    result = {"status": "GATE_AUDIT_COMPLETE", "run_protocol_sha256": protocol_sha,
        "seed": seed, "label": label, "checkpoint": reference, "selected_epoch": expected_epoch,
        "selected_predictions_sha256": ns.sha(expected_prediction),
        "replay_changed_classes": changed_replay, "replay_maximum_probability_error": max_error,
        "metrics": metrics, "gate_mean": details["gate_values"]["mean"],
        "median_relative_correction_l2": details["relative_correction_l2"]["quantiles"]["0.5"],
        "training_performed": False, "test_evaluated": False,
        "artifacts": {"actual_predictions": ns.ref(out, actual_path),
                      "correction_disabled_predictions": ns.ref(out, disabled_path),
                      "row_diagnostics": ns.ref(out, row_path), "diagnostic_summary": ns.ref(out, details_path)}}
    support.atomic_json(done_path, result)
    verify_record(result, expected_prediction, parent, out, protocol_sha, ctx)
    print("GATE AUDIT COMPLETE {}: changed_without_correction={}; median_ratio={:.6g}".format(
        label, metrics["predictions_changed_when_correction_disabled"], result["median_relative_correction_l2"]), flush=True)
    del model, unused_train_loader, loader, unused_generator, captures
    torch.cuda.empty_cache()
    return result
