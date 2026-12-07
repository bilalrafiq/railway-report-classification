#!/usr/bin/env python3
"""Bounded common-cap sensitivity and read-only VCF gate diagnostics."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import traceback
import uuid

HERE = Path(__file__).resolve().parent
COMMON_SHA = "f7d6b802ffe91ffdd47ed4e31c9747dfe596fb6bd505dacb4e3e1a4beff59486"
BUDGET_SHA = "6f3c9d256e556e7508af2bd3ce9781623ce4cc977931a4dcb104aa7f3e728678"
GATE_SHA = "578b5eacace99cc00c776f96f24936aa962243c87dc61e247ebb4bfad6ed59a4"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module(name, filename, expected):
    path = HERE / filename
    if digest(path) != expected:
        raise ValueError("Next-stage code hash mismatch: " + filename)
    spec = importlib.util.spec_from_file_location(name, str(path))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def execute(args, out, common, m, budget, gates):
    ns, support = m.ns, m.support
    parent = args.core.resolve()
    parent_protocol, parent_summary, eligible, used = common.verify_parent(parent, m)
    ns.need(shutil.disk_usage(out).free >= (8 if args.resume else 16) * 1024**3,
            "Need 16 GiB free for a fresh stage or 8 GiB reserve to resume")
    ctx = common.runtime_context(args, out, m, parent_protocol)
    m.common = common
    code = {"next_common.py": COMMON_SHA, "next_support.py": common.SUPPORT_SHA,
            "budget_sensitivity.py": BUDGET_SHA, "gate_audit.py": GATE_SHA,
            Path(__file__).name: digest(Path(__file__))}
    runtime = {"study_version": m.design["study_version"], "design": m.design,
               "design_sha256": common.DESIGN_SHA, "accepted_core_sha256": common.PROOF_SHA,
               "code_sha256": code, "parent_core_folder": str(parent),
               "core_bundle_folder": str(args.core_bundle.resolve()),
               "parent_run_protocol_sha256": m.proof["parent_run_protocol_sha256"],
               "parent_summary_sha256": m.proof["parent_summary_sha256"],
               "input_sha256": ctx.identities, "packages": ctx.versions, "backend": ctx.backend,
               "python": sys.version, "torch_threads": ctx.torch.get_num_threads(),
               "eligible_fits": eligible, "used_parent_checkpoint_refs": used,
               "test_read_by_this_stage": False, "prior_historical_test_access": True,
               "primary_v1_results_preserved": True}
    runtime_path = out / "run_protocol.json"
    if args.resume:
        ns.need(runtime_path.is_file() and ns.read(runtime_path) == runtime,
                "Resume code, input, backend or protocol differs")
    else:
        support.atomic_json(runtime_path, runtime)
        support.atomic_json(out / "environment.json", {"packages": ctx.versions, "backend": ctx.backend,
            "python": sys.version, "cuda_runtime": ctx.torch.version.cuda,
            "free_disk_bytes_at_launch": shutil.disk_usage(out).free,
            "free_gpu_bytes_at_launch": ctx.torch.cuda.mem_get_info(ctx.device)[0]})
    protocol_sha = ns.sha(runtime_path)
    m.pilot.resume_self_test(out, support, ctx.torch, ctx.np)
    extension_results = []
    for item in eligible:
        extension_results.append(budget.continue_fit(item["seed"], item["mode"], parent, out,
                                                     protocol_sha, parent_summary, ctx))
    combined = copy.deepcopy(parent_summary["results"])
    for result in extension_results:
        combined[str(result["seed"])][result["mode"]] = result
    aggregate = m.core.aggregate(combined)
    changes = [{"seed": result["seed"], "mode": result["mode"],
        "v1_best_macro_f1": parent_summary["results"][str(result["seed"])][result["mode"]]["best_validation_macro_f1"],
        "v2_best_macro_f1": result["best_validation_macro_f1"],
        "additional_epochs": result["additional_training_epochs"], "stop_reason": result["stop_reason"]}
        for result in extension_results]
    sensitivity_summary = {"status": "COMMON_CAP_20_SENSITIVITY_COMPLETE", "run_protocol_sha256": protocol_sha,
        "v1_primary_conditions": parent_summary["conditions"], "v2_conditions": aggregate["conditions"],
        "v1_paired_seed_contrasts": parent_summary["paired_seed_contrasts"],
        "v2_paired_seed_contrasts": aggregate["paired_seed_contrasts"], "results": combined,
        "continued_fits": changes, "carried_forward_fits": 15 - len(extension_results),
        "do_not_pool_versions_as_independent_seeds": True, "test_evaluated": False,
        "interpretation": "Exploratory budget sensitivity; the verified fixed-cap-15 comparison remains primary."}
    support.atomic_json(out / "budget_sensitivity_summary.json", sensitivity_summary)
    print("SENSITIVITY SUMMARY " + json.dumps(aggregate["conditions"]), flush=True)
    diagnostics = []
    for seed in ns.SEEDS:
        old = parent_summary["results"][str(seed)]["gated"]
        diagnostics.append(gates.audit_model(seed, "v1_seed_" + str(seed), dict(old["best_checkpoint"], scope="parent"),
            ns.checked(parent, old["best_validation_predictions"]), old["best_epoch"], parent, out, protocol_sha, ctx))
        ctx.torch.cuda.empty_cache()
    v2_diagnostic_selection = {}
    for result in extension_results:
        seed = result["seed"]
        old_ref = dict(parent_summary["results"][str(seed)]["gated"]["best_checkpoint"], scope="parent")
        if result["best_checkpoint"] == old_ref:
            v2_diagnostic_selection[str(seed)] = {"reuses": "v1_seed_" + str(seed),
                "reason": "The selected checkpoint is unchanged"}
        else:
            label = "v2_seed_" + str(seed)
            diagnostics.append(gates.audit_model(seed, label, result["best_checkpoint"],
                ns.checked(out, result["best_validation_predictions"]), result["best_epoch"],
                parent, out, protocol_sha, ctx))
            v2_diagnostic_selection[str(seed)] = {"audit": label}
            ctx.torch.cuda.empty_cache()
    support.atomic_json(out / "gate_audit_summary.json", {"run_protocol_sha256": protocol_sha,
        "v1_selected_models": 5, "audit_records": diagnostics, "v2_selection": v2_diagnostic_selection,
        "interpretation": m.design["gate_audit"]["interpretation"], "test_evaluated": False})
    # Verify the original v1 artifact bytes again after all work. No parent file
    # is written, checkpoint-linked, renamed, pruned or replaced by this stage.
    common.verify_parent(parent, m, check_used_weights=False)
    final = {"status": "NEXT_STAGE_COMPLETE", "run_protocol_sha256": protocol_sha,
        "parent_run_protocol_sha256": m.proof["parent_run_protocol_sha256"],
        "parent_primary_artifacts_unchanged": True, "continued_fits": len(extension_results),
        "v1_gate_models_audited": 5, "total_gate_audits": len(diagnostics),
        "additional_training_epochs": sum(item["additional_training_epochs"] for item in extension_results),
        "sensitivity_summary": ns.ref(out, out / "budget_sensitivity_summary.json"),
        "gate_summary": ns.ref(out, out / "gate_audit_summary.json"),
        "extension_receipts": [ns.ref(out, out / ("seed_" + str(item["seed"])) / item["mode"]
                                      / "extension_completion.json") for item in extension_results],
        "gate_receipts": [ns.ref(out, out / "gate_audit" / item["label"] / "completion.json") for item in diagnostics],
        "test_evaluated": False, "prior_historical_test_access": True,
        "architecture_superiority_established": False,
        "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    support.atomic_json(out / "completion.json", final)
    print("NEXT_STAGE_COMPLETE " + json.dumps({"additional_epochs": final["additional_training_epochs"],
        "gate_audits": len(diagnostics), "v2_conditions": aggregate["conditions"]}), flush=True)
    print("RESULTS=" + str(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--core-bundle", type=Path, default=HERE.parent / "Railway_Core_Comparison_20261204")
    parser.add_argument("--repo", type=Path, default=Path("/home/lab2439/railway-upload-VOJogJ"))
    parser.add_argument("--work", type=Path, default=Path("/home/lab2439/Work/bilal/railway_revision"))
    args = parser.parse_args()
    out, parent, work = args.out.resolve(), args.core.resolve(), args.work.resolve()
    if not (out.name.startswith("next_stage_ai_") and out.parent == (work / "results").resolve()
            and parent != out and parent not in out.parents and args.repo.resolve() not in out.parents):
        raise ValueError("Use a new next_stage_ai_* directory directly under work/results, outside v1 and the checkout")
    if args.resume:
        if not out.is_dir():
            raise ValueError("Resume stage directory is missing")
    else:
        out.mkdir(parents=True, exist_ok=False)
    print("OUTPUT=" + str(out), flush=True)
    print("Bounded common-cap-20 sensitivity, followed by read-only gate audits. No test scoring.", flush=True)
    try:
        common = module("_railway_next_common", "next_common.py", COMMON_SHA)
        m = common.modules(args.core_bundle.resolve())
        budget = module("_railway_budget_sensitivity", "budget_sensitivity.py", BUDGET_SHA)
        gates = module("_railway_gate_diagnostics", "gate_audit.py", GATE_SHA)
        with common.locks(parent, out):
            execute(args, out, common, m, budget, gates)
        return 0
    except BaseException as exc:
        report = {"status": "NEXT_STAGE_FAILED", "error_type": type(exc).__name__, "message": str(exc),
            "committed_epochs_preserved": True, "test_evaluated": False,
            "time_utc": datetime.now(timezone.utc).isoformat()}
        path = out / ("failure_" + uuid.uuid4().hex + ".json")
        with path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
        traceback.print_exc()
        print("STOPPED; preserve the stage and send its log: " + str(out), flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
