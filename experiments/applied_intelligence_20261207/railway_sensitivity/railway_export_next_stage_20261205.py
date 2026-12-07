#!/usr/bin/env python3
"""Check and export completed sensitivity/gate-audit records; no model loading."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import uuid
import zipfile

HERE = Path(__file__).resolve().parent
MAIN_SHA = "009855bf65f71729f85c50c7cd155e5a2ac7cc445879bf36ef2b1e23676a096e"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, filename, expected):
    path = HERE / filename
    if sha(path) != expected:
        raise ValueError("Export helper code hash differs: " + filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export(folder, output):
    import numpy as np
    main = load("_next_stage_export_main", "railway_next_stage_20261205.py", MAIN_SHA)
    common = load("_next_stage_export_common", "next_common.py", main.COMMON_SHA)
    runtime = read(folder / "run_protocol.json")
    core_bundle = Path(runtime["core_bundle_folder"])
    parent = Path(runtime["parent_core_folder"])
    m = common.modules(core_bundle)
    m.common = common
    ns = m.ns
    protocol_sha = ns.sha(folder / "run_protocol.json")
    done = ns.read(folder / "completion.json")
    ns.need(done["status"] == "NEXT_STAGE_COMPLETE" and done["run_protocol_sha256"] == protocol_sha
            and done["test_evaluated"] is False and done["parent_primary_artifacts_unchanged"] is True,
            "Next stage is incomplete")
    for name, expected in runtime["code_sha256"].items():
        ns.need(Path(name).name == name and ns.sha(HERE / name) == expected, "Stage source file differs: " + name)
    ns.need(runtime["design_sha256"] == common.DESIGN_SHA and runtime["accepted_core_sha256"] == common.PROOF_SHA,
            "Design or accepted-parent identity differs")
    budget = load("_next_stage_export_budget", "budget_sensitivity.py", main.BUDGET_SHA)
    gates = load("_next_stage_export_gates", "gate_audit.py", main.GATE_SHA)
    unused_protocol, parent_summary, eligible, unused_refs = common.verify_parent(parent, m)
    first = parent_summary["results"]["65"]["gated"]
    expected = m.core.saved_predictions(ns.checked(parent, first["best_validation_predictions"]))
    ctx = SimpleNamespace(m=m, np=np, expected_ids=expected["identities"], truth=np.asarray(expected["truth"]))
    sensitivity = ns.read(ns.checked(folder, done["sensitivity_summary"]))
    gate_summary = ns.read(ns.checked(folder, done["gate_summary"]))
    ns.need(sensitivity["run_protocol_sha256"] == gate_summary["run_protocol_sha256"] == protocol_sha
            and sensitivity["test_evaluated"] is False and gate_summary["test_evaluated"] is False,
            "Summary protocol/exposure differs")
    extensions = {}
    for item, reference in zip(eligible, done["extension_receipts"]):
        at = folder / ("seed_" + str(item["seed"])) / item["mode"]
        ns.need(reference["path"] == (at / "extension_completion.json").relative_to(folder).as_posix(),
                "Extension receipt path differs")
        result = ns.read(ns.checked(folder, reference))
        state = ns.read(at / "state.json")
        budget.verify_done(parent, folder, at, state, result, protocol_sha, ctx)
        extensions[(item["seed"], item["mode"])] = result
    ns.need(len(done["extension_receipts"]) == len(eligible) == done["continued_fits"],
            "Continuation coverage differs")
    ns.need(done["additional_training_epochs"] == sum(item["additional_training_epochs"] for item in extensions.values())
            and sensitivity["carried_forward_fits"] == 15 - len(extensions), "Sensitivity fit/epoch counts differ")
    for seed in m.ns.SEEDS:
        for mode in m.ns.MODES:
            expected_result = extensions.get((seed, mode), parent_summary["results"][str(seed)][mode])
            ns.need(sensitivity["results"][str(seed)][mode] == expected_result,
                    "Sensitivity did not carry the prescribed original/new fit result")
    aggregate = m.core.aggregate(sensitivity["results"])
    ns.need(sensitivity["v2_conditions"] == aggregate["conditions"]
            and sensitivity["v2_paired_seed_contrasts"] == aggregate["paired_seed_contrasts"]
            and sensitivity["v1_primary_conditions"] == parent_summary["conditions"],
            "Sensitivity aggregate differs")
    receipts = {reference["path"]: reference for reference in done["gate_receipts"]}
    ns.need(len(receipts) == len(gate_summary["audit_records"]) == done["total_gate_audits"],
            "Gate-audit coverage differs")
    v1_seeds = set()
    for record in gate_summary["audit_records"]:
        relative = "gate_audit/" + record["label"] + "/completion.json"
        ns.need(relative in receipts and ns.read(ns.checked(folder, receipts[relative])) == record,
                "Gate-audit summary/receipt differs")
        seed = record["seed"]
        if record["label"] == "v1_seed_" + str(seed):
            old = parent_summary["results"][str(seed)]["gated"]
            expected_path = ns.checked(parent, old["best_validation_predictions"])
            ns.need(record["checkpoint"] == dict(old["best_checkpoint"], scope="parent"),
                    "V1 diagnostic did not use the selected original model")
            v1_seeds.add(seed)
        else:
            new = extensions[(seed, "gated")]
            expected_path = ns.checked(folder, new["best_validation_predictions"])
            ns.need(record["checkpoint"] == new["best_checkpoint"], "V2 diagnostic selection differs")
        gates.verify_record(record, expected_path, parent, folder, protocol_sha, ctx)
    ns.need(v1_seeds == set(ns.SEEDS), "Not all five selected v1 VCF models were audited")
    ns.need(output.suffix == ".zip" and output.parent.is_dir() and folder not in output.parents
            and not output.exists() and not output.is_symlink(), "Use a new ZIP outside the next-stage folder")
    files = {}
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".csv"):
            relative = path.relative_to(folder).as_posix()
            ns.file_at(folder, relative)
            ns.need(path.stat().st_size < 16 * 1024**2, "Unexpectedly large metadata/prediction artifact")
            files[relative] = {"sha256": ns.sha(path), "size_bytes": path.stat().st_size}
    checkpoint_checks = {}
    for path in folder.glob("seed_*/*/checkpoints/*.pt"):
        relative = path.relative_to(folder).as_posix()
        ns.file_at(folder, relative)
        checkpoint_checks[relative] = {"sha256": ns.sha(path), "size_bytes": path.stat().st_size}
    report = {"status": "NEXT_STAGE_REVIEW_EXPORT_COMPLETE", "run_protocol_sha256": protocol_sha,
        "source_files": files, "new_stage_checkpoint_bytes_verified": checkpoint_checks,
        "source_code_sha256": runtime["code_sha256"], "design_sha256": common.DESIGN_SHA,
        "accepted_core_sha256": common.PROOF_SHA, "model_weights_included": False,
        "new_training_or_model_inference": False, "test_data_read": False,
        "exporter_sha256": sha(Path(__file__).resolve()),
        "created_at_utc": datetime.now(timezone.utc).isoformat()}
    temporary = output.parent / ("." + output.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for relative, item in sorted(files.items()):
                    data = ns.file_at(folder, relative).read_bytes()
                    ns.need(hashlib.sha256(data).hexdigest() == item["sha256"], "Artifact changed during export")
                    archive.writestr("stage/" + relative, data)
                for name, expected_sha in runtime["code_sha256"].items():
                    data = (HERE / name).read_bytes()
                    ns.need(hashlib.sha256(data).hexdigest() == expected_sha, "Code changed during export")
                    archive.writestr("source/" + name, data)
                for name in ("NEXT_STAGE_PROTOCOL.json", "ACCEPTED_CORE.json"):
                    archive.writestr("source/" + name, (HERE / name).read_bytes())
                archive.writestr("EXPORT_REPORT.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
                archive.writestr(Path(__file__).name, Path(__file__).read_bytes())
            stream.flush(); os.fsync(stream.fileno())
        with zipfile.ZipFile(temporary) as archive:
            ns.need(archive.testzip() is None, "ZIP CRC check failed")
        os.link(str(temporary), str(output))
    finally:
        if temporary.exists():
            temporary.unlink()
    print("NEXT_STAGE_REVIEW_EXPORT_COMPLETE", flush=True)
    print("EXPORT_ZIP=" + str(output), flush=True)
    print("ZIP_SIZE_MIB={:.2f}".format(output.stat().st_size / 1024**2), flush=True)
    print("ZIP_SHA256=" + sha(output), flush=True)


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
        parent = Path(read(folder / "run_protocol.json")["parent_core_folder"])
        with (folder / "next_stage.lock").open("rb") as lock, (parent / "core.lock").open("rb") as old_lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
                fcntl.flock(old_lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("The next-stage or parent writer is still active")
            export(folder, output)
        return 0
    except Exception as exc:
        print("STOP: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        print("Experiment files were not changed. Preserve them and send this error.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
