#!/usr/bin/env python3
"""Five fresh published-attention comparator fits; fixed cap20, validation only."""
import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import traceback
from types import SimpleNamespace
import uuid

HERE = Path(__file__).resolve().parent
SEEDS = (65, 66, 67, 68, 69)
MODES = ("published_attention",)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def load(name, filename):
    path = HERE / filename
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, "Cannot import " + filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_modules():
    manifest = read(HERE / "SOURCE_MANIFEST.json")
    for name, item in manifest["files"].items():
        p = Path(name)
        need(not p.is_absolute() and ".." not in p.parts, "Invalid package path")
        path = HERE / p
        need(path.is_file() and not path.is_symlink() and path.stat().st_size == item["size_bytes"]
             and sha(path) == item["sha256"], "Package file hash differs: " + name)
    common = load("_ablations_reviewed_common", "next_common.py")
    legacy = common.modules(HERE / "dependencies")
    return SimpleNamespace(common=common, legacy=legacy, manifest=manifest,
        design=read(HERE / "COMPARATOR_PROTOCOL.json"),
        accepted_sensitivity=read(HERE / "ACCEPTED_SENSITIVITY.json"),
        core=load("_comparator_support", "comparator_support.py"),
        fit=load("_comparator_fit", "comparator_fit.py"),
        model=load("_comparator_model", "published_attention.py"),
        accepted_ablations=read(HERE / "ACCEPTED_ABLATIONS.json"))


def verify_references(args, modules):
    common, m, ns = modules.common, modules.legacy, modules.legacy.ns
    protocol, primary, unused_eligible, unused_checkpoints = common.verify_parent(args.core, m, check_used_weights=False)
    proof = modules.accepted_sensitivity
    for name, item in proof["files"].items():
        path = ns.file_at(args.sensitivity, name)
        need(path.stat().st_size == item["size_bytes"] and ns.sha(path) == item["sha256"],
             "Accepted sensitivity artifact differs: " + name)
    done = read(args.sensitivity / "completion.json")
    need(done["status"] == "NEXT_STAGE_COMPLETE" and done["test_evaluated"] is False
         and sha(args.sensitivity / "run_protocol.json") == proof["run_protocol_sha256"],
         "Wrong completed sensitivity study")
    sensitivity = read(ns.checked(args.sensitivity, done["sensitivity_summary"]))
    need(sensitivity["carried_forward_fits"] == 14 and sensitivity["test_evaluated"] is False,
         "Sensitivity reference coverage differs")
    for name,item in modules.accepted_ablations["files"].items():
        path=ns.file_at(args.ablations,name)
        need(path.stat().st_size==item["size_bytes"] and ns.sha(path)==item["sha256"],
             "Accepted ablation artifact differs: "+name)
    ablation_done=read(args.ablations/"completion.json")
    need(ablation_done["status"]=="ABLATIONS_COMPLETE" and ablation_done["fits_completed"]==10
         and ablation_done["test_evaluated"] is False
         and sha(args.ablations/"run_protocol.json")==modules.accepted_ablations["run_protocol_sha256"],
         "Wrong completed ablation reference")
    ablation_summary=read(ns.checked(args.ablations,ablation_done["validation_summary"]))
    orders = {}
    for seed in SEEDS:
        for mode in ("text", "concat", "gated"):
            history = read(args.core / ("seed_"+str(seed)) / mode / "history.json")["epochs"]
            for item in history:
                key = (seed, item["epoch"])
                need(orders.setdefault(key, item["training_order_sha256"]) == item["training_order_sha256"],
                     "Parent within-seed data orders differ")
    for item in read(args.sensitivity / "seed_68/gated/history.json")["epochs"]:
        key = (68, item["epoch"])
        need(orders.setdefault(key, item["training_order_sha256"]) == item["training_order_sha256"],
             "Sensitivity data orders differ from original history")
    for seed in SEEDS:
        for mode in ("ungated","scalar"):
            for item in read(args.ablations/("seed_"+str(seed))/mode/"history.json")["epochs"]:
                key=(seed,item["epoch"])
                need(orders.setdefault(key,item["training_order_sha256"])==item["training_order_sha256"],
                     "Ablation reference sample orders differ")
    initial = {str(seed):read(args.core / ("seed_"+str(seed)) / "initialization.json") for seed in SEEDS}
    return protocol, primary, sensitivity, ablation_summary, initial, orders


@contextmanager
def locks(args, out):
    with ExitStack() as stack:
        specs = [(args.core / "core.lock", "rb", fcntl.LOCK_SH),
                 (args.sensitivity / "next_stage.lock", "rb", fcntl.LOCK_SH),
                 (args.ablations / "ablations.lock", "rb", fcntl.LOCK_SH),
                 (out / "comparator.lock", "a", fcntl.LOCK_EX),
                 (out.parent / "railway_next_stage_active.lock", "a", fcntl.LOCK_EX)]
        for path, mode, operation in specs:
            stream = stack.enter_context(path.open(mode))
            try:
                fcntl.flock(stream.fileno(), operation | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("A comparator/ablation/next-stage job or a reference writer is active")
        yield


def run(args, out, modules):
    need(modules.design["seeds"] == list(SEEDS) and modules.design["modes"] == list(MODES)
         and modules.design["fits"] == 5
         and modules.design["selection"] == {"maximum_epochs":20,"minimum_epochs":5,"patience_epochs":3,
             "strict_improvement":True,"ties":"earliest selected checkpoint","budget_extension":False},
         "Frozen comparator design differs")
    need(shutil.disk_usage(out).free >= (20 if args.resume else 80)*1024**3,
         "Need 80 GiB free for a fresh job or 20 GiB reserve to resume")
    parent_protocol, primary, sensitivity, ablation_summary, initial, orders = verify_references(args, modules)
    m = modules.legacy
    ctx = modules.common.runtime_context(args, out, m, parent_protocol)
    code_hashes = {name:item["sha256"] for name,item in modules.manifest["files"].items()}
    runtime = {"study_version":modules.design["study_version"],"design":modules.design,
        "design_sha256":sha(HERE/"COMPARATOR_PROTOCOL.json"),"code_sha256":code_hashes,
        "source_manifest_sha256":sha(HERE/"SOURCE_MANIFEST.json"),"seeds":list(SEEDS),"modes":list(MODES),"fits":5,
        "input_sha256":ctx.identities,"packages":ctx.versions,"backend":ctx.backend,"python":sys.version,
        "torch_threads":ctx.torch.get_num_threads(),"train_records":99784,"validation_records":6188,
        "reference_core_folder":str(args.core),"reference_sensitivity_folder":str(args.sensitivity),
        "reference_ablations_folder":str(args.ablations),
        "accepted_core_proof_sha256":modules.common.PROOF_SHA,
        "accepted_sensitivity_proof_sha256":sha(HERE/"ACCEPTED_SENSITIVITY.json"),
        "accepted_ablations_proof_sha256":sha(HERE/"ACCEPTED_ABLATIONS.json"),
        "parent_initialization":initial,"test_read_by_this_run":False,"prior_historical_test_access":True,
        "fresh_training":True,"historical_trained_weights_loaded":False}
    protocol_path = out / "run_protocol.json"
    if args.resume:
        need(protocol_path.is_file() and read(protocol_path) == runtime,
             "Resume protocol, code, inputs or environment differs")
    else:
        m.support.atomic_json(protocol_path, runtime)
        m.support.atomic_json(out / "environment.json", {"python":sys.version,"packages":ctx.versions,
            "backend":ctx.backend,"cuda_runtime":ctx.torch.version.cuda,
            "free_disk_bytes":shutil.disk_usage(out).free,"free_gpu_bytes":ctx.torch.cuda.mem_get_info(ctx.device)[0]})
    protocol_sha = sha(protocol_path)
    # Both tests use temporary/tiny models, not railway validation/test labels.
    m.pilot.resume_self_test(out, m.support, ctx.torch, ctx.np)
    modules.model.runtime_self_test(ctx, out)
    context = dict(vars(ctx))
    context.update({"core":modules.core,"support":m.support,"pilot":m.pilot,"common":modules.common,
        "profiler":SimpleNamespace(NUM=m.profiler.NUM,CAT=m.profiler.CAT,
                                   forward_for_mode=modules.model.forward_for_mode),
        "runtime_context":ctx,"fusion_model":modules.model,"parent_initialization":initial})
    results = {}
    for seed in SEEDS:
        results[str(seed)] = {}
        for mode in MODES:
            fit_number = (seed-SEEDS[0])+1
            print("FIT {}/5 seed={} mode={}".format(fit_number,seed,mode),flush=True)
            result = modules.fit.fit(seed,mode,out,protocol_sha,context,orders)
            receipt = read(modules.core.checked_ref(out,result["initialization"]))
            need(receipt["full_fresh_legacy_model_state_sha256"] == initial[str(seed)]["full_fresh_model_state_sha256"],
                 "Completed fit initialization differs from accepted parent")
            at = out / ("seed_"+str(seed)) / mode
            state = read(at/"state.json")
            modules.core.verify_fit_records(out,at,state,mode,seed,protocol_sha,m.support.advance_selection,
                                             ctx.expected_ids,ctx.truth.tolist(),orders,True)
            modules.core.verify_checkpoint_inventory(out,at,state,protocol_sha,True)
            results[str(seed)][mode] = result
    aggregate = modules.core.aggregate(results)
    summary_path = out / "validation_summary.json"
    m.support.atomic_json(summary_path, {"run_protocol_sha256":protocol_sha,**aggregate,"results":results,
        "reference_primary_cap15":primary["conditions"],"reference_sensitivity_cap20":sensitivity["v2_conditions"],
        "reference_ablations":ablation_summary["conditions"],
        "reference_versions_are_not_independent_seeds":True})
    # Verify read-only references again before declaring success.
    verify_references(args,modules)
    final = {"status":"PUBLISHED_COMPARATOR_COMPLETE","fits_completed":5,"seeds":list(SEEDS),"modes":list(MODES),
        "run_protocol_sha256":protocol_sha,"validation_summary":modules.core.ref(out,summary_path),
        "fit_receipts":{str(seed):{mode:modules.core.ref(out,out/("seed_"+str(seed))/mode/"completion.json")
            for mode in MODES} for seed in SEEDS},"test_evaluated":False,"prior_historical_test_access":True,
        "architecture_superiority_established":False,"completed_at_utc":datetime.now(timezone.utc).isoformat()}
    m.support.atomic_json(out / "completion.json",final)
    print("PUBLISHED_COMPARATOR_COMPLETE " + json.dumps(aggregate),flush=True)
    print("RESULTS="+str(out),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core",type=Path,required=True)
    parser.add_argument("--sensitivity",type=Path,required=True)
    parser.add_argument("--ablations",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--repo",type=Path,default=Path("/home/lab2439/railway-upload-VOJogJ"))
    parser.add_argument("--work",type=Path,default=Path("/home/lab2439/Work/bilal/railway_revision"))
    args=parser.parse_args()
    args.core,args.sensitivity,args.ablations,args.repo,args.work = [p.resolve() for p in
        (args.core,args.sensitivity,args.ablations,args.repo,args.work)]
    out=args.out.resolve()
    need(out.name.startswith("published_attention_ai_") and out.parent == args.work/"results"
         and all(p != out and p not in out.parents for p in (args.core,args.sensitivity,args.ablations,args.repo)),
         "Use a new published_attention_ai_* directory directly under work/results")
    if args.resume:
        need(out.is_dir(),"Resume output folder is missing")
    else:
        out.mkdir(parents=True,exist_ok=False)
    print("OUTPUT="+str(out),flush=True)
    print("Five fresh fits; adapted published attention; fixed cap20, min5, patience3; no test scoring.",flush=True)
    try:
        modules=load_modules()
        with locks(args,out):
            run(args,out,modules)
        return 0
    except BaseException as exc:
        failure={"status":"PUBLISHED_COMPARATOR_FAILED","error_type":type(exc).__name__,"message":str(exc),
            "committed_states_preserved":True,"test_evaluated":False}
        (out/("failure_"+uuid.uuid4().hex+".json")).write_text(json.dumps(failure,indent=2)+"\n")
        traceback.print_exc()
        print("STOPPED; preserve this folder and send its log: "+str(out),flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
