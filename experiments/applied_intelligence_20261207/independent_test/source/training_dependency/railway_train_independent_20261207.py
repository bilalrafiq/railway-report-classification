#!/usr/bin/env python3
"""Run the frozen independent binary-task development comparison, with no test scoring."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unicodedata

HERE = Path(__file__).resolve().parent
EXPECTED_COMMIT = "2eb0c9a7363c7889ef74ad90409f761f6ca79321"
MODES = ("text", "concat", "gated", "ungated", "scalar", "published_attention")
SEEDS = (65, 66, 67, 68, 69)
PACKAGES = {"numpy": "1.24.4", "scikit-learn": "1.3.2", "tokenizers": "0.20.3",
            "torch": "2.0.0+cu118", "transformers": "4.46.3"}
ORIGINAL = {"model.py": "b894b25efdcde3df7367be18298f3da4b90103d767273fdc08ddb62bf8f4ce98",
            "model_zoo.py": "f808d521d08d5b2919b2bdff2f5141598ad23b3049a70f22880b180ee9ccdcba"}
BACKEND = {"cuda_device_count": 1, "cuda_matmul_allow_tf32": False,
           "cudnn_allow_tf32": True, "cudnn_benchmark": False,
           "cudnn_deterministic": False, "device_name": "NVIDIA GeForce RTX 4090"}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe_file(root, relative):
    q = PurePosixPath(relative)
    need(relative and not q.is_absolute() and ".." not in q.parts and "\\" not in relative,
         "Unsafe source path")
    path = root
    for part in q.parts:
        path = path / part
        need(not path.is_symlink(), "Source symlink is not allowed")
    need(path.is_file(), "Missing source: " + relative)
    return path


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_package(root=HERE):
    manifest = read(root / "SOURCE_MANIFEST.json")
    need(manifest["format_version"] == 1 and manifest["self_excluded"] == "SOURCE_MANIFEST.json",
         "Invalid source manifest")
    required = {"railway_train_independent_20261207.py", "railway_export_independent_20261207.py",
                "clothing_data.py", "clothing_fit.py", "clothing_model.py", "clothing_records.py",
                "model_runtime.py", "training_checks.py", "INDEPENDENT_TRAINING_PROTOCOL.json"}
    need(required <= set(manifest["files"]), "Incomplete training package")
    for name, item in manifest["files"].items():
        path = safe_file(root, name)
        need(path.stat().st_size == item["size_bytes"] and sha(path) == item["sha256"],
             "Package file differs: " + name)
    design = read(root / "INDEPENDENT_TRAINING_PROTOCOL.json")
    need(design["modes"] == list(MODES) and design["seeds"] == list(SEEDS) and design["fits"] == 30,
         "Prespecified six-mode/five-seed plan differs")
    need(design["selection"] == {"maximum_epochs": 20, "minimum_epochs": 5, "patience_epochs": 3,
         "strict_improvement": True, "ties": "earliest selected checkpoint", "budget_extension": False},
         "Prespecified selection policy differs")
    need(design["optimizer"] == {"name": "AdamW", "learning_rate": .0001, "weight_decay": .01,
         "betas": [.9, .999], "eps": 1e-8, "amsgrad": False}
         and design["batch_size"] == 8 and design["maximum_tokens"] == 256
         and design["gradient_clip_l2"] == 1.0 and design["scheduler"] is None,
         "Training implementation and design disagree")
    for field, name in (("accepted_split_protocol_sha256", "run_protocol.json"),
                        ("accepted_split_summary_sha256", "split_summary.json"),
                        ("accepted_split_completion_sha256", "completion.json")):
        need(design[field] == sha(root / "accepted_split" / name), "Accepted split proof differs")
    for name, value in ORIGINAL.items():
        need(sha(root / "dependencies" / name) == value, "Original model source differs")
    return manifest, design


def git(repo, *arguments):
    result = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *arguments],
                            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return result.stdout.strip()


def environment_guards(repo, backbone, root=HERE):
    need(tuple(sys.version_info[:3]) == (3, 8, 20) and unicodedata.unidata_version == "12.1.0",
         "Use the recorded zyrailway Python 3.8.20 / Unicode 12.1.0")
    packages = {name: importlib.metadata.version(name) for name in PACKAGES}
    need(packages == PACKAGES, "Installed package versions differ from the verified environment")
    need(git(repo, "rev-parse", "HEAD") == EXPECTED_COMMIT and git(repo, "branch", "--show-current") == "main"
         and not git(repo, "status", "--porcelain=v1")
         and git(repo, "remote", "get-url", "origin") == "https://github.com/bilalrafiq/railway-report-classification.git",
         "Scientific checkout identity or clean-main status differs")
    identities = {}
    for name, value in ORIGINAL.items():
        path = repo / "src/original_model" / name
        need(sha(path) == value, "Scientific model source differs: " + name)
        identities[str(path)] = value
    for name, value in read(root / "BACKBONE_IDENTITIES.json").items():
        path = safe_file(backbone, name)
        need(sha(path) == value, "Backbone/tokenizer identity differs: " + name)
        identities[str(path)] = value
    return packages, identities


def tensor_environment(torch, packages):
    need(torch.cuda.is_available() and torch.cuda.device_count() == 1,
         "The frozen run requires one visible CUDA GPU")
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    backend = {"cuda_device_count": torch.cuda.device_count(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "device_name": torch.cuda.get_device_name(0)}
    need(backend == BACKEND and torch.version.cuda == "11.8", "CUDA/backend policy differs")
    free_gpu, total_gpu = torch.cuda.mem_get_info(0)
    need(free_gpu >= 3 * 1024**3, "Less than 3 GiB free GPU memory; preserve output and retry later")
    return {"python": sys.version, "unicode_database_version": unicodedata.unidata_version,
        "packages": packages, "backend": backend, "cuda_runtime": torch.version.cuda,
        "torch_threads": torch.get_num_threads(), "free_gpu_bytes": free_gpu,
        "total_gpu_bytes": total_gpu}


def commit_preflight_metadata(out, env, verification, io):
    """Recover interrupted metadata writes and authenticate stable resumed metadata."""
    environment_path = out / "environment.json"
    if environment_path.exists():
        recorded = read(environment_path)
        env_keys = set(env) - {"free_gpu_bytes", "free_disk_bytes"}
        need({k: recorded[k] for k in env_keys} == {k: env[k] for k in env_keys},
             "Committed environment metadata differs")
    else:
        io.atomic_json(environment_path, env)
    verification_path = out / "input_verification.json"
    if verification_path.exists():
        need(read(verification_path) == verification, "Committed input-verification metadata differs")
    else:
        io.atomic_json(verification_path, verification)


def main_run(args):
    sys.dont_write_bytecode = True
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "2"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    manifest, design = verify_package()
    work, repo, split, audit = (p.resolve(strict=True) for p in (args.work, args.repo, args.split, args.audit))
    backbone = work / "pretrained_models/roberta-base-v10"
    out = args.out.parent.resolve(strict=True) / args.out.name
    need(out.parent == (work / "results").resolve() and out.name.startswith("independent_task_ai_")
         and not args.out.is_symlink() and out != split and out != audit
         and split not in out.parents and audit not in out.parents,
         "Use an independent new independent_task_ai_* folder under the existing work/results")
    need((out.is_dir() if args.resume else not out.exists()),
         "Fresh output exists or resume output is absent")
    reserve = (20 if args.resume else 100) * 1024**3
    need(shutil.disk_usage(out.parent).free >= reserve,
         "Insufficient disk: require {} GiB free for {}".format(20 if args.resume else 100,
                                                               "resume" if args.resume else "fresh launch"))
    packages, fixed_inputs = environment_guards(repo, backbone)
    io = load(HERE / "dependencies/pilot_support.py", "_clothing_atomic_io")
    records = load(HERE / "clothing_records.py", "_clothing_record_checks")
    data = load(HERE / "clothing_data.py", "_clothing_data")
    need(tuple(records.MODES) == MODES and tuple(records.SEEDS) == SEEDS, "Recorded conditions differ")
    with ExitStack() as locks:
        global_lock = locks.enter_context((out.parent / "railway_next_stage_active.lock").open("a"))
        try:
            fcntl.flock(global_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another experiment driver is active; keep it running and retry later")
        if not args.resume:
            out.mkdir(exist_ok=False)
        run_lock = locks.enter_context((out / "clothing.lock").open("a"))
        fcntl.flock(run_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("OUTPUT=" + str(out), flush=True)
        print("Thirty fresh binary-task fits; six modes x five seeds; fixed cap20/min5/patience3. No test scoring.", flush=True)
        verified = data.verify_and_load(split, audit, HERE)
        # Imports occur only after source, environment and complete input identity guards.
        import numpy as np
        import torch
        from transformers import AutoTokenizer
        env = tensor_environment(torch, packages)
        env["free_disk_bytes"] = shutil.disk_usage(out).free
        model_zoo = load(HERE / "dependencies/model_zoo.py", "model_zoo")
        original_model = load(HERE / "dependencies/model.py", "_clothing_original_model")
        need(Path(model_zoo.__file__).resolve() == (HERE / "dependencies/model_zoo.py").resolve(),
             "Unexpected feature-tokenizer import")
        model_ops = load(HERE / "clothing_model.py", "_clothing_models")
        model_runtime = load(HERE / "model_runtime.py", "_clothing_model_runtime")
        checks = load(HERE / "training_checks.py", "_clothing_training_checks")
        fitting = load(HERE / "clothing_fit.py", "_clothing_fitting")
        need(tuple(model_ops.MODES) == MODES and fitting.CAP == 20 and fitting.MIN_EPOCHS == 5
             and fitting.PATIENCE == 3 and fitting.TRAIN_CASES == 15850, "Model/fit implementation design differs")
        code_hashes = {name: item["sha256"] for name, item in manifest["files"].items()}
        input_ids = {**fixed_inputs, **verified["input_identities"]}
        stable = {"study_version": design["study_version"], "design": design,
            "design_sha256": sha(HERE / "INDEPENDENT_TRAINING_PROTOCOL.json"),
            "source_manifest_sha256": sha(HERE / "SOURCE_MANIFEST.json"), "code_sha256": code_hashes,
            "input_sha256": input_ids, "split_folder": str(split), "audit_folder": str(audit),
            "scientific_checkout": str(repo), "scientific_commit": EXPECTED_COMMIT,
            "seeds": list(SEEDS), "modes": list(MODES), "fits": 30,
            "packages": packages, "python": sys.version, "backend": env["backend"],
            "torch_threads": 2, "train_records": 15850, "validation_records": 3396,
            "fresh_training": True, "historical_trained_weights_loaded": False,
            "prior_historical_railway_test_access": True, "clothing_test_evaluated": False,
            "test_read_by_model_loader": False, "test_artifact_integrity_reconstruction": True}
        protocol_path = out / "run_protocol.json"
        if args.resume and protocol_path.exists():
            protocol = read(protocol_path)
            need({k: protocol[k] for k in stable} == stable, "Resume code, inputs, environment or design differs")
        else:
            need(not protocol_path.exists(), "Run protocol already exists")
            # A restart after an interrupted preflight is allowed only while no fitted artifacts exist.
            need(not list(out.glob("seed_*")) and not (out / "classical_baselines").exists(),
                 "No committed run protocol; preserve this output and request diagnosis")
            protocol = dict(stable, created_at_utc=datetime.now(timezone.utc).isoformat())
            io.atomic_json(protocol_path, protocol)
        # Recover an interrupted metadata commit before any fit starts. Resource
        # availability may change, while the scientific environment must agree.
        commit_preflight_metadata(out, env, verified["verification"], io)
        protocol_sha = sha(protocol_path)
        tokenizer = AutoTokenizer.from_pretrained(str(backbone), local_files_only=True)
        ctx = SimpleNamespace(torch=torch, np=np, device=torch.device("cuda:0"), io=io,
            records=records, model_ops=model_ops, backbone=backbone, original=HERE / "dependencies",
            model_module=original_model, processor=verified["processor"], tokenizer=tokenizer,
            train_records=verified["train_records"], validation_records=verified["validation_records"],
            protocol_sha=protocol_sha, out=out)
        if (out / "model_runtime_self_test.json").exists():
            rt = read(out / "model_runtime_self_test.json")
            need(rt.get("passed") is True and rt.get("run_protocol_sha256") == protocol_sha
                 and isinstance(rt.get("checks"), dict) and rt["checks"]
                 and all(value is True for value in rt["checks"].values()),
                 "Existing model-runtime receipt differs")
        else:
            model_runtime.runtime_self_test(ctx, out)
        checks.resume_self_test(ctx, out)
        checks.resource_check(ctx, out)
        checks.verify_checks(out, protocol_sha)
        baselines = data.run_classical_baselines(ctx, out, protocol_sha)
        train_data = data.make_dataset(ctx, ctx.train_records)
        val_data = data.make_dataset(ctx, ctx.validation_records)
        context = {"torch": torch, "np": np, "device": ctx.device, "io": io,
            "records": records, "model_ops": model_ops, "runtime_context": ctx,
            "train_data": train_data, "val_data": val_data, "collate": data.make_collate(ctx),
            "expected_ids": [(r["example_id"], r["group_id"]) for r in ctx.validation_records],
            "truth": np.asarray([r["label"] for r in ctx.validation_records], dtype=np.int64)}
        orders, results, receipts = {}, {}, {}
        for seed in SEEDS:
            results[str(seed)], receipts[str(seed)] = {}, {}
            for mode in MODES:
                print("FIT {}/30 seed={} mode={}".format(
                    (seed - SEEDS[0]) * len(MODES) + MODES.index(mode) + 1, seed, mode), flush=True)
                result = fitting.fit(seed, mode, out, protocol_sha, context, orders)
                results[str(seed)][mode] = result
                receipts[str(seed)][mode] = records.ref(out, out / ("seed_" + str(seed)) / mode / "completion.json")
        # No decision or epoch extension is made from the resulting metric ranking.
        verify_package()
        for path, expected in input_ids.items():
            need(sha(Path(path)) == expected, "Input changed during training: " + path)
        summary = dict(records.aggregate(results), results=results,
                       run_protocol_sha256=protocol_sha, classical_baselines=baselines)
        io.atomic_json(out / "validation_summary.json", summary)
        done = {"status": "INDEPENDENT_TASK_TRAINING_COMPLETE", "fits_completed": 30,
            "seeds": list(SEEDS), "modes": list(MODES), "run_protocol_sha256": protocol_sha,
            "fit_receipts": receipts, "validation_summary": records.ref(out, out / "validation_summary.json"),
            "classical_baselines": records.ref(out, out / "classical_baselines/completion.json"),
            "test_evaluated": False, "clothing_test_evaluated": False,
            "prior_historical_railway_test_access": True, "architectural_superiority_established": False,
            "completed_at_utc": datetime.now(timezone.utc).isoformat()}
        io.atomic_json(out / "completion.json", done)
        print("INDEPENDENT_TASK_TRAINING_COMPLETE " + json.dumps(summary["conditions"]), flush=True)
        print("RESULTS=" + str(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("/home/lab2439/Work/bilal/railway_revision"))
    parser.add_argument("--repo", type=Path, default=Path("/home/lab2439/railway-upload-VOJogJ"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        main_run(args)
        return 0
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print("STOPPED: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        print("Preserve this output and the complete log. Existing experiments were not changed.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
