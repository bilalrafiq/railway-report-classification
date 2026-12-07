"""Verified inputs and shared runtime for the bounded next-stage package."""
from contextlib import contextmanager
import fcntl
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PROOF_SHA = "e8519fa5346f718c7adb14a2708dc618583f6b0566ef250d19e0ac438f928e20"
DESIGN_SHA = "14ac4da5a83c21439bc852f2a4f5710998a3e97bb9b0281503d834a9ddf53cc8"
SUPPORT_SHA = "269d39524afe371b9b4f4040c20a3e2af43ede1aaea05213fb21b76d0925bb83"
SOURCE_SHA = {
    "CORE_COMPARISON_DESIGN_20261204.json": "3b7a4f31b93496530812765de8ae3dbfb127baf0e3f9938a425ec9f488903960",
    "PILOT_ACCEPTANCE.json": "d73a763af1a263db34a1f20c61f568aff2c24a9d7f3163a7a1b916a1335b7a7d",
    "PILOT_PROTOCOL.json": "f20febf4ed485343ad91aaebc98f8ef751923e91047b2738aed3818b51bc07a2",
    "core_support.py": "faee18f7f0f4093338cd22cdb2a23a98cae66a485226e5bc6cf908034bc31c1a",
    "pilot_support.py": "86bb2c72a6b7b1079a07bb31fc8bd21134ddb66e31d4b3f447b7d2df503be853",
    "railway_convergence_pilot_20261203.py": "c5bd172265fff14dd85d13e01ed014db7e93f661ca4d7bcbf2fb6404a46a2f64",
    "railway_core_comparison_20261204.py": "131fb0939106f5b3177da6bd4578a3a11d588e50cfcda5f78da0544c92eaf948",
    "railway_training_profile_20261203_v2.py": "e08691bc2cc13813d32a9f911b4069cdfeaf5f00d0a1db8eebab76a40598aeb3",
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def load(name, path, expected_sha):
    import hashlib
    need(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha,
         "Code/input hash mismatch: " + str(path))
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, "Cannot import " + str(path))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def modules(bundle):
    ns = load("_railway_next_support", HERE / "next_support.py", SUPPORT_SHA)
    need(ns.sha(HERE / "ACCEPTED_CORE.json") == PROOF_SHA, "Accepted-parent proof changed")
    need(ns.sha(HERE / "NEXT_STAGE_PROTOCOL.json") == DESIGN_SHA, "Frozen stage design changed")
    for name, expected in SOURCE_SHA.items():
        need(ns.sha(bundle / name) == expected, "Reviewed v1 dependency changed: " + name)
    return SimpleNamespace(ns=ns,
        core=load("_railway_next_core", bundle / "core_support.py", SOURCE_SHA["core_support.py"]),
        support=load("_railway_next_checkpoint_support", bundle / "pilot_support.py", SOURCE_SHA["pilot_support.py"]),
        profiler=load("_railway_next_profiler", bundle / "railway_training_profile_20261203_v2.py",
                      SOURCE_SHA["railway_training_profile_20261203_v2.py"]),
        pilot=load("_railway_next_pilot", bundle / "railway_convergence_pilot_20261203.py",
                   SOURCE_SHA["railway_convergence_pilot_20261203.py"]),
        driver=load("_railway_next_v1_driver", bundle / "railway_core_comparison_20261204.py",
                    SOURCE_SHA["railway_core_comparison_20261204.py"]),
        proof=ns.read(HERE / "ACCEPTED_CORE.json"), design=ns.read(HERE / "NEXT_STAGE_PROTOCOL.json"))


@contextmanager
def locks(parent, out):
    with (parent / "core.lock").open("rb") as old_lock, (out / "next_stage.lock").open("a") as new_lock, \
            (out.parent / "railway_next_stage_active.lock").open("a") as gpu_lock:
        try:
            fcntl.flock(old_lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            fcntl.flock(new_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(gpu_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("A parent writer or another next-stage driver is active")
        try:
            yield
        finally:
            fcntl.flock(new_lock.fileno(), fcntl.LOCK_UN)
            fcntl.flock(old_lock.fileno(), fcntl.LOCK_UN)
            fcntl.flock(gpu_lock.fileno(), fcntl.LOCK_UN)


def verify_parent(parent, modules, check_used_weights=True):
    ns, proof = modules.ns, modules.proof
    for relative, item in proof["files"].items():
        path = ns.file_at(parent, relative)
        need(path.stat().st_size == item["size_bytes"] and ns.sha(path) == item["sha256"],
             "Accepted v1 artifact changed: " + relative)
    done = ns.read(parent / "completion.json")
    protocol = ns.read(parent / "run_protocol.json")
    summary = ns.read(parent / "validation_summary.json")
    need(done["status"] == "CORE_COMPARISON_COMPLETE" and done["fits_completed"] == 15
         and done["test_evaluated"] is False and protocol["test_read_by_this_run"] is False
         and protocol["code_sha256"] == SOURCE_SHA, "Wrong completed parent study")
    eligible = ns.select_eligible(summary["results"])
    need(eligible == proof["eligible_fits"] == modules.design["budget_sensitivity"]["eligible_fits"],
         "Eligible fits differ from the recorded common-cap decision")
    used = {}
    for seed in ns.SEEDS:
        reference = summary["results"][str(seed)]["gated"]["best_checkpoint"]
        used[reference["path"]] = reference
    for item in eligible:
        reference = summary["results"][str(item["seed"])][item["mode"]]["last_checkpoint"]
        used[reference["path"]] = reference
    if check_used_weights:
        for relative, reference in used.items():
            expected = proof["checkpoint_bytes"][relative]
            path = ns.checked(parent, reference)
            need(reference["sha256"] == expected["sha256"] and path.stat().st_size == expected["size_bytes"],
                 "Accepted checkpoint differs: " + relative)
    print("ACCEPTED CORE VERIFIED: 15 fits; continuation eligibility=" + json.dumps(eligible), flush=True)
    return protocol, summary, eligible, used


def runtime_context(args, out, m, parent_protocol):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "2")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.dont_write_bytecode = True
    repo, work = args.repo.resolve(), args.work.resolve()
    p = m.profiler
    need(p.git_read(repo, "rev-parse", "HEAD") == p.EXPECTED_COMMIT
         and not p.git_read(repo, "status", "--porcelain=v1"), "Scientific checkout revision/status differs")
    identities = {}
    _, processor, trainer_path, original, plm, unused = p.verify_source_inputs(repo, work, identities)
    source = work / "results/development_v10_20261115_132741_435856"
    for name, expected in parent_protocol["design"]["source_sha256"].items():
        p.verified_hash(source / name, expected, identities)
    for path, value in identities.items():
        need(path in parent_protocol["input_sha256"] and parent_protocol["input_sha256"][path] == value,
             "Input differs from accepted core study: " + path)
    import numpy as np
    import torch
    import transformers
    import importlib.metadata
    from transformers import AutoTokenizer
    versions = {"torch": str(torch.__version__), "transformers": transformers.__version__,
                "numpy": np.__version__, "scikit-learn": importlib.metadata.version("scikit-learn"),
                "tokenizers": importlib.metadata.version("tokenizers")}
    need(versions == parent_protocol["packages"] == p.EXPECTED_VERSIONS,
         "Scientific environment versions differ")
    need(torch.cuda.is_available() and torch.get_default_dtype() == torch.float32, "CUDA/FP32 requirement failed")
    device = torch.device("cuda:0")
    need(torch.cuda.mem_get_info(device)[0] >= 3 * 1024**3, "Less than 3 GiB free GPU memory at launch")
    backend = {"cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cuda_device_count": torch.cuda.device_count(), "device_name": torch.cuda.get_device_name(device)}
    need(backend == parent_protocol["backend"] and torch.get_num_threads() == parent_protocol["torch_threads"],
         "GPU backend or thread setting differs from parent")
    train = m.pilot.load_rows(source / "train.jsonl", 99784, 1982, 2017, np)
    validation = m.pilot.load_rows(source / "validation.jsonl", 6188, 2018, 2020, np)
    val_ids = [r["incident_id"] for r in validation]
    need(not {r["incident_id"] for r in train}.intersection(val_ids), "Training/validation identity overlap")
    truth = np.asarray([r["label"] for r in validation], dtype=np.int64)
    need([int((truth == k).sum()) for k in range(3)] == [2556, 2511, 1121], "Validation class support differs")
    tokenizer = AutoTokenizer.from_pretrained(str(plm), local_files_only=True)
    trainer = p.import_verified_trainer(trainer_path)
    need(trainer.NUM == p.NUM and trainer.CAT == p.CAT, "Input field order differs")
    sys.path.insert(0, str(original))
    model_module = importlib.import_module("model")
    need(Path(model_module.__file__).resolve() == (original / "model.py").resolve(), "Unexpected model import")

    def collate(batch):
        nums, cats, texts, labels, ids = zip(*batch)
        encoded = tokenizer(list(texts), padding=True, truncation=True, max_length=256, return_tensors="pt")
        return (torch.stack(nums), torch.stack(cats), encoded["input_ids"], encoded["attention_mask"],
                torch.tensor(labels), list(ids))

    return SimpleNamespace(m=m, torch=torch, np=np, device=device, processor=processor, plm=plm,
        original=original, model_module=model_module, train_data=trainer.Reports(train, processor),
        val_data=trainer.Reports(validation, processor), validation=validation, val_ids=val_ids, truth=truth,
        expected_ids=[(r["incident_id"], r["date"]) for r in validation], collate=collate,
        versions=versions, backend=backend, identities=identities)


def new_model(ctx, seed, mode="gated"):
    torch = ctx.torch
    random = importlib.import_module("random")
    random.seed(seed); ctx.np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    cfg = SimpleNamespace(D_MODEL=128, STRUCT_DROPOUT=.1, TRANSFORMER_LAYERS=2,
                          PLM_PATH=str(ctx.plm), GATE_BIAS=-3.0)
    model = ctx.model_module.RailwayDualExpertModel(len(ctx.m.profiler.NUM),
        {key: len(ctx.processor["maps"][key]) for key in ctx.m.profiler.CAT}, cfg)
    need(Path(sys.modules["model_zoo"].__file__).resolve() == (ctx.original / "model_zoo.py").resolve(),
         "Unexpected model_zoo import")
    ctx.m.profiler.freeze_for_mode(model, mode)
    return model.to(ctx.device)


def loaders(ctx, seed):
    from torch.utils.data import DataLoader
    generator = ctx.torch.Generator().manual_seed(seed)
    train = DataLoader(ctx.train_data, batch_size=8, shuffle=True, num_workers=0,
                        generator=generator, collate_fn=ctx.collate)
    validation = DataLoader(ctx.val_data, batch_size=8, shuffle=False, num_workers=0, collate_fn=ctx.collate)
    need(len(train) == 12473 and len(validation) == 774, "Data-loader lengths differ")
    return train, validation, generator


def equal_nested(a, b, torch):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(equal_nested(a[k], b[k], torch) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(equal_nested(x, y, torch) for x, y in zip(a, b))
    return a == b
