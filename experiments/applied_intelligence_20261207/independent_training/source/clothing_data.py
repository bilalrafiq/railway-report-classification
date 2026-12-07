"""Pinned clothing inputs, training-only batches and prespecified CPU baselines.

Importing this module uses only the Python standard library. Tensor, numerical
and estimator packages are imported only inside their explicitly called stage.
The test JSONL is authenticated and structurally reconstructed, never loaded as
model records or scored here.
"""
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path, PurePosixPath
import re
import tempfile
import uuid
import warnings

METADATA_SHA = {
    "run_protocol.json": "c0b3b3afb4823f54f184094e52f4bb9af1c563348d32f794729d993a00e1f407",
    "split_summary.json": "7d45a96f704165b5828144909ef82f54266c33180f55627f34dc485597e9df66",
    "completion.json": "c10b42987731bdb921e4a30663a43786f770ab6a3f1da3bed3b34493cc0b1ff7",
}
PREPARATION_MANIFEST_SHA = "1a93b12ed17ec718cb71979da753c52449c992fe41c6b3e0448ab407d33e9087"
PRIVATE_SHA = {
    "private_data/processor.json": "7c414eb3f0be0c9659524735f3d733d9f542cb77996abcb0daba34c2faae2fca",
    "private_data/split_manifest.csv": "7e22a4502c3892b8be1a700c3ccd32924f79332527fbba725c5f32fd077d7177",
    "private_data/test.jsonl": "3f6f4c85a37801ec5a82fdaedc466e0e9196c8c72e55f0f68b394a107bae9f00",
    "private_data/train.jsonl": "605db8e8a2a53d848e32ea1d51da96ebf80a99c291f0aa82ce664c2c37f49252",
    "private_data/validation.jsonl": "c1802c20260dd416cb5286449364845ffc82ee02eef3cbbd0a656147d675d901",
}
PARTITIONS = {
    "train": (15850, (2871, 12979), 823),
    "validation": (3396, (615, 2781), 175),
    "test": (3396, (615, 2781), 176),
}
CATEGORICAL = ("Division Name", "Department Name", "Class Name")
RECORD_FIELDS = {"text", "numeric", "categorical", "label", "example_id", "group_id"}
LOGISTIC_SETTINGS = {"C": 1.0, "penalty": "l2", "class_weight": None,
    "solver": "lbfgs", "max_iter": 2000, "random_state": 173,
    "fit_intercept": True, "tol": 1e-4, "n_jobs": 1}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe_file(root, relative):
    need(isinstance(relative, str) and bool(relative), "Unsafe clothing input path")
    p = PurePosixPath(relative)
    need("\\" not in relative
         and not p.is_absolute() and ".." not in p.parts, "Unsafe clothing input path")
    result = Path(root)
    for part in p.parts:
        result = result / part
        need(not result.is_symlink(), "Symlinked clothing input")
    need(result.is_file(), "Missing clothing input: " + relative)
    return result


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _identity(path):
    return {"sha256": sha(path), "size_bytes": Path(path).stat().st_size}


def absolute_input_hashes(split_folder, split_identities, report_path, snapshot):
    result = {str((Path(split_folder) / name).resolve()): entry["sha256"]
              for name, entry in split_identities.items()}
    result[str(Path(report_path).resolve())] = sha(report_path)
    result[str(Path(snapshot).resolve())] = sha(snapshot)
    return result


def authenticate_metadata(split_folder, package_root):
    """Check all accepted split pointers before opening any prepared records."""
    split_folder, package_root = Path(split_folder), Path(package_root)
    accepted = package_root / "accepted_split"
    identities = {}
    for name, expected in METADATA_SHA.items():
        bundled, actual = safe_file(accepted, name), safe_file(split_folder, name)
        need(sha(bundled) == expected == sha(actual), "Accepted split metadata differs: " + name)
        identities[name] = _identity(actual)
    protocol = read(split_folder / "run_protocol.json")
    summary = read(split_folder / "split_summary.json")
    completion = read(split_folder / "completion.json")
    need(summary["status"] == completion["status"] == "INDEPENDENT_GROUPED_SPLIT_PREPARED_NO_MODELS"
         and completion["run_protocol_sha256"] == METADATA_SHA["run_protocol.json"]
         and completion["split_summary_sha256"] == METADATA_SHA["split_summary.json"],
         "Accepted split completion pointers differ")
    need(completion["inputs_unchanged"] and completion["source_unchanged"]
         and summary["zero_product_overlap"] and summary["zero_nonblank_normalized_body_overlap"]
         and summary["component_membership_complete"]
         and summary["train_only_processor_fit_rows"] == PARTITIONS["train"][0],
         "Accepted split invariants differ")
    for item in (summary, completion, protocol):
        need(item["training_performed"] is False and item["model_inference_performed"] is False
             and item["test_metrics_examined"] is False, "Unexpected clothing model exposure")
    need(summary["eligible_rows"] == 22642 and summary["connected_components"] == 1174
         and summary["largest_component_rows"] == 987, "Accepted clothing cohort differs")
    for name, (count, support, groups) in PARTITIONS.items():
        allocation = summary["allocation"][name]
        need(allocation["rows"] == count and allocation["components"] == groups
             and allocation["class_support"] == {str(k): support[k] for k in (0, 1)},
             "Accepted partition counts differ: " + name)
    need(set(summary["private_artifacts"]) == set(PRIVATE_SHA)
         and summary["private_artifacts"] == completion["private_artifacts"],
         "Accepted private artifact inventory differs")
    for name, expected in PRIVATE_SHA.items():
        entry = summary["private_artifacts"][name]
        actual = safe_file(split_folder, name)
        need(entry["sha256"] == expected and _identity(actual) == entry,
             "Prepared clothing artifact differs: " + name)
        identities[name] = dict(entry)
    prep = package_root / "split_preparation"
    manifest_path = safe_file(prep, "SOURCE_MANIFEST.json")
    need(sha(manifest_path) == protocol["source_manifest_sha256"] == PREPARATION_MANIFEST_SHA,
         "Original split-preparation manifest differs")
    manifest = read(manifest_path)
    need(manifest["files"] == protocol["source_files"], "Original preparation source inventory differs")
    for name, entry in manifest["files"].items():
        need(_identity(safe_file(prep, name)) == entry, "Original preparation source differs: " + name)
    need(read(prep / "SPLIT_PROTOCOL.json") == protocol["design"]
         and sha(prep / "SPLIT_PROTOCOL.json") == protocol["design_sha256"],
         "Original split design differs")
    return protocol, summary, completion, identities


def validate_processor(processor, expected_fit_rows=15850):
    need(processor["format_version"] == 1 and processor["fit_partition"] == "train"
         and processor["fit_rows"] == expected_fit_rows and processor["output_classes"] == 2,
         "Processor fit scope differs")
    numeric = processor["numeric"]
    need(numeric["field"] == "Age" and all(type(numeric[k]) in (int, float)
         and math.isfinite(numeric[k]) for k in ("imputation_median", "mean_after_imputation",
             "population_standard_deviation", "scale_divisor")), "Invalid numeric processor")
    need(numeric["population_standard_deviation"] >= 0 and numeric["scale_divisor"] > 0,
         "Invalid age scaling divisor")
    expected_scale = numeric["population_standard_deviation"] or 1.0
    need(numeric["scale_divisor"] == expected_scale, "Age scaling policy differs")
    need(len(processor["categorical"]) == 3
         and tuple(p["field"] for p in processor["categorical"]) == CATEGORICAL,
         "Categorical processor fields/order differ")
    for entry in processor["categorical"]:
        mapping = entry["value_to_id"]
        need(entry["unknown_id"] == 0 and entry["missing_id"] == 1
             and entry["embedding_size"] == len(mapping) + 2
             and list(mapping) == sorted(mapping)
             and list(mapping.values()) == list(range(2, len(mapping) + 2))
             and all(isinstance(value, str) and value for value in mapping),
             "Training category vocabulary or reserved IDs differ")
    need(processor["excluded_predictors"] == ["Rating", "Positive Feedback Count", "Clothing ID", "source_index"],
         "Excluded predictor policy differs")


def validate_model_records(records, processor, count, class_support, groups):
    need(len(records) == count, "Prepared record count differs")
    seen, component_ids, support = set(), set(), Counter()
    for record in records:
        need(isinstance(record, dict) and set(record) == RECORD_FIELDS, "Unexpected prepared record fields")
        eid, gid = record["example_id"], record["group_id"]
        need(isinstance(eid, str) and eid.isdigit() and eid not in seen
             and isinstance(gid, str) and re.fullmatch(r"[0-9a-f]{64}", gid) is not None,
             "Invalid or repeated clothing example/group identity")
        seen.add(eid); component_ids.add(gid)
        need(isinstance(record["text"], str) and bool(record["text"].strip()), "Empty prepared review")
        need(type(record["label"]) is int and record["label"] in (0, 1), "Invalid binary label")
        support[record["label"]] += 1
        numeric, categorical = record["numeric"], record["categorical"]
        need(isinstance(numeric, list) and len(numeric) == 1
             and type(numeric[0]) in (int, float) and math.isfinite(numeric[0]),
             "Invalid numeric predictor")
        need(isinstance(categorical, list) and len(categorical) == 3
             and all(type(value) is int and 0 <= value < setting["embedding_size"]
                     for value, setting in zip(categorical, processor["categorical"])),
             "Invalid categorical predictor")
    need([support[k] for k in (0, 1)] == list(class_support) and len(component_ids) == groups,
         "Prepared class/group support differs")
    return seen, component_ids


def _read_model_records(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = []
        for line in stream:
            need(bool(line.strip()), "Blank prepared JSONL line")
            rows.append(json.loads(line))
    return rows


def verify_and_load(split_folder, audit_folder, package_root):
    """Rebuild accepted private bytes in a disposable directory, then load train/val.

    The original source and accepted split remain read-only. Test data are
    authenticated and rebuilt for structural identity, without model scoring.
    """
    split_folder, audit_folder, package_root = map(Path, (split_folder, audit_folder, package_root))
    protocol, summary, completion, identities = authenticate_metadata(split_folder, package_root)
    prep = package_root / "split_preparation"
    driver = _load(prep / "railway_prepare_independent_split_20261207.py", "_verified_clothing_prep_driver")
    driver.verify_package(prep)
    report, report_path, snapshot = driver.verify_input(audit_folder, enforce_environment=True)
    source_identity = driver.input_inventory(report_path, snapshot)
    need(source_identity == protocol["inputs"], "Accepted raw source identities differ")
    auditor = _load(prep / "dependencies/railway_independent_data_audit_20261206.py", "_verified_clothing_original_auditor")
    support = _load(prep / "split_support.py", "_verified_clothing_original_split")
    auditor.verify_snapshot(snapshot)
    csv.field_size_limit(4 * 1024 ** 2)
    with snapshot.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        need(reader.fieldnames == auditor.FIELDS, "Original CSV fields differ")
        raw = list(reader)
    actual_audit = auditor.audit_rows(raw)
    need(actual_audit == {key: report[key] for key in actual_audit}, "Original metadata-audit replay differs")
    rows, components, membership, group_for_member, allocation, rebuilt_processor = support.prepare_split(raw, auditor)
    need(allocation == summary["allocation"] and len(rows) == 22642 and len(components) == 1174,
         "Reconstructed split allocation differs")
    with tempfile.TemporaryDirectory(prefix="clothing_split_rebuild_") as name:
        rebuilt = driver.write_private_outputs(Path(name), rows, membership,
            group_for_member, rebuilt_processor, support)
        need(rebuilt == summary["private_artifacts"], "Reconstructed prepared artifact bytes differ")
    processor = read(split_folder / "private_data/processor.json")
    need(processor == rebuilt_processor, "Saved processor differs from training-only reconstruction")
    validate_processor(processor)
    train = _read_model_records(split_folder / "private_data/train.jsonl")
    validation = _read_model_records(split_folder / "private_data/validation.jsonl")
    train_ids, train_groups = validate_model_records(train, processor, *PARTITIONS["train"])
    val_ids, val_groups = validate_model_records(validation, processor, *PARTITIONS["validation"])
    need(not train_ids & val_ids and not train_groups & val_groups, "Training/validation identity or group overlap")
    need(driver.input_inventory(report_path, snapshot) == source_identity, "Original raw inputs changed during verification")
    _, _, _, after = authenticate_metadata(split_folder, package_root)
    need(identities == after, "Accepted split inputs changed during verification")
    input_hashes = absolute_input_hashes(split_folder, identities, report_path, snapshot)
    verification = {"status": "CLOTHING_SPLIT_AND_PROCESSOR_RECONSTRUCTION_PASSED",
        "metadata_audit_replayed": True, "private_artifacts_rebuilt_and_hash_matched": 5,
        "raw_source_and_split_unchanged": True, "zero_product_and_normalized_body_overlap": True,
        "train_only_processor_reconstructed": True, "train_records": len(train),
        "validation_records": len(validation), "train_groups": len(train_groups),
        "validation_groups": len(val_groups), "test_artifact_bytes_hashed_for_integrity": True,
        "test_partition_reconstructed_for_structural_identity": True,
        "test_jsonl_loaded_as_model_records": False, "test_model_scoring_performed": False,
        "authenticated_split_inventory": identities, "original_audit_inventory": source_identity}
    return {"processor": processor, "train_records": train, "validation_records": validation,
        "input_identities": input_hashes, "verification": verification}


def make_dataset(ctx, records):
    torch = ctx.torch
    class PreparedReviews(torch.utils.data.Dataset):
        def __init__(self):
            self.records = records
            self.numeric = torch.tensor([row["numeric"] for row in records], dtype=torch.float32)
            self.categorical = torch.tensor([row["categorical"] for row in records], dtype=torch.long)
        def __len__(self):
            return len(self.records)
        def __getitem__(self, i):
            row = self.records[i]
            return (self.numeric[i], self.categorical[i], row["text"], row["label"],
                    row["example_id"], row["group_id"])
    return PreparedReviews()


def make_collate(ctx):
    torch, tokenizer = ctx.torch, ctx.tokenizer
    def collate(batch):
        nums, cats, texts, labels, ids, groups = zip(*batch)
        encoded = tokenizer(list(texts), padding=True, truncation=True,
                            max_length=256, return_tensors="pt")
        return (torch.stack(nums), torch.stack(cats), encoded["input_ids"],
                encoded["attention_mask"], torch.tensor(labels, dtype=torch.long),
                list(ids), list(groups))
    return collate


def majority_class(training_rows):
    counts = Counter(row["label"] for row in training_rows)
    need(counts[0] > 0 and counts[1] > 0, "CPU baselines require both training classes")
    return max((0, 1), key=lambda k: (counts[k], -k))


def _record_signature(records):
    value = hashlib.sha256()
    for row in records:
        value.update((json.dumps(row, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
    return value.hexdigest()


def fit_fixed_logistic(training_rows, validation_rows, processor):
    """One prespecified fit, without model selection, retries or test records."""
    import numpy as np
    from scipy.sparse import csr_matrix, hstack
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder
    categories = [np.arange(entry["embedding_size"], dtype=np.int64)
                  for entry in processor["categorical"]]
    encoder = OneHotEncoder(categories=categories, handle_unknown="ignore",
                            sparse_output=True, dtype=np.float64)
    training_cats = np.asarray([row["categorical"] for row in training_rows], dtype=np.int64)
    validation_cats = np.asarray([row["categorical"] for row in validation_rows], dtype=np.int64)
    cat_train = encoder.fit_transform(training_cats)
    cat_validation = encoder.transform(validation_cats)
    train = hstack([csr_matrix(np.asarray([row["numeric"] for row in training_rows], dtype=np.float64)),
                    cat_train], format="csr")
    validation = hstack([csr_matrix(np.asarray([row["numeric"] for row in validation_rows], dtype=np.float64)),
                         cat_validation], format="csr")
    labels = np.asarray([row["label"] for row in training_rows], dtype=np.int64)
    model = LogisticRegression(**LOGISTIC_SETTINGS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(train, labels)
    need(not any(issubclass(item.category, ConvergenceWarning) for item in caught)
         and int(np.max(model.n_iter_)) < LOGISTIC_SETTINGS["max_iter"],
         "Fixed structured logistic baseline did not converge; preserve the run without retry/tuning")
    need(model.classes_.tolist() == [0, 1], "Structured logistic class order differs")
    probability = model.predict_proba(validation)
    need(probability.shape == (len(validation_rows), 2) and np.isfinite(probability).all(),
         "Invalid structured logistic probabilities")
    return {"estimator": model, "encoder": encoder, "processor": processor,
            "predictor_policy": "standardized Age plus train-vocabulary categorical one-hot columns; no text or identifiers",
            "classes": [0, 1]}, probability.tolist(), int(np.max(model.n_iter_))


def run_classical_baselines(ctx, out, protocol_sha):
    """Fit once or authenticate completed baseline receipts. No test scoring."""
    out = Path(out)
    folder = out / "classical_baselines"
    need(not folder.is_symlink(), "Classical baseline output must not be a symlink")
    folder.mkdir(exist_ok=True)
    io, records = ctx.io, ctx.records
    source_signatures = {"train": _record_signature(ctx.train_records),
                         "validation": _record_signature(ctx.validation_records)}
    completion_path = folder / "completion.json"
    expected_ids = [(row["example_id"], row["group_id"]) for row in ctx.validation_records]
    truth = [row["label"] for row in ctx.validation_records]
    if completion_path.exists():
        done = read(completion_path)
        need(done["status"] == "CLASSICAL_BASELINES_COMPLETE"
             and done["run_protocol_sha256"] == protocol_sha and done["test_evaluated"] is False
             and done["record_signatures"] == source_signatures
             and done["logistic_settings"] == LOGISTIC_SETTINGS,
             "Completed classical baseline identity differs")
        records.checked_ref(out, done["model_bundle"])
        need(set(done["results"]) == {"majority", "structured_logistic"}, "Missing classical baseline")
        for result in done["results"].values():
            saved = records.saved_predictions(records.checked_ref(out, result["predictions"]))
            need(saved["identities"] == expected_ids and saved["truth"] == truth,
                 "Completed baseline validation identities/labels differ")
            computed = records.metrics(saved["truth"], saved["probabilities"])
            need(computed == result["metrics"], "Completed baseline validation metrics differ")
        return done
    need(len(ctx.train_records) == 15850 and len(ctx.validation_records) == 3396,
         "CPU baseline cohort differs")
    # A new generation keeps partial previous attempts intact after interruption.
    generation = folder / ("generation_" + uuid.uuid4().hex[:12])
    generation.mkdir(exist_ok=False)
    majority = majority_class(ctx.train_records)
    majority_probability = [[float(k == majority) for k in (0, 1)] for _ in truth]
    bundle, probability, iterations = fit_fixed_logistic(ctx.train_records, ctx.validation_records, ctx.processor)
    import joblib
    bundle_path = generation / "structured_logistic_bundle.joblib"
    io._atomic_write(bundle_path, lambda stream: joblib.dump(bundle, stream), must_be_new=True)
    results = {}
    for name, probs in (("majority", majority_probability), ("structured_logistic", probability)):
        path = generation / (name + "_predictions.csv")
        records.write_predictions(path, expected_ids, truth, probs)
        results[name] = {"predictions": records.ref(out, path), "metrics": records.metrics(truth, probs)}
    done = {"status": "CLASSICAL_BASELINES_COMPLETE", "run_protocol_sha256": protocol_sha,
        "test_evaluated": False, "test_model_records_loaded": False,
        "train_records": len(ctx.train_records), "validation_records": len(ctx.validation_records),
        "record_signatures": source_signatures, "results": results,
        "model_bundle": records.ref(out, bundle_path), "majority_class_from_training": majority,
        "majority_tie_policy": "lowest class index", "logistic_settings": dict(LOGISTIC_SETTINGS),
        "logistic_converged": True, "logistic_iterations": iterations,
        "hyperparameter_search_or_retry": False, "selected_generation": generation.name,
        "predictors": "Already train-standardized Age plus one-hot categorical IDs using training-only vocabulary, unknown0/missing1; no text/identity/outcome proxies"}
    io.atomic_json(completion_path, done)
    return done
