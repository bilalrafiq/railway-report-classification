#!/usr/bin/env python3
"""Prepare one product/body-disjoint split. No models, training, inference or network."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import sys
import unicodedata
import uuid
import zipfile

HERE = Path(__file__).resolve().parent
AUDIT_SHA = "b8152f942ac5e90a447483ef558b013cb2f46813ab30722e82a9444876088e33"
AUDITOR_SHA = "4a1a9ef678416c1454421a8d943507f53ced4f5fc4cabcb459e6531209adbfe5"
SNAPSHOT_SHA = "bd93cc515747ad1f87b8bc863c9e40da758509e6db6506a96d06976e61e36ee0"
SNAPSHOT_SIZE = 8483448


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def safe_file(root, relative):
    p = PurePosixPath(relative)
    need(relative and "\\" not in relative and not p.is_absolute() and ".." not in p.parts,
         "Unsafe package/input path")
    result = root
    for part in p.parts:
        result = result / part
        need(not result.is_symlink(), "Symlinked input or package file")
    need(result.is_file(), "Missing required file: " + relative)
    return result


def verify_package(root=HERE):
    manifest = read(root / "SOURCE_MANIFEST.json")
    need(manifest["format_version"] == 1 and manifest["self_excluded"] == "SOURCE_MANIFEST.json",
         "Source manifest format differs")
    need({"split_support.py", "railway_prepare_independent_split_20261207.py", "SPLIT_PROTOCOL.json",
          "ACCEPTED_DATA_AUDIT.json", "dependencies/railway_independent_data_audit_20261206.py"}
         <= set(manifest["files"]), "Source manifest lacks required files")
    for relative, entry in manifest["files"].items():
        path = safe_file(root, relative)
        need(path.stat().st_size == entry["size_bytes"] and sha(path) == entry["sha256"],
             "Package source identity mismatch: " + relative)
    need(sha(root / "ACCEPTED_DATA_AUDIT.json") == AUDIT_SHA, "Accepted audit identity differs")
    need(sha(root / "dependencies/railway_independent_data_audit_20261206.py") == AUDITOR_SHA,
         "Included auditor identity differs")
    protocol = read(root / "SPLIT_PROTOCOL.json")
    need(protocol["accepted_audit_sha256"] == AUDIT_SHA
         and protocol["accepted_audit_script_sha256"] == AUDITOR_SHA
         and protocol["snapshot_sha256"] == SNAPSHOT_SHA
         and protocol["snapshot_size_bytes"] == SNAPSHOT_SIZE
         and protocol["required_runtime"] == {"python": "3.8.20", "unicode_database_version": "12.1.0"},
         "Frozen input protocol differs")
    return manifest, protocol


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_input(audit_folder, enforce_environment=True):
    report_path = safe_file(audit_folder, "independent_data_audit.json")
    need(sha(report_path) == AUDIT_SHA, "The successful accepted audit report differs")
    report = read(report_path)
    need(report["status"] == "DEVELOPMENT_DATASET_NOT_YET_TRAINED"
         and not report["training_performed"] and not report["model_inference_performed"]
         and not report["splits_created"] and not report["test_metrics_examined"],
         "The accepted audit has unexpected experiment exposure")
    snapshot = safe_file(audit_folder, report["snapshot"]["path"])
    need(snapshot.stat().st_size == SNAPSHOT_SIZE and sha(snapshot) == SNAPSHOT_SHA,
         "Pinned independent dataset bytes differ")
    if enforce_environment:
        need(tuple(sys.version_info[:3]) == (3, 8, 20), "Use the verified zyrailway Python 3.8.20 interpreter")
        need(unicodedata.unidata_version == "12.1.0" == report["unicode_database_version"],
             "Unicode normalization database differs from the accepted audit")
    return report, report_path, snapshot


def input_inventory(report_path, snapshot):
    return {"accepted_audit_report": {"sha256": sha(report_path), "size_bytes": report_path.stat().st_size},
            "pinned_csv": {"sha256": sha(snapshot), "size_bytes": snapshot.stat().st_size}}


def write_private_outputs(out, rows, membership, group_for_member, processor, support):
    private = out / "private_data"
    private.mkdir()
    write_json(private / "processor.json", processor)
    fields = ["source_index", "source_ordinal", "group_id", "split", "label"]
    ordered = sorted(range(len(rows)), key=lambda i: rows[i]["source_ordinal"])
    with (private / "split_manifest.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i in ordered:
            writer.writerow({"source_index": rows[i]["source_index"], "source_ordinal": rows[i]["source_ordinal"],
                "group_id": group_for_member[i], "split": membership[i], "label": rows[i]["label"]})
    for split in support.SPLITS:
        with (private / (split + ".jsonl")).open("x", encoding="utf-8") as stream:
            for i in ordered:
                if membership[i] == split:
                    record = support.transformed(rows[i], processor)
                    record.update(example_id=rows[i]["source_index"], group_id=group_for_member[i])
                    stream.write(support.canonical(record).decode("utf-8"))
    return {path.relative_to(out).as_posix(): {"sha256": sha(path), "size_bytes": path.stat().st_size}
            for path in sorted(private.iterdir())}


def export_review(out, root, source_manifest):
    """Allowlisted metadata/source only. Never include private_data or raw CSV."""
    export_path = out.parent / (out.name + "_review_" + uuid.uuid4().hex[:12] + ".zip")
    report_names = ("split_summary.json", "run_protocol.json", "completion.json")
    metadata = {name: {"sha256": sha(out / name), "size_bytes": (out / name).stat().st_size}
                for name in report_names}
    scope = {"status": "INDEPENDENT_SPLIT_REVIEW_EXPORTED", "raw_text_included": False,
             "raw_csv_included": False, "example_or_product_identifiers_included": False,
             "split_manifest_rows_included": False, "processor_vocabularies_included": False,
             "model_performance_metrics_included": False, "private_file_hashes_only": True,
             "metadata": metadata, "source_manifest_sha256": sha(root / "SOURCE_MANIFEST.json")}
    with export_path.open("xb") as stream:
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name in report_names:
                archive.writestr(name, (out / name).read_bytes())
            for relative, entry in sorted(source_manifest["files"].items()):
                path = safe_file(root, relative)
                need(sha(path) == entry["sha256"], "Source changed before export")
                archive.writestr("source/" + relative, path.read_bytes())
            archive.writestr("source/SOURCE_MANIFEST.json", (root / "SOURCE_MANIFEST.json").read_bytes())
            archive.writestr("EXPORT_SCOPE.json", json.dumps(scope, sort_keys=True, indent=2) + "\n")
    with zipfile.ZipFile(export_path) as archive:
        need(archive.testzip() is None, "Review ZIP integrity failed")
        need(not any("private_data" in name or name.endswith((".csv", ".jsonl", ".pt"))
                     for name in archive.namelist()), "Private data entered the review export")
    return export_path


def run(args):
    source_manifest, design = verify_package()
    audit_folder = args.audit.resolve(strict=True)
    report, report_path, snapshot = verify_input(audit_folder)
    original = input_inventory(report_path, snapshot)
    out = args.out
    need(not out.exists() and not out.is_symlink() and out.parent.is_dir()
         and out.name.startswith("independent_split_ai_") and out.parent.name == "results",
         "Use a new independent_split_ai_* folder in the existing results directory")
    out = out.parent.resolve() / out.name
    need(audit_folder not in out.parents and out not in audit_folder.parents,
         "Output must be separate from the accepted audit folder")
    out.mkdir(exist_ok=False)
    print("OUTPUT=" + str(out), flush=True)
    try:
        auditor = load(HERE / "dependencies/railway_independent_data_audit_20261206.py", "_accepted_clothing_auditor")
        support = load(HERE / "split_support.py", "_independent_clothing_split_support")
        need(design["split"]["targets"] == dict(zip(support.SPLITS, support.FRACTIONS))
             and design["split"]["allocation_seed"] == support.SEED == 173
             and design["split"]["maximum_absolute_deviation_from_target_for_rows_and_each_class"] == 0.03
             and design["split"]["restarts_or_alternative_seeds"] == 0
             and design["split"]["require_each_split_nonempty_and_both_classes"] is True
             and design["split"]["require_zero_product_or_nonblank_normalized_body_overlap"] is True
             and design["predictors"]["categorical"] == list(support.CATEGORICAL),
             "Frozen protocol disagrees with implemented split or predictor constants")
        auditor.verify_snapshot(snapshot)
        csv.field_size_limit(4 * 1024 ** 2)
        with snapshot.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            need(reader.fieldnames == auditor.FIELDS, "Pinned CSV header differs")
            raw_rows = list(reader)
        actual_audit = auditor.audit_rows(raw_rows)
        need(actual_audit == {key: report[key] for key in actual_audit},
             "Recomputed source metadata differ from the accepted audit")
        rows, groups, membership, group_for_member, summaries, processor = support.prepare_split(raw_rows, auditor)
        need(len(rows) == design["expected_eligible_rows"] and len(groups) == design["expected_components"]
             and {str(k): sum(r["label"] == k for r in rows) for k in (0, 1)} == design["expected_label_support"],
             "Eligible cohort or connected components differ")
        need(max(g["rows"] for g in groups) == report["candidate_product_and_body_components"]["largest_component_rows"],
             "Largest connected component differs")
        protocol = {"study_version": design["study_version"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "design": design, "design_sha256": sha(HERE / "SPLIT_PROTOCOL.json"),
            "source_manifest_sha256": sha(HERE / "SOURCE_MANIFEST.json"),
            "source_files": source_manifest["files"], "inputs": original,
            "python": sys.version, "unicode_database_version": unicodedata.unidata_version,
            "training_performed": False, "model_inference_performed": False, "test_metrics_examined": False,
            "test_labels_used_for_grouped_stratification_only": True}
        write_json(out / "run_protocol.json", protocol)
        private_files = write_private_outputs(out, rows, membership, group_for_member, processor, support)
        eligible_missing = {name: sum(not r["categories"][j] for r in rows)
                            for j, name in enumerate(support.CATEGORICAL)}
        missing_by_split = {split: {name: sum(not r["categories"][j] for i, r in enumerate(rows)
                                                if membership[i] == split)
                                    for j, name in enumerate(support.CATEGORICAL)} for split in support.SPLITS}
        unknown_by_split = {split: {name: sum(bool(r["categories"][j])
                                     and r["categories"][j] not in processor["categorical"][j]["value_to_id"]
                                     for i, r in enumerate(rows) if membership[i] == split)
                                    for j, name in enumerate(support.CATEGORICAL)} for split in support.SPLITS}
        summary = {"status": "INDEPENDENT_GROUPED_SPLIT_PREPARED_NO_MODELS",
            "eligible_rows": len(rows), "excluded_both_text_blank_rows": len(raw_rows) - len(rows),
            "class_support": {str(k): sum(r["label"] == k for r in rows) for k in (0, 1)},
            "connected_components": len(groups), "largest_component_rows": max(g["rows"] for g in groups),
            "allocation": summaries, "one_fixed_allocation_no_restarts": True,
            "zero_product_overlap": True, "zero_nonblank_normalized_body_overlap": True,
            "component_membership_complete": True, "train_only_processor_fit_rows": processor["fit_rows"],
            "eligible_categorical_missing": eligible_missing,
            "categorical_missing_by_split": missing_by_split,
            "unknown_nonmissing_categories_by_split": unknown_by_split,
            "training_category_cardinality": {entry["field"]: len(entry["value_to_id"]) for entry in processor["categorical"]},
            "age_missing_by_split": {split: sum(r["age"] is None for i, r in enumerate(rows) if membership[i] == split)
                                     for split in support.SPLITS},
            "private_artifacts": private_files, "input_identities_rechecked": True,
            "training_performed": False, "model_inference_performed": False, "test_metrics_examined": False,
            "test_labels_used_for_grouped_stratification_only": True,
            "limitations": ["Exact normalized body grouping does not detect near duplicates or paraphrases",
                            "No timestamps; product-grouped classification is not a temporal evaluation",
                            "Split metadata are not model performance or methodological novelty evidence"]}
        need(input_inventory(report_path, snapshot) == original, "Original inputs changed during preparation")
        verify_package()
        write_json(out / "split_summary.json", summary)
        completion = {"status": "INDEPENDENT_GROUPED_SPLIT_PREPARED_NO_MODELS",
            "run_protocol_sha256": sha(out / "run_protocol.json"),
            "split_summary_sha256": sha(out / "split_summary.json"), "private_artifacts": private_files,
            "source_unchanged": True, "inputs_unchanged": True,
            "training_performed": False, "model_inference_performed": False, "test_metrics_examined": False}
        write_json(out / "completion.json", completion)
        export_path = export_review(out, HERE, source_manifest)
        print("INDEPENDENT_GROUPED_SPLIT_PREPARED_NO_MODELS", flush=True)
        for split in support.SPLITS:
            print("{} rows={} classes={} components={}".format(split, summaries[split]["rows"],
                  summaries[split]["class_support"], summaries[split]["components"]), flush=True)
        print("EXPORT_ZIP=" + str(export_path), flush=True)
        print("ZIP_SHA256=" + sha(export_path), flush=True)
        return 0
    except Exception as exc:
        if not (out / "failure.json").exists():
            write_json(out / "failure.json", {"status": "STOPPED", "error_type": type(exc).__name__,
                       "message": str(exc), "training_performed": False, "test_metrics_examined": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        return run(args)
    except Exception as exc:
        print("STOPPED: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        print("Preserve the new output if created; existing inputs were not written.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
