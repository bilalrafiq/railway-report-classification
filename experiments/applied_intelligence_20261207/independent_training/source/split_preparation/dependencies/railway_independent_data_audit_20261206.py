#!/usr/bin/env python3
"""Acquire and audit a pinned independent dataset; no splits, models, or scores."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import ssl
import sys
import unicodedata
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import uuid
import zipfile

REPOSITORY = "georgian-io/Multimodal-Toolkit"
COMMIT = "a9df7291491b9fbcfd2c578eab73390a15868f75"
DATA_PATH = "datasets/Womens_Clothing_E-Commerce_Reviews/Womens Clothing E-Commerce Reviews.csv"
SOURCE_URL = ("https://raw.githubusercontent.com/" + REPOSITORY + "/" + COMMIT
    + "/datasets/Womens_Clothing_E-Commerce_Reviews/Womens%20Clothing%20E-Commerce%20Reviews.csv")
EXPECTED_SIZE = 8483448
EXPECTED_GIT_BLOB_SHA1 = "fbc03e5353458fd51f9eae90a2d0eb6ec8d2418f"
MAX_BYTES = 20 * 1024**2
EXPECTED_ROWS = 23486
FIELDS = ["", "Clothing ID", "Age", "Title", "Review Text", "Rating", "Recommended IND",
          "Positive Feedback Count", "Division Name", "Department Name", "Class Name"]
CATEGORICAL = ["Division Name", "Department Name", "Class Name"]


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            value.update(block)
    return value.hexdigest()


def verify_snapshot(path, expected_size=EXPECTED_SIZE, expected_git_sha=EXPECTED_GIT_BLOB_SHA1):
    size = Path(path).stat().st_size
    need(size == expected_size and size <= MAX_BYTES, "Dataset size differs from the pinned source")
    value = hashlib.sha1()
    value.update(b"blob " + str(size).encode("ascii") + b"\0")
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            value.update(block)
    need(value.hexdigest() == expected_git_sha, "Dataset Git blob identity differs from the pinned source")
    return {"size_bytes": size, "git_blob_sha1": value.hexdigest(), "sha256": sha256(path)}


def normalized_text(value):
    return " ".join(unicodedata.normalize("NFKC", value or "").casefold().split())


def row_label(value):
    need(str(value).strip() in ("0", "1"), "Recommended IND must be binary 0/1 without missing labels")
    return int(str(value).strip())


class Components:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        a, b = self.root(a), self.root(b)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def component_summary(row_count, labels, eligible, product_groups, text_groups, rule):
    components = Components(row_count)
    for group in list(text_groups.values()) + list(product_groups.values()):
        for i in group[1:]:
            components.union(group[0], i)
    members = defaultdict(list)
    for i in eligible:
        members[components.root(i)].append(i)
    sizes = sorted((len(group) for group in members.values()), reverse=True)
    class_support = {str(k): sum(any(labels[i] == k for i in group) for group in members.values()) for k in (0, 1)}
    largest_fraction = sizes[0] / len(eligible) if sizes else 0.0
    giant = largest_fraction > .70
    insufficient_class_groups = any(v < 3 for v in class_support.values())
    return {
        "rule": rule, "product_groups": len(product_groups), "components": len(members),
        "largest_component_rows": sizes[0] if sizes else 0, "largest_component_fraction": largest_fraction,
        "ten_largest_component_sizes": sizes[:10], "components_containing_each_class": class_support,
        "components_with_both_labels": sum(len({labels[i] for i in group}) == 2 for group in members.values()),
        "minimum_three_class_supporting_components_for_three_way_split": not insufficient_class_groups,
        "giant_component_above_70_percent": giant,
        "unsplit_components_block_70_15_15_candidate_by_size": giant,
        "both_class_three_way_split_blocked_by_group_support": insufficient_class_groups,
        "feasibility_status": ("BLOCKED_FOR_70_15_15_CANDIDATE_WITH_UNSPLIT_COMPONENTS" if giant else
            "BLOCKED_FOR_THREE_WAY_BOTH_CLASS_CANDIDATE" if insufficient_class_groups else
            "CANDIDATE_COMPONENTS_ONLY; allocation feasibility not established"),
        "no_allocation_or_split_has_been_created": True,
        "candidate_70_15_15_is_feasibility_reference_only_not_frozen_split": True,
    }


def audit_rows(rows):
    """Pure metadata audit. Never returns raw text, row identifiers, or splits."""
    need(bool(rows), "Dataset has no rows")
    need(all(set(row) == set(FIELDS) and None not in row for row in rows), "CSV row fields differ")
    labels = [row_label(row["Recommended IND"]) for row in rows]
    age_missing, age_invalid, ages = 0, 0, []
    rating_missing, feedback_missing, clothing_missing = 0, 0, 0
    titles_missing, narratives_missing, both_blank = 0, 0, 0
    categorical_missing = Counter({name: 0 for name in CATEGORICAL})
    categorical_values = {name: set() for name in CATEGORICAL}
    combined_keys, body_keys, product_keys, eligible = [], [], [], []
    for i, row in enumerate(rows):
        raw_age = (row["Age"] or "").strip()
        if not raw_age:
            age_missing += 1
        else:
            try:
                age = float(raw_age)
                valid = math.isfinite(age) and age.is_integer() and 1 <= age <= 120
            except (ValueError, TypeError):
                valid = False
            if valid:
                ages.append(int(age))
            else:
                age_invalid += 1
        title, narrative = normalized_text(row["Title"]), normalized_text(row["Review Text"])
        titles_missing += int(not title)
        narratives_missing += int(not narrative)
        both_blank += int(not title and not narrative)
        combined_keys.append((title, narrative) if title or narrative else None)
        body_keys.append(narrative if narrative else None)
        if title or narrative:
            eligible.append(i)
        product = (row["Clothing ID"] or "").strip()
        product_keys.append(product if product else None)
        clothing_missing += int(not product)
        rating_missing += int(not (row["Rating"] or "").strip())
        feedback_missing += int(not (row["Positive Feedback Count"] or "").strip())
        for name in CATEGORICAL:
            value = (row[name] or "").strip()
            categorical_missing[name] += int(not value)
            if value:
                categorical_values[name].add(value)
    text_groups = defaultdict(list)
    body_groups = defaultdict(list)
    product_groups = defaultdict(list)
    for i in eligible:
        text_groups[combined_keys[i]].append(i)
        if body_keys[i] is not None:
            body_groups[body_keys[i]].append(i)
        if product_keys[i] is not None:
            product_groups[product_keys[i]].append(i)
    duplicate_groups = [members for members in text_groups.values() if len(members) > 1]
    conflicts = [members for members in duplicate_groups if len({labels[i] for i in members}) > 1]
    body_duplicate_groups = [members for members in body_groups.values() if len(members) > 1]
    body_conflicts = [members for members in body_duplicate_groups if len({labels[i] for i in members}) > 1]
    body_different_titles = [members for members in body_duplicate_groups
                            if len({combined_keys[i][0] for i in members}) > 1]
    eligible_support = {str(k): sum(labels[i] == k for i in eligible) for k in (0, 1)}
    return {
        "raw_rows": len(rows), "raw_column_count_including_source_index": len(FIELDS),
        "schema": FIELDS,
        "raw_label_support": {str(k): labels.count(k) for k in (0, 1)},
        "age": {"valid_nonmissing_count": len(ages), "missing_count": age_missing,
                "invalid_or_outside_1_120_count": age_invalid,
                "minimum_valid": min(ages) if ages else None, "maximum_valid": max(ages) if ages else None},
        "missing": {"title": titles_missing, "review_text": narratives_missing, "both_text_fields": both_blank,
            "clothing_id": clothing_missing, "rating": rating_missing, "positive_feedback_count": feedback_missing,
            "categorical": dict(categorical_missing)},
        "categorical_observed_cardinality": {name: len(values) for name, values in categorical_values.items()},
        "candidate_nonblank_text_rows": len(eligible), "candidate_label_support": eligible_support,
        "exact_normalized_combined_text": {"normalization": "NFKC, casefold, whitespace collapse separately for Title and Review Text",
            "nonblank_unique_keys": len(text_groups), "duplicate_groups": len(duplicate_groups),
            "rows_in_duplicate_groups": sum(len(group) for group in duplicate_groups),
            "conflicting_label_groups": len(conflicts), "rows_in_conflicting_label_groups": sum(len(g) for g in conflicts)},
        "exact_normalized_review_body": {"normalization": "NFKC, casefold, whitespace collapse; nonblank Review Text only",
            "nonblank_unique_keys": len(body_groups), "duplicate_groups": len(body_duplicate_groups),
            "rows_in_duplicate_groups": sum(len(g) for g in body_duplicate_groups),
            "conflicting_label_groups": len(body_conflicts), "rows_in_conflicting_label_groups": sum(len(g) for g in body_conflicts),
            "body_duplicate_groups_with_different_titles": len(body_different_titles),
            "rows_in_body_duplicate_groups_with_different_titles": sum(len(g) for g in body_different_titles)},
        "candidate_product_and_duplicate_components": component_summary(len(rows), labels, eligible, product_groups, text_groups,
            "Union candidate rows sharing nonmissing Clothing ID or identical nonblank normalized (Title, Review Text); take connected components"),
        "candidate_product_and_body_components": component_summary(len(rows), labels, eligible, product_groups, body_groups,
            "Union candidate rows sharing nonmissing Clothing ID or identical nonblank normalized Review Text; title-only rows have product edges only; take connected components"),
        "task": {"target": "Recommended IND", "classes": {"0": "not recommended", "1": "recommended"},
            "proposed_text_fields": ["Title", "Review Text"], "proposed_numeric_fields": ["Age"],
            "proposed_categorical_fields": CATEGORICAL,
            "excluded_predictor_fields": {"Rating": "Concurrent rating/outcome proxy; excluded from recommendation predictors",
                "Positive Feedback Count": "Other customers' post-review response; excluded",
                "Clothing ID": "Product grouping identifier only, excluded from predictors",
                "source_index": "Identity/provenance only, excluded from predictors"},
            "evaluation_role": "Independent product-grouped text-plus-tabular classification candidate; no timestamps, not temporal or railway safety validation",
            "future_processing": "Fit imputation, scaling and category vocabularies on training rows only after a frozen split is recorded in code"},
        "unicode_database_version": unicodedata.unidata_version,
        "splits_created": False, "training_performed": False, "model_inference_performed": False,
        "test_metrics_examined": False,
    }


def acquire(path, local_csv=None):
    """Save only into a new private path; source CSV is never modified."""
    if local_csv is not None:
        need(local_csv.is_file(), "Supplied CSV is missing")
        source = local_csv.open("rb")
    else:
        request = Request(SOURCE_URL, headers={"User-Agent": "RailwayIndependentDataAudit/1.0"})
        source = urlopen(request, timeout=60, context=ssl.create_default_context())
        final = urlparse(source.geturl())
        need(final.scheme == "https" and final.hostname == "raw.githubusercontent.com", "Unexpected dataset redirect")
    with source, path.open("xb") as output:
        total = 0
        while True:
            block = source.read(256*1024)
            if not block:
                break
            total += len(block)
            need(total <= MAX_BYTES, "Dataset download exceeds the 20 MiB cap")
            output.write(block)
    return verify_snapshot(path)


def run(args):
    out = args.out.resolve()
    need(out.name.startswith("independent_data_audit_ai_") and out.parent.name == "results",
         "Use a new independent_data_audit_ai_* directory under a results directory")
    out.mkdir(parents=True, exist_ok=False)
    print("OUTPUT=" + str(out), flush=True)
    try:
        private = out / "private_inputs"
        private.mkdir()
        snapshot = private / "womens_clothing_reviews.csv"
        identity = acquire(snapshot, args.csv.resolve() if args.csv else None)
        csv.field_size_limit(4*1024**2)
        with snapshot.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            need(reader.fieldnames == FIELDS, "Pinned CSV header differs")
            rows = list(reader)
        need(len(rows) == EXPECTED_ROWS, "Pinned source row count differs")
        result = audit_rows(rows)
        result.update({"status": "DEVELOPMENT_DATASET_NOT_YET_TRAINED", "snapshot": dict(identity, path="private_inputs/womens_clothing_reviews.csv"),
            "source": {"repository": REPOSITORY, "commit": COMMIT, "path": DATA_PATH, "download_url": SOURCE_URL,
                "upstream_dataset_url": "https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews",
                "upstream_license_metadata": "CC0: Public Domain, as advertised by the Kaggle uploader; original commercial source is anonymous",
                "mirror_role": "CSV copy distributed in the Gu and Budhkar comparator authors' repository; pinned mirror identity, not a byte comparison against a separately downloaded Kaggle archive",
                "software_license_separate": "The repository's Apache-2.0 software license does not replace dataset terms"},
            "script_sha256": sha256(Path(__file__).resolve()), "python": sys.version,
            "audited_at_utc": datetime.now(timezone.utc).isoformat()})
        report = out / "independent_data_audit.json"
        report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        export = out.parent / (out.name + "_review_" + uuid.uuid4().hex[:12] + ".zip")
        with zipfile.ZipFile(export, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            archive.write(report, "independent_data_audit.json")
            archive.write(Path(__file__).resolve(), "railway_independent_data_audit_20261206.py")
            archive.writestr("EXPORT_SCOPE.json", json.dumps({"raw_narratives_included": False, "dataset_csv_included": False,
                "model_files_included": False, "audit_sha256": sha256(report), "source_sha256": result["script_sha256"],
                "status": "INDEPENDENT_DATA_AUDIT_REVIEW_EXPORTED"}, indent=2) + "\n")
        with zipfile.ZipFile(export) as archive:
            need(archive.testzip() is None, "Review ZIP CRC failed")
        print("DEVELOPMENT_DATASET_NOT_YET_TRAINED", flush=True)
        print("Candidate rows: {}; candidate connected groups: {}; largest group: {}".format(
            result["candidate_nonblank_text_rows"], result["candidate_product_and_duplicate_components"]["components"],
            result["candidate_product_and_duplicate_components"]["largest_component_rows"]), flush=True)
        print("EXPORT_ZIP=" + str(export), flush=True)
        print("ZIP_SHA256=" + sha256(export), flush=True)
        return 0
    except BaseException as exc:
        (out / ("failure_" + uuid.uuid4().hex + ".json")).write_text(json.dumps({"status": "DATA_AUDIT_STOPPED",
            "error_type": type(exc).__name__, "message": str(exc), "training_performed": False,
            "test_metrics_examined": False}, indent=2) + "\n", encoding="utf-8")
        print("STOPPED: {}: {}".format(type(exc).__name__, exc), file=sys.stderr, flush=True)
        print("Preserve this new directory and send the error; existing data were not changed.", file=sys.stderr)
        return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Optional existing exact pinned CSV; otherwise download the pinned public mirror")
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
