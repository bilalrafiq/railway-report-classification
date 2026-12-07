#!/usr/bin/env python3
"""Synthetic structural tests. No actual clothing CSV, training or performance scores."""
from argparse import Namespace
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


support = load(HERE / "split_support.py", "_test_split_support")
auditor = load(HERE / "dependencies/railway_independent_data_audit_20261206.py", "_test_auditor")
driver = load(HERE / "railway_prepare_independent_split_20261207.py", "_test_split_driver")


def raw(index, product=None, title="Title", body=None, age="30", label=None, categories=None):
    return {"": str(index), "Clothing ID": str(index if product is None else product), "Age": age,
            "Title": title, "Review Text": "Body " + str(index) if body is None else body,
            "Rating": "5", "Recommended IND": str(index % 2 if label is None else label),
            "Positive Feedback Count": "999", "Division Name": (categories or ("General", "Tops", "Blouses"))[0],
            "Department Name": (categories or ("General", "Tops", "Blouses"))[1],
            "Class Name": (categories or ("General", "Tops", "Blouses"))[2]}


def assignments_by_source(rows, groups, assignments):
    return {rows[i]["source_index"]: assignments[group["group_id"]]
            for group in groups for i in group["members"]}


class GroupingTests(unittest.TestCase):
    def test_transitive_product_and_changed_title_body_edges(self):
        data = [raw(0, "A", "One", "Shared BODY"), raw(1, "B", "Different title", " shared body "),
                raw(2, "B", "Third", "Other body"), raw(3, "C", "Fourth", "Other body"),
                raw(4, "D", "Separate", "Unique")]
        rows = support.prepare_rows(data, auditor)
        groups = support.build_components(rows)
        self.assertEqual(sorted(g["rows"] for g in groups), [1, 4])
        merged = next(g for g in groups if g["rows"] == 4)
        self.assertEqual(merged["class_support"], [2, 2])

    def test_blank_bodies_do_not_link_title_only_products(self):
        rows = support.prepare_rows([raw(0, "A", "Same title", ""), raw(1, "B", "Same title", ""),
                                     raw(2, "A", "Other title", "")], auditor)
        self.assertEqual(sorted(g["rows"] for g in support.build_components(rows)), [1, 2])

    def test_nfkc_casefold_whitespace_normalization(self):
        rows = support.prepare_rows([raw(0, "A", body="Ａ  Case\nBody"),
                                     raw(1, "B", body="a case body")], auditor)
        self.assertEqual(len(support.build_components(rows)), 1)
        self.assertEqual(rows[0]["body"], "A Case Body")

    def test_blank_title_body_exclusion_and_schema_guards(self):
        rows = support.prepare_rows([raw(0, title=" \t", body="\n"), raw(1, title="Title", body="")], auditor)
        self.assertEqual([r["source_index"] for r in rows], ["1"])
        broken = raw(0)
        del broken["Age"]
        with self.assertRaisesRegex(ValueError, "CSV fields"):
            support.prepare_rows([broken], auditor)
        with self.assertRaisesRegex(ValueError, "unique"):
            support.prepare_rows([raw(0), raw(0)], auditor)

    def test_group_identity_ignores_input_order(self):
        data = [raw(i, product=str(i // 3)) for i in range(120)]
        first = support.prepare_rows(data, auditor)
        second = support.prepare_rows(list(reversed(data)), auditor)
        a, b = support.build_components(first), support.build_components(second)
        self.assertEqual(sorted(g["group_id"] for g in a), sorted(g["group_id"] for g in b))
        self.assertEqual(assignments_by_source(first, a, support.allocate_components(a)),
                         assignments_by_source(second, b, support.allocate_components(b)))


class AllocationTests(unittest.TestCase):
    def test_deterministic_balanced_allocation_and_complete_disjoint_membership(self):
        data = [raw(i, product=str(i // 3)) for i in range(600)]
        first = support.prepare_split(data, auditor)
        rows, groups, membership, group_map, summary, processor = first
        self.assertEqual(len(rows), len(membership))
        self.assertEqual(set(membership.values()), set(support.SPLITS))
        self.assertEqual(processor["fit_rows"], summary["train"]["rows"])
        assignments = support.allocate_components(groups)
        reversed_groups = list(reversed(groups))
        self.assertEqual(assignments, support.allocate_components(reversed_groups))
        for split, fraction in zip(support.SPLITS, support.FRACTIONS):
            self.assertLessEqual(abs(summary[split]["row_fraction"] - fraction), 0.03)
        self.assertEqual(len(group_map), 600)

    def test_realistic_1174_components_22642_rows_and_4101_negative_labels(self):
        sizes = [987, 778, 735, 570, 561, 512, 471, 437, 414, 348] + [1] * 1164
        left = 22642 - sum(sizes)
        j = 10
        while left:
            sizes[j] += 1
            left -= 1
            j = 10 + ((j - 9) % 1164)
        negatives = [int(size * 4101 / 22642) for size in sizes]
        left = 4101 - sum(negatives)
        for j in range(left):
            negatives[10 + j] += 1
        groups = [{"group_id": hashlib.sha256(str(i).encode("ascii")).hexdigest(),
                   "rows": size, "class_support": [negative, size - negative]}
                  for i, (size, negative) in enumerate(zip(sizes, negatives))]
        assignments = support.allocate_components(groups)
        for split, fraction in zip(support.SPLITS, support.FRACTIONS):
            subset = [g for g in groups if assignments[g["group_id"]] == split]
            self.assertLessEqual(abs(sum(g["rows"] for g in subset) / 22642 - fraction), 0.03)
            for k, total in ((0, 4101), (1, 18541)):
                self.assertLessEqual(abs(sum(g["class_support"][k] for g in subset) / total - fraction), 0.03)

    def test_structural_failures_stop_instead_of_retrying(self):
        data = [raw(i, product="one giant product") for i in range(120)]
        with self.assertRaises(ValueError):
            support.prepare_split(data, auditor)
        groups = [{"group_id": "a", "rows": 10, "class_support": [0, 10]}]
        with self.assertRaisesRegex(ValueError, "Both target"):
            support.allocate_components(groups)

    def test_validator_rejects_cross_split_product_leakage(self):
        rows = support.prepare_rows([raw(i, product="shared") for i in range(120)], auditor)
        # Deliberately corrupt grouping into singleton components.
        groups = [{"group_id": str(i), "members": [i], "rows": 1,
                   "class_support": [int(i % 2 == 0), int(i % 2 == 1)]} for i in range(120)]
        assignments = support.allocate_components(groups)
        with self.assertRaisesRegex(ValueError, "overlap"):
            support.validate_allocation(rows, groups, assignments)


class ProcessorTests(unittest.TestCase):
    def test_training_only_imputation_scaling_vocabulary_and_unknown_missing(self):
        training = support.prepare_rows([raw(0, age="20", categories=("B", "Tops", "A")),
                                         raw(1, age="40", categories=("A", "Tops", "B")),
                                         raw(2, age="", categories=("", "Tops", "A"))], auditor)
        processor = support.fit_processor(training)
        before = support.canonical(processor)
        heldout = support.prepare_rows([raw(3, age="99", categories=("UNSEEN", "", "Z"))], auditor)[0]
        result = support.transformed(heldout, processor)
        self.assertEqual(processor["numeric"]["imputation_median"], 30.0)
        self.assertEqual(processor["numeric"]["mean_after_imputation"], 30.0)
        self.assertEqual(result["categorical"], [0, 1, 0])
        self.assertGreater(result["numeric"][0], 8)
        self.assertEqual(before, support.canonical(processor))
        self.assertEqual(processor["categorical"][0]["value_to_id"], {"A": 2, "B": 3})

    def test_zero_variance_age_and_no_outcome_proxies_or_identifiers_in_predictors(self):
        rows = support.prepare_rows([raw(i, age="42") for i in range(10)], auditor)
        processor = support.fit_processor(rows)
        record = support.transformed(rows[0], processor)
        self.assertEqual(processor["numeric"]["scale_divisor"], 1.0)
        self.assertEqual(record["numeric"], [0.0])
        self.assertEqual(set(record), {"text", "numeric", "categorical", "label"})
        self.assertEqual(record["text"], "Title\nBody 0")
        changed = copy.deepcopy(rows[0])
        changed.update(product="different product", source_index="9999", source_ordinal=1234, body_key="changed only metadata")
        self.assertEqual(record, support.transformed(changed, processor))


class IdentityAndExportTests(unittest.TestCase):
    def test_safe_paths_and_wrong_audit_or_csv_rejected_read_only(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            bad = root / "independent_data_audit.json"
            bad.write_text("{}")
            before = bad.read_bytes()
            with self.assertRaisesRegex(ValueError, "report differs"):
                driver.verify_input(root, enforce_environment=False)
            self.assertEqual(bad.read_bytes(), before)
            shutil.copyfile(HERE / "ACCEPTED_DATA_AUDIT.json", bad)
            private = root / "private_inputs"
            private.mkdir()
            csv_path = private / "womens_clothing_reviews.csv"
            csv_path.write_bytes(b"wrong CSV")
            original = csv_path.read_bytes()
            with self.assertRaisesRegex(ValueError, "dataset bytes differ"):
                driver.verify_input(root, enforce_environment=False)
            self.assertEqual(csv_path.read_bytes(), original)
            with self.assertRaises(ValueError):
                driver.safe_file(root, "../outside")
            link = root / "linked"
            link.symlink_to(bad)
            with self.assertRaisesRegex(ValueError, "Symlink"):
                driver.safe_file(root, "linked")

    def test_source_manifest_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for relative in ["split_support.py", "railway_prepare_independent_split_20261207.py", "SPLIT_PROTOCOL.json",
                             "ACCEPTED_DATA_AUDIT.json", "dependencies/railway_independent_data_audit_20261206.py"]:
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(HERE / relative, target)
            entries = {p.relative_to(root).as_posix(): {"sha256": driver.sha(p), "size_bytes": p.stat().st_size}
                       for p in root.rglob("*") if p.is_file()}
            driver.write_json(root / "SOURCE_MANIFEST.json", {"format_version": 1,
                              "self_excluded": "SOURCE_MANIFEST.json", "files": entries})
            driver.verify_package(root)
            (root / "split_support.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "source identity mismatch"):
                driver.verify_package(root)

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            results = root / "results"
            results.mkdir()
            out = results / "independent_split_ai_existing"
            out.mkdir()
            sentinel = out / "preserve.txt"
            sentinel.write_text("keep this")
            audit = root / "audit"
            audit.mkdir()
            report_path, snapshot = audit / "report.json", audit / "snapshot.csv"
            report_path.write_text("{}")
            snapshot.write_bytes(b"existing")
            with patch.object(driver, "verify_package", return_value=({}, {})), \
                 patch.object(driver, "verify_input", return_value=({}, report_path, snapshot)):
                with self.assertRaisesRegex(ValueError, "new independent_split"):
                    driver.run(Namespace(audit=audit, out=out))
            self.assertEqual(sentinel.read_text(), "keep this")
            self.assertEqual(set(p.name for p in out.iterdir()), {"preserve.txt"})
            self.assertEqual(snapshot.read_bytes(), b"existing")

    def test_metadata_export_excludes_private_text_rows_ids_and_vocabularies(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            package = root / "package"
            package.mkdir()
            (package / "safe_source.py").write_text("# synthetic source\n")
            source_files = {"safe_source.py": {"sha256": driver.sha(package / "safe_source.py"),
                                               "size_bytes": (package / "safe_source.py").stat().st_size}}
            source_manifest = {"format_version": 1, "self_excluded": "SOURCE_MANIFEST.json", "files": source_files}
            driver.write_json(package / "SOURCE_MANIFEST.json", source_manifest)
            out = root / "independent_split_ai_synthetic"
            out.mkdir()
            private = out / "private_data"
            private.mkdir()
            (private / "test.jsonl").write_text('{"text":"SYNTHETIC_PRIVATE_SENTINEL","example_id":"999"}\n')
            (private / "processor.json").write_text('{"category":"SYNTHETIC_PRIVATE_VOCAB"}')
            for filename in ("split_summary.json", "run_protocol.json", "completion.json"):
                driver.write_json(out / filename, {"synthetic": True, "private_artifact_hash": "abc"})
            archive_path = driver.export_review(out, package, source_manifest)
            with zipfile.ZipFile(archive_path) as archive:
                self.assertEqual(archive.testzip(), None)
                self.assertFalse(any(n.endswith((".csv", ".jsonl")) or "private_data" in n for n in archive.namelist()))
                combined = b"".join(archive.read(n) for n in archive.namelist())
                self.assertNotIn(b"SYNTHETIC_PRIVATE_SENTINEL", combined)
                self.assertNotIn(b"SYNTHETIC_PRIVATE_VOCAB", combined)


if __name__ == "__main__":
    unittest.main(verbosity=2)
