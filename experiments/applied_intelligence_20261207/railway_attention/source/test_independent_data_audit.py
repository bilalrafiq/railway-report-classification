"""Pure synthetic audit tests. No external download, scores, or training."""
import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_independent_audit_test", HERE / "railway_independent_data_audit_20261206.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def row(index, product, text, label="1", title="", age="30"):
    return {"": str(index), "Clothing ID": str(product), "Age": age, "Title": title, "Review Text": text,
        "Rating": "5", "Recommended IND": label, "Positive Feedback Count": "2",
        "Division Name": "General", "Department Name": "Tops", "Class Name": "Shirts"}


class AuditTests(unittest.TestCase):
    def test_normalization_uses_nfkc_casefold_whitespace(self):
        self.assertEqual(audit.normalized_text("  ＬＯＶＥ\nThis\tTop "), "love this top")

    def test_transitive_product_and_duplicate_groups(self):
        rows = [row(0, 10, "A"), row(1, 10, "B"), row(2, 20, " b "), row(3, 20, "C"), row(4, 30, "D", "0")]
        result = audit.audit_rows(rows)
        groups = result["candidate_product_and_duplicate_components"]
        self.assertEqual(groups["components"], 2)
        self.assertEqual(groups["largest_component_rows"], 4)
        self.assertEqual(result["exact_normalized_combined_text"]["duplicate_groups"], 1)
        self.assertFalse(result["splits_created"])

    def test_empty_text_does_not_join_products_or_become_candidate(self):
        rows = [row(0, 10, " "), row(1, 20, "", title=""), row(2, 30, "valid", "0")]
        result = audit.audit_rows(rows)
        self.assertEqual(result["candidate_nonblank_text_rows"], 1)
        self.assertEqual(result["missing"]["both_text_fields"], 2)
        self.assertEqual(result["candidate_product_and_duplicate_components"]["components"], 1)

    def test_conflicting_duplicate_labels_are_counted_without_resolving(self):
        result = audit.audit_rows([row(0, 1, "same", "0"), row(1, 2, "SAME", "1")])
        self.assertEqual(result["exact_normalized_combined_text"]["conflicting_label_groups"], 1)
        self.assertEqual(result["candidate_nonblank_text_rows"], 2)

    def test_missing_product_ids_do_not_join(self):
        result = audit.audit_rows([row(0, "", "A", "0"), row(1, "", "B", "1")])
        self.assertEqual(result["candidate_product_and_duplicate_components"]["components"], 2)

    def test_same_body_different_title_joins_only_body_candidate(self):
        result = audit.audit_rows([row(0, 10, "same body", "0", title="First title"),
                                   row(1, 20, " SAME BODY ", "1", title="Another title")])
        self.assertEqual(result["candidate_product_and_duplicate_components"]["components"], 2)
        self.assertEqual(result["candidate_product_and_body_components"]["components"], 1)
        self.assertEqual(result["exact_normalized_review_body"]["conflicting_label_groups"], 1)
        self.assertEqual(result["exact_normalized_review_body"]["body_duplicate_groups_with_different_titles"], 1)

    def test_generic_short_body_can_create_giant_component_and_blocks_candidate(self):
        rows = [row(i, i//2, "Love it", str(i%2), title="Unique title "+str(i)) for i in range(10)]
        result = audit.audit_rows(rows)
        combined = result["candidate_product_and_duplicate_components"]
        body = result["candidate_product_and_body_components"]
        self.assertEqual(combined["components"], 5)
        self.assertFalse(combined["giant_component_above_70_percent"])
        self.assertEqual(body["largest_component_fraction"], 1.0)
        self.assertTrue(body["unsplit_components_block_70_15_15_candidate_by_size"])
        self.assertIn("BLOCKED", body["feasibility_status"])
        self.assertTrue(body["no_allocation_or_split_has_been_created"])

    def test_labels_must_be_exact_binary(self):
        for label in ("", "2", "0.0", None):
            with self.assertRaises(ValueError):
                audit.audit_rows([row(0, 1, "Text", label)])

    def test_numeric_missing_invalid_and_range_counts(self):
        rows = [row(0, 1, "A", age=""), row(1, 2, "B", age="nan"), row(2, 3, "C", age="121"),
                row(3, 4, "D", age="30.5"), row(4, 5, "E", age="18")]
        result = audit.audit_rows(rows)["age"]
        self.assertEqual((result["missing_count"], result["invalid_or_outside_1_120_count"], result["valid_nonmissing_count"]), (1, 3, 1))

    def test_schema_error_rejected(self):
        bad = row(0, 1, "A"); del bad["Rating"]
        with self.assertRaises(ValueError):
            audit.audit_rows([bad])

    def test_snapshot_pin_rejects_wrong_bytes_even_same_size(self):
        with tempfile.TemporaryDirectory() as temporary:
            p = Path(temporary) / "data.csv"; p.write_bytes(b"abc")
            expected = hashlib.sha1(b"blob 3\0abc").hexdigest()
            self.assertEqual(audit.verify_snapshot(p, 3, expected)["sha256"], hashlib.sha256(b"abc").hexdigest())
            p.write_bytes(b"abd")
            with self.assertRaises(ValueError):
                audit.verify_snapshot(p, 3, expected)

    def test_report_does_not_include_raw_text_or_make_splits(self):
        result = audit.audit_rows([row(0, 1, "sensitive synthetic narrative", "0")])
        self.assertNotIn("sensitive synthetic narrative", repr(result))
        self.assertFalse(result["training_performed"])
        self.assertFalse(result["test_metrics_examined"])
        self.assertEqual(result["task"]["proposed_numeric_fields"], ["Age"])
        self.assertIn("Rating", result["task"]["excluded_predictor_fields"])

    def test_local_copy_rejects_unpinned_source_without_modifying_original(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.csv"; source.write_bytes(b"not the pinned source")
            destination = Path(temporary) / "new.csv"
            with self.assertRaises(ValueError):
                audit.acquire(destination, source)
            self.assertEqual(source.read_bytes(), b"not the pinned source")

    def test_synthetic_full_audit_exports_metadata_only_and_refuses_existing_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root / "source.csv"
            with source.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=audit.FIELDS); writer.writeheader()
                writer.writerows([row(0, 10, "synthetic private A", "0"), row(1, 20, "synthetic private B", "1")])
            data = source.read_bytes()
            expected = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            out = root / "results" / "independent_data_audit_ai_fixture"
            original_verify = audit.verify_snapshot
            with patch.object(audit, "EXPECTED_ROWS", 2), patch.object(audit, "verify_snapshot",
                    side_effect=lambda path: original_verify(path, len(data), expected)):
                self.assertEqual(audit.run(SimpleNamespace(out=out, csv=source)), 0)
            reports = list(out.parent.glob("*_review_*.zip")); self.assertEqual(len(reports), 1)
            with zipfile.ZipFile(reports[0]) as archive:
                self.assertIsNone(archive.testzip())
                self.assertFalse(any(name.endswith(".csv") for name in archive.namelist()))
                report = json.loads(archive.read("independent_data_audit.json"))
                self.assertFalse(report["splits_created"])
                self.assertEqual(report["status"], "DEVELOPMENT_DATASET_NOT_YET_TRAINED")
                self.assertNotIn("synthetic private A", json.dumps(report))
            self.assertEqual(source.read_bytes(), data)
            with self.assertRaises(FileExistsError):
                audit.run(SimpleNamespace(out=out, csv=source))


if __name__ == "__main__":
    unittest.main(verbosity=2)
