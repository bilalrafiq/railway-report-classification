#!/usr/bin/env python3
"""Pure receipt-guard tests using synthetic metadata, never Torch or model weights.

The tiny checkpoint fixture is an arbitrary byte string used solely to test
SHA-256 verification. It is never deserialized. These tests do not execute or
validate the server-only tensor, optimizer or CUDA diagnostic implementations.
"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_independent_training_checks_under_test", HERE / "training_checks.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)
PROTOCOL_SHA = "a" * 64


class RuntimeReceiptGuards(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        folder = self.root / "resume_self_test"
        folder.mkdir()
        self.checkpoint = folder / "tinyboundary.pt"
        self.checkpoint.write_bytes(b"synthetic-byte-hash-fixture; not serialized weights")
        self.resume = {
            "status": checks.RESUME_STATUS, "run_protocol_sha256": PROTOCOL_SHA,
            "passed": True, "checks": {key: True for key in checks.RESUME_CHECKS},
            "checkpoint": {"path": "resume_self_test/tinyboundary.pt",
                           "sha256": hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()},
            "output_classes": 2, "private_loader_generators": 2,
            "global_rng_preserved": True, "actual_dataset_used": False,
            "model_performance_scoring": False,
        }
        row = {
            "updates_completed": 15, "all_updates_finite": True, "weights_discarded": True,
            "optimizer_parameters": 100, "parameters_with_gradient": 100,
            "optimizer_names_without_gradient": [], "gradient_presence_includes_zero_gradients": True,
            "optimizer_state_parameter_tensors": 2, "measured_seconds": 1.,
            "seconds_per_measured_update": .1, "peak_allocated_bytes": 100,
            "peak_reserved_bytes": 110, "shared_parameters_sha256": "b" * 64,
            "full_fresh_binary_base_state_sha256": "c" * 64,
            "full_fresh_legacy_model_state_sha256": "d" * 64,
        }
        self.resource = {
            "status": checks.RESOURCE_STATUS, "run_protocol_sha256": PROTOCOL_SHA,
            "passed": True, "checks": {key: True for key in checks.RESOURCE_CHECKS},
            "seed": 65, "batch_size": 8, "maximum_tokens": 256,
            "warmup_updates_per_condition": 5, "measured_updates_per_condition": 10,
            "global_rng_preserved": True, "temporary_weights_discarded": True,
            "validation_scored": False, "test_scored": False,
            "train_batch_source": "first_eight_accepted_training_records",
            "conditions": {mode: dict(copy.deepcopy(row), mode=mode) for mode in checks.MODES},
            "common_initialization_matches_all_six": True,
        }
        self.write_receipts()

    def write_receipts(self):
        (self.root / "resume_self_test/result.json").write_text(json.dumps(self.resume), encoding="utf-8")
        (self.root / "resource_check.json").write_text(json.dumps(self.resource), encoding="utf-8")

    def test_complete_receipts_and_checkpoint_byte_hash_pass(self):
        result = checks.verify_checks(self.root, PROTOCOL_SHA)
        self.assertEqual(set(result), {"resume_self_test", "resource_check"})
        for reference in result.values():
            path = self.root / reference["path"]
            self.assertEqual(reference["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_incomplete_conditions_or_private_loader_checks_rejected(self):
        bad = copy.deepcopy(self.resource)
        del bad["conditions"]["scalar"]
        with self.assertRaises(ValueError):
            checks._check_resource_receipt(bad, PROTOCOL_SHA)
        bad_resume = copy.deepcopy(self.resume)
        del bad_resume["checks"]["validation_generator_state"]
        with self.assertRaises(ValueError):
            checks._check_resume_receipt(bad_resume, PROTOCOL_SHA)
        bad_resume = copy.deepcopy(self.resume)
        bad_resume["private_loader_generators"] = 1
        with self.assertRaises(ValueError):
            checks._check_resume_receipt(bad_resume, PROTOCOL_SHA)

    def test_wrong_fixed_counts_protocol_hash_or_checkpoint_paths_rejected(self):
        for field, value in [("seed", 66), ("batch_size", 7), ("maximum_tokens", 128),
                             ("warmup_updates_per_condition", 4), ("measured_updates_per_condition", 11),
                             ("run_protocol_sha256", "e" * 64)]:
            with self.subTest(field=field):
                bad = copy.deepcopy(self.resource)
                bad[field] = value
                with self.assertRaises(ValueError):
                    checks._check_resource_receipt(bad, PROTOCOL_SHA)
        bad = copy.deepcopy(self.resource)
        bad["conditions"]["text"]["updates_completed"] = 14
        with self.assertRaises(ValueError):
            checks._check_resource_receipt(bad, PROTOCOL_SHA)
        for path in ["../tinyboundary.pt", "/tmp/tinyboundary.pt", "other/tinyboundary.pt",
                     "resume_self_test/not_a_checkpoint.json", "resume_self_test\\tinyboundary.pt"]:
            with self.subTest(checkpoint_path=path):
                bad_resume = copy.deepcopy(self.resume)
                bad_resume["checkpoint"]["path"] = path
                with self.assertRaises(ValueError):
                    checks._check_resume_receipt(bad_resume, PROTOCOL_SHA)
        bad_resume = copy.deepcopy(self.resume)
        bad_resume["checkpoint"]["sha256"] = "invalid"
        with self.assertRaises(ValueError):
            checks._check_resume_receipt(bad_resume, PROTOCOL_SHA)

    def test_caller_rng_restoration_receipt_is_required(self):
        bad = copy.deepcopy(self.resource)
        bad["global_rng_preserved"] = False
        with self.assertRaises(ValueError):
            checks._check_resource_receipt(bad, PROTOCOL_SHA)
        bad_resume = copy.deepcopy(self.resume)
        bad_resume["global_rng_preserved"] = False
        with self.assertRaises(ValueError):
            checks._check_resume_receipt(bad_resume, PROTOCOL_SHA)

    def test_missing_active_parameter_gradients_rejected(self):
        bad = copy.deepcopy(self.resource)
        bad["conditions"]["text"]["parameters_with_gradient"] = 99
        with self.assertRaises(ValueError):
            checks._check_resource_receipt(bad, PROTOCOL_SHA)
        bad = copy.deepcopy(self.resource)
        bad["conditions"]["concat"]["optimizer_names_without_gradient"] = ["synthetic.weight"]
        with self.assertRaises(ValueError):
            checks._check_resource_receipt(bad, PROTOCOL_SHA)

    def test_different_common_or_binary_initializer_rejected(self):
        for field in ["shared_parameters_sha256", "full_fresh_binary_base_state_sha256",
                      "full_fresh_legacy_model_state_sha256"]:
            with self.subTest(field=field):
                bad = copy.deepcopy(self.resource)
                bad["conditions"]["concat"][field] = "e" * 64
                with self.assertRaises(ValueError):
                    checks._check_resource_receipt(bad, PROTOCOL_SHA)

    def test_failed_status_and_incomplete_pass_flags_rejected(self):
        for original, validator in [(self.resource, checks._check_resource_receipt),
                                    (self.resume, checks._check_resume_receipt)]:
            for field, value in [("status", "STOPPED"), ("passed", False), ("passed", "true")]:
                with self.subTest(kind=original["status"], field=field):
                    bad = copy.deepcopy(original)
                    bad[field] = value
                    with self.assertRaises(ValueError):
                        validator(bad, PROTOCOL_SHA)
            bad = copy.deepcopy(original)
            bad["checks"][next(iter(bad["checks"]))] = False
            with self.assertRaises(ValueError):
                validator(bad, PROTOCOL_SHA)
            bad = copy.deepcopy(original)
            bad["checks"] = {}
            with self.assertRaises(ValueError):
                validator(bad, PROTOCOL_SHA)

    def test_nonfinite_or_inconsistent_timing_rejected(self):
        for field, value in [("measured_seconds", float("nan")), ("measured_seconds", float("inf")),
                             ("measured_seconds", 0.), ("seconds_per_measured_update", .2)]:
            with self.subTest(field=field, value=value):
                bad = copy.deepcopy(self.resource)
                bad["conditions"]["gated"][field] = value
                with self.assertRaises(ValueError):
                    checks._check_resource_receipt(bad, PROTOCOL_SHA)

    def test_tampered_tiny_checkpoint_bytes_rejected(self):
        self.checkpoint.write_bytes(b"changed synthetic fixture")
        with self.assertRaisesRegex(ValueError, "checkpoint bytes differ"):
            checks.verify_checks(self.root, PROTOCOL_SHA)

    def test_metadata_only_review_can_explicitly_omit_checkpoint_bytes(self):
        self.checkpoint.unlink()
        with self.assertRaises(ValueError):
            checks.verify_checks(self.root, PROTOCOL_SHA)
        result = checks.verify_checks(self.root, PROTOCOL_SHA, check_checkpoint_bytes=False)
        self.assertEqual(set(result), {"resume_self_test", "resource_check"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
