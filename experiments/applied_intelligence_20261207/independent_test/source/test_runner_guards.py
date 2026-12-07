"""Synthetic inference-stage transaction and exposure guards; no Torch/test data."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, HERE / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load("_test_frozen_runner", "railway_evaluate_independent_20261207.py")
records = load("_test_frozen_records", "test_records.py")
io = load("_test_frozen_io", "training_dependency/dependencies/pilot_support.py")


class FrozenDesignTests(unittest.TestCase):
    def test_frozen_analysis_and_all_model_counts_cannot_change(self):
        original = runner.read(HERE / "TEST_EVALUATION_PROTOCOL.json")
        training = runner.read(HERE / "accepted_training/run_protocol.json")
        runner.validate_design(original, training)
        for field, changed in (("test_connected_components", 175), ("neural_checkpoints", 1),
                               ("changed_classes_allowed", 1), ("batch_size", 16)):
            bad = copy.deepcopy(original); bad[field] = changed
            with self.assertRaises(ValueError):
                runner.validate_design(bad, training)
        for field, changed in (("bootstrap_replicates", 100), ("bootstrap_seed", 1),
                               ("percentile_quantiles", [.025, .975])):
            bad = copy.deepcopy(original); bad["analysis"][field] = changed
            with self.assertRaises(ValueError):
                runner.validate_design(bad, training)

    def test_changed_training_frozen_plan_is_rejected(self):
        design = runner.read(HERE / "TEST_EVALUATION_PROTOCOL.json")
        training = runner.read(HERE / "accepted_training/run_protocol.json")
        training["design"]["planned_later_evaluation"]["primary_metric"] = "accuracy"
        with self.assertRaisesRegex(ValueError, "plan frozen before training"):
            runner.validate_design(design, training)


class ExposureRegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.out = self.root / "independent_test_ai_original"
        self.out.mkdir()
        io.atomic_json(self.out / "run_protocol.json", {"synthetic": True})
        self.protocol_sha = records.sha(self.out / "run_protocol.json")
        self.registry = self.root / ("independent_clothing_holdout_" + runner.TEST_SHA + ".json")

    def tearDown(self):
        self.temp.cleanup()

    def registry_record(self):
        return {"status": "FROZEN_TEST_EXPOSURE_REGISTERED", "format_version": 1,
            "test_artifact_sha256": runner.TEST_SHA,
            "training_protocol_sha256": runner.TRAINING_PROTOCOL_SHA,
            "evaluation_protocol_sha256": self.protocol_sha, "output_folder": str(self.out),
            "started_at_utc": "2026-01-01T00:00:00+00:00"}

    def barrier(self, omit=None):
        done = {"status": "ALL_THIRTY_PRETEST_VALIDATION_REPLAYS_PASSED",
            "run_protocol_sha256": self.protocol_sha, "replays_completed": 30,
            "baseline_replays_completed": 2,
            "receipts": {key: {"synthetic": True} for key in runner.NEURAL_KEYS},
            "baseline_receipts": {key: {"synthetic": True} for key in runner.BASELINE_KEYS},
            "completed_at_utc": "2000-01-01T00:00:00+00:00"}
        if omit:
            done["baseline_receipts"].pop(omit)
        directory = self.out / "pretest_validation"; directory.mkdir(exist_ok=True)
        io.atomic_json(directory / "completion.json", done)
        return records.ref(self.out, directory / "completion.json")

    def test_exclusive_registry_commit_never_overwrites_existing_bytes(self):
        value = self.registry_record()
        runner.commit_exposure_registry(self.registry, value)
        before = self.registry.read_bytes()
        expected = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()
        self.assertEqual(before, expected)
        with self.assertRaises(FileExistsError):
            runner.commit_exposure_registry(self.registry, dict(value, started_at_utc="changed"))
        self.assertEqual(before, self.registry.read_bytes())
        self.assertFalse(list(self.root.glob(".*.tmp")))

    def test_registry_blocks_new_output_and_changed_protocol(self):
        runner.commit_exposure_registry(self.registry, self.registry_record())
        another = self.root / "independent_test_ai_newtimestamp"
        with self.assertRaisesRegex(ValueError, "Resume the original output"):
            runner.guard_exposure_registry(self.registry, another, self.protocol_sha)
        with self.assertRaisesRegex(ValueError, "different evaluation protocol"):
            runner.guard_exposure_registry(self.registry, self.out, "f" * 64)
        self.assertFalse(another.exists())

    def test_registry_validates_original_committed_protocol_before_pretest_work(self):
        runner.commit_exposure_registry(self.registry, self.registry_record())
        self.assertEqual(runner.guard_exposure_registry(self.registry, self.out), self.registry_record())
        (self.out / "run_protocol.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "protocol is missing or changed"):
            runner.guard_exposure_registry(self.registry, self.out)

    def test_exposure_requires_all_thirty_neural_and_two_cpu_replays(self):
        barrier = self.barrier(omit="baseline/structured_logistic")
        with self.assertRaisesRegex(ValueError, "complete pretest barrier"):
            runner.mark_test_exposure(self.out, self.protocol_sha, barrier, io, records, self.registry)
        self.assertFalse(self.registry.exists())
        self.assertFalse((self.out / "TEST_EXPOSURE.json").exists())

    def test_exposure_commits_registry_and_recovers_missing_mirror_on_resume(self):
        barrier = self.barrier()
        reference = runner.mark_test_exposure(self.out, self.protocol_sha, barrier, io, records, self.registry)
        old_registry = self.registry.read_bytes()
        first = records.read(records.checked_ref(self.out, reference))
        self.assertEqual(first["registry_record"], runner.read(self.registry))
        self.assertEqual(first["registry_sha256"], records.sha(self.registry))
        self.assertEqual(first["first_scoring_started_at_utc"], first["registry_record"]["started_at_utc"])
        (self.out / "TEST_EXPOSURE.json").unlink()
        recovered = runner.mark_test_exposure(self.out, self.protocol_sha, barrier, io, records, self.registry)
        self.assertEqual(first, records.read(records.checked_ref(self.out, recovered)))
        self.assertEqual(old_registry, self.registry.read_bytes())

    def test_exposed_output_with_missing_registry_stops_instead_of_reregistering(self):
        barrier = self.barrier()
        runner.mark_test_exposure(self.out, self.protocol_sha, barrier, io, records, self.registry)
        self.registry.unlink()
        with self.assertRaisesRegex(ValueError, "registry is missing"):
            runner.mark_test_exposure(self.out, self.protocol_sha, barrier, io, records, self.registry)
        self.assertFalse(self.registry.exists())

    def test_predictions_without_registry_stop_before_creating_new_exposure(self):
        barrier = self.barrier()
        (self.out / "test_predictions").mkdir()
        with self.assertRaisesRegex(ValueError, "registry is missing"):
            runner.mark_test_exposure(self.out, self.protocol_sha, barrier, io, records, self.registry)
        self.assertFalse(self.registry.exists())
        self.assertFalse((self.out / "TEST_EXPOSURE.json").exists())

    def test_symlink_and_escape_paths_are_rejected(self):
        with self.assertRaises(ValueError):
            runner.owned_directory(self.out, "../old_training")
        linked = self.out / "linked"; linked.symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlinked"):
            runner.owned_directory(self.out, "linked/child")
        self.registry.symlink_to(self.out / "run_protocol.json")
        with self.assertRaisesRegex(ValueError, "symlinked"):
            runner.guard_exposure_registry(self.registry, self.out)


class BaselineInferenceTests(unittest.TestCase):
    def test_same_frozen_transform_matches_direct_synthetic_predictions_without_refit(self):
        import numpy as np
        from scipy.sparse import csr_matrix, hstack
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import OneHotEncoder
        from unittest.mock import patch
        rows = [{"numeric": [float(i % 5)], "categorical": [i % 3, i % 2, i % 4],
                 "label": i % 2} for i in range(60)]
        encoder = OneHotEncoder(categories=[np.arange(3), np.arange(2), np.arange(4)],
                                handle_unknown="ignore", sparse_output=True)
        matrix = hstack([csr_matrix(np.asarray([row["numeric"] for row in rows])),
            encoder.fit_transform(np.asarray([row["categorical"] for row in rows]))], format="csr")
        model = LogisticRegression(max_iter=2000).fit(matrix, [row["label"] for row in rows])
        expected = model.predict_proba(matrix)
        bundle = {"encoder": encoder, "estimator": model}
        protocol = {"selected_baselines": {"majority": {"class": 1}}}
        with patch.object(model, "fit", side_effect=AssertionError("No refit allowed")), \
             patch.object(encoder, "fit", side_effect=AssertionError("No vocabulary refit allowed")):
            actual = runner.predict_baseline("baseline/structured_logistic", rows, protocol, bundle, np)
            np.testing.assert_array_equal(actual, expected)
            majority = runner.predict_baseline("baseline/majority", rows, protocol, bundle, np)
            np.testing.assert_array_equal(majority, np.tile([0., 1.], (len(rows), 1)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
