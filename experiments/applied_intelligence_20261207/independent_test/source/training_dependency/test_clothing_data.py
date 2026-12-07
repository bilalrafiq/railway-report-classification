"""Synthetic input, collation and fixed-baseline checks; no actual dataset scores."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


data = load(HERE / "clothing_data.py", "_test_clothing_data")
split = load(HERE / "split_preparation/split_support.py", "_test_original_split_data")


def prepared(index, label=None, cats=None):
    return {"text": "Synthetic title\nSynthetic review " + str(index),
            "numeric": [float(index % 7 - 3)], "categorical": list(cats or [2, 2, 2]),
            "label": index % 2 if label is None else label, "example_id": str(index),
            "group_id": hashlib.sha256(str(index // 2).encode()).hexdigest()}


def processor():
    rows = [{"age": 20.0, "categories": ["General", "Tops", "Blouse"]},
            {"age": 40.0, "categories": ["General", "Tops", "Blouse"]}]
    return split.fit_processor(rows)


class InputTests(unittest.TestCase):
    def test_input_hash_map_uses_recheckable_absolute_paths(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            split_dir = root / "split"
            split_dir.mkdir()
            (split_dir / "completion.json").write_bytes(b"completion")
            report, snapshot = root / "audit.json", root / "data.csv"
            report.write_bytes(b"audit")
            snapshot.write_bytes(b"csv")
            inventory = {"completion.json": data._identity(split_dir / "completion.json")}
            result = data.absolute_input_hashes(split_dir, inventory, report, snapshot)
            self.assertEqual(set(result), {str((split_dir / "completion.json").resolve()),
                                           str(report.resolve()), str(snapshot.resolve())})
            self.assertTrue(all(Path(path).is_absolute() and data.sha(path) == digest
                                for path, digest in result.items()))

    def test_rejects_changed_accepted_metadata_before_reading_private_records(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "run_protocol.json").write_text("{}")
            original = (root / "run_protocol.json").read_bytes()
            with self.assertRaisesRegex(ValueError, "metadata differs"):
                data.authenticate_metadata(root, HERE)
            self.assertEqual((root / "run_protocol.json").read_bytes(), original)

    def test_rejects_changed_private_bytes_without_writing_inputs(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for item in data.METADATA_SHA:
                shutil.copyfile(HERE / "accepted_split" / item, root / item)
            private = root / "private_data"
            private.mkdir()
            (private / "processor.json").write_text('{"wrong":true}')
            before = (private / "processor.json").read_bytes()
            with self.assertRaisesRegex(ValueError, "Prepared clothing artifact differs"):
                data.authenticate_metadata(root, HERE)
            self.assertEqual((private / "processor.json").read_bytes(), before)
            self.assertEqual(set(p.name for p in private.iterdir()), {"processor.json"})

    def test_paths_reject_escape_and_symlinks(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "file.json").write_text("{}")
            (root / "link.json").symlink_to(root / "file.json")
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                data.safe_file(root, "../outside")
            with self.assertRaisesRegex(ValueError, "Symlinked"):
                data.safe_file(root, "link.json")

    def test_processor_requires_training_fit_reserved_ids_and_valid_scale(self):
        p = processor()
        data.validate_processor(p, expected_fit_rows=2)
        for mutate in [lambda x: x.update(fit_partition="validation"),
                       lambda x: x["categorical"][0].update(unknown_id=1),
                       lambda x: x["numeric"].update(scale_divisor=0),
                       lambda x: x["categorical"][0]["value_to_id"].update(General=4)]:
            bad = copy.deepcopy(p)
            mutate(bad)
            with self.assertRaises(ValueError):
                data.validate_processor(bad, expected_fit_rows=2)

    def test_records_allow_unknown_and_missing_but_reject_proxies_and_bad_values(self):
        p = processor()
        rows = [prepared(0, cats=[0, 1, 2]), prepared(1)]
        ids, groups = data.validate_model_records(rows, p, 2, (1, 1), 1)
        self.assertEqual(ids, {"0", "1"})
        self.assertEqual(len(groups), 1)
        mutations = [lambda r: r.update(Rating=5), lambda r: r.update(label=True),
                     lambda r: r.update(numeric=[float("nan")]),
                     lambda r: r.update(categorical=[2, 2, 3]),
                     lambda r: r.update(example_id="0"), lambda r: r.update(group_id="bad")]
        for mutate in mutations:
            bad = copy.deepcopy(rows)
            mutate(bad[1])
            with self.assertRaises(ValueError):
                data.validate_model_records(bad, p, 2, (1, 1), 1)

    def test_private_reconstruction_format_matches_saved_preparation_contract(self):
        # This tests serialization with synthetic rows; the accepted CSV is absent.
        driver = load(HERE / "split_preparation/railway_prepare_independent_split_20261207.py", "_test_prep_byte_writer")
        rows = [{"source_index": "1", "source_ordinal": 0, "title": "Title", "body": "Body",
                 "age": 20.0, "categories": ["General", "Tops", "Blouse"], "label": 0},
                {"source_index": "2", "source_ordinal": 1, "title": "Other", "body": "Review",
                 "age": 40.0, "categories": ["General", "Tops", "Blouse"], "label": 1}]
        members = {0: "train", 1: "validation"}
        group_ids = {0: "a" * 64, 1: "b" * 64}
        p = processor()
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            inventory = driver.write_private_outputs(root, rows, members, group_ids, p, split)
            self.assertEqual(set(inventory), set(data.PRIVATE_SHA))
            self.assertEqual((root / "private_data/test.jsonl").read_bytes(), b"")
            expected = split.transformed(rows[0], p)
            expected.update(example_id="1", group_id="a" * 64)
            self.assertEqual((root / "private_data/train.jsonl").read_bytes(), split.canonical(expected))
            manifest = (root / "private_data/split_manifest.csv").read_bytes()
            self.assertTrue(manifest.startswith(b"source_index,source_ordinal,group_id,split,label\r\n"))
            self.assertEqual(inventory["private_data/processor.json"]["sha256"], data.sha(root / "private_data/processor.json"))


class BatchTests(unittest.TestCase):
    def test_collation_sends_only_text_to_tokenizer_and_preserves_metadata_order(self):
        fake_torch = SimpleNamespace(long="long", float32="float32",
            stack=lambda values: list(values), tensor=lambda values, dtype=None: list(values),
            utils=SimpleNamespace(data=SimpleNamespace(Dataset=object)))
        calls = []
        def tokenizer(texts, **kwargs):
            calls.append((texts, kwargs))
            return {"input_ids": [[1, 2], [3, 4]], "attention_mask": [[1, 1], [1, 1]]}
        ctx = SimpleNamespace(torch=fake_torch, tokenizer=tokenizer)
        rows = [prepared(10), prepared(11)]
        dataset = data.make_dataset(ctx, rows)
        batch = data.make_collate(ctx)([dataset[0], dataset[1]])
        self.assertEqual(calls, [([rows[0]["text"], rows[1]["text"]],
            {"padding": True, "truncation": True, "max_length": 256, "return_tensors": "pt"})])
        self.assertEqual(batch[5], ["10", "11"])
        self.assertEqual(batch[6], [rows[0]["group_id"], rows[1]["group_id"]])
        self.assertEqual(batch[4], [0, 1])


class BaselineTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("sklearn") and (HERE / "clothing_records.py").is_file(),
                         "Numerical packages or record module unavailable for synthetic integration check")
    def test_complete_baseline_generation_and_resume_authenticate_without_refitting(self):
        # Dimensions match the fixed study, but all rows and responses are synthetic.
        record_module = load(HERE / "clothing_records.py", "_test_clothing_baseline_records")
        io = load(HERE / "dependencies/pilot_support.py", "_test_clothing_baseline_io")
        train = [prepared(i, label=0 if i < 2871 else 1) for i in range(15850)]
        validation = [prepared(i + 20000, label=0 if i < 615 else 1) for i in range(3396)]
        for i, row in enumerate(validation):
            row["group_id"] = hashlib.sha256(("validation:" + str(i % 175)).encode()).hexdigest()
        for row in train + validation:
            row["numeric"] = [-1.0 if row["label"] == 0 else 1.0]
        ctx = SimpleNamespace(io=io, records=record_module, train_records=train,
                              validation_records=validation, processor=processor())
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            done = data.run_classical_baselines(ctx, out, "a" * 64)
            self.assertEqual(done["status"], "CLASSICAL_BASELINES_COMPLETE")
            self.assertFalse(done["test_evaluated"])
            self.assertEqual(done["majority_class_from_training"], 1)
            self.assertEqual(set(done["results"]), {"majority", "structured_logistic"})
            self.assertTrue((out / done["model_bundle"]["path"]).is_file())
            with patch.object(data, "fit_fixed_logistic", side_effect=AssertionError("Must not refit")):
                repeated = data.run_classical_baselines(ctx, out, "a" * 64)
            self.assertEqual(done, repeated)
            self.assertEqual(len(list((out / "classical_baselines").glob("generation_*"))), 1)
            changed = out / done["results"]["majority"]["predictions"]["path"]
            changed.write_bytes(changed.read_bytes() + b"corrupt")
            with self.assertRaises(Exception):
                data.run_classical_baselines(ctx, out, "a" * 64)

    def test_majority_uses_training_counts_and_lowest_index_tie(self):
        self.assertEqual(data.majority_class([prepared(0), prepared(1)]), 0)
        self.assertEqual(data.majority_class([prepared(0), prepared(1), prepared(3)]), 1)
        with self.assertRaisesRegex(ValueError, "both training classes"):
            data.majority_class([prepared(1), prepared(3)])

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn unavailable for synthetic baseline check")
    def test_fixed_logistic_preserves_training_processor_and_reserved_onehot_columns(self):
        p = processor()
        original = copy.deepcopy(p)
        train = [prepared(i) for i in range(80)]
        for r in train:
            r["numeric"] = [-1.0 if r["label"] == 0 else 1.0]
        heldout = [prepared(100, cats=[0, 1, 2]), prepared(101, cats=[1, 0, 2])]
        bundle, probs, iterations = data.fit_fixed_logistic(train, heldout, p)
        self.assertEqual(p, original)
        self.assertEqual(bundle["classes"], [0, 1])
        self.assertEqual([list(a) for a in bundle["encoder"].categories_], [[0, 1, 2]] * 3)
        self.assertEqual(len(probs), 2)
        self.assertTrue(all(len(row) == 2 and abs(sum(row) - 1) < 1e-12 for row in probs))
        self.assertLess(iterations, 2000)
        encoded = bundle["encoder"].transform([r["categorical"] for r in heldout]).toarray()
        self.assertEqual(encoded[0].tolist(), [1, 0, 0, 0, 1, 0, 0, 0, 1])

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn unavailable for synthetic convergence guard")
    def test_nonconverged_logistic_stops_without_retry(self):
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression
        original_fit = LogisticRegression.fit
        count = []
        def warned_fit(estimator, x, y):
            count.append(1)
            result = original_fit(estimator, x, y)
            warnings.warn("synthetic convergence failure", ConvergenceWarning)
            return result
        with patch.object(LogisticRegression, "fit", warned_fit):
            with self.assertRaisesRegex(ValueError, "did not converge"):
                data.fit_fixed_logistic([prepared(i) for i in range(40)], [prepared(100), prepared(101)], processor())
        self.assertEqual(len(count), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
