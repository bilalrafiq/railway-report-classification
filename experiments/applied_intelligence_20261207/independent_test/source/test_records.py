"""Pure binary prediction and artifact checks for the frozen held-out stage."""
import csv
import hashlib
import json
import math
import numbers
import os
from pathlib import Path, PurePosixPath

MODES = ("text", "concat", "gated", "ungated", "scalar", "published_attention")
SEEDS = (65, 66, 67, 68, 69)
NEURAL_KEYS = tuple("seed_{}/{}".format(seed, mode) for seed in SEEDS for mode in MODES)
BASELINE_KEYS = ("baseline/majority", "baseline/structured_logistic")
MODEL_KEYS = NEURAL_KEYS + BASELINE_KEYS
FIELDS = ("example_id", "group_id", "true", "predicted", "p0", "p1")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def safe_file(root, relative):
    need(isinstance(relative, str), "Invalid artifact path")
    q = PurePosixPath(relative)
    need(q.parts and not q.is_absolute() and ".." not in q.parts and "\\" not in relative,
         "Artifact path escapes its owner")
    path = Path(root)
    for part in q.parts:
        path = path / part
        need(not path.is_symlink(), "Symlinked artifact is not allowed")
    need(path.is_file() and Path(root).resolve() in path.resolve().parents, "Missing artifact: " + relative)
    return path


def ref(root, path):
    path, root = Path(path), Path(root)
    relative = path.relative_to(root).as_posix()
    checked = safe_file(root, relative)
    return {"path": relative, "sha256": sha(checked)}


def checked_ref(root, reference):
    need(isinstance(reference, dict) and set(reference) == {"path", "sha256"}
         and is_sha(reference["sha256"]), "Invalid artifact reference")
    path = safe_file(root, reference["path"])
    need(sha(path) == reference["sha256"], "Artifact hash differs: " + reference["path"])
    return path


def _values(truth, probabilities):
    need(len(truth) == len(probabilities) and len(truth) > 0, "Prediction lengths differ or are empty")
    labels, predicted, converted = [], [], []
    for label, row in zip(truth, probabilities):
        need(isinstance(label, numbers.Integral) and not isinstance(label, bool)
             and label in (0, 1), "Truth must contain integer binary labels")
        need(len(row) == 2, "Expected two probability columns")
        values = [float(v) for v in row]
        need(all(math.isfinite(v) and 0 <= v <= 1 for v in values)
             and abs(sum(values) - 1.0) <= 1e-5, "Invalid binary probabilities")
        labels.append(int(label))
        predicted.append(0 if values[0] >= values[1] else 1)
        converted.append(values)
    return labels, predicted, converted


def metrics(truth, probabilities):
    labels, predicted, unused = _values(truth, probabilities)
    matrix = [[0, 0], [0, 0]]
    for y, p in zip(labels, predicted):
        matrix[y][p] += 1
    classwise = []
    for k in (0, 1):
        support = sum(matrix[k])
        positives = sum(matrix[j][k] for j in (0, 1))
        tp = matrix[k][k]
        classwise.append({"label": k, "support": support,
            "precision": tp / positives if positives else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (support + positives) if support + positives else 0.0})
    return {"macro_f1": sum(item["f1"] for item in classwise) / 2,
            "accuracy": sum(matrix[k][k] for k in (0, 1)) / len(labels),
            "confusion_matrix": matrix, "classwise": classwise}


def check_identities(identities, split="test"):
    need(split in ("test", "validation"), "Unsupported prediction partition")
    need(len(identities) == 3396, "Prediction partition count differs")
    examples, groups = set(), set()
    for identity in identities:
        need(isinstance(identity, (tuple, list)) and len(identity) == 2, "Invalid example/group identity")
        example, group = identity
        need(isinstance(example, str) and example and all(c in "0123456789" for c in example)
             and example not in examples and is_sha(group), "Repeated or invalid example/group identity")
        examples.add(example); groups.add(group)
    need(len(groups) == (176 if split == "test" else 175), "Prediction partition group count differs")


def write_predictions(path, identities, truth, probabilities, split="test"):
    check_identities(identities, split)
    labels, predicted, values = _values(truth, probabilities)
    need(len(labels) == len(identities) and [labels.count(k) for k in (0, 1)] == [615, 2781],
         "Prediction partition class support differs")
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows([identity[0], identity[1], label, prediction] + row
            for identity, label, prediction, row in zip(identities, labels, predicted, values))
        stream.flush()
        os.fsync(stream.fileno())


def saved_predictions(path, split="test"):
    identities, truth, predicted, probabilities = [], [], [], []
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        need(reader.fieldnames == list(FIELDS), "Prediction columns differ")
        for row in reader:
            need(None not in row and None not in row.values(), "Malformed prediction row")
            need(row["true"] in ("0", "1") and row["predicted"] in ("0", "1"), "Invalid binary class")
            identities.append((row["example_id"], row["group_id"]))
            truth.append(int(row["true"])); predicted.append(int(row["predicted"]))
            probabilities.append([float(row["p0"]), float(row["p1"])])
    check_identities(identities, split)
    need([truth.count(k) for k in (0, 1)] == [615, 2781], "Prediction class support differs")
    labels, expected, values = _values(truth, probabilities)
    need(predicted == expected, "Saved classes differ from probability argmax")
    return {"identities": identities, "truth": labels, "predicted": expected,
            "probabilities": values, **metrics(labels, values)}


def close(actual, expected, message="Numerical record differs", atol=1e-12):
    """Strict nested identity, with absolute tolerance only for real numeric values."""
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        need(type(actual) is type(expected) and actual == expected, message)
    elif isinstance(expected, numbers.Real):
        need(isinstance(actual, numbers.Real) and not isinstance(actual, bool)
             and math.isfinite(float(actual)) and math.isfinite(float(expected))
             and abs(float(actual) - float(expected)) <= atol, message)
    elif isinstance(expected, dict):
        need(isinstance(actual, dict) and set(actual) == set(expected), message)
        for key in expected:
            close(actual[key], expected[key], message + ":" + str(key), atol)
    elif isinstance(expected, (list, tuple)):
        need(isinstance(actual, (list, tuple)) and len(actual) == len(expected), message)
        for a, b in zip(actual, expected):
            close(a, b, message, atol)
    else:
        need(actual == expected, message)


def check_scores(saved, recorded):
    expected = {key: saved[key] for key in ("macro_f1", "accuracy", "confusion_matrix", "classwise")}
    close(recorded, expected, "Prediction metrics differ")
