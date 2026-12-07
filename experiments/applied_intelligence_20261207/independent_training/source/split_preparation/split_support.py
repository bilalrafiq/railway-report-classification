"""Pure, deterministic grouping, allocation and train-only preprocessing. Python 3.8."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import statistics
import unicodedata

SPLITS = ("train", "validation", "test")
FRACTIONS = (0.70, 0.15, 0.15)
CATEGORICAL = ("Division Name", "Department Name", "Class Name")
SEED = 173


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def normalized(value, casefold=False):
    text = unicodedata.normalize("NFKC", value or "")
    return " ".join((text.casefold() if casefold else text).split())


def prepare_rows(raw_rows, audit_module):
    """Reserve source index and product solely for identity/grouping, never predictors."""
    need(all(set(row) == set(audit_module.FIELDS) and None not in row for row in raw_rows),
         "CSV fields differ")
    eligible, seen = [], set()
    for ordinal, raw in enumerate(raw_rows):
        source = str(raw[""]).strip()
        need(source.isdigit() and source not in seen, "Source index must be unique nonnegative digits")
        seen.add(source)
        title, body = normalized(raw["Title"]), normalized(raw["Review Text"])
        if not title and not body:
            continue
        age_text = str(raw["Age"] or "").strip()
        age = None
        if age_text:
            age = float(age_text)
            need(math.isfinite(age) and age.is_integer() and 1 <= age <= 120, "Invalid age")
        eligible.append({"source_index": source, "source_ordinal": ordinal,
            "product": str(raw["Clothing ID"] or "").strip(),
            "body_key": normalized(raw["Review Text"], casefold=True),
            "title": title, "body": body, "label": audit_module.row_label(raw["Recommended IND"]),
            "age": age, "categories": [normalized(raw[name]) for name in CATEGORICAL]})
    return eligible


def build_components(rows):
    """Connect rows by product or nonblank exact normalized review body, transitively."""
    parent = list(range(len(rows)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        a, b = root(a), root(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    products, bodies = {}, {}
    for i, row in enumerate(rows):
        for key, mapping in ((row["product"], products), (row["body_key"], bodies)):
            if key:
                if key in mapping:
                    union(mapping[key], i)
                else:
                    mapping[key] = i
    components = defaultdict(list)
    for i in range(len(rows)):
        components[root(i)].append(i)
    groups = []
    for members in components.values():
        indices = sorted((rows[i]["source_index"] for i in members), key=lambda s: (int(s), s))
        group_id = digest(canonical(indices))
        support = [sum(rows[i]["label"] == k for i in members) for k in (0, 1)]
        groups.append({"group_id": group_id, "members": sorted(members), "rows": len(members),
                       "class_support": support})
    return sorted(groups, key=lambda g: g["group_id"])


def allocation_objective(counts, support, total_rows, class_totals):
    """Normalized Pearson-type squared errors over row/class allocation shares.

    Sum over splits: (row_share-fraction)^2/fraction plus the same term
    separately for class 0 and class 1. No model outcome enters allocation.
    """
    return math.fsum((counts[s] / total_rows - FRACTIONS[s]) ** 2 / FRACTIONS[s]
        + math.fsum((support[s][k] / class_totals[k] - FRACTIONS[s]) ** 2 / FRACTIONS[s]
                    for k in (0, 1)) for s in range(3))


def allocate_components(groups):
    """Exactly one greedy pass. No alternative seeds, restarts or local search."""
    need(groups and all(g["rows"] > 0 for g in groups), "Components must be nonempty")
    need(len({g["group_id"] for g in groups}) == len(groups), "Repeated component ID")
    total = sum(g["rows"] for g in groups)
    totals = [sum(g["class_support"][k] for g in groups) for k in (0, 1)]
    need(all(totals), "Both target classes are required")
    counts, support = [0, 0, 0], [[0, 0] for _ in range(3)]
    order = sorted(groups, key=lambda g: (-g["rows"],
        digest((str(SEED) + ":" + g["group_id"]).encode("ascii")), g["group_id"]))
    assignments = {}
    for group in order:
        costs = []
        for s in range(3):
            proposed_counts = list(counts)
            proposed_support = [list(row) for row in support]
            proposed_counts[s] += group["rows"]
            for k in (0, 1):
                proposed_support[s][k] += group["class_support"][k]
            costs.append(allocation_objective(proposed_counts, proposed_support, total, totals))
        # Exact cost ties resolve by fixed train, validation, test order.
        chosen = min(range(3), key=lambda s: (costs[s], s))
        assignments[group["group_id"]] = SPLITS[chosen]
        counts[chosen] += group["rows"]
        for k in (0, 1):
            support[chosen][k] += group["class_support"][k]
    return assignments


def validate_allocation(rows, groups, assignments, max_deviation=0.03):
    need(set(assignments) == {g["group_id"] for g in groups}, "Incomplete component allocation")
    member_to_split, group_for_member = {}, {}
    for group in groups:
        split = assignments[group["group_id"]]
        need(split in SPLITS, "Unknown split")
        for i in group["members"]:
            need(i not in member_to_split and 0 <= i < len(rows), "Repeated or invalid member")
            member_to_split[i], group_for_member[i] = split, group["group_id"]
    need(set(member_to_split) == set(range(len(rows))), "Eligible cohort not completely allocated")
    mappings = {"products": {}, "bodies": {}}
    totals = Counter(row["label"] for row in rows)
    summaries = {}
    for name, fraction in zip(SPLITS, FRACTIONS):
        members = [i for i in range(len(rows)) if member_to_split[i] == name]
        support = Counter(rows[i]["label"] for i in members)
        need(members and support[0] > 0 and support[1] > 0, "A split lacks rows or either class")
        share = len(members) / len(rows)
        need(abs(share - fraction) <= max_deviation + 1e-12, "Row allocation exceeds fixed tolerance")
        for k in (0, 1):
            need(abs(support[k] / totals[k] - fraction) <= max_deviation + 1e-12,
                 "Class allocation exceeds fixed tolerance")
        summaries[name] = {"rows": len(members), "row_fraction": share,
            "target_fraction": fraction, "class_support": {str(k): support[k] for k in (0, 1)},
            "class_allocation_fraction": {str(k): support[k] / totals[k] for k in (0, 1)},
            "components": sum(assignments[g["group_id"]] == name for g in groups)}
    for i, row in enumerate(rows):
        for field, key in (("products", row["product"]), ("bodies", row["body_key"])):
            if key:
                need(mappings[field].setdefault(key, member_to_split[i]) == member_to_split[i],
                     "Product or normalized review-body overlap between splits")
    return member_to_split, group_for_member, summaries


def fit_processor(training_rows):
    need(training_rows, "Empty training partition")
    ages = [r["age"] for r in training_rows if r["age"] is not None]
    need(ages, "Training age is wholly missing")
    median = float(statistics.median(ages))
    imputed = [r["age"] if r["age"] is not None else median for r in training_rows]
    mean = statistics.fmean(imputed)
    scale = math.sqrt(math.fsum((age - mean) ** 2 for age in imputed) / len(imputed))
    vocabularies = []
    for j, name in enumerate(CATEGORICAL):
        values = sorted({r["categories"][j] for r in training_rows if r["categories"][j]})
        vocabularies.append({"field": name, "value_to_id": {value: k + 2 for k, value in enumerate(values)},
                             "unknown_id": 0, "missing_id": 1, "embedding_size": len(values) + 2})
    return {"format_version": 1, "fit_partition": "train", "fit_rows": len(training_rows),
        "numeric": {"field": "Age", "imputation_median": median, "mean_after_imputation": mean,
                    "population_standard_deviation": scale, "scale_divisor": scale if scale > 0 else 1.0},
        "categorical": vocabularies,
        "text": {"fields": ["Title", "Review Text"], "normalization": "NFKC, whitespace collapse, preserve case",
                 "join": "nonblank title and body separated by a newline; no field-name tokens"},
        "excluded_predictors": ["Rating", "Positive Feedback Count", "Clothing ID", "source_index"],
        "output_classes": 2}


def transformed(row, processor):
    age_settings = processor["numeric"]
    age = row["age"] if row["age"] is not None else age_settings["imputation_median"]
    categorical = []
    for value, settings in zip(row["categories"], processor["categorical"]):
        categorical.append(settings["missing_id"] if not value else settings["value_to_id"].get(value, 0))
    return {"text": "\n".join(part for part in (row["title"], row["body"]) if part),
        "numeric": [(age - age_settings["mean_after_imputation"]) / age_settings["scale_divisor"]],
        "categorical": categorical, "label": row["label"]}


def prepare_split(raw_rows, audit_module, max_deviation=0.03):
    rows = prepare_rows(raw_rows, audit_module)
    groups = build_components(rows)
    assignments = allocate_components(groups)
    membership, group_for_member, summary = validate_allocation(rows, groups, assignments, max_deviation)
    train = [r for i, r in enumerate(rows) if membership[i] == "train"]
    processor = fit_processor(train)
    return rows, groups, membership, group_for_member, summary, processor
