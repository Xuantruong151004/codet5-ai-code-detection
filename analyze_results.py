"""Verify predictions, aggregate mistakes, and bootstrap paired comparisons."""
import json
from collections import defaultdict

import numpy as np

from evaluation import labels, load_split, metrics, test_splits, write_json
from protocol import EVALUATION_SPLITS, RESULTS, SEED

METHODS = ("codet5_frozen", "codet5_finetuned")
REPLICATES = 5000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def predictions(method, split):
    with (RESULTS / method / f"{split}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def by_length(rows):
    strata = defaultdict(list)
    for row in rows:
        length = row["lines"]
        if length <= 10:
            bucket = "01-10"
        elif length <= 25:
            bucket = "11-25"
        else:
            bucket = "26+"
        strata[bucket].append(row)
    return {key: counts(group) for key, group in sorted(strata.items())}


def counts(rows):
    n0 = sum(row["label"] == 0 for row in rows)
    n1 = len(rows) - n0
    fp = sum(row["error"] == "FP" for row in rows)
    fn = sum(row["error"] == "FN" for row in rows)
    return {"n": len(rows), "human": n0, "ai": n1, "fp": fp, "fn": fn,
            "fpr": fp / n0 if n0 else None, "fnr": fn / n1 if n1 else None}


def problem_counts(rows):
    confusion = defaultdict(lambda: np.zeros(4, dtype=int))
    for row in rows:
        confusion[row["problem_id"]][2 * row["label"] + row["predicted"]] += 1
    ids = sorted(confusion)
    return ids, np.stack([confusion[key] for key in ids])


def macro_f1(count_array):
    tn, fp, fn, tp = count_array.T
    wrong = fp + fn
    f1_human = np.divide(2 * tn, 2 * tn + wrong, out=np.zeros_like(tn, dtype=float),
                         where=(2 * tn + wrong) != 0)
    f1_ai = np.divide(2 * tp, 2 * tp + wrong, out=np.zeros_like(tp, dtype=float),
                     where=(2 * tp + wrong) != 0)
    return (f1_human + f1_ai) / 2


def paired_bootstrap(first, second):
    first_ids, first_counts = problem_counts(first)
    second_ids, second_counts = problem_counts(second)
    if first_ids != second_ids:
        raise ValueError("Paired comparisons require identical test problem IDs")
    rng = np.random.default_rng(SEED)
    draw = rng.integers(0, len(first_ids), size=(REPLICATES, len(first_ids)))
    deltas = macro_f1(first_counts[draw].sum(axis=1)) - macro_f1(second_counts[draw].sum(axis=1))
    point = macro_f1(first_counts.sum(axis=0)) - macro_f1(second_counts.sum(axis=0))
    return {"delta_macro_f1": float(point), "ci95": np.percentile(deltas, [2.5, 97.5]).tolist(),
            "bootstrap_replicates": REPLICATES, "problem_groups": len(first_ids)}


def verify_rows(rows, expected_split, threshold, expected_metrics):
    subset = load_split(expected_split)
    if [(row["id"], row["sha256"], row["label"]) for row in rows] != [
        (row["id"], row["sha256"], row["label"]) for row in subset
    ]:
        raise ValueError(f"Prediction order or sample metadata mismatch for {expected_split}")
    scores = np.array([row["score_ai"] for row in rows])
    predicted = np.array([row["predicted"] for row in rows])
    if not np.isfinite(scores).all() or not np.array_equal(scores >= threshold, predicted):
        raise ValueError(f"Invalid scores or threshold in {expected_split}")
    calculated = metrics(labels(subset), scores, threshold)
    for key, value in calculated.items():
        if value != expected_metrics[key]:
            raise ValueError(f"Metric mismatch for {expected_split} / {key}")


def main():
    report = {"methods": {}, "comparisons": {}, "error_analysis": {}}
    predicted = {}
    for method in METHODS:
        path = RESULTS / method
        result = read(path / "metrics.json")
        lock = read(path / "lock.json")
        if lock["threshold"] != result["threshold"] or lock["validation"] != result["evaluations"]["validation"]:
            raise ValueError(f"Validation lock mismatch for {method}")
        expected = set(test_splits())
        if set(result["evaluations"]) - {"validation"} != expected:
            raise ValueError(f"Missing or unexpected evaluation split for {method}")
        report["methods"][method] = result
        for split in EVALUATION_SPLITS:
            rows = predictions(method, split)
            verify_rows(rows, split, lock["threshold"], result["evaluations"][split])
            predicted[method, split] = rows
            analysis = report["error_analysis"].setdefault(method, {})
            severe = {
                "fp": sorted((r for r in rows if r["error"] == "FP"),
                             key=lambda row: -row["score_ai"])[:3],
                "fn": sorted((r for r in rows if r["error"] == "FN"),
                             key=lambda row: row["score_ai"])[:3],
            }
            fixed_scores = np.array([r["score_ai"] for r in rows])
            fixed_labels = np.array([r["label"] for r in rows])
            fixed_cutoff = metrics(fixed_labels, fixed_scores, 0.5)
            analysis[split] = {"total": counts(rows), "by_lines": by_length(rows),
                               "threshold_0_5": fixed_cutoff,
                               "examples": severe}

    for split in ("test_python", "test_generator"):
        name = f"{split}: codet5_finetuned - codet5_frozen"
        report["comparisons"][name] = paired_bootstrap(
            predicted["codet5_finetuned", split], predicted["codet5_frozen", split],
        )
    for method in METHODS:
        report["comparisons"][f"{method}: codestral - gemini"] = paired_bootstrap(
            predicted[method, "test_generator"], predicted[method, "test_python"],
        )
    write_json(RESULTS / "tong_hop.json", report)
    for name, diff in report["comparisons"].items():
        print(name, round(diff["delta_macro_f1"], 4), diff["ci95"])


if __name__ == "__main__":
    main()


