"""Uniform scoring, threshold selection, and error records."""
import json
import threading
from pathlib import Path

import numpy as np
import psutil
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_recall_fscore_support, roc_auc_score,
)

from protocol import DATA, EVALUATION_SPLITS, RESULTS, VALIDATION_THRESHOLDS


def load_split(name):
    with (DATA / f"{name}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def labels(rows):
    return np.array([r["label"] for r in rows], dtype=int)


def code_texts(rows):
    return [r["code"] for r in rows]


def choose_threshold(target, scores):
    ranked = [(f1_score(target, scores >= t, labels=[0, 1], average="macro"),
               -abs(round(t - 0.5, 4)), t) for t in VALIDATION_THRESHOLDS]
    return max(ranked)[2]


def metrics(target, scores, threshold):
    guesses = (scores >= threshold).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        target, guesses, labels=[0, 1], zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(target, guesses, labels=[0, 1]).ravel()
    return {
        "n": len(target), "accuracy": accuracy_score(target, guesses),
        "balanced_accuracy": balanced_accuracy_score(target, guesses),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()), "roc_auc": roc_auc_score(target, scores),
        "precision_ai": float(precision[1]), "recall_ai": float(recall[1]),
        "f1_ai": float(f1[1]), "f1_human": float(f1[0]), "support_ai": int(support[1]),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".tmp")
    staging.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


class PeakMemory:
    """Sample working-set RSS while timing the current phase."""

    def __enter__(self):
        self.process = psutil.Process()
        self.done = threading.Event()
        self.start_rss = self.process.memory_info().rss
        self.peak = self.start_rss
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        while not self.done.wait(0.02):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)

    def report(self):
        mib = 2 ** 20
        return {"peak_rss_mib": self.peak / mib,
                "start_rss_mib": self.start_rss / mib,
                "peak_above_start_mib": (self.peak - self.start_rss) / mib}


def save_predictions(destination, rows, scores, threshold):
    with destination.open("w", encoding="utf-8", newline="\n") as f:
        for row, score in zip(rows, scores, strict=True):
            metadata = {key: value for key, value in row.items() if key != "code"}
            guess = int(score >= threshold)
            metadata.update({
                "score_ai": float(score), "predicted": guess,
                "lines": len(row["code"].splitlines()),
                "characters": len(row["code"]),
                "error": ("FP" if guess else "FN") if row["label"] != guess else "",
            })
            f.write(json.dumps(metadata, ensure_ascii=False) + "\n")


def test_splits():
    return [name for name in EVALUATION_SPLITS if (DATA / f"{name}.jsonl").is_file()]


def result_dir(method):
    path = RESULTS / method
    path.mkdir(parents=True, exist_ok=True)
    return path

