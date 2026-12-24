"""Create matched-language diagnostic subsets from the official Droid test split."""
import random
from collections import Counter, defaultdict

import pyarrow.parquet as pq

from evaluation import load_split, write_json
from prepare_data import code_and_hash, describe, write_split
from protocol import DATA, RAW, SEED

SOURCE = "STARCODER_DATA"
GENERATOR = "GPT-4o"
MODE = "INSTRUCT"
HUMAN_LABEL = "HUMAN_GENERATED"
AI_LABEL = "MACHINE_GENERATED"


def main():
    previous_hashes = {row["sha256"] for split in (
        "train", "validation", "test_python", "test_generator",
        "test_repair_runtime", "test_repair_wrong",
    ) for row in load_split(split)}
    parquet = pq.ParquetFile(RAW / "droid-test.parquet")
    metadata = Counter()
    selected = defaultdict(list)
    rejected_overlap = 0
    counter = 0
    fields = ["Code", "Language", "Label", "Source", "Generator", "Generation_Mode"]
    for batch in parquet.iter_batches(batch_size=1024, columns=fields):
        for item in batch.to_pylist():
            counter += 1
            lang = str(item["Language"]).lower()
            if lang not in {"python", "java"}:
                continue
            metadata[lang, item["Label"], item["Source"], item["Generator"], item["Generation_Mode"]] += 1
            if not item["Code"]:
                continue
            if item["Source"] != SOURCE or item["Label"] not in {HUMAN_LABEL, AI_LABEL}:
                continue
            label = int(item["Label"] == AI_LABEL)
            if label and (item["Generator"], item["Generation_Mode"]) != (GENERATOR, MODE):
                continue
            code, fingerprint = code_and_hash(item["Code"])
            if fingerprint in previous_hashes:
                rejected_overlap += 1
                continue
            if not code.strip():
                continue
            selected[lang, label].append({
                "id": f'droid-test:{counter}:{fingerprint[:12]}',
                "problem_id": None, "generator": GENERATOR if label else "HUMAN",
                "language": lang.title(), "scenario": MODE if label else "human",
                "label": label, "sha256": fingerprint, "code": code,
            })
    print("Most frequent metadata:", metadata.most_common(18), flush=True)
    if not selected:
        raise ValueError("No records match the prespecified metadata filters")
    grouped = defaultdict(list)
    for rows in selected.values():
        for row in rows:
            grouped[row["sha256"]].append(row)
    unique = defaultdict(list)
    for rows in grouped.values():
        if len({(row["language"], row["label"]) for row in rows}) == 1:
            row = rows[0]
            unique[row["language"].lower(), row["label"]].append(row)
    keys = [(lang, label) for lang in ("python", "java") for label in (0, 1)]
    size = min(200, *(len(unique[k]) for k in keys))
    if size < 40:
        raise ValueError(f"Insufficient comparable data ({size} samples per class)")
    rng = random.Random(SEED)
    report = {"source": SOURCE, "generator": GENERATOR, "mode": MODE,
              "pre_sampling": {f"{lang}_{label}": len(unique[lang, label]) for lang, label in keys},
              "exact_overlap_with_aig_removed": rejected_overlap, "splits": {}}
    for lang in ("python", "java"):
        subset = rng.sample(unique[lang, 0], size) + rng.sample(unique[lang, 1], size)
        rng.shuffle(subset)
        name = f"droid_{lang}"
        write_split(name, subset)
        report["splits"][name] = describe(subset)
    write_json(DATA / "dataset_droid.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()


