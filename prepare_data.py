"""Build fixed AIGCodeSet splits, with only source text passed to detectors."""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict

from protocol import DATA, HELD_OUT_GENERATOR, RAW, SEED, TRAIN_GENERATOR


def code_and_hash(raw):
    # Keep internal spacing, line breaks, indentation, and comments as features.
    code = raw.replace("\r\n", "\n").replace("\r", "\n").strip("\n").removeprefix("\ufeff")
    canonical = "\n".join(line.rstrip() for line in code.split("\n")).strip("\n")
    return code, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_aigcodeset():
    files = (("human_selected_dataset.csv", 0), ("created_dataset_with_llms.csv", 1))
    buckets = defaultdict(list)
    rejected = Counter()
    for filename, label in files:
        with (RAW / filename).open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                if int(row["label"]) != label:
                    raise ValueError(f"Unexpected label in {filename}")
                generator = row["LLM"].upper()
                if label == 1 and generator not in {TRAIN_GENERATOR, HELD_OUT_GENERATOR}:
                    rejected["other_generator"] += 1
                    continue
                code, fingerprint = code_and_hash(row["code"])
                if not code.strip():
                    rejected["empty"] += 1
                    continue
                buckets[fingerprint].append({
                    "id": f'{row["problem_id"]}:{row["submission_id"]}:{generator}:{fingerprint[:12]}',
                    "problem_id": row["problem_id"],
                    "generator": generator,
                    "language": "Python",
                    "scenario": row["status_in_folder"],
                    "label": label,
                    "sha256": fingerprint,
                    "code": code,
                })
    records = []
    for group in buckets.values():
        contexts = {(r["problem_id"], r["generator"], r["scenario"], r["label"]) for r in group}
        if len(contexts) > 1:
            rejected["ambiguous_or_cross_group_duplicate"] += len(group)
            continue
        rejected["repeat_with_same_metadata"] += len(group) - 1
        records.append(group[0])
    return records, dict(rejected)


def make_aig_splits(records):
    groups = defaultdict(list)
    for record in records:
        groups[record["problem_id"]].append(record)
    indexed = {
        pid: {(gen, scenario): [r for r in group if (r["generator"], r["scenario"]) == (gen, scenario)]
              for gen, scenario in {(r["generator"], r["scenario"]) for r in group}}
        for pid, group in groups.items()
    }
    eligible = sorted(pid for pid, rows in indexed.items()
                      if all(rows.get(key) for key in (
                          ("HUMAN", "Accepted"), (TRAIN_GENERATOR, "Generate"),
                          (HELD_OUT_GENERATOR, "Generate"))))
    rng = random.Random(SEED)
    rng.shuffle(eligible)
    validation_size = round(0.15 * len(eligible))
    test_size = round(0.15 * len(eligible))
    partition = {
        "train": eligible[validation_size + test_size:],
        "validation": eligible[:validation_size],
        "test_python": eligible[validation_size:validation_size + test_size],
    }
    result = defaultdict(list)
    for split, problems in partition.items():
        for pid in sorted(problems):
            rows = indexed[pid]
            human = rows["HUMAN", "Accepted"]
            seen = rows[TRAIN_GENERATOR, "Generate"]
            unseen = rows[HELD_OUT_GENERATOR, "Generate"]
            count = min(len(human), len(seen), len(unseen), 3)
            paired_human = rng.sample(human, count)
            result[split].extend(paired_human + rng.sample(seen, count))
            if split == "test_python":
                result["test_generator"].extend(paired_human + rng.sample(unseen, count))
                for scenario in ("Runtime", "Wrong"):
                    human_variant = rows.get(("HUMAN", scenario), [])
                    ai_variant = rows.get((TRAIN_GENERATOR, scenario), [])
                    available = min(len(human_variant), len(ai_variant), 3)
                    result[f"test_repair_{scenario.lower()}"].extend(
                        rng.sample(human_variant, available) + rng.sample(ai_variant, available)
                    )
        if split in {"train", "validation"}:
            assert all(row["generator"] != HELD_OUT_GENERATOR for row in result[split])
    for subset in result.values():
        rng.shuffle(subset)
    development = {"train", "validation"}
    train_hashes = {row["sha256"] for row in result["train"]}
    val_hashes = {row["sha256"] for row in result["validation"]}
    assert not train_hashes & val_hashes
    held_out_hashes = {r["sha256"] for split, rows in result.items()
                       if split not in development for r in rows}
    assert not (train_hashes | val_hashes) & held_out_hashes
    assert len(set().union(*map(set, partition.values()))) == sum(map(len, partition.values()))
    return result, len(eligible)


def describe(rows):
    return {
        "records": len(rows),
        "problems": len({row["problem_id"] for row in rows if row["problem_id"]}),
        "by_label": dict(Counter(row["label"] for row in rows)),
        "by_generator": dict(Counter(row["generator"] for row in rows)),
        "by_scenario": dict(Counter(row["scenario"] for row in rows)),
    }


def write_split(name, rows):
    if set(row["label"] for row in rows) != {0, 1}:
        raise ValueError(f"{name} requires both classes")
    with (DATA / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    records, excluded = read_aigcodeset()
    subsets, eligible = make_aig_splits(records)
    for name, rows in subsets.items():
        write_split(name, rows)
    report = {"seed": SEED, "eligible_problems": eligible, "excluded": excluded,
              "splits": {name: describe(rows) for name, rows in subsets.items()}}
    (DATA / "dataset_aigcodeset.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

