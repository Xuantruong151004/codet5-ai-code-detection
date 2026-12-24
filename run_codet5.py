"""Compare the same CodeT5-Small encoder and head, frozen or fine-tuned."""
import argparse
import gc
import hashlib
import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from safetensors.torch import load_model, save_model
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, T5EncoderModel

from evaluation import (
    PeakMemory, choose_threshold, code_texts, labels, load_split, metrics,
    result_dir, save_predictions, test_splits, write_json,
)
from protocol import (
    ENCODER_LR, EPOCHS, EVAL_BATCH, HEAD_LR, MAX_TOKENS, PRETRAINED, SEED,
    THREADS, TRAIN_BATCH,
)


class Detector(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.config.d_model, 1)

    def encode(self, batch):
        hidden = self.encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

    def classify(self, vectors):
        return self.head(vectors).squeeze(-1)

    def forward(self, batch):
        return self.classify(self.encode(batch))


def tokenize_rows(tokenizer, rows):
    encodings = tokenizer(code_texts(rows), truncation=True, max_length=MAX_TOKENS,
                          return_attention_mask=False, verbose=False)["input_ids"]
    return encodings


def pad(tokenizer, inputs, indices):
    items = [{"input_ids": inputs[int(i)]} for i in indices]
    return tokenizer.pad(items, padding=True, pad_to_multiple_of=8, return_tensors="pt")


@torch.no_grad()
def embed(model, tokenizer, inputs):
    model.eval()
    vectors = []
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))
    for start in range(0, len(order), EVAL_BATCH):
        indices = order[start:start + EVAL_BATCH]
        vectors.append(model.encode(pad(tokenizer, inputs, indices)))
    return torch.cat(vectors)[np.argsort(order)]


@torch.no_grad()
def score(model, tokenizer, rows):
    vectors = embed(model, tokenizer, tokenize_rows(tokenizer, rows))
    return model.classify(vectors).sigmoid().numpy()


def create_model():
    encoder, info = T5EncoderModel.from_pretrained(
        PRETRAINED, local_files_only=True, use_safetensors=False,
        weights_only=True, output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"Unexpected missing or mismatched encoder parameters: {info}")
    return Detector(encoder)


def fit(model, tokenizer, method, destination, train, validation):
    frozen = method == "codet5_frozen"
    model.encoder.requires_grad_(not frozen)
    train_targets = torch.tensor(labels(train), dtype=torch.float32)
    validation_target = labels(validation)
    optimizer_groups = [{"params": model.head.parameters(), "lr": HEAD_LR}]
    if not frozen:
        optimizer_groups.append({"params": model.encoder.parameters(), "lr": ENCODER_LR})
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=0.01, foreach=False)
    random = np.random.default_rng(SEED)
    train_s, validation_s = 0.0, 0.0
    best = None
    history = []
    checkpoint = destination / "model.safetensors"

    start = time.perf_counter()
    train_inputs = tokenize_rows(tokenizer, train)
    if frozen:
        train_vectors = embed(model, tokenizer, train_inputs)
    train_s += time.perf_counter() - start
    start = time.perf_counter()
    validation_inputs = tokenize_rows(tokenizer, validation)
    if frozen:
        validation_vectors = embed(model, tokenizer, validation_inputs)
    validation_s += time.perf_counter() - start

    for epoch in range(1, EPOCHS + 1):
        model.train()
        if frozen:
            model.encoder.eval()
        order = random.permutation(len(train_targets))
        start = time.perf_counter()
        running_loss = 0.0
        for step, offset in enumerate(range(0, len(order), TRAIN_BATCH), 1):
            batch_indices = order[offset:offset + TRAIN_BATCH]
            optimizer.zero_grad(set_to_none=True)
            if frozen:
                logits = model.classify(train_vectors[batch_indices])
            else:
                logits = model(pad(tokenizer, train_inputs, batch_indices))
            loss = F.binary_cross_entropy_with_logits(logits, train_targets[batch_indices])
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            running_loss += loss.item() * len(batch_indices)
            if step % 15 == 0:
                print(f"{method} epoch {epoch}, batch {step}, "
                      f"running loss={running_loss / (offset + len(batch_indices)):.4f}", flush=True)
        train_s += time.perf_counter() - start

        start = time.perf_counter()
        model.eval()
        with torch.no_grad():
            features = validation_vectors if frozen else embed(model, tokenizer, validation_inputs)
            scores = model.classify(features).sigmoid().numpy()
        threshold = choose_threshold(validation_target, scores)
        val = metrics(validation_target, scores, threshold)
        validation_s += time.perf_counter() - start
        history.append({"epoch": epoch, "training_loss": running_loss / len(train_targets),
                        "threshold": threshold, **val})
        print(f"{method} epoch {epoch}: validation macro-F1={val['macro_f1']:.4f}, "
              f"threshold={threshold:.2f}", flush=True)
        if best is None or val["macro_f1"] > best["validation"]["macro_f1"]:
            staging = checkpoint.with_suffix(".tmp")
            save_model(model, str(staging))
            staging.replace(checkpoint)
            best = {"epoch": epoch, "threshold": threshold, "validation": val}

    return checkpoint, best, history, train_s, validation_s


def run(method):
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    destination = result_dir(method)
    train, validation = load_split("train"), load_split("validation")
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED, local_files_only=True)
    # Use the low-level pad path without a performance advisory for the pre-tokenized batches.
    tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True
    print(f"Loading {method} on CPU using {THREADS} threads", flush=True)
    start = time.perf_counter()
    model = create_model()
    load_s = time.perf_counter() - start
    start = time.perf_counter()
    with PeakMemory() as memory:
        checkpoint, best, history, train_s, validation_s = fit(
            model, tokenizer, method, destination, train, validation
        )
    resources = {"fit_s": train_s, "validation_s": validation_s,
                 "fit_loop_wall_s": time.perf_counter() - start, "load_s": load_s,
                 "fit_memory": memory.report(), "threads_limit": THREADS,
                 "device": "cpu", "vram_mib": None,
                 "parameters": sum(p.numel() for p in model.parameters()),
                 "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                 "checkpoint_bytes": checkpoint.stat().st_size}
    with checkpoint.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    write_json(destination / "lock.json", {
        "method": method, "model": "Salesforce/codet5-small", "seed": SEED,
        "max_tokens": MAX_TOKENS, "encoder_lr": ENCODER_LR, "head_lr": HEAD_LR,
        "checkpoint_sha256": digest, "history": history, **best,
    })
    load_model(model, str(checkpoint))
    model.eval()
    gc.collect()
    reports = {"validation": best["validation"]}
    threshold = best["threshold"]
    for split in test_splits():
        rows = load_split(split)
        start = time.perf_counter()
        with PeakMemory() as memory:
            scores = score(model, tokenizer, rows)
        report = metrics(labels(rows), scores, threshold)
        report["inference_s"] = time.perf_counter() - start
        report["inference_memory"] = memory.report()
        reports[split] = report
        save_predictions(destination / f"{split}.jsonl", rows, scores, threshold)
        print(method, split, f'macro-F1={report["macro_f1"]:.4f}', flush=True)

    samples = load_split("test_python")[:64]
    score(model, tokenizer, samples[:1])
    times = []
    for row in samples:
        start = time.perf_counter()
        score(model, tokenizer, [row])
        times.append(1000 * (time.perf_counter() - start))
    resources["batch1_ms_p50"] = float(np.median(times))
    resources["batch1_ms_p95"] = float(np.percentile(times, 95))
    write_json(destination / "metrics.json", {
        "method": method, "threshold": threshold, "evaluations": reports, "resources": resources,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("codet5_frozen", "codet5_finetuned"))
    run(parser.parse_args().method)


