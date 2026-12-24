"""Local demonstration for the saved CodeT5-Small detector."""
import argparse
from functools import lru_cache
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import torch
from safetensors.torch import load_model
from transformers import AutoTokenizer, T5Config, T5EncoderModel

from evaluation import load_split
from prepare_data import code_and_hash
from protocol import PRETRAINED, RESULTS, THREADS
from run_codet5 import Detector, score

ARTIFACTS = RESULTS / "codet5_finetuned"
PAGE = Path(__file__).with_name("minh_hoa.html")
MAX_BYTES = 1048576
EXAMPLES = {
    "human": ("test_python", "HUMAN", "Mã do con người viết"),
    "gemini": ("test_python", "GEMINI", "Mã do Gemini sinh"),
    "codestral": ("test_generator", "CODESTRAL", "Mã do Codestral sinh"),
}


@lru_cache(maxsize=1)
def load_detector():
    if not (ARTIFACTS / "model.safetensors").is_file() or not (ARTIFACTS / "lock.json").is_file():
        raise FileNotFoundError("Hãy huấn luyện CodeT5-Small tinh chỉnh bằng notebook 04 trước khi mở web.")
    with (ARTIFACTS / "lock.json").open(encoding="utf-8") as source:
        locked = json.load(source)
    checkpoint = ARTIFACTS / "model.safetensors"
    with checkpoint.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != locked["checkpoint_sha256"]:
            raise RuntimeError("Tệp trọng số không khớp với lần thực nghiệm đã lưu.")
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED, local_files_only=True)
    tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True
    config = T5Config.from_pretrained(PRETRAINED, local_files_only=True)
    model = Detector(T5EncoderModel(config))
    load_model(model, str(checkpoint), device="cpu")
    model.eval()
    return model, tokenizer, float(locked["threshold"])


@lru_cache(maxsize=None)
def get_example(key):
    split, generator, label = EXAMPLES[key]
    row = next(
        row for row in load_split(split)
        if row["problem_id"] == "p03759" and row["generator"] == generator
    )
    return {"code": row["code"], "label": label, "problem_id": row["problem_id"]}


def predict(code):
    code, _ = code_and_hash(code)
    if not code.strip():
        raise ValueError("Hãy nhập hoặc tải lên đoạn mã.")
    model, tokenizer, threshold = load_detector()
    probability = float(score(model, tokenizer, [{"code": code}])[0])
    return {
        "score_ai": probability,
        "threshold": threshold,
        "prediction": "Mã do AI sinh" if probability >= threshold else "Mã do con người viết",
    }


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def reply_json(self, value, status=200):
        self.reply(status, "application/json; charset=utf-8", json.dumps(value, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
        elif path.removeprefix("/vi-du/") in EXAMPLES and path.startswith("/vi-du/"):
            self.reply_json(get_example(path.rsplit("/", 1)[1]))
        else:
            self.reply_json({"error": "Đường dẫn không tồn tại."}, 404)

    def do_POST(self):
        if self.path != "/phan-loai":
            self.reply_json({"error": "Đường dẫn không tồn tại."}, 404)
            return
        if self.headers.get_content_type() != "application/json":
            self.reply_json({"error": "Định dạng yêu cầu không hợp lệ."}, 415)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BYTES:
                raise ValueError("Dữ liệu gửi lên phải nhỏ hơn 1 MiB.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict) or not isinstance(data.get("code"), str):
                raise ValueError("Hãy gửi đoạn mã dưới dạng văn bản.")
            self.reply_json(predict(data["code"]))
        except (ValueError, UnicodeError) as error:
            self.reply_json({"error": str(error)}, 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    load_detector()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

