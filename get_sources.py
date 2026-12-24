"""Restore and verify official source files against the pinned SHA-256 manifest."""
import hashlib
import json
import shutil
import urllib.request

from protocol import RAW, ROOT


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    items = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    for item in items:
        path = ROOT / item["path"]
        if path.is_file() and path.stat().st_size == item["bytes"] and sha256(path) == item["sha256"]:
            print(f"Verified {item['path']}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(item["url"], timeout=120) as response, staged.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        if staged.stat().st_size != item["bytes"] or sha256(staged) != item["sha256"]:
            raise ValueError(f"Checksum mismatch for {item['path']}")
        staged.replace(path)
        print(f"Restored {item['path']}")


if __name__ == "__main__":
    main()

