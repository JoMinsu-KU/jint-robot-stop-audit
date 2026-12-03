"""Check the experiment files against the contents of the seven archived supplements."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def fingerprint(root):
    digest = sha256()
    count = 0
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink: {path.relative_to(ROOT)}")
        if not path.is_file() or "__pycache__" in path.relative_to(root).parts:
            continue
        relative = path.relative_to(root).as_posix()
        file_hash = sha256(path.read_bytes()).hexdigest()
        digest.update(f"{file_hash}  {relative}\n".encode("utf-8"))
        count += 1
    return count, digest.hexdigest()


def verify():
    record = json.loads((ROOT / "provenance.json").read_text("utf-8"))
    for name, package in record["experiments"].items():
        count, fingerprint_hash = fingerprint(ROOT / "experiments" / name)
        if (count, fingerprint_hash) != (package["file_count"], package["tree_sha256"]):
            raise ValueError(f"Experiment differs from the archived release: {name}")


if __name__ == "__main__":
    verify()
    print("All seven experiment packages match the archived release.")
