"""Immutable blobs exchanged by the model worker and the Windows World."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def publish(path, data):
    """Atomic create-once. Repeated identical transfers can safely share a directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Immutable file conflict: {path}")
    finally:
        os.unlink(tmp.name)


def artifact(root, kind, value):
    data = canonical(value)
    sha = digest(data)
    uri = f"artifacts/{sha}.json"
    publish(Path(root) / uri, data)
    return {"id": f"{kind}:{sha}", "version": "1", "sha256": sha, "uri": uri}


def resolve(root, ref):
    root = Path(root).resolve()
    path = (root / ref.get("path", ref.get("uri", ""))).resolve()
    if not path.is_relative_to(root) or not path.is_file() or file_digest(path) != ref["sha256"]:
        raise ValueError(f"Missing or incorrect evidence reference: {ref}")
    return path
