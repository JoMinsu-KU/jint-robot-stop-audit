"""Verify the transport split and construct the cell split from public training identities."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

def digest(data):
    return sha256(data).hexdigest()

def ordered(keys, salt):
    return sorted(keys, key=lambda key: digest((salt + "\n" + key).encode()))

def main():
    transport, public_cell, train_file, cell_file, output = map(Path, sys.argv[1:])
    manifest = json.loads(transport.read_bytes())
    assert manifest["input_sha256"] == digest(train_file.read_bytes())
    rows = manifest["episodes"]
    assert len(rows) == len({r["episode_id"] for r in rows}) == 699
    valid = set(ordered([r["episode_id"] for r in rows], "machine-tending-policy-validation-v1")[:70])
    assert valid == {r["episode_id"] for r in rows if r["role"] == "validation"}
    data = json.loads(public_cell.read_bytes())
    records = data["training"]
    actual = json.loads(cell_file.read_bytes())["rows"]
    source_hash = digest(cell_file.read_bytes())
    assert source_hash == data["source_sha256"]["training_decisions"]
    counts = Counter(r["episode_ref"]["sha256"] for r in actual)
    assert all(r["split"] == "train" for r in actual)
    assert counts == {r["episode_sha256"]: r["decisions"] for r in records}
    assert len(records) == len(counts) == 96 and sum(counts.values()) == 560
    cell_valid = set(ordered(counts, "cell-adaptation-validation-v1")[:10])
    roles = [{"episode_sha256": key, "role": "validation" if key in cell_valid else "fit",
              "decisions": counts[key]} for key in sorted(counts)]
    split = {"salt": "cell-adaptation-validation-v1",
             "order": "Ascending SHA-256 of UTF-8(salt + LF + episode_sha256). First ten episodes validate.",
             "input_sha256": source_hash, "episodes": roles,
             "fit_episodes":86, "validation_episodes":10, "validation_decisions":sum(counts[k] for k in cell_valid),
             "criterion":manifest["criterion"],
             "adaptation": "Initialize from the selected transferred adapter and train two epochs on the 86 cell fit episodes. Select on the ten cell validation episodes. The historical four-billion-parameter adapters keep their original training and selection."}
    payload = (json.dumps(split, ensure_ascii=False, indent=2) + "\n").encode()
    if output.exists() and output.read_bytes() != payload:
        raise ValueError("Existing roster has different contents")
    if not output.exists():
        output.write_bytes(payload)
    print(f"Transport 629/70 episodes. Cell 86/10 with {split['validation_decisions']} validation decisions.")

if __name__ == "__main__":
    main()
