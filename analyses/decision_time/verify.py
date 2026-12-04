"""Validate package hashes and reproduce the three archived analyses."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
expected = json.loads((ROOT / "fingerprints.json").read_bytes())
for member, digest in expected.items():
    if hashlib.sha256((ROOT / member).read_bytes()).hexdigest() != digest:
        raise ValueError(member)
for folder, script in (("benchmark_records","recount.py"),("cell_evidence","verify.py"),("first_actions","verify_endpoints.py")):
    result = subprocess.run([sys.executable, "-I", "-B", script], cwd=ROOT / folder, text=True, capture_output=True, check=True)
    if folder == "benchmark_records" and json.loads(result.stdout) != json.loads((ROOT / folder / "results.json").read_bytes()):
        raise ValueError("Paired benchmark recount differed from the archived table")
    print(folder, "passed")
