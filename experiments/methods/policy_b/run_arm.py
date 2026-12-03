"""Launch the isolated environment and one persistent authenticated CUDA actor."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SIM = Path("D:/JINT_StopStudy_20261203/RecoverBench/venv/Scripts/python.exe")
GPU = Path("D:/PI-LAM-runtime/venvs/learning/Scripts/python.exe")
SHARED = HERE.parent / "study_b"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev_clean", "dev_error", "error", "clean"], required=True)
    parser.add_argument("--run", type=Path, required=True, help="New or resumable directory within policy_b")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=100000)
    args = parser.parse_args()
    out = (HERE / args.run).resolve()
    out.relative_to(HERE)
    if not args.split.startswith("dev"):
        expected = json.loads((HERE / "freeze.json").read_text(encoding="utf-8"))
        for name, sha in expected["files"].items():
            if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != sha:
                raise RuntimeError(f"Policy freeze mismatch in {name}")
    out.mkdir(parents=True, exist_ok=True)
    bridge = [str(GPU), "-B", "-X", "utf8", str(HERE / "qwen_bridge.py"), "--out", str(out / "traces")]
    command = [str(SIM), "-B", "-X", "utf8", str(SHARED / "run_pairs.py"), "--split", args.split,
               "--start", str(args.start), "--count", str(args.count), "--out", str(out / "episodes"),
               "--bridge", json.dumps(bridge)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run(command, check=True, env=env)

if __name__ == "__main__":
    main()
