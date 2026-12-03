"""Relocated launcher for the unchanged, hash-checked Windows simulator and actor sources."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent


def setting(name):
    if not os.environ.get(name):
        raise SystemExit(f"Set {name} to the path on your host.")
    path = Path(os.environ[name]).resolve()
    if not path.exists():
        raise SystemExit(f"{name} is unavailable: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", choices=["rule", "b1"])
    parser.add_argument("cohort", choices=["original-error", "original-clean", "refreshed-error", "open-clean"])
    parser.add_argument("--run", required=True, help="New directory name under the extracted policy_b/runs directory.")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if Path(args.run).name != args.run or args.run in {".", ".."}:
        parser.error("--run must be a directory name.")
    script, split = {"original-error": ("run_pairs.py", "error"), "original-clean": ("run_pairs.py", "clean"),
                     "refreshed-error": ("run_error_reference_restore.py", "error"),
                     "open-clean": ("run_clean_reference_settle.py", "clean")}[args.cohort]
    if args.start < 0 or args.count < 1 or args.start + args.count > (240 if split == "error" else 50):
        parser.error("The requested range is outside the chosen cohort.")
    cache = setting("JINT_RB_ROOT")
    sim = setting("JINT_SIM_PYTHON")
    run = HERE / "policy_b" / "runs" / args.run
    if run.exists():
        parser.error("The run directory already exists.")
    env = dict(os.environ, JINT_RB_ROOT=str(cache), PYTHONDONTWRITEBYTECODE="1",
               PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    cmd = [str(sim), "-B", "-X", "utf8", str(HERE / "study_b" / script),
           "--split", split, "--start", str(args.start), "--count", str(args.count), "--out", str(run / "episodes")]
    if args.actor == "b1":
        source = HERE / "policy_b"
        manifest = json.loads((source / "freeze.json").read_bytes())
        for name, digest in manifest["files"].items():
            if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Frozen actor source changed: {name}")
        actor = [str(setting("JINT_ACTOR_PYTHON")), "-B", "-X", "utf8", str(source / "qwen_bridge.py"),
                 "--base", str(setting("JINT_QWEN_BASE")), "--adapter", str(setting("JINT_B1_ADAPTER")),
                 "--selection", str(setting("JINT_B1_SELECTION")), "--out", str(run / "traces")]
        cmd.extend(["--bridge", json.dumps(actor)])
    run.mkdir(parents=True)
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
