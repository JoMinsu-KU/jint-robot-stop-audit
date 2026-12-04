"""Run the seven offline reproduction checks and compare their outputs with results/."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from verify_payloads import verify
CHECKS = {
    "methods": "smoke.py",
    "stop_decisions": "review_replay.py",
    "cell_replay": "validate.py",
    "decision_probes": "verify_decisions.py",
    "initial_sensor": "verify_initial.py",
    "native_layouts": "recount.py",
    "public_budget": "budget_review.py",
}


def recount(name, script, scratch):
    folder = ROOT / "experiments" / name
    command = [sys.executable, "-I", "-B", "-X", "utf8", script]
    detailed_budget = scratch / "public_budget.json"
    if name == "public_budget":
        command.extend(["--output", str(detailed_budget)])
    process = subprocess.run(command, cwd=folder, capture_output=True,
                             text=True, encoding="utf-8")
    if process.returncode:
        raise RuntimeError(f"{name} exited with code {process.returncode}\n"
                           f"{process.stdout}{process.stderr}")
    if name == "methods":
        # The geometry routine prints a diagnostic before the final JSON.
        result = json.loads(process.stdout.strip().splitlines()[-1])
        geometry = json.loads((folder / "geometry/geometry_results.json").read_bytes())
        result["unique_edge_signatures"] = geometry["unique_edge_signatures"]
        result["clear_path_histogram"] = geometry["histogram"]
        return result
    if name == "public_budget":
        return json.loads(detailed_budget.read_bytes())
    return json.loads(process.stdout)


def serialize(result):
    return (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-results", action="store_true",
                        help="replace expected results after every check executes successfully")
    args = parser.parse_args()
    verify()
    extra = ROOT / "analyses" / "decision_time"
    receipt = json.loads((ROOT / "provenance_submission.json").read_bytes())["additional_package"]
    if hashlib.sha256((extra / "fingerprints.json").read_bytes()).hexdigest() != receipt["fingerprints_sha256"]:
        raise ValueError("Additional evidence manifest differs from the published digest")
    subprocess.run([sys.executable, "-I", "-B", "verify.py"], cwd=extra, check=True)
    results = ROOT / "results"
    computed = {}
    with TemporaryDirectory(prefix="stop_audit_") as tmp:
        for name, script in CHECKS.items():
            computed[name] = serialize(recount(name, script, Path(tmp)))
            print(f"Recomputed {name}", flush=True)
    if args.write_results:
        results.mkdir(exist_ok=True)
        for name, data in computed.items():
            (results / (name + ".json")).write_bytes(data)
        print(f"Wrote {len(computed)} result files.")
        return 0
    mismatches = []
    for name, data in computed.items():
        reference = results / (name + ".json")
        if not reference.is_file():
            mismatches.append(f"Missing results/{name}.json")
            continue
        expected = serialize(json.loads(reference.read_bytes()))
        if data != expected:
            mismatches.append(f"results/{name}.json differs: "
                              f"expected {hashlib.sha256(expected).hexdigest()}, "
                              f"computed {hashlib.sha256(data).hexdigest()}")
    if mismatches:
        print("\n".join(mismatches), file=sys.stderr)
        return 1
    print(f"All {len(computed)} result files match.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
