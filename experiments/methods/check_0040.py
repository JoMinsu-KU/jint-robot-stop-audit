"""Optional native MuJoCo replay using local released inputs, without model inference."""
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
if not os.environ.get("JINT_RB_ROOT"):
    raise SystemExit("Set JINT_RB_ROOT to your prepared RecoverBench installation.")
sys.path.insert(0, str(ROOT / "revision_02/branch_probe"))
from probe import execute, make


def main():
    entries = json.loads((ROOT / "revision_02/branch_probe/roster.json").read_bytes())
    entry = next(row for row in entries if row["condition"] == "frozen_error" and row["index"] == 40)
    env, wrapper = make()
    try:
        results = {}
        for action, end in (("bread", 459), ("observe", 460)):
            result = execute(env, wrapper, entry, action)
            assert result["complete"] and result["allowed_steps"] == 141 and result["allowed_calls"] == 8
            assert result["end_steps"] == end
            results[action] = {k: result[k] for k in ("complete", "initial_step", "end_steps", "allowed_calls", "allowed_steps", "used_steps")}
        print(json.dumps(results, sort_keys=True))
    finally:
        env.close()


if __name__ == "__main__":
    main()
