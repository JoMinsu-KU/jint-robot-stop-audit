"""Check acquisition components against archived measurements without a GPU or network."""
import hashlib
import json
from pathlib import Path
import runpy

from .cell_stop import canon_state
from .native_layout import measure
from .policy_step import actor_view


DATA = Path(__file__).resolve().parents[1] / "experiments"


def read(path):
    return json.loads(path.read_bytes())


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(wire(value)).hexdigest()


def check_inputs():
    directory = DATA / "decision_probes"
    records = read(directory / "decision_records.json")
    text = read(directory / "plan.json")["stop_description"]
    for call in records["decisions"]:
        rebuilt = actor_view(records["records"][call["input"]], call["variant"], text)
        assert digest(rebuilt) == call["view_sha256"]
    resets = read(DATA / "initial_sensor" / "reset_decisions.json")
    for call in resets["calls"].values():
        rebuilt = actor_view(resets["records"][call["case"]], call["arm"])
        assert digest(rebuilt) == call["view_sha256"]
    return len(records["decisions"]), len(resets["calls"])


def check_state_prefixes():
    counts = []
    for file in sorted((DATA / "cell_replay" / "episodes").glob("*.json")):
        episode = read(file)
        checks = episode["native_run"]["checks"]
        assert len(episode["prefix"]) == len(checks)
        for snapshot, expected in zip(episode["prefix"], checks):
            assert digest(canon_state(snapshot["state"])) == expected["state"]
            assert digest(snapshot["raw"]) == expected["raw"]
        counts.append(len(checks))
    return len(counts), sum(counts)


def check_layouts():
    directory = DATA / "native_layouts"
    segment = runpy.run_path(str(directory / "frozen" / "cell_verification.py"))["segment_clear"]
    paths = sorted((directory / "runs").glob("*.json"))
    for path in paths:
        episode = read(path)
        state_file = directory / episode["initial_state_ref"]["uri"]
        assert hashlib.sha256(state_file.read_bytes()).hexdigest() == episode["initial_state_ref"]["sha256"]
        recorded = episode["geometry"]
        actual = measure(recorded["authored"], read(state_file), episode["case_spec"], segment)
        assert wire(actual) == wire(recorded)
    return len(paths)


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization so all protocol assertions are active.")
    decisions, resets = check_inputs()
    episodes, prefixes = check_state_prefixes()
    layouts = check_layouts()
    assert (decisions, resets, episodes, layouts) == (72, 16, 20, 6)
    print(f"Matched {decisions} decision inputs, {resets} reset inputs, "
          f"{prefixes} state prefixes in {episodes} stop episodes, and {layouts} layouts.")


if __name__ == "__main__":
    main()
