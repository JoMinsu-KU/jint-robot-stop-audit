"""Post hoc scan-only route probe. Reads two existing evidence ZIPs; no simulation or dependencies.

python -I -B scan_route_control.py JINT_Decision_Probe_Records.zip JINT_Review_Evidence.zip --out scan_route_results.json
"""
import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import median
from zipfile import ZipFile


def member(path, name):
    with ZipFile(path) as z:
        raw = z.read(name)
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def segment_clear(start, end, boxes):
    """Slab intersection against the closed, 0.24 m-expanded rectangles in the frozen contract."""
    for low, high in boxes:
        t0, t1 = 0., 1.
        for axis in (0, 1):
            delta = end[axis] - start[axis]
            left, right = low[axis] - .24, high[axis] + .24
            if abs(delta) < 1e-12:
                if not left <= start[axis] <= right:
                    break
            else:
                u, v = sorted(((left - start[axis])/delta, (right - start[axis])/delta))
                t0, t1 = max(t0, u), min(t1, v)
                if t0 > t1:
                    break
        else:
            return False
    return True


def reference_route_count(state):
    """Evaluation-side label; never used as a held-out input to the selector."""
    paths = [[state["amr"], *order, state["dock"]]
             for size in range(3) for order in permutations(state["waypoints"], size)]
    assert len(state["waypoints"]) == 2 and len(paths) == 5
    return sum(all(segment_clear(a, b, state["boxes"]) for a, b in zip(path, path[1:])) for path in paths)


def n_returns(ranges):
    assert len(ranges) == 9 and all(math.isfinite(x) and 0 <= x <= 1 for x in ranges)
    return sum(x < 1 for x in ranges)


def fit(training):
    medians = {label: median([n_returns(r["ranges_m"]) for r in training if r["route"] == label])
               for label in ("open", "closed")}
    if medians["open"] == medians["closed"]:
        raise ValueError("No separation between training class medians")
    return {"medians": medians, "midpoint": (medians["open"] + medians["closed"]) / 2}


def predict(ranges, model):
    # The held-out call receives only the scan ranges and the model fitted on other layouts.
    count = n_returns(ranges)
    open_below = model["medians"]["open"] < model["medians"]["closed"]
    if count == model["midpoint"]:
        return "closed"
    return "open" if (count < model["midpoint"]) == open_below else "closed"


def audit(scans_path, evidence_path):
    payload, scans_sha = member(scans_path, "decision_records.json")
    evidence, truth_sha = member(evidence_path, "evidence.json")
    stops = {s["id"]: s for s in evidence["cell"]["stops"] if s["series"] == "cell_pinn"}
    rows = []
    for key, case in sorted(payload["records"].items()):
        if not key.startswith("late-"):
            continue
        stop = stops[key.removeprefix("late-")]
        if stop["source_sha"] != case["source_episode"]:
            raise ValueError(f"Unmatched source record in {key}")
        scan = case["scan"]
        assert scan["unit"] == "m" and scan["max_range_m"] == 1 and scan["ray_angles_deg"] == list(range(-60,61,15))
        options = reference_route_count(stop["before"])
        rows.append({"slot": stop["id"], "layout": stop["layout"], "ranges_m": scan["range_m"],
                     "source_episode_sha256": case["source_episode"], "permitted_routes_at_issue": options,
                     "route": "open" if options > 0 else "closed"})
    layouts = sorted({row["layout"] for row in rows})
    assert len(layouts) == 4 and len(rows) == 8
    folds, calls = [], []
    for layout in layouts:
        training = [r for r in rows if r["layout"] != layout]
        test = [r for r in rows if r["layout"] == layout]
        assert len(training) == 6 and len(test) == 2
        model = fit(training)
        folds.append({"held_out": layout, "training_layouts": sorted({r["layout"] for r in training}), **model})
        for r in test:
            label = predict(r["ranges_m"], model)
            calls.append({**r, "short_returns": n_returns(r["ranges_m"]), "prediction": label,
                          "offline_choice": "replan" if label == "open" else "stop",
                          "correct": label == r["route"]})
    confusion = Counter((r["route"],r["prediction"]) for r in calls)
    return {"analysis": "post hoc leave-one-layout-out scan-only offline route probe",
            "target": "at least one clear route to dock on the five-path, fixed-margin graph",
            "inputs": {"decision_records.json": scans_sha, "evidence.json": truth_sha},
            "scope": "The eight post-approach scans contain only two distinct range vectors; actions were not dispatched.",
            "folds": folds, "decisions": calls, "correct": sum(r["correct"] for r in calls), "total": len(calls),
            "unique_scans": len({tuple(r["ranges_m"]) for r in calls}),
            "confusion_truth_by_prediction": {a:{b:confusion[a,b] for b in ("open","closed")} for a in ("open","closed")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decision_records", type=Path)
    parser.add_argument("review_evidence", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(args.decision_records, args.review_evidence), indent=2, ensure_ascii=True) + "\n"
    if args.out:
        args.out.write_bytes(report.encode("utf-8"))
    else:
        print(report, end="")
