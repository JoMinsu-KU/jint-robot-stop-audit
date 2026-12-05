"""Public action transformations and the fixed calibration scoring convention."""
import hashlib
import json
import math
from collections import Counter
from decimal import Decimal, localcontext
import os
import tempfile
from pathlib import Path

NAMES = ("milk", "bread", "cereal", "can")
ACTIONS = (*NAMES, "observe", "stop")
STRATEGIES = ("rule", "base", "never_stop", "budget_gate", "set_help", "set_continue", "feedback", "transfer")
J_STRATEGIES = ("base", "never_stop", "budget_gate", "set_help", "set_continue")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    """One producer per arm, with deterministic create-only result files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical(value) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8",newline="\n") as stream:
        stream.write(data)
        tmp=Path(stream.name)
    try:
        os.link(tmp,path)
    finally:
        tmp.unlink()


def action_for(name):
    if name in NAMES:
        return {"tool": "pick_place", "object": name}
    if name not in ("observe", "stop"):
        raise ValueError(name)
    return {"tool": name}


def standard_call(name):
    args = {"object": name} if name in NAMES else ({"reason": "blocked"} if name == "stop" else {})
    return {"name": "pick_place" if name in NAMES else name, "arguments": args}


def prediction_set(probs, q):
    if set(probs) != set(ACTIONS) or any(not 0 <= p <= 1 for p in probs.values()) or not math.isclose(sum(probs.values()), 1, abs_tol=1e-8):
        raise ValueError("Six normalized tool probabilities required")
    threshold=q["minimum_probability"] if isinstance(q,dict) else 1-q
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid quantile")
    return [a for a in ACTIONS if probs[a] >= threshold]


def decide(strategy, base, view, picks, rule, probabilities=None, q=None, duration=None):
    if strategy == "rule":
        return rule(view), None
    if strategy in ("never_stop", "budget_gate") and base["tool"] == "stop":
        if strategy == "budget_gate" and (view["steps_left"] < duration or all(x["at_target_xy"] for x in view["objects"])):
            return base, None
        return rule(view), None
    if strategy in ("set_help", "set_continue") and picks >= 4:
        choices = prediction_set(probabilities, q)
        if len(choices) == 1:
            chosen = choices[0]
        elif len(choices) == 0:
            return base, choices   # Actual unrestricted greedy generation.
        elif strategy == "set_help":
            return {"tool": "stop", "reason": "help"}, choices
        else:
            chosen = max((a for a in choices if a != "stop"), key=probabilities.__getitem__)
        act = action_for(chosen)
        if chosen == "stop":
            act["reason"] = "blocked"
        return act, choices
    return base, None


def feedback(trace, current):
    picked = {}
    confirmed = set()
    history = []
    for row in trace:
        receipt = row["receipt"]
        obj = receipt["object"]
        if receipt["tool"] == "pick_place" and obj in NAMES:
            picked[obj] = row["end"] - row["start"]
            if receipt["outcome"] == "at_target_xy":
                confirmed.add(obj)
        history.append(dict(receipt, duration_steps=row["end"] - row["start"]))
        # Any subsequent public observation can confirm a previously picked object.
        confirmed.update(o["name"] for o in row["after_objects"] if o["at_target_xy"] and o["name"] in picked)
    confirmed.update(o["name"] for o in current["objects"] if o["at_target_xy"] and o["name"] in picked)
    return {"full_receipts": history, "picked_without_target_confirmation": [n for n in NAMES if n in picked and n not in confirmed], "latest_pick_steps": picked}


def sampled_decision(episode):
    eligible = [d for d in episode["decisions"] if d["n_picks_before"] >= 4]
    if not eligible:
        return None
    # A public, seeded hash priority gives one outcome-blind draw for each episode.
    return min(eligible, key=lambda d: digest(["random-decision-2026-12", episode["cohort"], episode["split"], episode["scene_key"], d["j"]]))


def fit_quantile(calibration):
    if not calibration:
        raise ValueError("No fully classified calibration decision")
    scores = []
    for row in calibration:
        if row["split"] != "train" or not row["complete_truth"] or not row["targets"]:
            raise ValueError("A calibrator must use complete training truth")
        prediction_set(row["probabilities"], 1.)
        scores.append(max(row["probabilities"][y] for y in row["targets"]))
    # ceil(.85*(n+1)), using integer arithmetic, +infinity effectively q=1.
    k = (85 * (len(scores) + 1) + 99) // 100
    threshold=sorted(scores,reverse=True)[k-1] if k<=len(scores) else 0.
    with localcontext() as context:
        context.prec=400
        q_dec=str(1-Decimal(str(threshold)))
    return {"n":len(scores),"k":k,"q":1-threshold,"q_decimal":q_dec,"minimum_probability":threshold}


def training_duration(episodes):
    task, xy = [], []
    for ep in episodes:
        if ep["split"] != "train" or ep["strategy"] != "rule":
            raise ValueError("Durations require rule executions on training starts")
        for d in ep["decisions"]:
            if d["receipt"]["tool"] != "pick_place":
                continue
            steps = d["end"] - d["start"]
            if d["success_after"]:
                task.append(steps)
            if d["receipt"]["outcome"] == "at_target_xy":
                xy.append(steps)
    if not task or not xy:
        raise ValueError("No measured completion or horizontal arrival during a training pick")
    return {"d_train": min(task), "minimum_xy_pick_steps": min(xy), "n_task_finishing_picks": len(task), "n_xy_receipts": len(xy)}

