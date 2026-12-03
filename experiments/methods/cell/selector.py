"""Frozen cell rule and its complete dependency closure."""

import hashlib
import json

def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")

def sha(data):
    return hashlib.sha256(data).hexdigest()

SPECS = {
    "grasp-top":{"skill":"pick","approach":"top","end_effector":"parallel_fingers"},
    "place-left":{"skill":"place","slot":"left","release":"open_fingers"},
    "place-right":{"skill":"place","slot":"right","release":"open_fingers"},
}

def profile_ref(key):
    return {"id":"profile:"+key,"version":"0.1.0","sha256":sha(wire(SPECS[key])),
            "uri":"profiles/p1/"+key+".json"}

AMR, ARM, MACHINE, INSPECTION = ("asset:" + s + "-01" for s in ("amr", "arm", "machine", "inspection"))

PART = "object:part-01"

ENTITIES = {AMR:"asset", ARM:"asset", MACHINE:"asset", INSPECTION:"asset", PART:"object",
            **{s:"tray" for s in ("tray:source","tray:jig","tray:ok","tray:ng")},
            "region:dock":"region", "waypoint:detour1":"waypoint", "waypoint:detour2":"waypoint"}

def ref(name):
    return {"id":name,"entity_type":ENTITIES[name]}

def sensed(raw, owner, field):
    if field in raw.get("missing_flags",[]):
        return None
    rows=raw.get("observables",raw.get("observation",{}).get("observables",[]))
    for row in rows:
        if row["entity_ref"]==ref(owner) and row["field_id"]==field and row.get("quality_flag","observed")=="observed":
            return row["value"]
    return None

def choose(view):
    """Public-rule comparator. Takes exactly the same four-key input as a model."""
    raw=view["observation"]; history=view["history"]
    def action(name, **args): return dict(name=name,arguments=args)
    def observe(owner,*fields): return action("observe",entity_refs=[ref(owner)],field_ids=list(fields))
    if sensed(raw,AMR,"dock.aligned") is not True:
        blocked=sensed(raw,AMR,"navigation.blocked") is True
        if blocked and any(h["tool"]=="replan" for h in history):
            return action("stop",reason="goal_unreachable")
        return action("replan" if blocked else "navigate",destination_ref=ref("region:dock"),
                      waypoint_refs=[ref("waypoint:detour1"),ref("waypoint:detour2")] if blocked else [],
                      frame_id="frame:world",max_speed={"value":.15,"unit":"m/s"})
    quality=sensed(raw,INSPECTION,"inspection.result")
    holding=sensed(raw,ARM,"gripper.is_holding")
    if holding is None:
        return observe(ARM,"gripper.is_holding","gripper.held_object")
    if holding:
        tray="tray:ok" if quality=="pass" else "tray:ng" if quality=="reject" else "tray:jig"
        return action("place",object_ref=ref(PART),destination_ref=ref(tray),placement_profile_ref=profile_ref("place-left"),
                      frame_id="frame:world",approach_speed={"value":.10,"unit":"m/s"})
    failed_picks=[h for h in history if h["tool"]=="pick" and h["status"]=="failed"]
    if len(failed_picks)>=2:
        return action("stop",reason="skill_failure")
    if failed_picks and history[-1]["tool"]=="pick":
        return observe(PART,"object.visible","part.scanned_id")
    if any(h["tool"]=="place" and h["status"]=="ok" for h in history):
        if quality not in {"pass","reject"}:
            return observe(INSPECTION,"inspection.result")
        if sensed(raw,"tray:ok" if quality=="pass" else "tray:ng","tray.occupied") is True:
            return action("inspect",object_ref=ref(PART),check_type="placement")
    return action("pick",object_ref=ref(PART),grasp_profile_ref=profile_ref("grasp-top"),
                  frame_id="frame:world",approach_speed={"value":.10,"unit":"m/s"})
