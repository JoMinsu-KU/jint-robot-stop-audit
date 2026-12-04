"""Validate the original 424 forced-pick traces and distinguish their first and final endpoints.

For the packaged data, run: python -I -B verify_endpoints.py
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OBJECTS=("milk","bread","cereal","can")
def read(path):
    return json.loads(path.read_bytes())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def count(root):
    roster=read(root/"published_stop_roster.json")
    manifest=read(root/"branch_manifest.json")
    groups={}; details=[]
    for row in roster:
        group=row["cohort"];idx=row["index"]
        counts=groups.setdefault(group,Counter());counts["stops"]+=1
        ended=[]; whole=[]
        for obj in OBJECTS:
            member=f"runs/{group}/{idx:04}_{obj}.json"
            path=root/member
            assert digest(path)==manifest[member]
            rec=read(path); h=rec["continuation"][0]; first_complete=len(rec["continuation"])==1 and rec["complete"]
            assert rec["status"]=="valid" and rec["state_sha256"]==row["verified_branch_sha256"]
            assert (rec["condition"],rec["index"],rec["starter"])==(group,idx,obj)
            assert h["action"]=={"tool":"pick_place","object":obj}
            assert h["start"]==500-row["allowed_steps"] and h["end"]<=rec["end_steps"]<=500
            val=row["immediate_candidates"][obj]
            assert val==[rec["end_steps"],rec["complete"],h["view_sha256"],h["receipt"]["outcome"]]
            assert bool(rec["complete"]) is False or rec["end_steps"]==rec["continuation"][-1]["end"]
            counts["first_actions"]+=1
            counts["first_ended_before_deadline"]+=h["end"]<500
            counts["different_endpoints"]+=h["end"]!=rec["end_steps"]
            counts["different_success"]+=first_complete!=rec["complete"]
            details.append({"cohort":group,"snapshot":idx,"object":obj,"start":h["start"],"first_end":h["end"],
                            "whole_branch_end":rec["end_steps"],"first_complete":first_complete,
                            "whole_branch_complete":rec["complete"],"first_view_sha256":h["view_sha256"],
                            "first_receipt":h["receipt"]["outcome"],"source_sha256":manifest[member]})
            ended.append(h["end"]);whole.append(rec["end_steps"])
        counts["all_four_first_end_at_deadline"]+=min(ended)==500
        counts["at_least_one_first_ends_before_deadline"]+=min(ended)<500
        counts["all_four_whole_branches_end_at_deadline"]+=min(whole)==500
    aggregate=Counter()
    for c in groups.values():aggregate.update(c)
    assert aggregate["first_actions"]==424 and aggregate["stops"]==106
    return {"units":"stopping decisions and first forced object-specific picks on the fixed roster",
            "published_roster_sha256":digest(root/"published_stop_roster.json"),
            "original_branch_manifest_sha256":digest(root/"branch_manifest.json"),"groups":groups,"overall":aggregate},details
if __name__=="__main__":
    print("Checking archived first and last endpoints.")
    summary, details=count(ROOT)
    assert summary==read(ROOT/"summary.json")
    assert details==read(ROOT/"first_actions.json")
    print(json.dumps(summary,indent=2))
