"""Independently verify the closed search frontier and historical checks for every stop."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path

ACTIONS = ("milk","bread","cereal","can","observe")

def read(path):
    return json.loads(path.read_bytes())

def verify(root):
    manifest = read(root/"manifest.json")
    roster = manifest["roster"]
    assert len(roster)==106
    counts = defaultdict(Counter)
    immediate = short = 0
    file_manifest = {}
    for case in roster:
        name = f"{case['cohort']}_{case['index']:04d}"
        folder = root/"cases"/name
        result = read(folder/"stop.json")
        paths = {}
        for path in [*folder.glob("*.json")]:
            data = path.read_bytes()
            file_manifest[path.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()
            if path.name == "stop.json":
                continue
            record = json.loads(data)
            key = tuple(record["program"])
            assert path.stem == "".join(str(ACTIONS.index(a)) for a in key) and key not in paths
            if record["status"] == "valid":
                assert record["branch"] == case["verified_branch_sha256"] and len(key) == len(record["steps"])
                before = 500-case["allowed_steps"]
                for n,(step,action) in enumerate(zip(record["steps"],key)):
                    assert step["before"] == before and before < step["end"] <= 500
                    assert step["action"] == ({"tool":"observe"} if action=="observe" else {"tool":"pick_place","object":action})
                    if step["success"]:
                        assert n == len(key)-1
                    before = step["end"]
                assert record["complete"] == record["steps"][-1]["success"] and record["end_step"] == before
                assert record["can_extend"] == (not record["complete"] and before<500 and len(key)<case["allowed_calls"])
            paths[key] = record
        queue = deque((a,) for a in ACTIONS)
        visited = errors = 0
        release = win = False
        while queue and visited < 5000:
            key = queue.popleft()
            row = paths[key]
            visited += 1
            if row["status"] != "valid":
                errors += 1
                continue
            release |= row["release_passed"]
            if row["complete"]:
                win = True
                assert list(key)==result["witness"]
                break
            if row["can_extend"]:
                queue.extend(key+(a,) for a in ACTIONS)
        label = "W" if win else "U" if queue or errors else "I"
        assert visited==result["visited"] and errors==result["invalid"] and len(queue)==result["pending"]
        assert label==result["label"] and result["all_checks"] and result["release_passed"]==release
        for a,original in case["first"].items():
            h = paths[(a,)]["steps"][0]
            assert (h["end"],h["success"],h["view"],h["outcome"]) == tuple(original[k] for k in ("end","success","view","outcome"))
            immediate += 1
        assert not result["prior_witness"] or label=="W"
        if name=="frozen_error_0040":
            for seq,expected in [(("bread",),459),(("observe","bread"),460)]:
                assert paths[seq]["complete"] and paths[seq]["end_step"]==expected
        short += result["short_cases_matched"]
        group = counts[case["cohort"]]
        group[label] += 1
        group["programs"] += len(paths)
        group["exclusions_all_first_deadline"] += int(label=="I" and result["all_first_deadline"])
        group["exclusions_release_traversed"] += int(label=="I" and release)
        group["truncated"] += int(result["cutoff"])
        group["historical_exclusions_reproduced"] += int(case["allowed_steps"]<29 and label=="I")
        group["source_reset_succeeded_"+label] += int(case["reset_complete"])
    assert (immediate,short)==(424,863)
    assert [counts[k]["historical_exclusions_reproduced"] for k in ("frozen_error","sync_error","open_clean")]==[14,12,1]
    return {"cases":106,"first_actions_matched":immediate,"historical_short_programs_matched":short,"cohorts":counts},file_manifest

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    summary,files=verify(args.work)
    args.output.mkdir(exist_ok=True,parents=True)
    for name,obj in (("continuation_results.json",summary),("continuation_file_hashes.json",files)):
        path=args.output/name
        data=(json.dumps(obj,indent=2,sort_keys=True)+"\n").encode()
        if path.exists() and path.read_bytes()!=data:
            raise ValueError("Conflicting results at "+str(path))
        if not path.exists():
            path.write_bytes(data)
    print(json.dumps(summary))
