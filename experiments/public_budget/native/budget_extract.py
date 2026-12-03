"""Build a compact table of 1,160 run records from the frozen public-task pair manifests."""
import csv
from hashlib import sha256
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[1]
SAVE=HERE.parent/"diagnostics"/"public_budget"
COHORTS={
    "frozen_error":("error","main","main_rule","final",240),
    "frozen_clean":("clean","main","main_rule","final",50),
    "sync_error":("error","sensitivity","error_sensitivity_rule","error_sensitivity",240),
    "open_clean":("clean","sensitivity","clean_sensitivity_rule","clean_sensitivity",50),
}


def read_verified(path,digest):
    blob=path.read_bytes()
    assert sha256(blob).hexdigest()==digest
    return json.loads(blob)


def main():
    records=[]
    for cohort,(split,analysis,rule_dir,b1_dir,count) in COHORTS.items():
        with (STUDY/"analysis"/analysis/"external_pairs.csv").open(encoding="utf8",newline="") as file:
            rows=[r for r in csv.DictReader(file) if r["split"]==split]
        assert len(rows)==count
        for row in rows:
            index=int(row["index"])
            filename=f"{split}_{index:04}.json"
            pair={}
            for arm,path in (("rule",STUDY/"study_b"/rule_dir/filename),
                             ("b1",STUDY/"policy_b"/b1_dir/"episodes"/filename)):
                episode=read_verified(path,row[arm+"_sha256"])
                assert episode["infra_valid"] and episode["index"]==index
                assert episode["complete"]==(row[arm+"_complete"]=="True")
                assert episode["initial_obs_digest"]==row["first_obs_sha256"]
                assert episode["initial_sim_digest"]==row["first_state_sha256"]
                decisions=[]
                for d in episode["decisions"]:
                    a=d["action"]
                    tool=a.get("tool")
                    decisions.append([tool,a.get("object"),d["start"],d["end"]])
                pair[arm]=dict(actions=decisions,complete=episode["complete"],termination=episode["termination"],
                               sha256=row[arm+"_sha256"])
            p=STUDY/"study_b"/rule_dir/filename
            initial=json.loads(p.read_bytes())["decisions"][0]["obs"]["objects"]
            indicators={entry["name"]:bool(entry["at_target_xy"]) for entry in initial}
            assert sum(not value for value in indicators.values())==int(row["unsorted"])
            records.append(dict(cohort=cohort,index=index,xy=indicators,pair=pair))
    SAVE.mkdir(exist_ok=True,parents=True)
    (SAVE/"paired_calls.json").write_text(json.dumps(records,separators=(",",":")),"utf8")
    stops=[]
    baseline=STUDY/"revision_02/branch_probe"
    hist=json.loads((baseline/"result_manifest.json").read_bytes())
    for entry in json.loads((baseline/"roster.json").read_bytes()):
        cohort,index=entry["condition"],entry["index"]
        prior=read_verified(STUDY/entry["prior_path"],entry["prior_sha256"])
        assert prior["deterministic_replay_hashes"]==[entry["branch_sha256"]]*2
        rule,= [r["pair"]["rule"] for r in records if r["cohort"]==cohort and r["index"]==index]
        candidates={}
        for obj in ("milk","bread","cereal","can"):
            name=f"runs/{cohort}/{index:04}_{obj}.json"
            actual=read_verified(baseline/name,hist[name])
            assert actual["state_sha256"]==entry["branch_sha256"]
            first=actual["continuation"][0]
            candidates[obj]=[actual["end_steps"],actual["complete"],first["view_sha256"],first["receipt"]["outcome"]]
        stops.append(dict(cohort=cohort,index=index,actor_sha256=entry["actor_sha256"],
                          verified_branch_sha256=entry["branch_sha256"],previous_rule_sha256=entry["prior_sha256"],
                          reset_complete=rule["complete"],rule_completed=prior["recovered"],
                          allowed_steps=prior["allowed_steps"],allowed_calls=prior["allowed_calls"],
                          immediate_candidates=candidates))
    (SAVE/"all_stops.json").write_text(json.dumps(stops,separators=(",",":")),"utf8")


if __name__=="__main__":main()
