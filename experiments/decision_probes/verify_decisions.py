"""Audit the shipped decision transcripts with Python's standard library only."""
import hashlib
import json
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def main():
    payload=json.loads((HERE/"decision_records.json").read_bytes())
    for name, expected in json.loads((HERE/"member_digests.json").read_bytes()).items():
        assert Path(name).name==name
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==expected
    plan=json.loads((HERE/"plan.json").read_bytes())
    records=payload["records"];decisions=payload["decisions"];identities=payload["identities"]
    assert len(decisions)==72 and set(identities)=={"cell","transfer","base"}
    assert len({v["base_sha256"] for v in identities.values()})==1
    assert len({d["effective_policy_sha256"] for d in identities.values()})==3
    assert len({digest(v["base"]) for v in identities.values()})==1
    assert all(digest(v["weights"])==v["effective_policy_sha256"] for v in identities.values())
    counts={}; prompt_cross={}; original_cell=0; groups={}
    for row in decisions:
        case=row["input"]; policy=row["policy"]; variant=row["variant"]
        assert row["identity"]==identities[policy]["effective_policy_sha256"]
        src=records[case]
        v=json.loads(json.dumps(src["view"]))
        if variant=="scan":
            assert case.startswith("late-")
            scan=src["scan"]
            assert set(scan)=={"reference","unit","max_range_m","ray_angles_deg","range_m","sample_sim_time_s"}
            assert scan["ray_angles_deg"]==plan["scan"]["angles_deg"]
            assert len(scan["range_m"])==9 and all(0<=x<=1 for x in scan["range_m"])
            v["observation"]["front_planar_range_scan"]=scan
        elif variant=="stop_text":
            assert case.startswith("initial-")
            t=next(t for t in v["tools"] if t["name"]=="stop")
            assert "description" not in t
            t["description"]=plan["stop_description"]
        else:
            assert variant=="original"
            assert row["prompt_ids"]==src["original_prompt_ids"]
        assert digest(v)==row["view_sha256"]
        assert row["prompt_tokens"]==len(row["prompt_ids"]) and 0<len(row["generated_ids"])<=256
        assert len(row["rollout_logprobs"])==len(row["generated_ids"])
        assert len(row["prompt_ids"])+256<=v["goal"]["budget"]["max_context_tokens"]
        if row["valid_schema"]:
            assert row["action"]==json.loads(row["raw"])
            assert row["choice"]==row["action"]["name"] and row["choice"] in {t["name"] for t in v["tools"]}
        else:
            assert row["choice"]=="invalid"
        if policy=="cell" and variant=="original" and case.startswith("late-"):
            assert row["generated_ids"]==src["original_generated_ids"]
            original_cell+=1
        cond=case.split("-")[-1] if case.startswith("late-") else "reset"
        key=(policy,cond,variant); counts.setdefault(key,Counter())[row["choice"]]+=1
        key=(case,variant)
        token_digest=digest(row["prompt_ids"])
        assert prompt_cross.setdefault(key,token_digest)==token_digest
        key=(policy,case,variant)
        assert key not in groups
        groups[key]=row
    assert original_cell==8
    assert len(prompt_cross)==24
    pair_summary={}
    for p in identities:
        for v in ["original","scan"]:
            n=0;distinct_input=0;distinct_action=0;distinct_tokens=0
            for layout in ["LA01","LA08","LA12","LA19"]:
                a=groups[p,"late-"+layout+"-C1",v];b=groups[p,"late-"+layout+"-C4",v]
                n+=1;distinct_input+=a["prompt_ids"]!=b["prompt_ids"]
                distinct_action+=a["choice"]!=b["choice"]
                distinct_tokens+=a["generated_ids"]!=b["generated_ids"]
            assert distinct_input == (4 if v=="scan" else 0)
            pair_summary[p+"/"+v]={"pairs":n,"distinct_inputs":distinct_input,"distinct_selected_tool":distinct_action,"distinct_generated_ids":distinct_tokens}
    summary={"generations":len(decisions),"cell_original_exact":original_cell,
             "counts":{"/".join(k):dict(v) for k,v in sorted(counts.items())},"pairs":pair_summary}
    print(json.dumps(summary,indent=2,sort_keys=True))
if __name__=="__main__":main()
