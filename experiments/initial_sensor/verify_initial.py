"""Check the 16 reset-decision transcripts using only the evidence packet."""
from collections import Counter
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def main():
    for n,h in json.loads((HERE/"sha256.json").read_bytes()).items():
        assert Path(n).name==n and hashlib.sha256((HERE/n).read_bytes()).hexdigest()==h
    pack=json.loads((HERE/"reset_decisions.json").read_bytes());records=pack["records"]; calls=pack["calls"]
    assert len(records)==8 and len(calls)==16
    counts={};pairs={a:{"input_diff":0,"tool_diff":0,"tokens_diff":0} for a in ["original","scan"]}
    for label,rec in records.items():
        assert rec["view"]["history"]==[] and rec["scan"]["sample_sim_time_s"]==0 and len(rec["scan"]["range_m"])==9
        assert len(rec["normalized_reset_sha256"])==64
        v=rec["view"]
        for arm in ["original","scan"]:
            r=calls[label+"-"+arm]
            assert r["case"]==label and r["arm"]==arm and r["identity"]==pack["policy"]
            assert r["source_episode"]==rec["source_episode"] and r["view_sha256"]==digest(v)
            if arm=="original":assert r["prompt_ids"]==rec["original_prompt_ids"]
            assert len(r["generated_ids"])==len(r["rollout_logprobs"]) and 1<=len(r["generated_ids"])<=256
            if r["valid_schema"]:
                assert r["action"]==json.loads(r["raw"]) and r["action"]["name"]==r["choice"] and r["choice"] in {x["name"] for x in v["tools"]}
            k=label[-2:]+"/"+arm; counts.setdefault(k,Counter())[r["choice"]]+=1
            if arm=="original":
                assert "front_planar_range_scan" not in v["observation"]
                v["observation"]["front_planar_range_scan"]=rec["scan"]
    for layout in ["L01","L02","L03","L04"]:
        for variant in pairs:
            a=calls[layout+"-C1-"+variant];b=calls[layout+"-C4-"+variant]
            pairs[variant]["input_diff"]+=a["prompt_ids"]!=b["prompt_ids"]
            pairs[variant]["tool_diff"]+=a["choice"]!=b["choice"]
            pairs[variant]["tokens_diff"]+=a["generated_ids"]!=b["generated_ids"]
    assert pairs["original"]["input_diff"]==0
    print(json.dumps({"orders":8,"generations":16,"paired_layouts":4,"pairs":pairs,"counts":counts},indent=2,sort_keys=True))
if __name__=="__main__":main()
