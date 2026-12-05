"""Fail closed on paired physical, public and model traces from the historical arms."""
import argparse
from collections import Counter
from pathlib import Path
from rules import digest, file_hash, read, save

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent.parent


def ledger(folder):
    rows={}
    for f in sorted(folder.rglob("decisions-*.jsonl")):
        with f.open(encoding="utf8") as lines:
            for line in lines:
                import json
                row=json.loads(line)
                decision=row["decision"]
                tr=decision["trace"]
                key=(decision["episode_id"],decision["decision_index"])
                state=(digest(tr["prompt_token_ids"]),digest(tr["generated_token_ids"]),decision["raw_output"])
                if key in rows and rows[key]!=state:
                    raise ValueError("Historical duplicate inference differs")
                rows[key]=state
    if not rows:raise ValueError("Missing historical generation ledgers")
    return rows


def compare(root,cohort,split,arm):
    label="final" if cohort=="direct" else ("error_sensitivity" if split=="error" else "clean_sensitivity")
    oldroot=(STUDY/"policy_b"/label/"episodes" if arm=="base" else STUDY/"study_b"/("main_rule" if cohort=="direct" else label+"_rule"))
    n=240 if split=="error" else 50
    oldtrace=ledger(STUDY/"policy_b"/label/"traces") if arm=="base" else {}
    matches=Counter()
    for i in range(n):
        old=read(oldroot/f"{split}_{i:04}.json")
        new=read(root/arm/cohort/split/"500"/f"episode_{i:04}.json")
        assert old["infra_valid"] and new["scene_key"]==(old["scene"] or f"clean_{i:04}")
        assert (new["seed"],new["initial_sim"],new["complete"],new["steps"])==(old["seed"],old["initial_sim_digest"],old["complete"],old["steps"])
        assert len(old["decisions"])==len(new["decisions"])
        for k,(o,d) in enumerate(zip(old["decisions"],new["decisions"])):
            action={kk:vv for kk,vv in d["action"].items() if kk!="reason"}
            assert (o["decision"],o["start"],o["end"],o["obs"],o["action"],o["receipt"])==(k,d["start"],d["end"],d["obs"],action,d["receipt"])
            if arm=="base":
                actor=d["actor"]
                assert (actor["prompt_sha256"],actor["output_sha256"],actor["raw"])==oldtrace[old["episode_id"],k]
                matches["generated_decisions"]+=1
            matches["physical_decisions"]+=1
        matches["episodes"]+=1
    return dict(matches)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    counts={f"{arm}/{cohort}/{split}":compare(a.episodes,cohort,split,arm) for arm in ("base","rule") for cohort in ("direct","refreshed") for split in ("error","clean")}
    save(a.out,{"verified":counts})


if __name__=="__main__":
    main()

