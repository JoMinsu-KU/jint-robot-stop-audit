"""Enumerate bounded macro continuations by replaying every candidate from reset."""
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ACTIONS = ("milk", "bread", "cereal", "can", "observe")
LIMIT = 5000
SOURCE = Path(__file__).resolve()
FILES = ("study_b/posthoc/late_stop.py","study_b/environment.py","study_b/run_pairs.py","study_b/skills.py",
         "revision_02/branch_probe/roster.json","revision_02/branch_probe/result_manifest.json")
def read(path):
    return json.loads(path.read_bytes())
def hd(path):
    return sha256(path.read_bytes()).hexdigest()
def timestamp():
    return datetime.now(timezone.utc).isoformat()
def write(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)
def name(row):
    return f"{row['cohort']}_{row['index']:04d}"
def evidence(study, public):
    baseline = read(public/"all_stops.json")
    sealed = read(study/FILES[-1])
    roster = {(row["condition"],row["index"]):row for row in read(study/FILES[-2])}
    assert len(baseline) == len(roster) == 106
    first = []
    totals = Counter()
    for row in baseline:
        lane, idx = row["cohort"], row["index"]
        source = roster[lane,idx]
        assert source["branch_sha256"] == row["verified_branch_sha256"]
        for k in ("actor","prior"):
            assert hd(study/source[k+"_path"]) == source[k+"_sha256"]
        actor=read(study/source["actor_path"]); prior=read(study/source["prior_path"])
        assert prior["deterministic_replay_hashes"] == [source["branch_sha256"]]*2
        assert (prior["allowed_steps"],prior["allowed_calls"]) == (row["allowed_steps"],row["allowed_calls"])
        assert prior["recovered"] == row["rule_completed"]
        firsts={}
        for pick in ACTIONS[:4]:
            path=study/"revision_02/branch_probe/runs"/lane/f"{idx:04}_{pick}.json"
            assert sealed[path.relative_to(study/"revision_02/branch_probe").as_posix()] == hd(path)
            run=read(path); trace=run["continuation"]; head=trace[0]
            assert run["status"]=="valid" and run["state_sha256"]==source["branch_sha256"]
            assert head["action"] == {"tool":"pick_place","object":pick}
            public_record = row["immediate_candidates"][pick]
            assert public_record==[run["end_steps"],run["complete"],head["view_sha256"],head["receipt"]["outcome"]]
            firsts[pick]={"start":head["start"],"end":head["end"],"view":head["view_sha256"],
                          "success":len(trace)==1 and run["complete"],"outcome":head["receipt"]["outcome"],
                          "whole_branch_end":run["end_steps"],"whole_branch_success":run["complete"],"source":hd(path)}
            totals["different_endpoints"]+=head["end"]!=run["end_steps"]
        totals[lane+"_all_first_deadline"]+=all(h["end"]==500 for h in firsts.values())
        totals["all_first_deadline"]+=all(h["end"]==500 for h in firsts.values())
        first.append(dict(row,actor_path=source["actor_path"],prior_path=source["prior_path"],first=firsts))
    return first,dict(totals)

def freeze(study,public,workspace):
    rows, counts=evidence(study,public)
    manifest={"roster":rows, "historical_first_action_check":counts, "created":timestamp(),
              "source_sha256":hd(SOURCE),"frozen_sha256":{k:hd(study/k) for k in FILES},
              "public_cases_sha256":hd(public/"all_stops.json"),
              "schedule":"FIFO with object order milk, bread, cereal, can, then observe. Expand a nonterminal prefix only when calls and physical steps remain. Each dispatched program independently replays from reset.",
              "target":"Admissible completion within the recorded 12-call and 500-step macro contract. Cases remain distinct across restoration protocols.",
              "cutoff":"After 5000 verified or attempted breadth-first programs without success, an unexhausted stopping-state tree remains unresolved. A winning program need not exhaust its tree. An invalid replay blocks exclusion. Historical comparison failure blocks publication.",
              "comparison":"Independently validate four immediate picks at every stopping state, both bread witnesses on direct case 0040, and match the field content of all 863 historical short-horizon programs, excluding timestamps of distinct invocations.",
              "release_traversed":"A manipulation passed the release phase if at least one physics step of retreat was executed after release. Count exclusions with at least one such admitted pick anywhere in their exhausted tree.",
              "knowledge":"The public immediate candidate endpoints of resulting rule rollouts and historical short-horizon outcomes were inspected before this enumeration. Inspection of the first receipts exposed the endpoint ambiguity; this is exploratory."}
    path=workspace/"manifest.json"
    if path.exists():
        old=read(path)
        for k in manifest.keys()-{"created"}:
            if old[k]!=manifest[k]: raise RuntimeError(f"Changed execution input: {k}")
    else: write(path,manifest)
    return rows

def worker_init(study, public, workspace):
    global STUDY, PUBLIC, WORK, api, ENV, wrapper
    STUDY, PUBLIC, WORK = map(Path,(study,public,workspace))
    scratch=WORK/"workers"/str(os.getpid());scratch.mkdir(parents=True,exist_ok=True)
    tempfile.tempdir=str(scratch)
    sys.path.insert(0,str(STUDY/"study_b/posthoc"))
    import late_stop
    api=late_stop;ENV,wrapper=api.make()

def execute(row, actor, sequence):
    run, history, slot = api.replay(ENV,wrapper,actor,row["cohort"])
    digest=api.bundle_digest(api.state_at_branch(run))
    assert digest == row["verified_branch_sha256"] and not run.success
    assert (12-slot,500-run.steps)==(row["allowed_calls"],row["allowed_steps"])
    start=run.steps; results=[]; release=False
    for pos,choice in enumerate(sequence):
        assert slot+pos<12 and run.steps<500 and not run.success
        view=api.public(run.obs,12-slot-pos,500-run.steps,history)
        action={"tool":"observe"} if choice=="observe" else {"tool":"pick_place","object":choice}
        before=run.steps; before_phase=len(run.debug)
        receipt=api.act(run,action); history.append(receipt)
        if choice=="observe":
            assert run.steps==before+1
        else:
            phases=run.debug[before_phase:]
            assert [r[0] for r in phases]==["approach","descend","close","lift","carry","lower","release","retreat"]
            release |= phases[-1][1]>phases[-2][1]
        results.append(dict(action=action,view=api.digest(view),outcome=receipt["outcome"],before=before,end=run.steps,success=bool(run.success)))
    assert results
    return dict(status="valid",branch=digest,first_step=start,steps=results,complete=bool(run.success),
                end_step=run.steps,release_passed=release,
                can_extend=not run.success and run.steps<500 and len(sequence)<row["allowed_calls"])

def run_case(row):
    key=name(row); dest=WORK/"cases"/key
    dest.mkdir(exist_ok=True,parents=True)
    summary=dest/"stop.json"
    if summary.exists():return read(summary)
    actor=read(STUDY/row["actor_path"])
    records={}
    def get(seq):
        if seq in records:return records[seq]
        ident="".join(str(ACTIONS.index(i)) for i in seq)
        path=dest/(ident+".json")
        if path.exists():record=read(path)
        else:
            start=time.perf_counter()
            try: record=execute(row,actor,seq)
            except Exception as exc:
                record={"status":"invalid","error":str(exc),"exception":type(exc).__name__}
            record.update(program=seq,elapsed_s=time.perf_counter()-start)
            write(path,record)
        assert tuple(record["program"])==seq
        records[seq]=record
        return record
    queue=deque((x,) for x in ACTIONS)
    witness=None; visited=0; invalid=0; release=False
    while queue and visited<LIMIT:
        seq=queue.popleft();visited+=1
        result=get(seq)
        if result["status"]!="valid":
            invalid+=1;continue
        release |= result["release_passed"]
        if result["complete"]:
            witness=seq;break
        if result["can_extend"]:
            queue.extend(seq+(a,) for a in ACTIONS)
    label="W" if witness else ("U" if queue or invalid else "I")
    oracle=[]
    for obj,k in row["first"].items():
        out=get((obj,))
        if out["status"]!="valid":
            oracle.append(False); continue
        h=out["steps"][0]
        oracle.append((h["end"],h["success"],h["view"],h["outcome"])==(k["end"],k["success"],k["view"],k["outcome"]))
    expected=rootcheck=None
    if key=="frozen_error_0040":
        rootcheck=all(get(seq)["complete"] and get(seq)["end_step"]==target for seq,target in [(("bread",),459),(("observe","bread"),460)])
    old_rows=0; old_match=True
    if row["allowed_steps"]<29:
        for base in sorted((PUBLIC/"runs"/row["cohort"]).glob(f"{row['index']:04}_*.json")):
            old=read(base); delay=old["leading_observations"]
            seq=("observe",)*delay+((old["object"],) if old["object"] else ())
            out=get(seq)
            old_rows+=1
            valid=out["status"]=="valid"
            keys=("status","branch","first_step","steps","complete","end_step")
            old_match &= valid and all(out[k]==old[k] for k in keys)
            # The immutable manifest supplies the bytes and invocation timestamps of the old run.
            assert old["index"]==row["index"] and old["condition"]==row["cohort"] and old["started"]<=old["ended"]
        expected=4*min(row["allowed_steps"],row["allowed_calls"])+1
        old_match &= old_rows==expected and label=="I"
    known_witness=row["rule_completed"] or any(x["whole_branch_success"] for x in row["first"].values())
    d=dict(cohort=row["cohort"],index=row["index"],label=label,visited=visited,pending=len(queue),
           invalid=invalid,cutoff=visited>=LIMIT and bool(queue) and not witness,early_return=witness is not None,
           witness=witness,reset_success=row["reset_complete"],release_passed=release,
           all_first_deadline=all(h["end"]==500 for h in row["first"].values()),first_matches=oracle,
           short_cases_matched=old_rows,short_match=bool(old_match),bread_regression=rootcheck,
           prior_witness=known_witness,all_checks=all(oracle) and old_match and rootcheck is not False and (not known_witness or label=="W"))
    write(summary,d); return d

def tally(work):
    done=[read(p) for p in (work/"cases").glob("*/stop.json")]
    stat={lane:dict(Counter(x["label"] for x in done if x["cohort"]==lane)) for lane in ("frozen_error","sync_error","open_clean")}
    result=dict(completed=len(done),by_cohort=stat,visited=sum(x["visited"] for x in done),
                historical_short_matches=sum(x["short_cases_matched"] for x in done),immediate_matches=sum(sum(x["first_matches"]) for x in done),
                complete_acceptance=len(done)==106 and all(x["all_checks"] for x in done), failed_checks=[(x["cohort"],x["index"]) for x in done if not x["all_checks"]])
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("run","status","freeze"));p.add_argument("--study",type=Path,required=True)
    p.add_argument("--public-budget",type=Path,required=True);p.add_argument("--work",type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--case",action="append",help="Restrict this invocation to a named case for an integration check.")
    args=p.parse_args()
    study, public, work=map(Path.resolve,(args.study,args.public_budget,args.work))
    work.mkdir(parents=True,exist_ok=True)
    if args.mode=="status": print(json.dumps(tally(work)));return
    rows=freeze(study,public,work)
    if args.mode=="freeze":print(read(work/"manifest.json")["historical_first_action_check"]);return
    for key in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
    os.environ["PYTHONDONTWRITEBYTECODE"]="1"
    # The first case tests the two known witnesses. Remaining cases are distributed across workers.
    rows.sort(key=lambda x:(name(x)!="frozen_error_0040", x["allowed_steps"]<29, -x["allowed_steps"],x["cohort"],x["index"]))
    if args.case:
        rows=[r for r in rows if name(r) in args.case]
        assert len(rows)==len(set(args.case))
    with ProcessPoolExecutor(max_workers=args.workers,initializer=worker_init,initargs=(study,public,work)) as pool:
        jobs=[pool.submit(run_case,x) for x in rows]
        for f in as_completed(jobs):
            row=f.result()
            if not row["all_checks"]:
                print("Historical comparison failed",row,flush=True)
            print(name(row),row["label"],row["visited"],flush=True)
    result=tally(work);write(work/"summary.json",result);print(json.dumps(result),flush=True)
    if result["failed_checks"] or (not args.case and not result["complete_acceptance"]):sys.exit(2)
if __name__=="__main__":main()
