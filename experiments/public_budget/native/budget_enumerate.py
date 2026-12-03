"""Enumerate every permitted nonterminal action sequence for stops with <29 steps."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
SAVE = HERE.parent / "diagnostics" / "public_budget"
PREVIOUS = STUDY / "revision_02" / "branch_probe"
PHASE_MINIMA = [3, 3, 6, 3, 3, 3, 5, 3]
OBJECTS = ("milk", "bread", "cereal", "can")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def freeze():
    old = json.loads((PREVIOUS / "roster.json").read_bytes())
    cases = []
    for entry in old:
        prior = json.loads((STUDY / entry["prior_path"]).read_bytes())
        assert digest(STUDY / entry["prior_path"]) == entry["prior_sha256"]
        if prior["allowed_steps"] < sum(PHASE_MINIMA):
            assert prior["allowed_steps"] > 0 and prior["allowed_calls"] > 0
            cases.append(dict(entry, allowed_steps=prior["allowed_steps"],
                              allowed_calls=prior["allowed_calls"]))
    assert len(cases) == 27
    SAVE.mkdir(parents=True, exist_ok=True)
    record = {
        "utc": utc(), "stage": "Post hoc review-triggered exact finite-interface audit, design recorded before new branches.",
        "source_sha256": digest(Path(__file__)), "prior_roster_sha256": digest(PREVIOUS / "roster.json"),
        "skill_sha256": digest(STUDY / "study_b/skills.py"), "cases": cases,
        "population": "All 106 previously matched policy-issued noninitial stops, reported by cohort. Roster includes all with 1 to 28 remaining steps, regardless of earlier continuation result.",
        "logic": "The eight minimum uninterrupted, nonterminal phase lengths sum to 29. With fewer steps left, a named manipulation must trigger first success or the episode horizon before the macro can return. Each prior one-step neutral action corresponds to observe (same physical transition for a rejected call). An explicit stop immediately terminates without changing the unsolved state. All other permitted programs consist of zero or more observations then one of four named picks, or observations until a budget terminates the episode.",
        "protocol": "For every possible number of leading observations, execute each of four named picks; also execute observations alone to the earlier of the call or step limit. Each path uses an independent reset and exact reconstruction of the original prefix matching both frozen historical reconstruction hashes, original logged views, call receipts and steps. Check the goal after each physics step and preserve original 12-call and 500-step limits. Mark any missing/error case unresolved. Classify a stop excluded only with every branch valid and no successful branch. Compare path with zero leading observations to the frozen five-first-action results. Do not pool repeat scenes to estimate a population rate.",
        "phase_minima": PHASE_MINIMA,
        "local_dependencies": {s:digest(STUDY / s) for s in (
            "study_b/posthoc/late_stop.py","study_b/environment.py","study_b/run_pairs.py",
            "study_b/skills.py","revision_02/branch_probe/freeze.json","revision_02/branch_probe/result_manifest.json")},
    }
    with (SAVE / "protocol.json").open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2)
    print(utc(), "frozen", len(cases), "stops", len(paths(record)), "continuations")


def paths(record):
    jobs = []
    for case in record["cases"]:
        limit = min(case["allowed_steps"], case["allowed_calls"])
        for delay in range(limit):
            jobs.extend((case, delay, name) for name in OBJECTS)
        jobs.append((case, limit, None))
    return jobs


def execute(env, wrapper, case, delay, obj, api):
    actor_path, prior_path = (STUDY / case[k] for k in ("actor_path","prior_path"))
    assert (digest(actor_path),digest(prior_path)) == (case["actor_sha256"],case["prior_sha256"])
    actor, prior = (json.loads(p.read_bytes()) for p in (actor_path, prior_path))
    run, history, decision = api.replay(env, wrapper, actor, case["condition"])
    branch = api.bundle_digest(api.state_at_branch(run))
    assert prior["deterministic_replay_hashes"] == [branch, branch] and branch == case["branch_sha256"]
    assert (500 - run.steps,12 - decision) == (case["allowed_steps"],case["allowed_calls"])
    start = run.steps
    final = 500
    assert not run.success and actor["decisions"][-1]["receipt"]["tool"]=="stop"
    actions = [{"tool":"observe"} for _ in range(delay)]
    if obj:
        actions.append({"tool":"pick_place","object":obj})
    steps = []
    for action in actions:
        view = api.public(run.obs, 12-decision-len(steps), 500-run.steps, history)
        before = run.steps
        receipt = api.act(run, action)
        history.append(receipt)
        steps.append({"view":api.digest(view),"action":action,"before":before,"end":run.steps,
                      "outcome":receipt["outcome"],"success":bool(run.success)})
        if action["tool"]=="observe":
            assert run.steps == before+1
        elif not run.success:
            assert run.steps == final, "Manipulation returned without success before horizon."
        if run.success or run.steps == final:
            break
    assert run.success or run.steps==final or len(steps)==case["allowed_calls"]
    if obj and delay==0:
        oldp=PREVIOUS/"runs"/case["condition"]/f'{case["index"]:04}_{obj}.json'
        old=json.loads(oldp.read_bytes())
        assert old["status"]=="valid" and old["state_sha256"]==branch
        assert old["end_steps"]==run.steps and old["complete"]==bool(run.success)
        assert old["continuation"][0]["view_sha256"]==steps[0]["view"]
        assert old["continuation"][0]["receipt"]["outcome"]==steps[0]["outcome"]
    return dict(status="valid", branch=branch, first_step=start, steps=steps,
                complete=bool(run.success),end_step=run.steps)


def worker(index, shards):
    info = json.loads((SAVE/"protocol.json").read_bytes())
    assert info["source_sha256"]==digest(Path(__file__))
    assert all(digest(STUDY/k)==v for k,v in info["local_dependencies"].items())
    os.environ["NUMBA_CACHE_DIR"]=str(SAVE/"scratch"/"numba")
    temp=SAVE/"scratch"/f"temp_{index}"
    temp.mkdir(parents=True,exist_ok=True)
    import tempfile
    tempfile.tempdir=str(temp)
    sys.path.insert(0,str(STUDY/"study_b/posthoc"))
    import late_stop as api
    env,wrapper=api.make()
    try:
        for i,(case,delay,obj) in enumerate(paths(info)):
            if i%shards!=index:continue
            condition,n=case["condition"],case["index"]
            dest=SAVE/"runs"/condition/f'{n:04}_{delay:02}_{obj or "neutral"}.json'
            if dest.exists():continue
            dest.parent.mkdir(exist_ok=True,parents=True)
            started=utc()
            try:
                record=execute(env,wrapper,case,delay,obj,api)
            except Exception as exc:
                record=dict(status="failed",reason=repr(exc))
            record.update(condition=condition,index=n,leading_observations=delay,object=obj,started=started,ended=utc())
            temp_path=dest.with_suffix(".writing")
            temp_path.write_text(json.dumps(record,separators=(",",":")),"utf8")
            temp_path.replace(dest)
    finally:
        env.close()


def launch(shards):
    py=Path("D:/JINT_StopStudy_20261203/RecoverBench/venv/Scripts/python.exe")
    logs=SAVE/"logs";logs.mkdir(exist_ok=True)
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",
             MKL_NUM_THREADS="1")
    workers=[]
    for index in range(shards):
        out=(logs/f"{index:02}.log").open("ab")
        process=subprocess.Popen([str(py),"-B","-X","utf8",str(Path(__file__).resolve()),"worker",
                                  "--shards",str(shards),"--index",str(index)],stdout=out,stderr=subprocess.STDOUT,
                                 env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        workers.append(process);out.close()
    print(utc(),"launched",len(workers),"CPU workers",flush=True)
    while any(w.poll() is None for w in workers):time.sleep(2)
    if any(w.returncode for w in workers):raise RuntimeError([w.returncode for w in workers])
    print(utc(),"finished",flush=True)


if __name__ == "__main__":
    args=argparse.ArgumentParser()
    args.add_argument("mode",choices=["freeze","worker","launch"])
    args.add_argument("--shards",type=int,default=12)
    args.add_argument("--index",type=int,default=0)
    opts=args.parse_args()
    if opts.mode=="freeze":freeze()
    elif opts.mode=="worker":worker(opts.index,opts.shards)
    else:launch(opts.shards)
