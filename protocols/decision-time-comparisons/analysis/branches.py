"""Reconstruct decisions from reset and execute native continuations."""
import argparse
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

from rules import ACTIONS, action_for, digest, file_hash, read, sampled_decision, save
from rollouts import ROOT, act, bundle_digest, init, make, public, rule, state_at_branch, state_fingerprint

CAP = 5000
MACROS = ACTIONS[:-1]


@lru_cache(maxsize=512)
def upper_nodes(calls, steps):
    if calls <= 0 or steps <= 0:
        return 0
    # A returning unsuccessful pick used at least 29 steps. A shorter pick is terminal.
    return min(CAP+1, 5 + 4*upper_nodes(calls-1, steps-29) + upper_nodes(calls-1, steps-1))


def replay(env, wrapper, ep, j):
    scene = None if ep["split"] == "clean" else ROOT / ("train" if ep["split"] == "train" else "eval") / (ep["scene_key"]+".npz")
    run, already = init(env,wrapper,ep["split"],ep["cohort"],ep["seed"],scene,ep["deadline"])
    if already or state_fingerprint(env.sim.get_state().flatten()) != ep["initial_sim"]:
        raise ValueError("Initial identity differs")
    history = []
    for d in ep["decisions"][:j]:
        view = public(run.obs,13-d["j"],ep["deadline"]-run.steps,history)
        if run.success or d["start"] != run.steps or d["obs"] != view:
            raise ValueError("Prefix public history differs")
        if d["j"] == j:
            h = bundle_digest(state_at_branch(run))
            if h != d["branch_sha256"]:
                raise ValueError("Reconstructed decision state differs")
            return run, history
        rec = act(run,d["action"])
        if rec != d["receipt"] or run.steps != d["end"]:
            raise ValueError("Prefix transition differs")
        history.append(rec)
    raise ValueError("Decision missing")


def reference_suffix(env,wrapper,ep,j):
    run,history = replay(env,wrapper,ep,j)
    trace = []
    for index in range(j,13):
        view = public(run.obs,13-index,ep["deadline"]-run.steps,history)
        a = rule(view)
        start = run.steps
        r = act(run,a)
        history.append(r)
        trace.append({"action":a,"receipt":r,"start":start,"end":run.steps})
        if run.success or run.steps == ep["deadline"] or a["tool"]=="stop":
            break
    return {"complete":run.success,"trace":trace}


def program(env,wrapper,ep,j,seq):
    run, hist = replay(env,wrapper,ep,j)
    trace = []
    for offset, choice in enumerate(seq):
        if j+offset > 12 or run.steps >= ep["deadline"] or run.success:
            raise ValueError("Dispatched beyond a terminal transition")
        before = run.steps
        receipt = act(run,action_for(choice))
        hist.append(receipt)
        trace.append([choice,before,run.steps,receipt["outcome"],run.success])
    return {"complete":run.success,"more":not run.success and run.steps < ep["deadline"] and j+len(seq) <= 12,"trace":trace}


def evaluate(env,wrapper,ep,j,truth,checkpoint):
    d = ep["decisions"][j-1]
    if d["j"]!=j:
        raise ValueError("Decision index mismatch")
    out = {"episode":ep["id"],"j":j,"branch":d["branch_sha256"],"mode": "targets" if truth else "existence",
           "probabilities":(d["actor"] or {}).get("probabilities"), "split":ep["split"],"cohort":ep["cohort"],
           "scene_key":ep["scene_key"],"source_demo":ep["source_demo"],"targets":None,"complete_truth":False,
           "label":"U","visited":0,"invalid":[],"witnesses":{},"cutoff":False}
    try:
        replay(env,wrapper,ep,j)
        replay(env,wrapper,ep,j)
    except Exception as exc:
        out["invalid"].append({"phase":"identity","error":repr(exc)})
        return out
    if checkpoint:
        try:
            out["reference_suffix"] = reference_suffix(env,wrapper,ep,j)
        except Exception as exc:
            out["reference_error"]=repr(exc)
    lookup = out.get("reference_suffix",{}).get("complete",False)
    if ep["deadline"]>500 and upper_nodes(13-j,ep["deadline"]-d["start"])>CAP:
        out["skipped_large_tree"] = True
        if lookup:
            out["label"]="W"
        return out
    queue = deque((a,) for a in MACROS)
    records = []
    while queue and out["visited"]<CAP:
        seq = queue.popleft()
        if seq[0] in out["witnesses"]:
            continue
        out["visited"] += 1
        try:
            branch = program(env,wrapper,ep,j,seq)
        except Exception as exc:
            out["invalid"].append({"seq":seq,"error":repr(exc)})
            continue
        records.append([seq,branch["trace"]])
        if branch["complete"]:
            out["witnesses"][seq[0]] = {"seq":seq,"trace":branch["trace"]}
            if not truth:
                break
        elif branch["more"]:
            queue.extend(seq+(a,) for a in MACROS)
    unresolved = ({s[0] for s in queue} | {e["seq"][0] for e in out["invalid"]}) - out["witnesses"].keys()
    out["records"] = records
    out["cutoff"] = out["visited"]>=CAP and any(s[0] not in out["witnesses"] for s in queue)
    out["unresolved_first_actions"] = sorted(unresolved)
    if out["witnesses"]:
        out["label"] = "W"
    elif unresolved:
        out["label"] = "W" if lookup else "U"
    else:
        if lookup:
            raise RuntimeError("Reference completion conflicts with exhaustive exclusion")
        out["label"] = "I"
    if truth and not unresolved:
        out["targets"] = [a for a in MACROS if a in out["witnesses"]] or ["stop"]
        out["complete_truth"] = True
    return out


def plan(roster):
    episodes = [read(p) for p in roster]
    if len({e["id"] for e in episodes})!=len(episodes):
        raise ValueError("Duplicate episodes")
    groups = defaultdict(list)
    for ep,p in zip(episodes,roster):
        groups[(ep["arm"],ep["cohort"],ep["split"],ep["deadline"])].append((ep,p))
    jobs=[]
    for (arm,cohort,split,deadline), records in sorted(groups.items()):
        stopped_j = {ep["decisions"][-1]["j"] for ep,_ in records if ep["termination"]=="stop"}
        staged=[]
        for ep,path in records:
            sampled = sampled_decision(ep) if ep["strategy"]=="base" and deadline==500 and split in ("error","train") else None
            if sampled:
                staged.append((digest(["sample-episodes-2026-12",cohort,ep["scene_key"]]),ep["id"],sampled["j"]))
        selected = dict((e,j) for _,e,j in (sorted(staged)[:300] if split=="train" else staged))
        for ep,path in records:
            for d in ep["decisions"]:
                stop = d["action"]["tool"]=="stop"
                target = selected.get(ep["id"])==d["j"]
                post = d["n_picks_before"]>=4
                flags=[]
                if split=="train":
                    if target:
                        flags.append("training_draw")
                else:
                    if stop or (post and deadline==500):
                        flags.append("strategy")
                    if d["j"] in stopped_j and split=="error" and deadline==500:
                        flags.append("risk_set")
                    if target:
                        flags.append("evaluation_draw")
                    if stop and post and ep["strategy"] in ("base","set_help","set_continue") and deadline==500 and split=="error":
                        flags.append("stop_coverage")
                    if not ep["complete"] and deadline==500:
                        flags.append("checkpoint")
                if flags:
                    jobs.append({"episode_file":str(path.resolve()),"episode_hash":file_hash(path),"j":d["j"],"flags":flags})
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest="command",required=True)
    create=sp.add_parser("plan")
    create.add_argument("--episodes",type=Path,required=True)
    create.add_argument("--out",type=Path,required=True)
    run=sp.add_parser("run")
    run.add_argument("--plan",type=Path,required=True)
    run.add_argument("--out",type=Path,required=True)
    run.add_argument("--receipt",type=Path)
    run.add_argument("--shards",type=int,default=1)
    run.add_argument("--shard",type=int,default=0)
    args=p.parse_args()
    if args.command=="plan":
        paths=sorted(args.episodes.rglob("episode_*.json"))
        if not paths:
            p.error("Empty episode roster")
        grouped=defaultdict(list)
        for f in paths:
            grouped[f.parent].append(f)
        for folder,files in grouped.items():
            if len(files)!=read(folder/"arm.json")["expected"]:
                raise ValueError("Complete each source arm before selecting a representative decision")
        save(args.out,plan(paths))
        return
    if not 0 <= args.shard < args.shards:
        p.error("Invalid shard")
    env,wrapper=make()
    try:
        for ix,job in enumerate(read(args.plan)):
            if ix%args.shards != args.shard: continue
            if file_hash(job["episode_file"])!=job["episode_hash"]:
                raise ValueError("Changed source trace")
            ep=read(job["episode_file"])
            path=args.out/(ep["id"]+f"_{job['j']:02}.json")
            if path.exists():
                old = read(path)
                if old["episode_hash"]!=job["episode_hash"] or old["flags"]!=job["flags"]:
                    raise ValueError("Changed existing work item")
                continue
            flags=job["flags"]
            truth=any(f in flags for f in ("training_draw","evaluation_draw","stop_coverage"))
            if flags==["checkpoint"]:
                try:
                    replay(env,wrapper,ep,job["j"])
                    ref=reference_suffix(env,wrapper,ep,job["j"])
                    result={"reference_suffix":ref}
                except Exception as exc:
                    result={"invalid":[{"phase":"checkpoint","error":repr(exc)}]}
                result.update(episode=ep["id"],j=job["j"])
            else:
                result=evaluate(env,wrapper,ep,job["j"],truth,"checkpoint" in flags)
            save(path,dict(result,flags=flags,episode_hash=job["episode_hash"]))
    finally:
        env.close()
    if args.receipt:
        save(args.receipt,{"plan_sha256":file_hash(args.plan),"shard":args.shard,"shards":args.shards})


if __name__=="__main__":
    main()

