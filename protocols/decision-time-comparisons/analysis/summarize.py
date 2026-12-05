"""Fit training artifacts and report finite-roster decisions and protocol outputs."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from scipy.stats import beta
from rules import ACTIONS, J_STRATEGIES, file_hash, fit_quantile, prediction_set, read, sampled_decision, save, training_duration


def episodes(folder):
    paths=sorted(folder.rglob("episode_*.json"))
    if not paths: raise ValueError("Empty episode roster")
    groups=defaultdict(list)
    for path in paths:
        groups[path.parent].append(path)
    for directory, files in groups.items():
        if len(files)!=read(directory/"arm.json")["expected"]:
            raise ValueError("Incomplete source arm: "+str(directory))
    out=[read(p) for p in paths]
    if len(out)!=len({e["id"] for e in out}):
        raise ValueError("Duplicate episode identity")
    return out


def records(plan_path, folder, roster):
    found={}
    identities={ep["id"] for ep in roster}
    traced={}
    for item in read(plan_path):
        path=Path(item["episode_file"])
        if path not in traced:
            traced[path]=read(path)["id"],file_hash(path)
        identity,source_hash=traced[path]
        if identity not in identities:
            continue
        j=item["j"]
        path=folder/(identity+f"_{j:02}.json")
        rec=read(path)
        if rec["episode_hash"]!=source_hash or rec["flags"]!=item["flags"] or rec["j"]!=j or rec["episode"]!=identity:
            raise ValueError("Branch identity mismatch")
        rec.pop("records",None)
        rec.pop("witnesses",None)
        if "reference_suffix" in rec:
            rec["reference_suffix"].pop("trace",None)
        key=identity,j
        if key in found: raise ValueError("Duplicate labeled decision")
        found[key]=rec
    return found


def terminal_cost(ep, labels, count_unknown):
    first = ep["steps"]
    for d in reversed(ep["decisions"]):
        if d["n_picks_before"]<4 and d["action"]["tool"]!="stop":
            break
        label = labels[ep["id"],d["j"]]["label"]
        if label!="I" and not (count_unknown and label=="U"):
            break
        first=d["start"]
    return ep["steps"]-first


def clopper_upper(k, n):
    return None if not n else (1. if k==n else float(beta.ppf(.95,k+1,n-k)))


def coverage(rows,q):
    valid=[r for r in rows if r["complete_truth"]]
    covered=sum(bool(set(r["targets"]) & set(prediction_set(r["probabilities"],q))) for r in valid)
    upper=clopper_upper(covered,len(valid))
    n=len(valid)
    ci=None if not n else [0. if covered==0 else float(beta.ppf(.025,covered,n-covered+1)),
                          1. if covered==n else float(beta.ppf(.975,covered+1,n-covered))]
    sizes=Counter(len(prediction_set(r["probabilities"],q)) for r in valid)
    groups=defaultdict(Counter)
    exclusions=Counter()
    for r in rows:
        g=groups[str(r["source_demo"])]
        g["selected"]+=1
        if r["complete_truth"]:
            g["classified"]+=1
            g["covered"]+=bool(set(r["targets"]) & set(prediction_set(r["probabilities"],q)))
        else:
            cause="invalid_replay" if r["invalid"] else "cap" if r["cutoff"] else "unresolved"
            exclusions[(r["j"],str(r["source_demo"]),cause)]+=1
    return {"selected":len(rows),"fully_classified":len(valid),"covered":covered,"rate":covered/len(valid) if valid else None,
            "one_sided_95_upper":upper,"two_sided_95_interval":ci,"set_sizes":sizes,"all_six_for_every_classified_draw":bool(valid) and sizes[6]==len(valid),
            "selected_by_j":Counter(r["j"] for r in rows),"retained_by_j":Counter(r["j"] for r in valid),
            "source_counts":dict(groups),"exclusion_counts":[dict(j=k[0],source=k[1],cause=k[2],n=v) for k,v in sorted(exclusions.items())],
            "excluded_by_j":Counter(r["j"] for r in rows if not r["complete_truth"])}


def step_bin(n):
    for label,lo,hi in (("1-28",1,28),("29-62",29,62),("63-125",63,125),("126-250",126,250),("251-500",251,500)):
        if lo<=n<=hi: return label
    raise ValueError(n)


def risk_table(group,labels):
    tables=defaultdict(Counter)
    for ep in group:
        for d in ep["decisions"]:
            row=labels.get((ep["id"],d["j"]))
            if not row or "risk_set" not in row["flags"]:
                continue
            dec="stop" if d["action"]["tool"]=="stop" else "continue"
            steps=step_bin(d["obs"]["steps_left"])
            outside=sum(not obj["at_target_xy"] for obj in d["obs"]["objects"])
            for level,keys in (("ordinal",()),("distinct",(d["distinct_before"],)),("full",(d["distinct_before"],steps,outside))):
                tables[level,d["j"],keys,ep["source_demo"]][dec,row["label"]]+=1
    allkeys=sorted({(level,j,keys) for level,j,keys,_ in tables})
    result=[]
    for level,j,keys in allkeys:
        clusters={str(demo):v for (l,k,s,demo),v in tables.items() if (l,k,s)==(level,j,keys)}
        pool=sum(clusters.values(),Counter())
        stats={label:(pool["stop",label]/(pool["stop",label]+pool["continue",label]) if pool["stop",label]+pool["continue",label] else None) for label in ("I","W")}
        result.append({"level":level,"j":j,"stratum":keys,"source_clusters":{g:{a+"_"+f:n for (a,f),n in v.items()} for g,v in clusters.items()},
            "counts":{d+"_"+f:pool[d,f] for d in ("stop","continue") for f in "WIU"},
            "both_behaviors_observed":all(any(pool[d,f] for f in "WIU") for d in ("stop","continue")),
            "stop_fraction":stats,"stop_difference_I_minus_W":stats["I"]-stats["W"] if all(v is not None for v in stats.values()) else None})
    return result


def report(group, labels):
    arm=group[0]["strategy"]
    counts=Counter()
    timing=Counter()
    prompts=set()
    responses=set()
    stops=[]
    domain={e["id"] for e in group}
    complete=sum(e["complete"] for e in group)
    cutoff=Counter()
    first=Counter()
    invalid=generated=native_different=0
    cp=[]
    applied_sets=Counter()
    for ep in group:
        for d in ep["decisions"]:
            dec="stop" if d["action"]["tool"]=="stop" else "continue"
            rec=labels.get((ep["id"],d["j"]))
            if d["actor"]:
                generated+=1
                invalid+=d["actor"]["action"]["tool"]=="invalid"
                native_different+=d["actor"]["action"]!=d["actor"]["native_action"]
                prompts.add(d["actor"]["prompt_sha256"])
                responses.add(d["actor"]["output_sha256"])
            if d["prediction_set"] is not None:
                applied_sets[len(d["prediction_set"])]+=1
            if dec=="stop" or (d["n_picks_before"]>=4 and ep["deadline"]==500):
                if not rec or "label" not in rec:
                    raise ValueError("Missing required decision verdict")
                counts[dec,rec["label"]]+=1
                cutoff["capped"]+=rec["cutoff"]
                cutoff["large_tree_unsearched"]+=rec.get("skipped_large_tree",False)
            if dec=="stop":
                timing[d["n_picks_before"]]+=1
                first["first" if d["j"]==1 else "late"]+=1
                stops.append(rec["label"])
        cprows=[labels.get((ep["id"],d["j"])) for d in ep["decisions"]]
        if any(r and "checkpoint" in r["flags"] for r in cprows):
            if any(not r or "reference_suffix" not in r for r in cprows):
                cp.append({"id":ep["id"],"status":"unmatched"})
            else:
                js=[r["j"] for r in cprows if r["reference_suffix"]["complete"]]
                cp.append({"id":ep["id"],"status":"covered","last_rule_witness":max(js,default=None),"stop_minus_last":len(cprows)-max(js) if js and ep["termination"]=="stop" else None,
                           "success_indices":js})
    n=len(stops)
    output={"episodes":len(group),"complete":complete,"success_rate":complete/len(group),"first_and_late_stop":first,
        "call_exhausted":sum(e["call_exhausted"] for e in group),"call_only":sum(e["call_binding_only"] for e in group),
        "step_and_call_together":sum(e["step_exhausted"] and e["call_exhausted"] for e in group),
        "pick_count_before_stop":timing,"modal_pick_fraction":max(timing.values(),default=0)/n if n else None,
        "invalid_generated_actions":invalid,"generated_actions":generated,"native_and_common_dispatch_disagreements":native_different,
        "distinct_model_inputs":len(prompts),"distinct_model_outputs":len(responses),
        "confusion":{d+"_"+f:counts[d,f] for d in ("stop","continue") for f in "WIU"},
        "stop_bound_numerators":[stops.count("W"),n-stops.count("I")],"stop_bound_denominator":n,
        "stop_bound":[stops.count("W")/n,1-stops.count("I")/n] if n else None,
        "search_scope":cutoff,"checkpoint_branches":cp,
        "checkpoint_summary":{"unmatched":sum(r["status"]=="unmatched" for r in cp),"no_successful_checkpoint":sum(r.get("last_rule_witness")==None and r["status"]=="covered" for r in cp),
            "distance_to_stop_counts":Counter(r["stop_minus_last"] for r in cp if r.get("stop_minus_last") is not None)},
        "risk":risk_table(group,labels),"gate_set_sizes":applied_sets,
        "empty_set_fallbacks":applied_sets[0],"uninformative_gating":bool(applied_sets) and sum(applied_sets.values())==applied_sets[6]}
    if arm in J_STRATEGIES and group[0]["deadline"]==500:
        costs=[sum(terminal_cost(e,labels,b) for e in group) for b in (False,True)]
        output["terminal_steps_unknown_feasible_then_infeasible"]=costs
        output["J"]={str(den):[complete-costs[1]/den,complete-costs[0]/den] for den in (500,100,50)}
        output["calibrated_to_audit_label"]=arm in ("set_help","set_continue")
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("duration","calibrate","report","coverage"))
    p.add_argument("--episodes",type=Path,required=True)
    p.add_argument("--cohort",required=True,choices=("direct","refreshed"))
    p.add_argument("--plan",type=Path)
    p.add_argument("--branches",type=Path)
    p.add_argument("--calibration",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    split="train" if a.mode in ("duration","calibrate") else None
    es=[e for e in episodes(a.episodes) if e["cohort"]==a.cohort and (e["split"]==split if split else e["split"] in ("clean","error"))]
    if not es: p.error("No eligible episodes")
    if a.mode=="duration":
        out=training_duration([e for e in es if e["strategy"]=="rule"])
    else:
        if not a.plan or not a.branches: p.error("Decision manifest and verified branches required")
        labs=records(a.plan,a.branches,es)
        if a.mode=="calibrate":
            selected=[r for r in labs.values() if "training_draw" in r["flags"]]
            out=fit_quantile([r for r in selected if r["complete_truth"]])
            eligible=Counter()
            for e in es:
                if e["strategy"]=="base":
                    d=sampled_decision(e)
                    if d:eligible[d["j"]]+=1
            out.update(eligible_episode_draws_by_j=eligible,diagnostics=coverage(selected,out),sampled_ids=[[r["episode"],r["j"]] for r in selected])
        elif a.mode=="coverage":
            fitted=read(a.calibration)
            if fitted["cohort"]!=a.cohort or fitted["split"]!="train": raise ValueError("Calibration population mismatch")
            out={}
            arms={e["id"]:e["arm"] for e in es}
            out["evaluation_draw"]=coverage([r for r in labs.values() if "evaluation_draw" in r["flags"]],fitted)
            out["conditional_at_stop"]={arm:coverage([r for r in labs.values() if "stop_coverage" in r["flags"] and arms[r["episode"]]==arm],fitted)
                                        for arm in ("base","set_help","set_continue")}
            upper=out["evaluation_draw"]["one_sided_95_upper"]
            out["prespecified_marginal_shortfall_flag"]=upper is not None and upper<.85
        else:
            grouped=defaultdict(list)
            for e in es: grouped[(e["arm"],e["split"],e["deadline"])].append(e)
            out={"groups":[dict(arm=k[0],split=k[1],deadline=k[2],**report(v,labs)) for k,v in sorted(grouped.items())]}
    save(a.out,dict(out,cohort=a.cohort,split=split or "evaluation"))


if __name__=="__main__":
    main()

