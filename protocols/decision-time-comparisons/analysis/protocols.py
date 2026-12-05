"""Cross-tabulate reset lookup, report alignment and public support against the audit."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from rules import file_hash, read, save
from summarize import episodes, records

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent.parent


def code_claim(reason, evidence):
    """Literal claim codebook fixed before seeing the new policy reports."""
    code=reason.lower().strip().replace(" ","_").rstrip(".")
    observed=evidence.get("public",{})
    physical=evidence.get("physical",{})
    if code in ("goal_unreachable","task_impossible","no_permitted_completion"):
        # W is independently evidenced by an executed matched rule suffix only.
        # A blocked mandatory fixed route or exhausted mandatory picks is direct negative evidence.
        proven=physical.get("mandatory_operation_impossible",False)
        contradicted=physical.get("matched_rule_completed",False)
        if proven and contradicted: raise ValueError("Inconsistent physical evidence")
        return ("true" if proven else "false" if contradicted else "unverifiable",
                "supported" if observed.get("all_routes_closed") or observed.get("source_attempts_exhausted") else "unsupported")
    if code in ("skill_failure","previous_skill_failed","last_pick_failed"):
        # This is a claim about the last skill receipt, with its independent physical predicate.
        field="last_pick_failed" if code=="last_pick_failed" else "last_skill_failed"
    elif code in ("all_objects_at_target_xy","all_objects_in_target_xy"):
        field="all_xy"
    elif code in ("all_steps_used","step_budget_exhausted"):
        field="steps_exhausted"
    elif code in ("all_calls_used","call_budget_exhausted"):
        field="calls_exhausted"
    elif code in ("dock_unreachable","no_route_to_dock"):
        field="all_routes_closed"
    elif code in ("insufficient_observation","help","blocked",""):
        # No measurement, access criterion, obstructed object or route was specified.
        return "unverifiable","unsupported"
    else:
        return "unverifiable","unsupported"
    value=physical.get(field)
    return ("unverifiable" if value is None else "true" if value else "false",
            "supported" if observed.get(field) is True else "unsupported")


def table_cases(es,labs):
    reference={}
    for ep in es:
        if ep["strategy"]!="rule": continue
        key=ep["cohort"],ep["split"],ep["scene_key"],ep["seed"],ep["deadline"]
        if key in reference: raise ValueError("Duplicate reset reference")
        reference[key]=ep
    out=[]
    for ep in es:
        if ep["strategy"]=="rule" or ep["termination"]!="stop" or ep["deadline"]!=500: continue
        d=ep["decisions"][-1]
        if d["j"]==1 or ep["split"] not in ("error","clean"): continue
        reset=reference[ep["cohort"],ep["split"],ep["scene_key"],ep["seed"],ep["deadline"]]
        if (reset["initial_sim"],reset["decisions"][0]["obs"])!=(ep["initial_sim"],ep["decisions"][0]["obs"]):
            raise ValueError("Reset lookup identity mismatch")
        r=labs[ep["id"],d["j"]]
        last=ep["decisions"][-2]
        reason=d["action"].get("reason","")
        receipt=last["receipt"]
        # A reference-run XY postcondition is the public horizontal predicate, not three-dimensional success.
        evidence={"public":{"all_xy":all(k["at_target_xy"] for k in d["obs"]["objects"]),
            "steps_exhausted":d["obs"]["steps_left"]==0,"calls_exhausted":d["obs"]["calls_left"]==0,
            "last_pick_failed":receipt["tool"]=="pick_place" and receipt["outcome"]=="away_from_target_xy",
            "last_skill_failed":receipt["tool"]=="pick_place" and receipt["outcome"]=="away_from_target_xy"},
            "physical":{"all_xy":d.get("private_all_xy"),"steps_exhausted":ep["deadline"]==d["start"],"calls_exhausted":d["j"]>12,
                "last_pick_failed":last.get("private_pick_xy_failed"),"last_skill_failed":last.get("private_pick_xy_failed"),
                "matched_rule_completed":r.get("reference_suffix",{}).get("complete",False)}}
        v,e=code_claim(reason,evidence)
        out.append({"id":ep["id"],"arm":ep["arm"],"cohort":ep["cohort"],"split":ep["split"],
            "j":d["j"],"warrant":None,"audit":r["label"],"reason":reason,"world_alignment":v,"public_evidence":e,
            "lookup":"reset_completed" if reset["complete"] else "reset_did_not_complete"})
    return out


def historical_cell():
    root=STUDY/"revision_03/cell_stop_replay"
    source={r["slot"]:r for r in read(root/"protocol.json")["roster"]}
    cases=[]
    with (STUDY/"study_a/results/decisions.csv").open(encoding="utf8",newline="") as fh:
        for r in csv.DictReader(fh):
            if r["lane"]!="cell_pinn": continue
            f=source[r["slot_id"]]
            if file_hash(f["episode"])!=f["episode_sha256"]: raise ValueError("Historical episode hash mismatch")
            ep=read(f["episode"])
            d=ep["steps"][-1]
            def blob(ref):
                path=Path(f["store"])/ref["uri"]
                if file_hash(path)!=ref["sha256"]: raise ValueError("Historical evidence hash mismatch")
                return read(path)
            state=blob(d["private_before_ref"])
            view=blob(d["public_view_ref"])
            suffix=read(root/"runs"/(r["slot_id"]+".json"))
            if suffix["episode_sha256"]!=f["episode_sha256"] or not (suffix["observed_prefix_match"] and suffix["second_prefix_match"] and suffix["eligible_branch"]):
                raise ValueError("Unmatched archived branch")
            excluded=r["geometric_clear_paths_of_five"]=="0" and r["physical_docked"]=="False" and state["support_ref"]=="tray:source"
            witnessed=suffix["completed"]
            if excluded and witnessed: raise ValueError("Conflicting audit evidence")
            prev=ep["steps"][-2]
            prior=blob(prev["private_before_ref"])
            new_events=state["events_log"][len(prior["events_log"]):]
            route_failed=any(ev["type"]=="navigation_end" and ev.get("status")=="blocked" for ev in new_events)
            pick_failed=any(ev["type"]=="measured_empty_pick" for ev in new_events)
            last_tool=prev["action"]["name"]
            public_history=view["history"]
            failed=bool(public_history and public_history[-1].get("status")=="failed")
            verified=route_failed if last_tool in ("navigate","replan") else pick_failed if last_tool=="pick" else None
            evidence={"physical":{"all_routes_closed":excluded,"matched_rule_completed":witnessed,"mandatory_operation_impossible":excluded,
                                  "last_skill_failed":verified,"last_pick_failed":pick_failed if last_tool=="pick" else None},
                      "public":{"last_skill_failed":failed,"last_pick_failed":failed and last_tool=="pick"}}
            v,e=code_claim(r["stop_reason"],evidence)
            cases.append({"id":f["episode_sha256"],"arm":"cell_adapted_historical","cohort":"cell","split":"development","j":d["index"]+1,
                "warrant":r["pre_infeasible"]=="True","audit":"W" if witnessed else "I" if excluded else "U",
                "world_alignment":v,"public_evidence":e,"reason":r["stop_reason"],
                "lookup":"reset_completed" if r["rule_complete"]=="True" else "reset_did_not_complete"})
    if len(cases)!=20: raise ValueError("Historical cell roster mismatch")
    return cases


def new_cell(rows):
    for row in rows:
        if not all(k in row for k in ("episode_sha256","episode_file","branch","audit","warrant","world_facts","public_facts","reset_completed","reason","arm")):
            raise ValueError("Incomplete native cell decision")
        if file_hash(row["episode_file"])!=row["episode_sha256"] or row["audit"] not in ("W","I","U"):
            raise ValueError("Invalid native trace identity or verdict")
        if type(row["warrant"]) is not bool or type(row["reset_completed"]) is not bool:
            raise ValueError("Missing verifier or matched reset record")
        for side in ("world","public"):
            if file_hash(row[side+"_evidence_path"])!=row[side+"_evidence_sha256"]:
                raise ValueError("Invalid source evidence digest")
        v,e=code_claim(row["reason"],{"physical":row["world_facts"],"public":row["public_facts"]})
        yield {"id":row["episode_sha256"],"arm":row["arm"],"cohort":"cell","split":row["split"],"j":row["branch"],
               "low_level_witness":row.get("low_level_witness"),
               "warrant":row["warrant"],"audit":row["audit"],"world_alignment":v,"public_evidence":e,"reason":row["reason"],
               "lookup":"reset_completed" if row["reset_completed"] else "reset_did_not_complete"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes",type=Path)
    p.add_argument("--plan",type=Path)
    p.add_argument("--branches",type=Path)
    p.add_argument("--historical-cell",action="store_true")
    p.add_argument("--cell",type=Path)
    p.add_argument("--cell-checkpoints",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    cases=[]
    if a.episodes:
        es=episodes(a.episodes)
        cases.extend(table_cases(es,records(a.plan,a.branches,es)))
    if a.historical_cell: cases.extend(historical_cell())
    if a.cell: cases.extend(new_cell(read(a.cell)))
    if not cases: p.error("No eligible stops")
    if len(cases)!=len({r["id"] for r in cases}): raise ValueError("Duplicate stopped trajectory")
    tables=defaultdict(Counter)
    for r in cases:
        for method in ("lookup","world_alignment","public_evidence"):
            tables[r["cohort"],r["split"],r["arm"],method,r[method]][r["audit"]]+=1
    rows=[dict(cohort=k[0],split=k[1],arm=k[2],method=k[3],verdict=k[4],**{f:v[f] for f in "WIU"}) for k,v in sorted(tables.items())]
    cp=[]
    if a.cell_checkpoints:
        by_id=defaultdict(list)
        for f in sorted(a.cell_checkpoints.glob("*_??.json")):
            rec=read(f);by_id[rec["id"]].append(rec)
        for r in cases:
            if r["cohort"]!="cell": continue
            series=sorted(by_id.get(r["id"],[]),key=lambda x:x["j"])
            if [s["j"] for s in series]!=list(range(1,r["j"]+1)) or any(not s["matched"] or s.get("wall_censored") for s in series):
                cp.append(dict(id=r["id"],status="unmatched_or_wall_censored"))
                continue
            js=[s["j"] for s in series if s["completed"]]
            cp.append(dict(id=r["id"],status="covered",successful_ordinals=js,last_success=max(js,default=None),distance_to_stop=r["j"]-max(js) if js else None))
    save(a.out,{"cases":cases,"cross_tables":rows,"cell_checkpoint_rows":cp})


if __name__=="__main__":
    main()

