"""Standard-library recount of recorded pick durations and exhaustive short-budget branches."""
import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


COHORTS = ("frozen_error", "frozen_clean", "sync_error", "open_clean")
OBJECTS = ("milk","bread","cereal","can")


def distribution(values):
    return [len(values),min(values),median(values),max(values)] if values else [0,None,None,None]


def read(root,name):
    return json.loads((root/name).read_bytes())


def summarize(root, verify_checksums=True):
    if verify_checksums:
        cover=(root/"SHA256SUMS.txt").read_text("utf8").splitlines()
        for line in cover:
            digest,name=line.split("  ",1)
            path=(root/name).resolve()
            path.relative_to(root.resolve())
            if sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError("File digest mismatch: "+name)
    protocol=read(root,"protocol.json")
    assert protocol["phase_minima"]==[3,3,6,3,3,3,5,3]
    if verify_checksums:
        source=(root/"frozen"/"skills.py").read_bytes()
        assert sha256(source).hexdigest()==protocol["skill_sha256"]
        parsed=ast.parse(source)
        roll=next(n for n in parsed.body if isinstance(n,ast.ClassDef) and n.name=="Rollout")
        exe=next(n for n in roll.body if isinstance(n,ast.FunctionDef) and n.name=="execute")
        moves=[n for n in ast.walk(exe) if isinstance(n,ast.Call) and
               isinstance(n.func,ast.Name) and n.func.id=="way"]
        timings=[(n.args[0].value,n.args[4].value) for n in sorted(moves,key=lambda n:n.lineno)]
        assert timings==[("approach",3),("descend",3),("close",6),("lift",3),("carry",3),
                         ("lower",3),("release",5),("retreat",3),("retreat",3)]
    minima=sum(protocol["phase_minima"])
    rows=read(root,"paired_calls.json")
    roster=read(root,"all_stops.json")
    cases={(c["condition"],c["index"]):c for c in protocol["cases"]}
    all_stops={(s["cohort"],s["index"]):s for s in roster}
    assert len(rows)==580 and len(all_stops)==len(roster)==106 and len(cases)==27
    pairs={}
    calls=defaultdict(lambda:defaultdict(list))
    budgets=defaultdict(list)
    checks=defaultdict(Counter)
    initial_flags={}
    for item in rows:
        cohort,index = item["cohort"],item["index"]
        assert (cohort,index) not in pairs
        pair=item["pair"]; pairs[cohort,index]=pair
        b1,rule = pair["b1"],pair["rule"]
        if cohort in ("frozen_error","sync_error"):
            initial_flags[cohort,index]=item["xy"]
        for ep in (rule,b1):
            actions=ep["actions"]
            assert len(actions)<=12 and actions[0][2]==0
            end=0
            for ordinal,(tool,obj,start,finish) in enumerate(actions):
                assert start==end and 0<=start<=finish<=500
                end=finish
                if tool!="pick_place" or obj not in OBJECTS:continue
                if ordinal==len(actions)-1 and ep["complete"]:
                    key="goal"
                elif finish==500:
                    key="horizon"
                else:
                    key="uninterrupted"
                    assert finish-start>=minima
                calls[cohort][key].append(finish-start)
        checks[cohort]["pairs"]+=1
        checks[cohort]["both"]+=int(b1["complete"] and rule["complete"])
        checks[cohort]["neither"]+=int(not b1["complete"] and not rule["complete"])
        actions=b1["actions"]
        if actions[-1][0]=="stop" and len(actions)>1:
            stop=all_stops[cohort,index]
            assert stop["actor_sha256"]==b1["sha256"] and stop["allowed_steps"]==500-actions[-1][2]
            assert stop["allowed_calls"]==13-len(actions) and stop["reset_complete"]==rule["complete"]
            assert actions[-1][2]==actions[-1][3] and not b1["complete"]
            checks[cohort]["reset_completions"]+=int(rule["complete"])
            checks[cohort]["rule_witnesses"]+=int(stop["rule_completed"])
            budgets[cohort].append(stop["allowed_steps"])
        else:
            assert (cohort,index) not in all_stops
    assert all(initial_flags["frozen_error",i]==initial_flags["sync_error",i] for i in range(240))
    full={k:[v for c in COHORTS for v in calls[c][k]] for k in ("goal","horizon","uninterrupted")}
    global_min_goal=min(full["goal"])
    assert set(cases)=={key for key,s in all_stops.items() if s["allowed_steps"]<minima}
    status_rows=[]
    expected_files=set()
    for key,case in cases.items():
        cohort,index=key
        source=all_stops[key]
        assert not source["rule_completed"], "Avoid double counting a short-budget witness."
        assert case["branch_sha256"]==source["verified_branch_sha256"]
        assert case["actor_sha256"]==source["actor_sha256"]
        assert (case["allowed_steps"],case["allowed_calls"])==(source["allowed_steps"],source["allowed_calls"])
        allowed_steps,allowed_calls=case["allowed_steps"],case["allowed_calls"]
        max_delay=min(allowed_steps,allowed_calls)
        programs=[(delay,obj) for delay in range(max_delay) for obj in OBJECTS]+[(max_delay,None)]
        checked=0
        positive=0
        prefix_views={}
        for delay,obj in programs:
            fname=f'runs/{cohort}/{index:04}_{delay:02}_{obj or "neutral"}.json'
            expected_files.add(fname)
            path=root/fname
            if not path.is_file():continue
            result=read(root,fname)
            if result["status"]!="valid":continue
            assert (result["condition"],result["index"],result["leading_observations"],result["object"])==(*key,delay,obj)
            assert result["branch"]==case["branch_sha256"] and result["first_step"]==500-allowed_steps
            actions=result["steps"]
            assert 0<len(actions)<=allowed_calls and len(actions)<=delay+(obj is not None)
            end=result["first_step"]
            for j,step in enumerate(actions):
                assert step["before"]==end and step["before"]<step["end"]<=500
                assert step["view"]==prefix_views.setdefault(j,step["view"])
                end=step["end"]
                tool=step["action"]["tool"]
                if j<delay:
                    assert tool=="observe" and end==step["before"]+1
                else:
                    assert tool=="pick_place" and step["action"]["object"]==obj
                    assert j==len(actions)-1
                    assert step["success"] or end==500
                if step["success"]:assert j==len(actions)-1
            assert end==result["end_step"] and result["complete"]==actions[-1]["success"]
            assert result["complete"] or end==500 or len(actions)==allowed_calls
            if delay==0:
                old=source["immediate_candidates"][obj]
                assert [end,result["complete"],actions[0]["view"],actions[0]["outcome"]]==old
            positive+=int(result["complete"])
            checked+=1
        result="witnessed" if positive else "excluded" if checked==len(programs) else "unresolved"
        checks[cohort][result]+=1
        if result=="excluded" and source["reset_complete"]:
            checks[cohort]["excluded_reset_positive"]+=1
        checks[cohort]["checked_programs"]+=checked
        status_rows.append(dict(cohort=cohort,index=index,allowed_steps=allowed_steps,allowed_calls=allowed_calls,
                                enumeration_status=result,checked=checked,expected=len(programs),positive=positive))
    present={p.relative_to(root).as_posix() for p in (root/"runs").glob("*/*.json")}
    assert present.issubset(expected_files)
    summary={}
    for c in COHORTS:
        counts=checks[c]
        n=len(budgets[c])
        summary[c]=dict(paired=dict(counts), stops=n, residual_steps=distribution(budgets[c]),
                        has_at_least_29=sum(v>=minima for v in budgets[c]),
                        has_at_least_empirical_goal_minimum=sum(v>=global_min_goal for v in budgets[c]),
                        durations={k:distribution(calls[c][k]) for k in full},
                        recoverable_bounds_numerators=[counts["rule_witnesses"]+counts["witnessed"],n-counts["excluded"]]
                        if n else None)
    return dict(all_durations={k:distribution(v) for k,v in full.items()}, per_cohort=summary,
                eligible_short=len(cases), expected_programs=len(expected_files),
                observed_programs=len(present), individual_short_stops=status_rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path,nargs="?",default=Path(__file__).resolve().parent)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    results=summarize(args.folder)
    if args.output:args.output.write_text(json.dumps(results,indent=2)+"\n","utf8")
    print(json.dumps({k:v for k,v in results.items() if k!="individual_short_stops"}))
