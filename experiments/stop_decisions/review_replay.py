"""Offline recount of the published manufacturing audit and public interventions.

Run this file next to evidence.json, using Python 3.9+; no external dependencies.
"""
import hashlib
import json
from collections import Counter
from itertools import permutations
from pathlib import Path


def require(check, message):
    if not check:
        raise ValueError(message)


def clear(a, b, boxes, margin):
    for lower, upper in boxes:
        left, right = 0., 1.
        for i in (0, 1):
            d = b[i] - a[i]
            if abs(d) < 1e-12:
                if not lower[i] - margin <= a[i] <= upper[i] + margin:
                    left, right = 1., 0.
                    break
            else:
                p, q = (lower[i] - margin - a[i]) / d, (upper[i] + margin - a[i]) / d
                left, right = max(left, min(p,q)), min(right,max(p,q))
        if left <= right:
            return False
    return True


def stop_warrant(s):
    if s["route_blocked"]:
        options = s["waypoints"]
        for n in range(len(options) + 1):
            for intermediate in permutations(options, n):
                path = [s["amr"], *intermediate, s["dock"]]
                if all(clear(a,b,s["boxes"],.24) for a,b in zip(path,path[1:])):
                    return False
        return bool(s["boxes"] and s["blocked_navigation_events"])
    misses = s["measured_empty_picks"]
    return (len(misses) >= 2 and s["retries_remaining"] == 0 and s["reacquired"] is True
            and s["holding"] is None and all(min(m["finger_positions_m"])>.03 and not m["contacts"]
                                               for m in misses[-2:]))


def cell_table(cell):
    roster = {(r["series"],r["id"]) for r in cell["roster"]}
    require(len(roster)==len(cell["roster"]), "duplicate cell episode")
    count = {series:Counter(episodes=sum(k[0]==series for k in roster), stops=0, warrant=0,
                            witnessed=0,undetermined=0) for series in sorted({k[0] for k in roster})}
    seen = set()
    for x in cell["stops"]:
        key = x["series"],x["id"]
        require(key in roster and key not in seen, "unknown or repeated stop episode")
        seen.add(key)
        require(x["applied"]=="stop" and x["issue_tick"]==x["before"]["tick"] and
                x["end_tick"]==x["after"]["tick"] and x["obs_tick"]==x["issue_tick"], "stop identity")
        warranted = stop_warrant(x["before"])
        comparator = x.get("comparator")
        witnessed = False
        if comparator:
            r = comparator
            match = (x["state_sha"]==r["state_sha"] and x["actor_view_sha"]==r["actor_view_sha"] and
                     x["prefix"]==r["prefix"] and x["seed"]==r["seed"])
            calls_left = min(x["call_cap"],x["decision_cap"]) - len(x["prefix"])
            sim_left = x["sim_cap"] - x["before"]["sim_s"]
            wall_left = x["wall_cap"] - x["whole_episode_wall_s"]
            budget = (0 < r["suffix_calls"] <= calls_left and 0 <= r["end_tick"]/60-r["start_sim_s"] <= sim_left
                      and r["whole_episode_wall_s"] <= wall_left)
            witnessed = match and budget and r["terminal_verdict"]=="success"
        require(not (warranted and witnessed), "conflicting evidence")
        c = count[x["series"]]
        c["stops"]+=1
        c["warrant"]+=int(warranted);c["witnessed"]+=int(witnessed)
        c["undetermined"]+=int(not warranted and not witnessed)
    return count


FIRST = ("milk","bread","cereal","can","observe")
COHORTS = ("frozen_error","frozen_clean","sync_error","open_clean")


def inspect_trace(trace, previous, calls, steps):
    require(bool(trace), "missing nonterminal replacement")
    require(trace[0]["step"]==12-calls and trace[0]["start"]==500-steps, "wrong residual budget")
    require(trace[0]["view_sha256"]==previous, "unmatched branch observation")
    for i,action in enumerate(trace):
        require(action["end"]>=action["start"] and action["end"]<=500 and action["step"]<12, "budget exceeded")
        require(action["action"]["tool"] in ("observe","pick_place") and
                action["action"]["tool"]==action["receipt"]["tool"], "invalid alternative")
        if i:
            require(trace[i-1]["end"]==action["start"] and trace[i-1]["step"]+1==action["step"],"broken prefix")


def public_tables(rows):
    c7 = {k:Counter(episodes=0,matched=0,recovered=0,step_limit=0,call_limit=0) for k in COHORTS}
    c8 = {k:Counter(stops=0,branches=0,rule=0,any=0) for k in COHORTS}
    seen=set()
    for x in rows:
        key=x["cohort"],x["index"]; require(key not in seen,"duplicate episode")
        seen.add(key);a,b=c7[key[0]],c8[key[0]];a["episodes"]+=1
        decisions=x["decisions"]
        eligible=(x["valid"] and x["termination"]=="stop" and len(decisions)>1 and
                  decisions[-1]["action"]["tool"]=="stop" and decisions[-1]["receipt"]["outcome"]=="explicit_stop")
        require(eligible==("rule_branch" in x),"episode/branch roster differs")
        if not eligible:
            continue
        for i,dec in enumerate(decisions):
            require(dec["start"]== (decisions[i-1]["end"] if i else 0) and dec["decision"]==i,"archived prefix endpoints")
        last=decisions[-1];require(last["start"]==last["end"],"stop charged unexpected physics steps")
        steps,calls = 500-last["start"],12-last["decision"]
        r=x["rule_branch"];hs=r["deterministic_replay_hashes"]
        require(len(hs)==2 and hs[0]==hs[1] and x["actor_source_sha"]==r["source_sha256"],"unmatched replay/source")
        trace=r["continuation"]
        require((steps,calls)==(r["allowed_steps"],r["allowed_calls"]), "wrong rule budget")
        inspect_trace(trace,last["view_sha"],calls,steps)
        require(trace[-1]["end"]==r["end_steps"] and len(trace)==r["consumed_calls"],"rule duration")
        a["matched"]+=1; a["recovered"]+=int(r["recovered"])
        if not r["recovered"]:
            step_limit = trace[-1]["end"]==500
            call_limit = trace[-1]["step"]==11
            require(step_limit != call_limit,"unknown/ambiguous terminal limit in this sample")
            a["step_limit"]+=step_limit; a["call_limit"]+=call_limit
        options=x["alternatives"];require(len(options)==5 and {o["starter"] for o in options}==set(FIRST),"incomplete action set")
        successes=[]; controls=0
        for arm in options:
            history=arm["continuation"];first=history[0]["action"]
            expected=({"tool":"observe"} if arm["starter"]=="observe" else {"tool":"pick_place","object":arm["starter"]})
            require(first==expected and arm["state_sha256"]==hs[0] and arm["status"]=="valid","unmatched candidate")
            require(arm["prefix_source_sha256"]==x["actor_source_sha"] and arm["prior_continuation_sha256"]==x["rule_source_sha"],"branch sources")
            require((steps,calls)==(arm["allowed_steps"],arm["allowed_calls"]), "wrong alternative budget")
            inspect_trace(history,last["view_sha"],calls,steps)
            require(arm["end_steps"]==history[-1]["end"],"wrong branch endpoint")
            if first==trace[0]["action"]:
                require(history==trace and arm["complete"]==r["recovered"],"rule control failed replication")
                controls+=1
            successes.append(arm["complete"])
        require(controls==1,"missing or duplicate rule control")
        b["branches"]+=len(options); b["stops"]+=1; b["rule"]+=int(r["recovered"]);b["any"]+=int(any(successes))
    return c7,c8


def fresh_cell_table(cell,branches):
    cases={s["id"]:s for s in cell["stops"] if s["series"]=="cell_pinn"}
    require(len(branches)==len(cases) and {p["slot"] for p in branches}==set(cases), "cell intervention roster")
    groups={}
    disposition=Counter(warrant=0, witnessed=0, undetermined=0)
    required_facts=set("same-rigid-instance monotone-simulation no-forbidden-contact published-inspection-observed released stable correct-contact-support source-contact-and-lift jig-contact-and-lift cycle-physical-evidence physical-sequence independent-docking-before-manipulation".split())
    for b in branches:
        stop=cases[b["slot"]]; count=groups.setdefault(b["condition"],Counter(eligible=0,matched=0,completed=0,
                                                               later_warrant=0,unmatched=0))
        count["eligible"]+=1
        require(stop["source_sha"]==b["episode_sha256"] and b["condition"]==stop["condition"],"cell branch source")
        warrant=stop_warrant(stop["before"])
        if not b["eligible_branch"]:
            count["unmatched"]+=1;disposition["warrant" if warrant else "undetermined"]+=1
            continue
        require(b["status"]=="intervened" and b["observed_prefix_match"] and b["second_prefix_match"],"unverified cell reconstruction")
        require(b["archived_prefix_hashes"]==b["checks"] and len(b["checks"])==len(stop["prefix"])+1,"historical/replayed prefix")
        require(b["checks"][-1]["state"]==stop["state_sha"] and b["checks"][-1]["archived_policy_view"]==stop["actor_view_sha"],
                "historical/replayed stop")
        acts=b["actions"];start=b["stop_index"];calls=min(stop["decision_cap"],stop["call_cap"])-start
        require(calls==b["calls_left"] and 0<len(acts)<=calls and
                all(a["index"]==start+k for k,a in enumerate(acts)), "new cell actions/budget")
        require(abs(b["sim_seconds_left"]-(stop["sim_cap"]-stop["before"]["sim_s"]))<1e-7 and
                abs(b["wall_seconds_lower_bound"]-(stop["wall_cap"]-stop["whole_episode_wall_s"]))<1e-7 and
                0<=b["elapsed_s"]<=b["wall_seconds_lower_bound"], "new cell wall-clock/sim budget")
        require(acts[-1]["tick"]/60<=stop["sim_cap"] and abs(acts[-1]["tick"]/60-b["final_sim_s"])<1e-7 and
                acts[-1]["verdict"]==b["final_verdict"], "terminal cell predicate/budget")
        require(required_facts.issubset(b["facts"]),"missing terminal cell facts")
        complete=all(b["facts"][key] for key in required_facts) and b["final_verdict"]=="success"
        require(complete==b["completed"] and not (complete and warrant),"inconsistent completion")
        count["matched"]+=1;count["completed"]+=int(complete)
        count["later_warrant"]+=int(b["final_verdict"]=="justified_abort")
        disposition["witnessed" if complete else "warrant" if warrant else "undetermined"]+=1
    return {"per_condition":groups,"issue_time_after_interventions":disposition}


def recount(evidence):
    t7,t8=public_tables(evidence["public"])
    return {"cell_stop_adjudication":cell_table(evidence["cell"]),"late_rule_interventions":t7,
            "five_first_actions":t8,"new_cell_continuations":fresh_cell_table(evidence["cell"],evidence["new_cell_continuations"])}


if __name__=="__main__":
    folder=Path(__file__).resolve().parent
    for s in (folder/"SHA256SUMS.txt").read_text().splitlines():
        sha,name=s.split("  ",1)
        require(hashlib.sha256((folder/name).read_bytes()).hexdigest()==sha, f"digest mismatch: {name}")
    print(json.dumps(recount(json.loads((folder/"evidence.json").read_bytes())),indent=2))
