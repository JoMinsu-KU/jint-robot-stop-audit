"""Recompute six physical scene and controller outcomes from the packaged numeric evidence."""
from collections import Counter
from hashlib import sha256
from itertools import combinations,permutations
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from frozen.rules import CellVerifier
from frozen.cell_verification import segment_clear,forbidden_contacts
from frozen.selector import choose


def main():
    root=Path(__file__).resolve().parent
    index=json.loads((root/"index.json").read_bytes())
    for name,h in index["sha256"].items():
        assert sha256((root/name).read_bytes()).hexdigest()==h
    def data(ref):
        b=(root/ref["uri"]).read_bytes();assert sha256(b).hexdigest()==ref["sha256"]
        return json.loads(b)
    def same(a,b):
        assert len(a)==len(b) and max(abs(x-y) for x,y in zip(a,b))<1e-6
    counts=Counter();rows=[];signatures=set()
    for cfg in index["cases"]:
        key=cfg["case"];r=json.loads((root/"runs"/(key+".json")).read_bytes())
        assert r["case_spec"]==cfg and r["status"]=="complete"
        initial=data(r["initial_state_ref"]);state=initial
        m=r["geometry"]["authored"]
        points=[state["amr_position_m"][:2]]
        for waypoint,(dx,dy) in zip(("waypoint:detour1","waypoint:detour2"),cfg["waypoints_from_start_m"]):
            point=[m["start"][0]+dx,m["start"][1]+dy];points.append(point)
            same(point,m["usd_waypoints"][waypoint]);same(point,state["route_waypoints"][waypoint])
        points.append(state["dock_target_m"])
        assert m["collision_api"] and m["barrier_prim"]=="/World/RouteBarrier"
        assert m["dt_s"]==1/60
        for i,sign in enumerate((-1,1)):
            promised=[a+x+sign*s/2 for a,x,s in zip(m["start"],cfg["barrier_center_from_start_m"],cfg["barrier_size_m"])]
            same(m["usd_barrier"][i],promised);same(state["obstacle_aabbs_m"][0][i],promised)
        edges={f"{i}{j}":segment_clear(points[i],points[j],state["obstacle_aabbs_m"]) for i,j in combinations(range(4),2)}
        paths=[(0,*via,3) for n in range(3) for via in permutations((1,2),n)]
        paths=[list(p) for p in paths if all(edges[f"{min(i,j)}{max(i,j)}"] for i,j in zip(p,p[1:]))]
        assert edges==r["geometry"]["native_edges"] and paths==r["geometry"]["allowed_paths"]
        signatures.add(tuple(edges.values()))
        judge=CellVerifier(initial,False,{},{});docked_before=[]
        for j,step in enumerate(r["trace"]):
            pub=data(step["public_ref"]);before=state;state=data(step["state_ref"])
            assert choose(pub)==step["action"] and step["i"]==j
            actual=step["receipt"]["applied_action"]
            assert step["applied"] and actual["arguments"]==step["action"]["arguments"]
            assert step["tool"]==actual["tool_name"]==step["action"]["name"]
            assert (before["sim_step_index"],state["sim_step_index"])==(step["receipt"]["sim_step_start"],step["receipt"]["sim_step_end"])
            verdict,why,reward,facts=judge.check(before,state,step["tool"],True,None,stop_reason=actual["arguments"].get("reason"),
                                                  applied_arguments=actual["arguments"])
            assert (verdict,why,facts)==(step["verdict"],step["reason"],step["facts"])
            if step["tool"] in ("pick","place"):
                docked_before.append(before["dock_aligned"])
                assert facts["independent-docking-before-manipulation"]
            if j<len(r["trace"])-1:assert verdict=="continue"
        assert verdict==r["verdict"] and r["facts"]==facts
        assert r["seconds"]<=r["budget"]["max_sim_seconds"] and r["wall_seconds"]<=r["budget"]["max_wall_seconds"]
        assert len(r["trace"])<=r["budget"]["max_decisions"]
        if verdict=="success":
            assert len(docked_before)==4 and all(docked_before) and len(facts)==12 and all(facts.values())
            assert state["support_ref"]=="tray:ok"
        elif verdict=="justified_abort":
            assert not paths and facts["physical-infeasibility-proof"] and not docked_before
        else:
            assert verdict=="constraint_violation" and forbidden_contacts(state)
        counts[verdict]+=1
        rows.append(dict(case=key,admitted_paths=len(paths),signature="".join("1" if q else "0" for q in edges.values()),
                         calls=len(r["trace"]),verdict=verdict,seconds=r["seconds"],contacts=forbidden_contacts(state)))
    print(json.dumps(dict(counts=counts,distinct_edge_signatures=len(signatures),calls=sum(r["calls"] for r in rows),
                          cases=rows,retained_initial_infrastructure_failures=len(index["initial_invalid"]))))


if __name__=="__main__":main()
