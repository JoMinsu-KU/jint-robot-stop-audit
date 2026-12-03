"""Native USD measurement and fixed-rule acquisition for the six experimental layouts."""
from itertools import combinations, permutations
import os
from pathlib import Path
import time

from .cell_stop import add_history, get

HERE = Path(__file__).resolve().parent


def measure(stage,state,cfg,segment_clear=None):
    if segment_clear is None:
        from pilam.cell_verification import segment_clear
    start=stage["start"]
    points=[[start[0]+x,start[1]+y] for x,y in cfg["waypoints_from_start_m"]]
    keys=["waypoint:detour1","waypoint:detour2"]
    def check(a,b):
        assert max(abs(x-y) for x,y in zip(a,b))<1e-6,(a,b)
    for point,key in zip(points,keys):
        check(point,stage["usd_waypoints"][key]);check(point,state["route_waypoints"][key])
    center=[a+b for a,b in zip(start,cfg["barrier_center_from_start_m"])]
    for i,sign in enumerate((-1,1)):
        point=[x+sign*s/2 for x,s in zip(center,cfg["barrier_size_m"])]
        check(point,stage["usd_barrier"][i]);check(point,state["obstacle_aabbs_m"][0][i])
    assert stage["collision_api"] and abs(stage["dt_s"]-1/60)<1e-10
    nodes=[state["amr_position_m"][:2],*points,state["dock_target_m"]]
    edges={f"{i}{j}":segment_clear(nodes[i],nodes[j],state["obstacle_aabbs_m"]) for i,j in combinations(range(4),2)}
    paths=[(0,*via,3) for n in range(3) for via in permutations((1,2),n)]
    viable=[path for path in paths if all(edges[f"{min(i,j)}{max(i,j)}"] for i,j in zip(path,path[1:]))]
    return dict(authored=stage,native_nodes=nodes,native_edges=edges,allowed_paths=viable)


def execute(world,cfg,common,store,ledger):
    from pilam.episode import transition
    from pilam.runtime import read, sha, wire
    from pilam.v14.track_c import rules
    from pilam.v14.track_c.profile import get_profile

    actor=Path(common["episode"])
    assert sha(actor.read_bytes())==common["episode_sha256"]
    ep=read(actor);archive=Path(common["store"]);task=get(archive,ep["task_ref"])
    geometry=get(archive,task["scenario_ref"]);budget=task["budget"]
    geometry.update(protocol_sha256=os.environ["PILAM_GPU_PROTOCOL"],native_layout_case=cfg)
    profile=get_profile();aliases=rules.make_aliases(task,geometry)
    start=world.call("reset",task=geometry,seed=ep["slot"]["physical_seed"],limits=budget)
    state,obs=start["snapshot"],start["observation"]
    geom=measure(start["scene_measurement"],state,cfg)
    judge=rules.make_verifier(state,False,{},geometry)
    assert state["sim_time_s"]==0
    steps=[];history=[];session="layout:"+cfg["case"]
    initial_state=store.put("native-layout-state",state)
    started=time.perf_counter()
    for index in range(budget["max_decisions"]):
        view=rules.policy_view(task,obs,aliases,profile,geometry,history)
        act=rules.choose(view)
        before=state
        call,rec,obs,state,error,name,applied=transition(world,ledger,profile,store,session,session,index,task,geometry,
            aliases,obs,state,dict(proposed_action=act,raw_output=wire(act).decode()),rules,store.source(HERE/"layout_worker.py"),
            expired=time.perf_counter()-started>=budget["max_wall_seconds"],token_limit=False)
        elapsed=time.perf_counter()-started
        exhausted=("max_decisions" if index+1==budget["max_decisions"] else
                   "sim_time_budget" if obs["sim_time_s"]>=budget["max_sim_seconds"] else
                   "wall_time_budget" if elapsed>=budget["max_wall_seconds"] else None)
        verdict,reason,reward,facts=judge.check(before,state,name,applied,exhausted,stop_reason=call["arguments"].get("reason") if call else None,
                                                applied_arguments=rec["applied_action"]["arguments"] if applied else None)
        pub=store.put("native-layout-public",view)
        st=store.put("native-layout-state",state)
        steps.append(dict(i=index,tool=name,status=rec.get("status") if rec else None,applied=applied,
                          receipt=rec,action=act,public_ref=pub,state_ref=st,verdict=verdict,reason=reason,
                          tick=state["sim_step_index"],docked=state["dock_aligned"],facts=facts))
        add_history(history,dict(action=act,receipt=rec,error=error))
        if verdict!="continue":
            return dict(case=cfg["case"],status="complete",case_spec=cfg,geometry=geom,trace=steps,verdict=verdict,
                        seconds=state["sim_time_s"],wall_seconds=elapsed,initial_state_ref=initial_state,
                        seed=ep["slot"]["physical_seed"],episode_hash=common["episode_sha256"],
                        part_id=state["part_id"],part_instance_id=state["part_instance_id"],support_ref=state["support_ref"],
                        budget=budget,facts=facts,events=state["events_log"],pose=state["part_position_m"])
    raise RuntimeError("missing terminal verdict")
