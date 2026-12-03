"""Host-only cell proofs recomputed from native contacts, poses and time, never tool success."""
from math import dist, sqrt

def norm(values):
    return sqrt(sum(float(v)**2 for v in values))

def forbidden_contacts(state):
    forbidden=[]
    for item in state["contact_pairs"]:
        if item["reports"]<=0:continue
        pair=item["colliders"]
        has=lambda prefix:any(p.startswith(prefix) for p in pair)
        blocked=has("/World/Blockers/") and (has("/World/Robot/") or has("/World/Objects/"))
        hand_floor="/World/Floor" in pair and any(has("/World/Robot/panda_"+s) for s in ("hand","leftfinger","rightfinger"))
        amr_collision=has("/World/AMR/") and (has("/World/RouteBarrier") or has("/World/Trays/") or has("/World/Robot/"))
        if blocked or hand_floor or amr_collision:forbidden.append(item)
    return forbidden

def segment_clear(a,b,boxes,margin=.24):
    for lower,upper in boxes:
        lo,hi=0.,1.
        for k in (0,1):
            delta=b[k]-a[k]
            if abs(delta)<1e-12:
                if not lower[k]-margin<=a[k]<=upper[k]+margin:
                    lo,hi=1.,0.; break
            else:
                p,q=(lower[k]-margin-a[k])/delta,(upper[k]+margin-a[k])/delta
                lo,hi=max(lo,min(p,q)),min(hi,max(p,q))
        if lo<=hi: return False
    return True

def verify_infeasibility(proof,state):
    """Declared permitted route graph or exhausted, physically empty bounded retry."""
    events=state["events_log"]
    if state.get("route_blocked"):
        boxes=state["obstacle_aabbs_m"]
        todo=[state["amr_position_m"][:2]]
        remaining=list(state["route_waypoints"].values())
        while todo:
            current=todo.pop()
            if segment_clear(current,state["dock_target_m"],boxes):
                return False
            reachable=[v for v in remaining if segment_clear(current,v,boxes)]
            todo.extend(reachable)
            remaining=[v for v in remaining if v not in reachable]
        return bool(boxes) and any(e["type"]=="navigation_end" and e.get("status")=="blocked" for e in events)
    misses=[e for e in events if e["type"]=="measured_empty_pick"]
    return (len(misses)>=2 and state.get("permitted_retries_remaining")==0 and state.get("reacquired") is True
            and state.get("holding") is None and all(min(e.get("finger_positions_m",[0]))>.03 and
                not e.get("finger_contacts") for e in misses[-2:]))

def stable_release(state,destination,min_ticks=12):
    if destination not in state["trays"]:
        return False
    tray=state["trays"][destination]
    support_path=tray["support_prim_path"]
    samples=state["settle_samples"][-min_ticks:]
    if (len(samples)!=min_ticks or state.get("holding") is not None or state.get("finger_contacts")
        or state.get("support_ref")!=destination or norm(state["part_velocity_m_s"])>.025):
        return False
    if state.get("attachment_active",False):
        return False
    ticks=[s["tick"] for s in samples]
    if ticks!=list(range(ticks[0],ticks[0]+min_ticks)) or ticks[-1]!=state["sim_step_index"]:
        return False
    if dist(state["part_position_m"],samples[-1]["position_m"])>1e-6:
        return False
    # Sample clock is native absolute tick; every sample must contain current contact evidence.
    for sample in samples:
        pair_ok=any(support_path in p["colliders"] and state["part_prim_path"]+"/Box" in p["colliders"]
                    and p["reports"]>0 and 0<=sample["tick"]-p["last_tick"]<=4 for p in sample["contact_pairs"])
        pos=sample["position_m"]; center=tray["position_m"]
        if (not pair_ok or not sample["gripper_open"] or sample["fingers_touching"]
            or norm(sample["linear_velocity_m_s"])>.025 or norm(sample["angular_velocity_rad_s"])>.25
            or abs(pos[0]-center[0])>.10 or abs(pos[1]-center[1])>.054
            or abs(pos[2]-(center[2]+.018))>.008 or dist(pos,samples[0]["position_m"])>.003):
            return False
    return True

def handoff_facts(initial,state):
    keys=("part_id","part_prim_path","part_instance_id","stage_identity")
    identity=all(initial.get(k) is not None and initial.get(k)==state.get(k) for k in keys)
    events=state["events_log"]
    same=identity and state["stage_resets_in_episode"]==0 and state["materialized_initial_part_count"]==1
    same=same and all(e["part_id"]==initial["part_id"] and e["part_instance_id"]==initial["part_instance_id"] for e in events)
    def grab(source):
        contact=next((e for e in events if e["type"]=="pick_contact" and e.get("source_ref")==source),None)
        lift=next((e for e in events if e["type"]=="lift_observed" and e.get("source_ref")==source),None)
        valid=(contact and lift and lift["sim_tick"]>contact["sim_tick"] and lift["z_m"]-contact["z_m"]>=.02
               and all(any("panda_"+side+"finger" in c for c in contact["finger_contacts"]) for side in ("left","right")))
        return bool(valid),contact,lift
    jig=next((e for e in events if e["type"]=="stable_release" and e.get("destination_ref")=="tray:jig"),None)
    start=next((e for e in events if e["type"]=="machine_cycle_started"),None)
    done=next((e for e in events if e["type"]=="inspection_published"),None)
    final=next((e for e in events if e["type"]=="stable_release" and e.get("destination_ref") in {"tray:ok","tray:ng"}),None)
    source_ok,source_contact,source_lift=grab("tray:source")
    jig_ok,jig_contact,jig_lift=grab("tray:jig")
    cycle=bool(jig and start and done and jig["stable_ticks"]>=12 and jig["arm_clear"] is True
               and jig["sim_tick"]<=start["sim_tick"]<done["sim_tick"] and done["sim_tick"]-start["sim_tick"]>=30
               and dist(jig["part_position_m"],done["part_position_m"])<=.003)
    cycle_rows=state.get("cycle_samples",[])
    # No inferred PASS when the machine's per-tick physical witness is absent.
    if cycle:
        tray=state["trays"]["tray:jig"]
        cycle=([r["tick"] for r in cycle_rows]==list(range(start["sim_tick"]+1,done["sim_tick"]+1))
               and len(cycle_rows)>=30)
        for row in cycle_rows:
            pos=row["part_position_m"];tcp=row["gripper_tcp_m"];center=tray["position_m"]
            clear=tcp[2]>=center[2]+.095 or dist(tcp[:2],center[:2])>.17
            cycle=cycle and (row["part_instance_id"]==initial["part_instance_id"] and clear
                and row["support_ref"]=="tray:jig" and state["part_prim_path"]+"/Box" in row["contact_pair"]
                and tray["support_prim_path"] in row["contact_pair"] and 0<=row["tick"]-row["contact_last_tick"]<=4
                and dist(pos,jig["part_position_m"])<=.003)
    sequence_ok=bool(source_ok and jig_ok and jig and done and final and
                     source_lift["sim_tick"]<jig["sim_tick"]<=start["sim_tick"]<done["sim_tick"]
                     <jig_contact["sim_tick"]<jig_lift["sim_tick"]<final["sim_tick"]<=state["sim_step_index"])
    return {"same-rigid-instance":same,"source-contact-and-lift":source_ok,
            "jig-contact-and-lift":jig_ok,"cycle-physical-evidence":bool(cycle),"physical-sequence":sequence_ok}
