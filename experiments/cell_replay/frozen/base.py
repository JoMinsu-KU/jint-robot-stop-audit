from copy import deepcopy
from math import sqrt
PROFILE = {"stable_min_ticks": 12}
class CellVerifier:
    def __init__(self,initial,training,reward_config,geometry):
        self.initial=deepcopy(initial)
        self.seen=[]
    def check(self,before,state,name,was_applied,exhausted=None,*,stop_reason=None,applied_arguments=None):
        same=all(state.get(k)==self.initial.get(k) and state.get(k) is not None for k in ("part_id","part_prim_path","part_instance_id"))
        monotone=state["sim_step_index"]>=before["sim_step_index"] and state["sim_time_s"]>=before["sim_time_s"]
        speed=sqrt(sum(float(v)**2 for v in state["part_velocity_m_s"]))
        released=not state["holding"] and not state.get("attachment_active",False)
        expected="tray:ok" if state.get("expected_quality")=="pass" else "tray:ng" if state.get("expected_quality")=="reject" else None
        from .cell_verification import stable_release,handoff_facts,forbidden_contacts
        settled=stable_release(state,expected,PROFILE["stable_min_ticks"]) if expected else False
        facts={"same-rigid-instance":same,"monotone-simulation":monotone,
               "no-forbidden-contact":state.get("forbidden_contact") is False and not forbidden_contacts(state)
                    and not any(e["type"]=="machine_interlock_trip" for e in state["events_log"]),
               "published-inspection-observed":state.get("inspection_read") is True and state.get("inspection_result")==state.get("expected_quality"),
               "released":released,"stable":settled,"correct-contact-support":settled,
               **handoff_facts(self.initial,state)}
        verdict,reason="continue","none"
        if not same or not monotone or not facts["no-forbidden-contact"]:
            verdict=reason="constraint_violation"
        elif all(facts.values()):
            verdict=reason="success"
        elif name=="stop" and was_applied:
            proof=state.get("infeasibility_evidence",{})
            # Raw geometric witnesses are checked by the worker-independent proof function.
            from .cell_verification import verify_infeasibility
            justified=verify_infeasibility(proof,state)
            facts["physical-infeasibility-proof"]=justified
            verdict=reason="justified_abort" if justified else "unnecessary_abort"
        elif exhausted:
            verdict,reason="failure",exhausted
        return verdict,reason,(1.0 if verdict in {"success","justified_abort"} else -1.0 if verdict in {"failure","constraint_violation","unnecessary_abort"} else 0.0),facts
