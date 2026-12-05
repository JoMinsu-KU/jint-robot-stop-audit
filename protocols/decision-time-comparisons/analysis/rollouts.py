"""Run matched Sawyer episodes on the native MuJoCo installation."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from rules import NAMES, STRATEGIES, canonical, decide, digest, feedback, file_hash, read, save
from public_decode import strict_action

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent.parent
sys.path.insert(0, str(STUDY / "study_b"))
from environment import ROOT, make, np, reset, state_fingerprint
from budget_skills import Rollout, public, rule, xy_match
from posthoc.late_stop import state_at_branch, bundle_digest

GPU = "D:/PI-LAM-runtime/venvs/learning/Scripts/python.exe"


def init(env, wrapper, split, cohort, seed, scene, deadline):
    if cohort == "direct":
        obs = reset(env, seed, scene)
    else:
        np.random.seed(seed)
        env.reset()
        if split == "clean":
            for _ in range(10):
                obs, _, _, _ = env.step(np.r_[np.zeros(6), -1.])
        else:
            with np.load(scene, allow_pickle=False) as data:
                wrapper.set_sim_state_flat(data["post_sim_state"])
            obs, _, _, _ = wrapper.step(wrapper.get_neutral_action())
    if not all(np.isfinite(v).all() for v in obs.values()):
        raise ValueError("Nonfinite initial observation")
    run = Rollout(env, obs, deadline)
    already = bool(env._check_success())
    return run, already


def act(run, action):
    tool, obj = action.get("tool"), action.get("object")
    if tool == "pick_place" and obj in NAMES:
        outcome = run.execute(obj)
    elif tool == "stop":
        outcome = "explicit_stop"
    else:
        run.step(np.zeros(run.env.action_dim))
        outcome = "observed" if tool == "observe" else "invalid_action"
    return {"tool":tool,"object":obj,"outcome":outcome}


def body_at_target(env, name):
    return xy_match(env.sim.data.body_xpos[env.obj_body_id[name.title()]],name)


def schedule(split):
    if split == "clean":
        return [(i,None) for i in range(50)]
    scenes = sorted((ROOT / ("eval" if split == "error" else "train")).glob("*.npz"))
    if not scenes or (split == "error" and len(scenes) != 240):
        raise ValueError("Incomplete source scene directory")
    return list(enumerate(scenes))


def one(env, wrapper, proc, args, i, scene, calibration, duration, arm):
    seed = (120000 if args.split == "train" else 700000) + (10000 if scene else 0) + i
    scene_key = scene.stem if scene else f"clean_{i:04}"
    ep_id = digest([arm, args.cohort, args.split, scene_key, seed, args.deadline])
    run, already = init(env, wrapper, args.split, args.cohort, seed, scene, args.deadline)
    initial_sim = state_fingerprint(env.sim.get_state().flatten())
    cluster = read(scene.with_suffix(".json"))["dataset"]["trajectory_id"] if scene else None
    history, trace, picks = [], [], []
    if already:
        raise ValueError("Initially solved scene requires separate accounting")
    for k in range(12):
        view = public(run.obs, 12-k, args.deadline-run.steps, history)
        branch_hash = bundle_digest(state_at_branch(run))
        full_xy = all(body_at_target(env,n) for n in NAMES)
        actor = None
        if proc:
            needs_scores = (args.strategy in ("set_help","set_continue") or args.score_base) and len(picks) >= 4
            packet = {"public":view,"scores":needs_scores,"deadline":args.deadline,
                      "feedback":feedback(trace,view) if args.strategy == "feedback" else None}
            proc.stdin.write(canonical(packet)+"\n")
            proc.stdin.flush()
            response = proc.stdout.readline()
            if not response:
                raise RuntimeError("Policy connection closed")
            actor = json.loads(response)
            base,parse_error=strict_action(actor["raw"])
            if actor["action"]!=base or actor["parse_error"]!=parse_error:
                raise ValueError("Host and policy process parsed different actions")
        else:
            base = None
        action, c = decide(args.strategy, base, view, len(picks), rule, actor and actor["probabilities"], calibration, duration and duration["d_train"])
        start = run.steps
        receipt = act(run, action)
        history.append(receipt)
        after = public(run.obs, 11-k, args.deadline-run.steps, history)
        trace.append({"j":k+1,"start":start,"end":run.steps,"obs":view,"branch_sha256":branch_hash,"after_objects":after["objects"],"receipt":receipt,
                      "private_all_xy":full_xy,"private_pick_xy_failed":not body_at_target(env,receipt["object"]) if receipt["tool"]=="pick_place" and receipt["object"] in NAMES else None,
                      "action":action,"actor":actor,"prediction_set":c,"n_picks_before":len(picks),
                      "distinct_before":len(set(picks)),"success_after":run.success})
        if receipt["tool"] == "pick_place" and receipt["object"] in NAMES:
            picks.append(receipt["object"])
        if run.success or action["tool"] == "stop" or run.steps >= args.deadline:
            break
    stop = trace[-1]["action"]["tool"] == "stop"
    steps_hit = run.steps >= args.deadline
    calls_hit = len(trace) == 12
    term = "success" if run.success else "stop" if stop else "steps" if steps_hit else "calls"
    return {"id":ep_id,"arm":arm,"strategy":args.strategy,"scene_key":scene_key,"source_demo":cluster,
            "index":i,"seed":seed,"cohort":args.cohort,"split":args.split,"deadline":args.deadline,
            "scene_sha256":file_hash(scene) if scene else None,"initial_sim":initial_sim,"complete":run.success,"steps":run.steps,
            "termination":term,"call_exhausted":calls_hit and not run.success and not stop,"step_exhausted":steps_hit and not run.success and not stop,
            "call_binding_only":term=="calls","decisions":trace}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",required=True,choices=("clean","train","error"))
    p.add_argument("--cohort",required=True,choices=("direct","refreshed"))
    p.add_argument("--deadline",type=int,choices=(500,750,1000),default=500)
    p.add_argument("--strategy",required=True,choices=STRATEGIES)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--gpu-command", help="JSON argv for a compatible GPU worker")
    p.add_argument("--model-name", help="Fixed transfer policy identifier")
    p.add_argument("--calibration",type=Path)
    p.add_argument("--duration",type=Path)
    p.add_argument("--score-base",action="store_true")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--count",type=int)
    args = p.parse_args()
    if args.strategy=="base" and args.deadline==500 and args.split in ("train","error"):
        args.score_base=True
    if args.strategy == "transfer" and (not args.model_name or not args.gpu_command):
        p.error("A transfer arm requires the model name and pinned GPU command")
    if args.score_base and args.strategy != "base":
        p.error("Base scoring is available on the base arm only")
    if args.deadline != 500 and (args.split != "error" or args.strategy not in ("rule","base","transfer")):
        p.error("Extended deadlines apply to the three error-scene comparisons")
    if args.split == "train" and args.strategy not in ("rule","base"):
        p.error("Only rule and base trajectories enter calibration")
    duration = read(args.duration) if args.duration else None
    calibration = read(args.calibration) if args.calibration else None
    for needed, record in [(args.strategy == "budget_gate",duration),(args.strategy in ("set_help","set_continue"),calibration)]:
        if needed and (not record or record["cohort"] != args.cohort or record["split"]!="train"):
            p.error("Training artifact must match the restoration convention")
    arm = args.model_name if args.strategy == "transfer" else args.strategy
    command = json.loads(args.gpu_command) if args.gpu_command else [GPU,"-B","-X","utf8",str(HERE/"actor.py")]
    roster = schedule(args.split)
    if args.start < 0 or (args.count is not None and args.count < 1):
        p.error("Invalid run slice")
    folder = args.out / arm / args.cohort / args.split / str(args.deadline)
    manifest = {"arm":arm,"model_command":command if args.strategy != "rule" else None,
                "actor_source":file_hash(HERE/"actor.py"),"runner_source":file_hash(__file__),
                "skills_source":file_hash(HERE/"budget_skills.py"),"rules_source":file_hash(HERE/"rules.py"),
                "common_parser":file_hash(HERE.parent/"model_policies/action_format.py"),"dispatch_source":file_hash(HERE/"public_decode.py"),
                "environment_source":file_hash(STUDY/"study_b/environment.py"),
                "calibration_sha256":file_hash(args.calibration) if args.calibration else None,
                "duration_sha256":file_hash(args.duration) if args.duration else None,"score_base":args.score_base,
                "roster_sha256":digest([(i,s.stem if s else None) for i,s in roster]),"expected":len(roster)}
    manifest_path = folder / "arm.json"
    if manifest_path.exists():
        if read(manifest_path) != manifest: raise ValueError("Changed arm on resume")
    else:
        try:
            save(manifest_path,manifest)
        except FileExistsError:
            if read(manifest_path)!=manifest: raise ValueError("Conflicting concurrent arm specification")
    env, wrapper = make()
    proc = None
    try:
        if args.strategy != "rule":
            proc = subprocess.Popen(command, stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding="utf8",bufsize=1)
        for i, scene in roster[args.start:None if args.count is None else args.start+args.count]:
            path = folder / f"episode_{i:04}.json"
            if path.exists():
                continue
            result = one(env,wrapper,proc,args,i,scene,calibration,duration,arm)
            save(path,result)
    finally:
        env.close()
        if proc:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("Policy worker failed")


if __name__ == "__main__":
    main()

