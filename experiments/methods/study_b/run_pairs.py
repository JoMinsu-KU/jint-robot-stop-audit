"""Run either matched policy. Main results require a frozen development receipt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from environment import ROOT, make, reset, state_fingerprint, np
from skills import Rollout, public, rule, NAMES

HERE=Path(__file__).resolve().parent
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def get_sources(split):
    if split.endswith('clean'):
        return [None]*(50 if split=='clean' else 24)
    return sorted((ROOT/('eval' if split=='error' else 'train')).glob('*.npz'))

def generate(args):
    bundled=HERE/'freeze.json'
    if not args.split.startswith('dev'):
        frozen=json.loads(bundled.read_text())
        for name, sha in frozen['files'].items():
            if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=sha: raise RuntimeError(f'freeze mismatch {name}')
    output=Path(args.out)
    output.mkdir(exist_ok=True,parents=True)
    files=get_sources(args.split)
    if args.split=='error' and len(files)!=240: raise RuntimeError('release count')
    env, wrapper=make()
    actual=wrapper.get_fingerprint()
    bridge=None
    if args.bridge:
        bridge=subprocess.Popen(json.loads(args.bridge),stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                text=True,encoding="utf-8",bufsize=1)
    try:
        for i in range(args.start,min(len(files),args.start+args.count)):
            if i%args.shards !=args.shard:continue
            scene=files[i]
            is_dev=args.split.startswith('dev')
            seed=(120000 if is_dev else 700000)+(0 if scene is None else 10000)+i
            opaque=hashlib.sha256(f'{args.split}-opaque-{i:05}'.encode()).hexdigest()[:16]
            dest=output/f'{args.split}_{i:04}.json'
            if dest.exists():
                continue
            row=dict(index=i,episode_id=opaque,split=args.split,scene=None if scene is None else scene.stem,
                     seed=seed,infra_valid=False,policy="rule" if not bridge else "B1",
                     runtime_xml=actual["xml_hash"],termination="infrastructure_error")
            try:
                if scene:
                    meta=json.loads(scene.with_suffix('.json').read_text())
                    expected=meta["env_fingerprint"];row["expected_xml"]=expected["xml_hash"]
                    try:wrapper.verify_fingerprint(actual,expected);row['official_fingerprint_match']=True
                    except Exception as exc:
                        row['official_fingerprint_match']=False;row['fingerprint_error']=str(exc)
                    row["error_name"]=meta["error_spec"].get("error_name")
                    row["degree"]=meta["error_spec"].get("degree")
                obs=reset(env,seed,scene)
                if not all(np.all(np.isfinite(field)) for field in obs.values()):
                    raise RuntimeError("nonfinite observation after reset")
                run=Rollout(env,obs)
                row['protocol_tier']=('clean_macro_adaptation' if scene is None else
                                      'raw_fingerprint_matched_macro_adaptation' if row['official_fingerprint_match']
                                      else 'reconstructed_model_secondary')
                row['already_success']=bool(env._check_success())
                row['initial_sim_digest']=state_fingerprint(env.sim.get_state().flatten())
                previous=[];trace=[]
                for k in range(12):
                    view=public(run.obs,12-k,500-run.steps,previous)
                    if k==0:row['initial_obs_digest']=digest(view)
                    if bridge:
                        bridge.stdin.write(json.dumps(dict(episode_id=opaque,decision_index=k,public=view))+'\n');bridge.stdin.flush()
                        response=bridge.stdout.readline()
                        if not response: raise RuntimeError('policy bridge transport closed')
                        action=json.loads(response)
                    else:action=rule(view)
                    tool=action.get("tool");name=action.get("object")
                    before=run.steps
                    if tool=="stop":
                        outcome='explicit_stop';termination='stop'
                    elif tool=="pick_place" and name in NAMES:
                        outcome=run.execute(name);termination=None
                    else:
                        run.step(np.zeros(env.action_dim))
                        outcome="observed" if tool=="observe" else "invalid_action"
                        termination=None
                    if not k:row['first_tool']=tool
                    receipt=dict(tool=tool,object=name,outcome=outcome)
                    previous.append(receipt)
                    trace.append(dict(decision=k,obs=view,action=action,receipt=receipt,start=before,end=run.steps))
                    if run.success:termination='first_success'
                    elif run.steps>=500:termination='step_budget'
                    if termination:break
                row.update(infra_valid=True,steps=run.steps,complete=run.success,
                           termination=termination or 'call_budget',decisions=trace)
                if is_dev:row["motion_debug"]=run.debug
            except Exception as exc:
                row['infra_error']=repr(exc)
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(row,ensure_ascii=True,separators=(',',':')),encoding='utf8')
            tmp.replace(dest)
            print(args.split,i,row['termination'],row.get('steps'),flush=True)
    finally:
        env.close()
        if bridge:
            bridge.stdin.close(); bridge.wait(timeout=180)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['dev_error','dev_clean','error','clean'],required=True)
    p.add_argument('--out',required=True);p.add_argument('--start',type=int,default=0)
    p.add_argument('--count',type=int,default=100000);p.add_argument('--bridge')
    p.add_argument('--shards',type=int,default=1);p.add_argument('--shard',type=int,default=0)
    generate(p.parse_args())
