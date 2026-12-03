"""Verify logged prefixes twice, then branch at the later explicit terminal decision."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
POLICY=STUDY.parent/'policy_b'
sys.path.insert(0,str(STUDY))
from environment import ROOT, make, reset, state_fingerprint, np
from skills import Rollout, public, rule, NAMES
from run_pairs import digest

CONDITIONS={
    'frozen_error':('error','final',240),
    'frozen_clean':('clean','final',50),
    'sync_error':('error','error_sensitivity',240),
    'open_clean':('clean','clean_sensitivity',50)
}
def init_run(env,w,row,condition):
    scene=ROOT/'eval'/(row['scene']+'.npz') if row['scene'] else None
    if condition in ('frozen_error','frozen_clean'):
        obs=reset(env,row['seed'],scene)
    else:
        np.random.seed(row['seed']);env.reset()
        if condition=='open_clean':
            for _ in range(10):
                obs,_,_,_=env.step(np.r_[np.zeros(6),-1.])
        else:
            with np.load(scene,allow_pickle=False) as f:w.set_sim_state_flat(f['post_sim_state'])
            obs,_,_,_=w.step(w.get_neutral_action())
    _=env._check_success()
    if state_fingerprint(env.sim.get_state().flatten())!=row['initial_sim_digest']:
        raise ValueError('Initial serialized simulator digest differs from archived original.')
    return Rollout(env,obs)

def act(run,action):
    tool=action.get('tool');name=action.get('object')
    if tool=='pick_place' and name in NAMES:outcome=run.execute(name)
    elif tool=='stop':outcome='explicit_stop'
    else:
        run.step(np.zeros(run.env.action_dim))
        outcome='observed' if tool=='observe' else 'invalid_action'
    return {'tool':tool,'object':name,'outcome':outcome}

def replay(env,w,row,condition):
    run=init_run(env,w,row,condition)
    history=[]
    for k,dec in enumerate(row['decisions']):
        view=public(run.obs,12-k,500-run.steps,history)
        if view!=dec['obs'] or run.steps!=dec['start'] or k!=dec['decision']:
            raise ValueError('Archived policy view or time mismatch at decision '+str(k))
        if (k==0 and digest(view)!=row['initial_obs_digest']) or run.success:
            raise ValueError('Initial view or first-success mismatch preceding branch.')
        if dec['action'].get('tool')=='stop':
            if k!=len(row['decisions'])-1 or dec['start']!=dec['end'] or dec['receipt']['outcome']!='explicit_stop':
                raise ValueError('Archive has invalid stop receipt.')
            return run,history,k
        rec=act(run,dec['action'])
        if rec!=dec['receipt'] or run.steps!=dec['end']:
            raise ValueError('Archived receipt or timing mismatch at decision '+str(k))
        history.append(rec)
    raise ValueError('No explicit stop in stop episode.')

def state_at_branch(run):
    env=run.env
    # MuJoCo 2.3.2 has no mj_getState; retain complete flattened dynamic state,
    # continuation-relevant arrays, and selected robot control caches explicitly.
    state={'sim_state':env.sim.get_state().flatten().copy()}
    data=env.sim.data._data
    for name in ('qacc','qacc_warmstart','ctrl','mocap_pos','mocap_quat','qfrc_applied','xfrc_applied','userdata','plugin_state'):
        if hasattr(data,name):state['mj_'+name]=np.array(getattr(data,name),copy=True)
    for i,robot in enumerate(env.robots):
        for name in ('goal_pos','goal_ori','ee_pos','ee_ori_mat','torques','new_update','initial_joint'):
            value=getattr(robot.controller,name,None)
            if value is not None:state[f'r{i}_ctrl_{name}']=np.array(value,copy=True)
        state[f'r{i}_gripper_action']=np.asarray(robot.gripper.current_action).copy()
    state['step']=np.asarray(run.steps)
    for key,obs in run.obs.items():state['obs_'+key]=np.array(obs,copy=True)
    return state

def bundle_digest(state):
    h=hashlib.sha256()
    for key in sorted(state):
        value=np.ascontiguousarray(state[key])
        h.update(key.encode()+b'\0'+value.dtype.str.encode()+b'\0'+str(value.shape).encode()+b'\0'+value.tobytes())
    return h.hexdigest()

def process(env,w,original,condition,output):
    raw=original.read_bytes();row=json.loads(raw)
    result=dict(condition=condition,index=row['index'],scene=row.get('scene'),episode_id=row['episode_id'],
                source_sha256=hashlib.sha256(raw).hexdigest(),eligible=False)
    if not row['infra_valid']:result['status']='original_infrastructure_error';return result
    if row['termination']!='stop':
        result['status']='no_explicit_terminal_stop';return result
    if row['decisions'][0]['action'].get('tool')=='stop':
        result['status']='first_decision_stop';return result
    result['eligible']=True
    run1,hist1,k1=replay(env,w,row,condition)
    state1=state_at_branch(run1);hash1=bundle_digest(state1)
    run,history,k=replay(env,w,row,condition)
    state=state_at_branch(run);hash2=bundle_digest(state)
    result.update(deterministic_replay_hashes=[hash1,hash2],divergence_recorded_step=row['steps'],
                  original_stop_decision=k+1,allowed_calls=12-k,allowed_steps=500-run.steps)
    if hash1!=hash2 or k1!=k or hist1!=history:
        result['status']='two_prefixes_differ'
        result['differing_arrays']=[key for key in state if not np.array_equal(state[key],state1[key])]
        return result
    p=output/'states';p.mkdir(exist_ok=True)
    np.savez_compressed(p/f'{row["index"]:04}.npz',**state)
    result['continuation']=[]
    for step in range(k,12):
        view=public(run.obs,12-step,500-run.steps,history)
        action=rule(view);start=run.steps;rec=act(run,action);history.append(rec)
        result['continuation'].append({'step':step,'start':start,'end':run.steps,'view_sha256':digest(view),'action':action,'receipt':rec})
        if run.success or run.steps>=500 or action['tool']=='stop':break
    result.update(status='branch_completed',recovered=run.success,consumed_steps=run.steps-row['steps'],
                  consumed_calls=len(result['continuation']),end_steps=run.steps)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true')
    p.add_argument('--shards',type=int,default=1);p.add_argument('--shard',type=int,default=0)
    options=p.parse_args()
    seal=json.loads((HERE/'plan.json').read_text())
    for name,sha in seal['files'].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=sha:raise RuntimeError('post hoc plan mismatch')
    env,w=make()
    try:
        while True:
            missing=0
            for condition,(split,name,limit) in CONDITIONS.items():
                output=HERE/'results'/condition;output.mkdir(exist_ok=True,parents=True)
                for i in range(options.shard,limit,options.shards):
                    out=output/f'{i:04}.json'
                    if out.exists():continue
                    origin=POLICY/name/'episodes'/f'{split}_{i:04}.json'
                    if not origin.exists():missing+=1;continue
                    try:result=process(env,w,origin,condition,output)
                    except Exception as exc:
                        r=json.loads(origin.read_text())
                        result={'condition':condition,'index':i,'scene':r.get('scene'),'episode_id':r['episode_id'],
                                'source_sha256':hashlib.sha256(origin.read_bytes()).hexdigest(),
                                'eligible':True,'status':'replay_or_branch_error','reason':repr(exc)}
                    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,separators=(',',':')));tmp.replace(out)
            if not options.watch or not missing:return
            time.sleep(15)
    finally:env.close()
if __name__=='__main__':main()
