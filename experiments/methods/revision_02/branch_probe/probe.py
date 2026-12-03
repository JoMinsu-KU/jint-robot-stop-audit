"""Execute the five prespecified first continuations from archived later stops."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
PRIOR = STUDY/'study_b'/'posthoc'
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['NUMBA_CACHE_DIR']=str(HERE/'scratch'/'numba')
(HERE/'scratch'/'temp').mkdir(exist_ok=True,parents=True)
tempfile.tempdir=str(HERE/'scratch'/'temp')
sys.path.insert(0,str(PRIOR))
from late_stop import make, replay, state_at_branch, bundle_digest, act, public, rule, digest, CONDITIONS

STARTS = ('milk','bread','cereal','can','observe')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.writing')
    temp.write_text(json.dumps(data,ensure_ascii=True,separators=(',',':')),encoding='utf8')
    temp.replace(path)

def execute(env, wrapper, entry, starter):
    prior_path=STUDY/entry['prior_path']
    actor_path=STUDY/entry['actor_path']
    assert sha(prior_path)==entry['prior_sha256'] and sha(actor_path)==entry['actor_sha256']
    prior=json.loads(prior_path.read_text())
    actor=json.loads(actor_path.read_text())
    run,history,k=replay(env,wrapper,actor,entry['condition'])
    state_sha=bundle_digest(state_at_branch(run))
    if state_sha!=entry['branch_sha256'] or prior['deterministic_replay_hashes']!=[state_sha,state_sha]:
        raise ValueError("The current prefix replay does not reproduce the archived branch state.")
    before=run.steps
    if (12-k,500-before)!=(prior['allowed_calls'],prior['allowed_steps']):
        raise ValueError("The continuation budget differs from the archived decision.")
    continuation=[]
    for step in range(k,12):
        view=public(run.obs,12-step,500-run.steps,history)
        if step==k:
            action={'tool':'observe'} if starter=='observe' else {'tool':'pick_place','object':starter}
            standard_choice=rule(view)
        else:
            action=rule(view)
        old=run.steps
        receipt=act(run,action)
        history.append(receipt)
        continuation.append(dict(step=step,start=old,end=run.steps,view_sha256=digest(view),action=action,receipt=receipt))
        if run.success or run.steps>=500 or action['tool']=='stop':
            break
    if len(continuation)>prior['allowed_calls'] or run.steps-before>prior['allowed_steps']:
        raise ValueError("Budget exceeded.")
    standard=standard_choice==continuation[0]['action']
    if standard and (prior['continuation']!=continuation or prior['end_steps']!=run.steps or prior['recovered']!=bool(run.success)):
        raise ValueError("Frozen first-action control did not reproduce the prior trajectory.")
    return dict(status='valid',state_sha256=state_sha,eligible=True,initial_step=before,
                allowed_calls=prior['allowed_calls'],allowed_steps=prior['allowed_steps'],
                first_view_sha256=continuation[0]['view_sha256'],original_rule_control=standard,
                complete=bool(run.success),end_steps=run.steps,used_calls=len(continuation),
                used_steps=run.steps-before,continuation=continuation)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--shards',type=int,required=True);parser.add_argument('--shard',type=int,required=True)
    args=parser.parse_args()
    freeze=json.loads((HERE/'freeze.json').read_text())
    for name,expected in freeze['dependencies_sha256'].items():
        if sha(STUDY/name)!=expected:raise RuntimeError('Dependency changed: '+name)
    entries=json.loads((HERE/'roster.json').read_text())
    env,wrapper=make()
    attempted=0
    try:
        for episode,entry in enumerate(entries):
            for candidate,starter in enumerate(STARTS):
                if (episode*len(STARTS)+candidate)%args.shards!=args.shard:continue
                dest=HERE/'runs'/entry['condition']/f'{entry["index"]:04}_{starter}.json'
                if dest.exists():continue
                started=dt.datetime.now(dt.timezone.utc).isoformat()
                begin=time.perf_counter()
                try:results=execute(env,wrapper,entry,starter)
                except Exception as e:results=dict(status='failed',reason=repr(e))
                results.update(condition=entry['condition'],index=entry['index'],episode_id=entry['episode_id'],
                               starter=starter,utc_start=started,elapsed_s=time.perf_counter()-begin,
                               prefix_source_sha256=entry['actor_sha256'],prior_continuation_sha256=entry['prior_sha256'])
                save(dest,results)
                attempted+=1
        print(f'worker {args.shard}/{args.shards} completed {attempted} records',flush=True)
    finally:env.close()
if __name__=='__main__':main()
