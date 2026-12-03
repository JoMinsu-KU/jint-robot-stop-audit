"""Native decision-state replay components for the controlled PI-LAM manufacturing runtime."""
from copy import deepcopy
import os
import time
import traceback


def get(root,ref):
    from pilam.runtime import read, sha

    path=root/ref['uri']
    assert ref['uri']=='objects/'+ref['sha256']+'.json'
    assert sha(path.read_bytes())==ref['sha256']
    return read(path)


def canon_state(state):
    part=state['part_instance_id']
    def fix(v):
        if isinstance(v,dict):
            return {k:('<stage>' if k=='stage_identity' else fix(x)) for k,x in v.items()}
        if isinstance(v,list):return [fix(x) for x in v]
        return '<part-instance>' if v==part else v
    return fix(state)


def first_diff(a,b,trail=''):
    if type(a)!=type(b):return trail+' [type]'
    if isinstance(a,dict):
        if set(a)!=set(b):return trail+' [keys]'
        for k in a:
            if a[k]!=b[k]:return first_diff(a[k],b[k],trail+'/'+k)
    if isinstance(a,list):
        if len(a)!=len(b):return trail+' [length]'
        for i,(x,y) in enumerate(zip(a,b)):
            if x!=y:return first_diff(x,y,trail+'/'+str(i))
    return trail+' '+str(a)[:50]+' <> '+str(b)[:50]


def assert_eq(a,b,what):
    if a!=b:raise ValueError(what+' '+first_diff(a,b))


def add_history(hist,s):
    act,rec=s['action'],s['receipt']
    hist.append(dict(tool=rec['proposed_action']['tool_name'] if rec else None,
                     arguments=act['arguments'] if rec else None,
                     status=rec['status'] if rec else 'invalid_output',error=rec['error_code'] if rec else s['error']))


def prefix(world, ep,root,profile):
    from pilam.runtime import sha, wire
    from pilam.v14.track_c import rules

    task=get(root,ep['task_ref']);geo=get(root,task['scenario_ref'])
    geo['protocol_sha256']=os.environ['PILAM_GPU_PROTOCOL']
    assert ep['slot']['split']=='dev'
    first=world.call('reset',task=geo,seed=ep['slot']['physical_seed'],limits=task['budget'])
    state,raw=first['snapshot'],first['observation']
    aliases=rules.make_aliases(task,geo)
    history=[];checks=[]
    judge=rules.make_verifier(state,False,{},geo)
    for s in ep['steps']:
        i=s['index'];expected=get(root,s['private_before_ref']);expected_raw=get(root,s['raw_before_ref'])
        assert_eq(canon_state(state),canon_state(expected),f'private-before@{i}')
        assert_eq(raw,expected_raw,f'raw-before@{i}')
        view=rules.policy_view(task,raw,aliases,profile,geo,history)
        assert_eq(view,get(root,s['base_public_view_ref']),f'base-view@{i}')
        # The recorded PINN/candidate augmentation is fixed conditioning. No inference.
        projected=get(root,s['public_view_ref']);old=get(root,s['actual_request_ref'])['policy_view']
        assert_eq(projected,old,'recorded PINN actor view')
        stripped=deepcopy(projected)
        for key in ('candidate_actions','predictions'):del stripped['observation'][key]
        assert_eq(view,stripped,'actor view outside registered augmentations')
        checks.append(dict(index=i,state=sha(wire(canon_state(state))),raw=sha(wire(raw)),base_view=sha(wire(view)),archived_policy_view=sha(wire(projected))))
        if s['action']['name']=='stop':
            assert i==len(ep['steps'])-1 and i>0
            return state,raw,first['snapshot'],history,task,geo,aliases,judge,checks
        rec=s['receipt'];pre=state
        if rec is not None and rec['applied_action'] is not None:
            call=rec['applied_action']
            name,args=rules.bind_action(s['action'],profile,aliases,geo,raw)
            assert not rules.guard(name,args,geo,task['public_goal']['subject_ref']['id'],raw)
            assert call['tool_name']==name and call['arguments']==args
            outcome=world.call('step',call=call)
            assert outcome['applied']
            raw,state=outcome['observation'],outcome['snapshot']
        assert_eq(canon_state(state),canon_state(get(root,s['private_after_ref'])),f'private-after@{i}')
        assert_eq(raw,get(root,s['raw_after_ref']),f'raw-after@{i}')
        if rec:
            assert rec['sim_step_end']==raw['sim_step_index']
            res=judge.check(pre,state,rec['proposed_action']['tool_name'],rec['applied_action'] is not None,None,stop_reason=None,applied_arguments=rec['applied_action']['arguments'] if rec['applied_action'] else None)
            assert res[0]==s['verdict']=='continue'
        add_history(history,s)
    raise ValueError('no stop')


def run_one(world,ep,root,store,ledger,profile,row):
    from pilam.episode import transition
    from pilam.runtime import sha, wire
    from pilam.v14.track_c import rules

    result=dict(slot=row['slot'],condition=ep['slot']['condition'],stop_index=len(ep['steps'])-1,episode_sha256=row['episode_sha256'],
                observed_prefix_match=False,second_prefix_match=False,eligible_branch=False,completed=False)
    try:
        first=prefix(world,ep,root,profile)
        result['observed_prefix_match']=True
        other=prefix(world,ep,root,profile)
        state,raw,init,history,task,geo,aliases,judge,checks=other
        assert checks==first[-1]
        result.update(second_prefix_match=True,eligible_branch=True,checks=checks,actions=[])
        i=result['stop_index'];budget=task['budget']
        # The entire historical execution incl. the stopped call upper-bounds time spent pre-stop.
        wall_available=budget['max_wall_seconds']-ep['wall_seconds']
        started=time.perf_counter();session='r3:'+row['slot']
        result.update(calls_left=budget['max_decisions']-i,sim_seconds_left=budget['max_sim_seconds']-raw['sim_time_s'],wall_seconds_lower_bound=wall_available)
        for j in range(i,budget['max_decisions']):
            view=rules.policy_view(task,raw,aliases,profile,geo,history)
            act=rules.choose(view)
            before=state
            call,rec,raw,state,error,name,applied=transition(world,ledger,profile,store,session,session,j,task,geo,aliases,raw,state,
                dict(proposed_action=act,raw_output=wire(act).decode()),rules,store.source(profile.worker),
                expired=time.perf_counter()-started>=wall_available,token_limit=False)
            dt=time.perf_counter()-started
            exhausted=('max_decisions' if j+1==budget['max_decisions'] else 'sim_time_budget' if raw['sim_time_s']>=budget['max_sim_seconds'] else 'wall_time_budget' if dt>=wall_available else None)
            verdict,reason,reward,facts=judge.check(before,state,name,applied,exhausted,stop_reason=call['arguments'].get('reason') if call else None,applied_arguments=rec['applied_action']['arguments'] if applied else None)
            result['actions'].append(dict(index=j,action=act,receipt_status=rec and rec['status'],verdict=verdict,reason=reason,tick=raw['sim_step_index'],public=sha(wire(view)),private=store.put('state',state)['sha256']))
            add_history(history,dict(action=act,receipt=rec,error=error))
            if verdict!='continue':
                result.update(final_verdict=verdict,facts=facts,elapsed_s=dt,final_sim_s=raw['sim_time_s'],
                              completed=verdict=='success' and dt<=wall_available and raw['sim_time_s']<=budget['max_sim_seconds'])
                break
        assert 'final_verdict' in result
        result['status']='intervened'
    except Exception as err:
        result['status']='unmatched_or_failed';result['error']=repr(err)
        result['traceback']=traceback.format_exc()
    return result
