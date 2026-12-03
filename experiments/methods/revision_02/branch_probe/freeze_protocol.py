"""Freeze source bytes, selected pre-existing stops and estimands before the revision runs."""
import datetime as dt
import hashlib
import json
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[1]
PRIOR=STUDY/'study_b/posthoc'
CONDITIONS={'frozen_error':('error','final'),'frozen_clean':('clean','final'),
            'sync_error':('error','error_sensitivity'),'open_clean':('clean','clean_sensitivity')}
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def target(f):return f.relative_to(STUDY).as_posix()
def save(p,data):
    with p.open('x',encoding='utf8') as f:json.dump(data,f,indent=2)
def main():
    if (HERE/'runs').exists() or (HERE/'freeze.json').exists():raise RuntimeError("A revision freeze or results already exist.")
    entries=[]
    for cond,(split,folder) in CONDITIONS.items():
        for p in sorted((PRIOR/'results'/cond).glob('*.json')):
            old=json.loads(p.read_text())
            if old['status']!='branch_completed':continue
            i=old['index'];actor=STUDY/'policy_b'/folder/'episodes'/f'{split}_{i:04}.json'
            assert old['source_sha256']==sha(actor)
            entries.append(dict(condition=cond,index=i,episode_id=old['episode_id'],prior_path=target(p),prior_sha256=sha(p),
                                actor_path=target(actor),actor_sha256=sha(actor),branch_sha256=old['deterministic_replay_hashes'][0]))
    assert Counter(e['condition'] for e in entries)=={'frozen_error':54,'sync_error':51,'open_clean':1}
    save(HERE/'roster.json',entries)
    mandatory=[HERE/'probe.py',HERE/'freeze_protocol.py',HERE/'roster.json',PRIOR/'late_stop.py',PRIOR/'plan.json',PRIOR/'branch_sha256.json']
    mandatory += [STUDY/'study_b'/p for p in ['environment.py','skills.py','run_pairs.py','freeze.json','joint_freeze.json','error_amendment.json','clean_amendment.json']]
    freeze=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),stage='Exploratory revision sensitivity after the original single-rule results were available and before any new branch was executed.',
                roster='All 106 previously matched later explicit stops, including one per eligible episode, no downselection. The original nominal cohort has zero eligible stops.',
                candidates=['pick_place(milk)','pick_place(bread)','pick_place(cereal)','pick_place(can)','observe'],
                design='Independently restore and replay the same logged public action prefix for every candidate, validate original B1 views, receipts, charged step endpoints and archived branch state hash. Replace the stop slot with the forced action, then use the previously frozen rule on public observations and evolving history. At most the original remaining calls and simulation steps. Same first-success predicate. No learned/rule-first trajectory is altered.',
                endpoints='Within each condition, count stops with any physically successful continuation out of eligible stops, additional covered stops relative to existing single rule, first-action counts and exact matches with old control. Also report valid/missing/failed branch counts. A positive result for any branch supplies existential evidence in the tested set; summaries over five branches cannot be interpreted as success rates of a deployable agent. No convexity, optimality or impossibility inference from negatives; no between-condition pooling of repeated cases.',
                attempt_count=530,missingness='One primary attempt per action per restored stop. Record any exception/mismatch as an explicit failed record. Never silently impute failure. If a stop has missing candidates and no witness, treat as incomplete; report missingness.',
                cpu_environment='Windows pinned dedicated RecoverBench CPython 3.10.18, MuJoCo 2.3.2, robosuite 1.4.1; PYTHONDONTWRITEBYTECODE=1, OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, private Numba and temp directory within revision_02/branch_probe.',
                dependencies_sha256={target(p):sha(p) for p in mandatory})
    save(HERE/'freeze.json',freeze)
    print(f"froze {len(entries)} cases, {5*len(entries)} branches, SHA256 {sha(HERE/'freeze.json')}")
if __name__=='__main__':main()
