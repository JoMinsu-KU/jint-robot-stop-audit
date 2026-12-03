"""Read the training split only. Contrast the physics state before and after the uncharged step."""
from pathlib import Path
from environment import ROOT, make, state_fingerprint, np, json
from skills import public
from run_pairs import digest

env,wrapper=make()
files=sorted((ROOT/'train').glob('*.npz'))
rows=[]
for i in range(0,len(files),len(files)//12):
    with np.load(files[i],allow_pickle=False) as f: source=f['post_sim_state']
    row={'scene':files[i].stem}
    for label in ['direct','synchronized']:
        np.random.seed(130000+i);env.reset()
        if label=='direct':
            env.sim.set_state_from_flattened(source);env.sim.forward()
        else:
            wrapper.set_sim_state_flat(source)
        before=env.sim.get_state().flatten().copy()
        obs,_,_,_=wrapper.step(wrapper.get_neutral_action())
        after=env.sim.get_state().flatten().copy()
        row[label]={'before':state_fingerprint(before),'after':state_fingerprint(after),
                    'max_abs_source_error':float(np.max(np.abs(before-source))),
                    'view_sha256':digest(public(obs,12,500,[]))}
    rows.append(row)
env.close()
(Path(__file__).resolve().parent/'restore_training_diagnostic.json').write_text(json.dumps(rows,indent=2))
