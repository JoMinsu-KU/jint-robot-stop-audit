"""Numerical provenance audit on training data. Never reads study evaluation scenes."""
import argparse
import collections
import difflib
import hashlib
import re
import xml.etree.ElementTree as ET
from environment import ROOT, OFFICIAL, make, reset, np, h5py, json
from pathlib import Path

def model_text(xml):
    """Convert asset file paths to repository-relative locations only."""
    return re.sub(r'file="[^"]+?[/\\]assets[/\\]', 'file="@assets/', xml).replace('\\','/')

def diff_xml(a,b):
    aa=list(ET.fromstring(a).iter());bb=list(ET.fromstring(b).iter())
    differences=[]
    if len(aa)!=len(bb):return [dict(nodes=[len(aa),len(bb)])]
    for x,y in zip(aa,bb):
        if x.tag!=y.tag:
            differences.append(dict(tags=[x.tag,y.tag]))
        for k in sorted(x.attrib.keys()|y.attrib.keys()):
            if x.get(k)!=y.get(k):
                differences.append(dict(tag=x.tag,name=x.get('name'),field=k,local=x.get(k),released=y.get(k)))
    return differences

def main():
    import robosuite, subprocess
    env,w=make()
    lxml=env.sim.model.get_xml()
    actual=w.get_fingerprint()
    scenes=sorted((ROOT/'train').glob('*.npz'))
    expected=json.loads(scenes[0].with_suffix('.json').read_text())['env_fingerprint']
    with h5py.File(ROOT/'pick_place.hdf5') as f:
        # Author-provided unmodified XML from every public source demonstration.
        demo_mismatches={}
        for name,g in f['data'].items():
            diff=diff_xml(model_text(lxml),model_text(g.attrs['model_file']))
            demo_mismatches[name]=diff
        params=json.loads(f['data'].attrs['env_args'])['env_kwargs']
    params.update(has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    base=robosuite.make('PickPlace',**params)
    base_xml=base.sim.model.get_xml()
    base_comparison=dict(raw_hash=hashlib.sha1(base_xml.encode()).hexdigest(),
                         compared_to_d0=diff_xml(model_text(base_xml),model_text(lxml)))
    base.close()
    restores=[]
    for scene in scenes[::max(1,len(scenes)//12)]:
        env.reset()
        with np.load(scene,allow_pickle=False) as d: state=d['post_sim_state']
        env.sim.set_state_from_flattened(state);env.sim.forward()
        restored=env.sim.get_state().flatten()
        obs,_,_,_=env.step(np.zeros(env.action_dim))
        restores.append(dict(scene=scene.stem,dims=list(state.shape),
                             max_absolute_restore_error=float(np.max(np.abs(restored-state))),
                             finite_neutral_obs=all(np.all(np.isfinite(x)) for x in obs.values())))
    env.close()
    def sha(p):
        h=hashlib.sha256()
        with open(p,'rb') as f:
            for ch in iter(lambda:f.read(1048576),b''):h.update(ch)
        return h.hexdigest()
    rows=dict(expected=expected,actual=actual,base_comparison=base_comparison,
              normalized_runtime_xml_sha256=hashlib.sha256(model_text(lxml).encode()).hexdigest(),
              per_source_demo_xml_differences=demo_mismatches,restore_sentinels=restores,
              data_sha256={s:sha(ROOT/s) for s in ['SHA256SUMS','training_scenes.tar','eval_data.tar','eval_scene_ids.tsv','pick_place.hdf5']},
              benchmark_commit=subprocess.check_output(['git','-C',str(OFFICIAL),'rev-parse','HEAD'],text=True).strip(),
              seed_source_revision=(ROOT/'seed_revision.txt').read_text().strip(),
              raw_fingerprint_valid=actual['xml_hash']==expected['xml_hash'],
              local_model_conclusion='Reference seed demonstration model cross-check only. The released injected-scene original serialized XML was not provided.')
    (Path(__file__).resolve().parent/'qualification.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
if __name__=='__main__':main()
