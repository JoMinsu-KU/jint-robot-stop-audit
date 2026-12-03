"""Compare actual post-reset XML, with only asset-location relocation, to ten source XMLs."""
from pathlib import Path
import hashlib
import h5py
import json
from environment import ROOT, make
from qualify import model_text, diff_xml

env,_=make()
before=env.sim.model.get_xml()
env.reset()
after=env.sim.model.get_xml()
env.close()
(ROOT/'post_reset_working_model.xml').write_bytes(after.encode())
def sha(x):return hashlib.sha256(x.encode()).hexdigest()
rows=[]
with h5py.File(ROOT/'pick_place.hdf5') as f:
    for name,g in f['data'].items():
        source=g.attrs['model_file']
        rows.append({'source_demo':name,'raw_source_sha1':hashlib.sha1(source.encode()).hexdigest(),
                     'path_relocated_source_sha256':sha(model_text(source)),
                     'path_relocated_post_reset_text_equal':model_text(after)==model_text(source),
                     'post_reset_all_parsed_nodes_equal':not diff_xml(model_text(after),model_text(source)),
                     'raw_match_release_snapshot_expected':hashlib.sha1(after.encode()).hexdigest()=='8d63de52612f4d4a62f6ad94b4a895dbadf1151d'})
result={'raw_before_any_reset':hashlib.sha1(before.encode()).hexdigest(),'raw_after_first_reset':hashlib.sha1(after.encode()).hexdigest(),
        'source_snapshot_expected':'8d63de52612f4d4a62f6ad94b4a895dbadf1151d','normalized_post_sha256':sha(model_text(after)),
        'changed_model_attributes_at_reset':diff_xml(model_text(before),model_text(after)),'ten_source_demos':rows}
(Path(__file__).resolve().parent/'reset_xml_equality.json').write_text(json.dumps(result,indent=2),encoding='utf8')
