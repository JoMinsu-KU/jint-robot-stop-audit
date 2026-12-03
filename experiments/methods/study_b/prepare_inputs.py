"""Install released inputs into a new dedicated directory; writes no project code.

Run with Python >=3.10 in a trusted environment. Large files are verified against
the study record. The pinned sources remain inspectable in the scratch directory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request

HERE=Path(__file__).resolve().parent
DATA_REV="f2f9cfe9ad2135f40c0b47a70269cc806541b58d"
SOURCE_REV="33016f8a62c02334f929f2913af8fdd2a8a129e1"
SOURCE_REPO="https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark.git"

def checksum(path):
    h=hashlib.sha256()
    with path.open('rb') as rd:
        for block in iter(lambda:rd.read(1048576),b''):h.update(block)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--bootstrap-python",required=True,
                        help="Windows Python 3.10 executable, used only to create an isolated venv")
    args=parser.parse_args()
    out=args.destination.resolve()
    if out.exists() and any(out.iterdir()):raise SystemExit("Choose a new empty study-specific directory.")
    out.mkdir(parents=True,exist_ok=True)
    record=json.loads((HERE/'qualification.json').read_text())
    git=out/'official'
    subprocess.run(['git','clone','--no-checkout',SOURCE_REPO,str(git)],check=True)
    subprocess.run(['git','-C',str(git),'checkout',record['benchmark_commit']],check=True)
    subprocess.run(['git','-C',str(git),'submodule','update','--init','--depth','1'],check=True)
    rs=git/'shared/mimicgen_workspace/robosuite'
    patch=git/'patches/robosuite-c848ca84-recoverbench.patch'
    subprocess.run(['git','-C',str(rs),'apply','--check',str(patch)],check=True)
    subprocess.run(['git','-C',str(rs),'apply',str(patch)],check=True)
    pick=rs/'robosuite/environments/manipulation/pick_place.py'
    src=pick.read_text()
    for old,new in [('        robots,\n','        robots,\n        z_rotation=None,\n'),
                    ('        self.obj_names =','        self.z_rotation = z_rotation\n        self.obj_names ='),
                    ('                rotation=None,','                rotation=self.z_rotation,')]:
        if src.count(old)!=1:raise ValueError(f"Unexpected pinned D0 source: {old!r}")
        src=src.replace(old,new)
    pick.write_text(src)
    exe=out/'venv/Scripts/python.exe'
    subprocess.run([args.bootstrap_python,'-m','venv',str(out/'venv')],check=True)
    subprocess.run([str(exe),'-m','pip','install','--cache-dir',str(out/'cache'),
                    '-r',str(HERE/'requirements_win310.lock')],check=True)
    shutil.copyfile(out/'venv/Lib/site-packages/mujoco/mujoco.dll',rs/'robosuite/utils/mujoco.dll')
    (rs/'robosuite/macros_private.py').write_text('MUJOCO_GPU_RENDERING = False\n',encoding='ascii')
    for name,expected in record["data_sha256"].items():
        if name=='pick_place.hdf5':
            url=f'https://huggingface.co/datasets/amandlek/mimicgen_datasets/resolve/{SOURCE_REV}/source/{name}'
        else:
            url=f'https://huggingface.co/datasets/ErrorRecovery/ErrorRecoveryBenchmark/resolve/{DATA_REV}/{name}'
        dest=out/name
        with urllib.request.urlopen(url,timeout=240) as rd, dest.open('wb') as wr:shutil.copyfileobj(rd,wr)
        if checksum(dest)!=expected:raise ValueError(f"Upstream bytes changed: {name}")
        if name.endswith('.tar'):
            split=out/('train' if name=='training_scenes.tar' else 'eval')
            split.mkdir()
            with tarfile.open(dest) as archive:
                for member in archive:
                    if '/pick_place/' in member.name and member.isfile() and member.name.endswith(('.npz','.json')):
                        with archive.extractfile(member) as rd, (split/Path(member.name).name).open('wb') as wr:
                            shutil.copyfileobj(rd,wr)
    (out/'seed_revision.txt').write_text(SOURCE_REV)
    print(f"Prepared standalone data and Windows interpreter. Set JINT_RB_ROOT={out}")

if __name__=="__main__":main()
