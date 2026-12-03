"""Paired nominal sensitivity using the benchmark clean script's gripper command.

The original frozen runner and the primary error procedure stay intact.
"""
import hashlib
import json
from pathlib import Path
import runpy
import sys

import environment as rb

HERE=Path(__file__).resolve().parent
if '--split' not in sys.argv or sys.argv[sys.argv.index('--split')+1] != 'clean':
    raise ValueError("This sensitivity applies only to the 50 nominal episodes.")
record=json.loads((HERE/'clean_amendment.json').read_text())
if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=record['wrapper_sha256']:
    raise RuntimeError("Amendment mismatch")

def settle_open(env,seed,scene=None):
    if scene is not None:raise ValueError("Nominal only")
    rb.np.random.seed(seed)
    env.reset()
    for _ in range(10):
        obs,_,_,_=env.step(rb.np.r_[rb.np.zeros(6),-1.])
    return obs

rb.reset=settle_open
runpy.run_path(str(HERE/'run_pairs.py'),run_name='__main__')
