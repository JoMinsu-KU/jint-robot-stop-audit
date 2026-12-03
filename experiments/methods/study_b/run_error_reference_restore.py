"""Restore error snapshots and synchronize controller caches through the pinned source wrapper."""
import hashlib
import json
from pathlib import Path
import runpy
import sys
import environment as rb

HERE=Path(__file__).resolve().parent
if '--split' not in sys.argv or sys.argv[sys.argv.index('--split')+1] != 'error':
    raise ValueError("This variant only applies to the published error snapshots.")
record=json.loads((HERE/'error_amendment.json').read_text())
if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=record['wrapper_sha256']:
    raise RuntimeError("Amendment mismatch")

original_make=rb.make
def make_registered():
    env,wrapper=original_make()
    def official_reset(instance,seed,scene):
        assert instance is env and scene is not None
        rb.np.random.seed(seed)
        env.reset()
        with rb.np.load(scene,allow_pickle=False) as archive:
            wrapper.set_sim_state_flat(archive['post_sim_state'])
        obs,_,_,_=wrapper.step(wrapper.get_neutral_action())
        return obs
    env._jint_error_restore=official_reset
    return env,wrapper

rb.make=make_registered
def reset_with_controller(env,seed,scene=None):
    return env._jint_error_restore(env,seed,scene)
rb.reset=reset_with_controller
runpy.run_path(str(HERE/'run_pairs.py'),run_name='__main__')
