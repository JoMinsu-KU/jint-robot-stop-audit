"""Read the pinned numerical task, free of policy and scoring inputs."""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("JINT_RB_ROOT", "D:/JINT_StopStudy_20261203/RecoverBench"))
OFFICIAL = ROOT / "official"
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "jit-cache"))
sys.dont_write_bytecode = True
for path in (OFFICIAL, OFFICIAL / "shared/mimicgen_workspace/robosuite",
             OFFICIAL / "shared/mimicgen_workspace/mimicgen"):
    sys.path.insert(0, str(path))

import hashlib
import json
import h5py
import numpy as np
import yaml
from mimicgen.envs.robosuite.pick_place import PickPlace_D0
from error_benchmark.framework.env_wrapper import EnvWrapper
from error_benchmark.scripts.utils.script_utils import create_env

def make():
    yaml_path = OFFICIAL / "error_benchmark/configs/tasks/pick_place.yaml"
    config = yaml.safe_load(yaml_path.read_text(encoding="utf8"))
    env = create_env(config, str(ROOT / "pick_place.hdf5"), enable_camera=False)
    assert isinstance(env, PickPlace_D0)
    return env, EnvWrapper(env, config)

def state_fingerprint(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).astype('<f8').tobytes()).hexdigest()

def reset(env, seed, scene=None):
    np.random.seed(seed)
    env.reset()
    if scene:
        with np.load(scene, allow_pickle=False) as f:
            state = f["post_sim_state"]
        env.sim.set_state_from_flattened(state)
        env.sim.forward()
    for _ in range(1 if scene else 10):
        obs, _, _, _ = env.step(np.zeros(env.action_dim))
    return obs

if __name__ == "__main__":
    scene = sorted((ROOT / "train").glob("*.npz"))[0]
    expected = json.loads(scene.with_suffix(".json").read_text())["env_fingerprint"]
    env, wrapper = make()
    observed = wrapper.get_fingerprint()
    xml = env.sim.model.get_xml()
    (ROOT / "working_model.xml").write_text(xml, encoding="utf8")
    obs = reset(env, 20261203, scene)
    try:
        wrapper.verify_fingerprint(observed, expected)
        validity = True
    except Exception as exc:
        validity = str(exc)
    print(json.dumps(dict(source=scene.stem,expected=expected,actual=observed,valid=validity,
                          sensors=list(obs),shape=env.sim.get_state().flatten().shape,
                          success_after_neutral=bool(env._check_success()),
                          robot_eef=obs["robot0_eef_pos"].tolist()), indent=2))
    env.close()
