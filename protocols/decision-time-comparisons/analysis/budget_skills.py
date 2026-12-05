"""Shared D0 tabletop skills. Uses means of perception and fixed fixture geometry."""
import numpy as np
from scipy.spatial.transform import Rotation
from itertools import permutations

NAMES = ("milk", "bread", "cereal", "can")
GOAL = "Sort milk, bread, cereal, and can into their marked compartments."
# The named icons and bin construction are part of the task instructions.
CENTRES = {n: np.array([0.1 + (-1 if i % 2 == 0 else 1) * 0.39 / 4,
                       0.28 + (-1 if i < 2 else 1) * 0.49 / 4])
           for i, n in enumerate(NAMES)}
Z_OFFSET = {"milk": 0.035, "bread": 0.001, "cereal": 0.038, "can": 0.005}

def xy_match(xyz, name):
    return bool(np.all(np.abs(np.asarray(xyz[:2]) - CENTRES[name]) < [0.089, 0.114]))

def public(obs, calls, steps, previous):
    objects = []
    for n in NAMES:
        xyz = obs[n.title() + "_pos"].round(4).tolist()
        objects.append(dict(name=n, xyz_m=xyz, target_xy_m=CENTRES[n].round(4).tolist(),
                            at_target_xy=xy_match(xyz, n)))
    return dict(goal=GOAL, objects=objects, gripper_xyz_m=obs["robot0_eef_pos"].round(4).tolist(),
                calls_left=calls, steps_left=steps, previous=previous[-4:])

def rule(view):
    # Prefer an unsorted object; a failed object should not starve the others.
    pending = [x for x in view["objects"] if not x["at_target_xy"]]
    if not pending:
        return {"tool": "observe"}
    def route_cost(order):
        start = np.asarray(view["gripper_xyz_m"][:2])
        length = 0.
        for x in order:
            source = np.asarray(x["xyz_m"][:2])
            length += np.linalg.norm(start-source)
            start = np.asarray(x["target_xy_m"])
        failures = sum(p.get("object")==order[0]["name"] and p.get("outcome")=="away_from_target_xy" for p in view["previous"])
        return failures, length
    choice=min(permutations(pending),key=route_cost)[0]
    return {"tool": "pick_place", "object": choice["name"]}

class Rollout:
    def __init__(self, env, obs, deadline):
        self.env, self.obs, self.steps, self.success = env, obs, 0, False
        self.debug = []
        self.deadline = deadline

    def step(self, action):
        if self.steps >= self.deadline or self.success:
            return
        self.obs, _, _, _ = self.env.step(np.asarray(action))
        self.steps += 1
        self.success = bool(self.env._check_success())

    def move(self, xyz, rot, grip, max_steps, min_steps=1, tol=.010):
        for i in range(max_steps):
            if self.steps >= self.deadline or self.success: break
            cur = Rotation.from_quat(self.obs["robot0_eef_quat"])
            delta = np.asarray(xyz) - self.obs["robot0_eef_pos"]
            ang = (rot * cur.inv()).as_rotvec()
            a = np.r_[np.clip(delta/.05, -1, 1), np.clip(ang/.5, -1, 1), grip]
            self.step(a)
            if i+1 >= min_steps and np.linalg.norm(delta) < tol and np.linalg.norm(ang)<.15: break

    def execute(self, name):
        key = name.title()
        xyz = self.obs[key+"_pos"].copy()
        # Top-down grasp along object yaw modulo the two-finger half turn.
        yaw = Rotation.from_quat(self.obs[key+"_quat"]).as_euler("xyz")[2]
        cur = Rotation.from_quat(self.obs["robot0_eef_quat"])
        rots = [Rotation.from_euler("xyz", [np.pi, 0, yaw+k*np.pi]) for k in [0,1]]
        rot = min(rots,key=lambda r:(r*cur.inv()).magnitude())
        above = 1.025
        def way(label, p, grip, max_steps, min_steps=1, tol=.010):
            self.move(p,rot,grip,max_steps,min_steps,tol)
            self.debug.append((label,self.steps,self.obs["robot0_eef_pos"].round(3).tolist(),self.obs[key+"_pos"].round(3).tolist()))
        way("approach", [*xyz[:2],max(.979,xyz[2]+Z_OFFSET[name]+.064)], -1, 80,3,.025)
        xyz = self.obs[key+"_pos"].copy()
        xyz[2] += Z_OFFSET[name]
        way("descend", xyz, -1, 22, 3, .007)
        way("close", xyz, 1, 7, 6, .009)
        xy = CENTRES[name]
        ahead = xy-xyz[:2]
        ahead = ahead/max(np.linalg.norm(ahead),.0001)*min(.065,np.linalg.norm(ahead))
        way("lift", [*(xyz[:2]+ahead),above], 1, 18, 3,.020)
        way("carry", [*xy,above], 1, 90, 3, .038)
        way("lower", [*xy,.995], 1, 5, 3, .025)
        way("release", [*xy,.995], -1, 7, 5, .025)
        all_xy = all(xy_match(self.obs[n.title()+"_pos"], n) for n in NAMES)
        if all_xy:
            way("retreat", [*xy,1.13], -1, 20,3,.015)
        else:
            way("retreat", [xy[0],xy[1]-.045,above], -1, 6,3,.025)
        return "at_target_xy" if xy_match(self.obs[key+"_pos"],name) else "away_from_target_xy"
