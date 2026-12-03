"""Headless Isaac scene adapter. Only waypoint landmarks and the static barrier differ."""
import json
import os
import sys
import traceback

from pilam.v14.track_c.world import V14CellWorld, base, require_gpu_lease


class VariedDrive(base.CellDrive):
    def __init__(self, arm, start, dock, condition):
        assert condition=="C1"
        # C0 omits only the hardcoded RouteBarrier in the inherited drive builder.
        super().__init__(arm,start,dock,"C0")
        cfg=arm.layout_case
        self.waypoints={}
        self.paths={}
        for key,(dx,dy) in zip((base.VIA1,base.VIA2),cfg["waypoints_from_start_m"]):
            path="/World/LayoutWaypoints/"+key.split(":")[-1]
            prim=base.UsdGeom.Xform.Define(self.stage,path)
            prim.AddTranslateOp().Set(base.Gf.Vec3d(start[0]+dx,start[1]+dy,0))
            xyz=list(arm.matrix(path).ExtractTranslation())
            self.waypoints[key]=tuple(xyz[:2])
            self.paths[key]=path
        self.barrier="/World/RouteBarrier"
        x,y=cfg["barrier_center_from_start_m"]
        sx,sy=cfg["barrier_size_m"]
        arm.box(self.barrier,(start[0]+x,start[1]+y,.17),(sx,sy,.34),
                arm.material("FactoryFloor",.75))
        self.obstacle_bounds=[self.read_bounds()]

    def read_bounds(self):
        prim=self.stage.GetPrimAtPath(self.barrier)
        assert prim.HasAPI(base.UsdPhysics.CollisionAPI)
        cache=base.UsdGeom.BBoxCache(base.Usd.TimeCode.Default(),[base.UsdGeom.Tokens.default_])
        bounds=cache.ComputeWorldBound(prim).ComputeAlignedRange()
        return [list(bounds.GetMin())[:2],list(bounds.GetMax())[:2]]


class Scene(V14CellWorld):
    def reset(self,task,seed,limits=None):
        self.layout_case=task["native_layout_case"]
        result=super().reset(task,seed,limits)
        xy={k:list(self.matrix(v).ExtractTranslation())[:2] for k,v in self.mobile.paths.items()}
        return dict(result,scene_measurement=dict(start=list(self.start),dock=list(self.dock),
                    barrier_prim=self.mobile.barrier,collision_api=True,usd_barrier=self.mobile.read_bounds(),
                    waypoint_prims=self.mobile.paths,usd_waypoints=xy,dt_s=self.dt))


def main():
    require_gpu_lease(os.environ["PILAM_GPU_PROTOCOL"])
    app=base.isaac_physics.launch_isaac()
    bindings=base.isaac_physics.usd_bindings()
    for module in (base,base.transport,base.pick_place):
        module.__dict__.update(bindings)
    base.CellDrive=VariedDrive  # Process-local factory used before attaching each new USD stage.
    world=Scene()
    send=base.isaac_physics.respond
    try:
        send(dict(id=None,ok=True,result=dict(ready=True,mode="isaac")))
        for line in sys.stdin.buffer:
            req=json.loads(line)
            try:
                op=req["op"]
                if op=="reset":res=world.reset(req["task"],req["seed"],req["limits"])
                elif op=="step":res=world.step(req["call"])
                elif op=="observe":res=world.observe()
                elif op=="snapshot":res=world.snapshot()
                elif op=="provenance":res=world.provenance()
                elif op=="close":
                    send(dict(id=req["id"],ok=True,result={}))
                    break
                else:raise ValueError(op)
                send(dict(id=req["id"],ok=True,result=res))
            except Exception as err:
                traceback.print_exc(file=sys.stderr)
                send(dict(id=req["id"],ok=False,error=dict(message=repr(err))))
    finally:
        world.close()
        app.close(wait_for_replicator=False)

if __name__=="__main__":main()
