"""Native read-only planar range projection at a decision boundary."""
import math


def scan(raw, spec):
    from omni.physx import get_physx_scene_query_interface
    fields = {item["field_id"]: item["value"] for item in raw["observables"]
              if item["entity_ref"]["id"] == "asset:amr-01"}
    x, y, z = fields["pose.position"]
    yaw = fields["pose.yaw"]
    origin = (x + spec["forward_m"] * math.cos(yaw), y + spec["forward_m"] * math.sin(yaw),
              z + spec["height_above_base_m"])
    query = get_physx_scene_query_interface()
    distances = []
    for degree in spec["angles_deg"]:
        angle = yaw + math.radians(degree)
        result = query.raycast_closest(origin, (math.cos(angle), math.sin(angle), 0.0), spec["max_range_m"])
        value = result["distance"] if result["hit"] else spec["max_range_m"]
        assert math.isfinite(value) and 0 <= value <= spec["max_range_m"] + 1e-6
        distances.append(round(min(value, spec["max_range_m"]), 2))
    return {"reference": "AMR forward; positive angle is left", "unit": "m",
            "max_range_m": spec["max_range_m"], "ray_angles_deg": spec["angles_deg"],
            "range_m": distances, "sample_sim_time_s": raw["sim_time_s"]}
