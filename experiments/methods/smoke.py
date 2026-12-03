"""Offline integrity, actual selector/observation and route-geometry checks."""
import ast
import hashlib
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import shutil


ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((ROOT / name).read_bytes())


def main():
    manifest = read("MANIFEST.json")
    for name, expected in manifest["members_sha256"].items():
        assert digest(ROOT / name) == expected, name
    for area in ("study_b", "policy_b"):
        for name, expected in read(f"{area}/freeze.json")["files"].items():
            assert digest(ROOT / area / name) == expected, (area, name)
    for name, expected in read("revision_02/branch_probe/freeze.json")["dependencies_sha256"].items():
        assert digest(ROOT / name) == expected, name
    roster = read("revision_02/branch_probe/roster.json")
    for row in roster:
        for prefix in ("actor", "prior"):
            assert digest(ROOT / row[prefix + "_path"]) == row[prefix + "_sha256"]
    assert len(roster) == 106
    cell = runpy.run_path(str(ROOT / "cell/selector.py"))["choose"]
    for name, expected in (("base", "navigate"), ("stop", "replan")):
        view = read(f"prompts/cell_{name}_public_view.json")
        assert {x["name"] for x in view["tools"]} == {"pick", "place", "navigate", "replan", "inspect", "observe", "stop"}
        assert cell(view)["name"] == expected
    sys.path.insert(0, str(ROOT / "policy_b"))
    from qwen_bridge import policy_view
    public = read("policy_b/final/episodes/error_0040.json")["decisions"][-1]["obs"]
    assert policy_view(public) == read("prompts/tabletop_stop_view.json")
    rule = runpy.run_path(str(ROOT / "study_b/skills.py"))["rule"]
    assert rule(public) == {"tool": "pick_place", "object": "bread"}
    tree = ast.parse((ROOT / "policy_b/frozen_source/policy.py").read_bytes())
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and getattr(node.targets[0], "id", None) == "INSTRUCTION")
    assert ast.literal_eval(assignment.value) == (ROOT / "prompts/system.txt").read_text("utf8").rstrip("\n")
    with TemporaryDirectory() as scratch:
        dest = Path(scratch) / "geometry"
        shutil.copytree(ROOT / "geometry", dest)
        runpy.run_path(str(dest / "geometry_stress.py"), run_name="__main__")
        assert json.loads((dest / "geometry_results.json").read_bytes()) == read("geometry/geometry_results.json")
    print(json.dumps({"sha256_members": len(manifest["members_sha256"]), "branch_input_pairs": len(roster),
                      "cell_actions": ["navigate", "replan"], "tabletop_stop_replacement": "pick_place(bread)",
                      "geometry_edge_checks": read("geometry/geometry_results.json")["edge_checks"]}, sort_keys=True))


if __name__ == "__main__":
    main()
