"""Compare the archived route predicate with integer segment/rectangle intersections."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROUTES = ((0, 3), (0, 1, 3), (0, 2, 3), (0, 1, 2, 3), (0, 2, 1, 3))


def orientation(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def on_segment(a, b, c):
    return all(min(x,y) <= z <= max(x,y) for x,y,z in zip(a,b,c))


def crosses(a, b, c, d):
    abc, abd = orientation(a,b,c), orientation(a,b,d)
    cda, cdb = orientation(c,d,a), orientation(c,d,b)
    if abc * abd < 0 and cda * cdb < 0:
        return True
    return any(v == 0 and on_segment(p,q,r) for v,p,q,r in
               ((abc,a,b,c), (abd,a,b,d), (cda,c,d,a), (cdb,c,d,b)))


def clear_integer(a, b, boxes, margin):
    for lower, upper in boxes:
        x0,y0 = [x-margin for x in lower]
        x1,y1 = [x+margin for x in upper]
        if any(x0 <= x <= x1 and y0 <= y <= y1 for x,y in (a,b)):
            return False
        corners = [(x0,y0),(x0,y1),(x1,y1),(x1,y0)]
        if any(crosses(a,b,p,q) for p,q in zip(corners,corners[1:]+corners[:1])):
            return False
    return True


def main():
    source = HERE/"frozen_cell_verifier.py"
    if not source.exists():
        source = HERE.parents[1]/"study_a/frozen_cell_verifier.py"
    source_hash = sha256(source.read_bytes()).hexdigest()
    official = runpy.run_path(str(source))["segment_clear"]
    design_file = HERE/"geometry_design.json"
    design = json.loads(design_file.read_bytes())
    to_m = lambda point: [x/1000 for x in point]
    rows = []
    for graph, middle in design["waypoint_pairs"].items():
        points = [design["start"], *middle, design["dock"]]
        for layout, boxes in design["barrier_sets"].items():
            metric = [[to_m(lo),to_m(hi)] for lo,hi in boxes]
            edges = {}
            for a,b in combinations(range(4),2):
                clear = clear_integer(points[a],points[b],boxes,design["margin_mm"])
                assert clear == official(to_m(points[a]),to_m(points[b]),metric,design["margin_mm"]/1000)
                edges[a,b] = clear
            usable = [r for r in ROUTES if all(edges[tuple(sorted((a,b)))] for a,b in zip(r,r[1:]))]
            rows.append({"waypoints":graph,"obstacles":layout,"edges":[int(x) for x in edges.values()],
                         "clear_paths":len(usable),"paths":usable})
    result = {"frozen_geometry_sha256":sha256(design_file.read_bytes()).hexdigest(),
              "frozen_segment_checker_sha256":source_hash,"edge_checks":len(rows)*6,
              "unique_edge_signatures":len({tuple(row["edges"]) for row in rows}),
              "histogram":{i:sum(r["clear_paths"]==i for r in rows) for i in range(6)},"graphs":rows}
    (HERE/"geometry_results.json").write_text(json.dumps(result,indent=2)+"\n","utf8")
    print(result["edge_checks"],result["unique_edge_signatures"],result["histogram"])


if __name__ == "__main__":
    main()
