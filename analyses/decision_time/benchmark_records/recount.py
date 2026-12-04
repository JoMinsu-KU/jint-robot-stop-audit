"""Recompute the local benchmark-format table and paired finite-roster diagnostics."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def truth(row, key):
    if row[key] not in ("True", "False"):
        raise ValueError((key, row[key]))
    return row[key] == "True"

def count_success(rows):
    return {
        "n": len(rows),
        "reference_controller": sum(truth(row, "rule_complete") for row in rows),
        "transferred_policy": sum(truth(row, "b1_complete") for row in rows),
    }

def group_counts(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return {level: count_success(cases) for level, cases in sorted(groups.items())}

def recount(path):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len({(r["split"], r["index"]) for r in rows}) == 290
    assert all(truth(r, "matched") and truth(r, "rule_valid") and truth(r, "b1_valid") for r in rows)
    errors = [r for r in rows if r["split"] == "error"]
    clean = [r for r in rows if r["split"] == "clean"]
    assert len(errors) == 240 and len(clean) == 50
    assert not any(truth(r, "already_success") for r in rows)
    demos = group_counts(errors, "source_demo")
    differences = [d["transferred_policy"] - d["reference_controller"] for d in demos.values()]
    observed = sum(differences)
    signed_sums = [sum(s * d for s, d in zip(signs, differences))
                   for signs in product((-1, 1), repeat=len(differences))]
    assert len(signed_sums) == 1024
    discordance = Counter((truth(r, "rule_complete"), truth(r, "b1_complete")) for r in errors)
    reference_only = discordance[True, False]
    policy_only = discordance[False, True]
    n = reference_only + policy_only
    p_scene = min(1., 2 * sum(comb(n, i) for i in range(min(reference_only, policy_only) + 1)) / 2**n)
    n_extreme = sum(abs(v) >= abs(observed) for v in signed_sums)
    report = {
       "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
       "clean": count_success(clean), "error": count_success(errors),
       "strict_fingerprint_matches": sum(truth(r, "official_fingerprint_pair") for r in errors),
       "by_group": group_counts(errors, "group"), "by_degree": group_counts(errors, "degree"),
       "by_unplaced": group_counts(errors, "unsorted"), "by_source_demo": demos,
       "immediate_stops_among_reference_completions": sum(truth(r, "b1_first_stop") and truth(r, "rule_complete") for r in errors),
       "paired_error_completions": {"reference_only": reference_only, "policy_only": policy_only,
                                    "both": discordance[True, True], "neither": discordance[False, False]},
       "post_hoc_cluster_sign_flip": {"difference_count_policy_minus_reference": observed,
           "assignments": len(signed_sums), "at_least_as_extreme": n_extreme,
           "two_sided_p": n_extreme / len(signed_sums)},
       "post_hoc_scene_exact_McNemar_two_sided_p": p_scene,
    }
    return rows,report

def main():
    reports = {}
    rosters = []
    for name in ("direct_assignment", "evaluator_restoration"):
        rows,reports[name] = recount(ROOT / f"{name}.csv")
        rosters.append([(r["split"],r["index"],r["scene"],r["seed"]) for r in rows])
    assert rosters[0] == rosters[1]
    print(json.dumps(reports, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
