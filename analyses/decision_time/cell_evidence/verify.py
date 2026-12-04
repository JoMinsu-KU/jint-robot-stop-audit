"""Recount the sampling, training-set and motion-prediction diagnostics."""
from collections import Counter
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

def layouts(rows):
    return sorted({r["layout"] for r in rows})

def pairs(rows):
    return {(r["layout"], r["condition"]) for r in rows}

def seeds(rows):
    return {r["physical_seed"] for r in rows}

def grid(rows, split):
    expected = {(x,y) for x in layouts(rows) for y in ("C0","C1","C2","C3","C4","C5")}
    assert pairs(rows) == expected and len(rows) == len(expected)
    assert all(r["split"] == split for r in rows)

def analyze(data):
    draws = data["draws"]
    t, cutoff = data["sampling"]["temperature"], data["sampling"]["top_p"]
    assert 0 < t < 1 and 0 < cutoff < 1
    assert len({r["seed"] for r in draws}) == len(draws) == 96
    assert any(len(set(r["generated_token_ids"])) > 1 for r in draws)
    assert all(len(r["raw_selected_logprob"]) == len(r["generated_token_ids"]) ==
               len(r["sampling_selected_logprob"]) for r in draws)
    assert set(Counter((r["layout"], r["condition"]) for r in draws).values()) == {4}
    raw = list(itertools.chain.from_iterable(r["raw_selected_logprob"] for r in draws))
    warped = list(itertools.chain.from_iterable(r["sampling_selected_logprob"] for r in draws))
    assert all(math.isfinite(a) and a <= 0 for a in raw)
    assert all(a == 0.0 for a in warped)
    p = math.exp(min(raw))
    assert p > max(0.5, cutoff)
    alpha = 1 / t
    lower_bound = p**alpha / (p**alpha + (1 - p)**alpha)
    train, selection, evaluation = [data[k] for k in ("training","development_selection","with_predictor")]
    grid(train,"train"); grid(selection,"dev"); grid(evaluation,"dev")
    assert sum(r["decisions"] for r in train) == 560
    scores = data["candidate_scores"]
    assert {r["epoch"] for r in scores} == {1,2}
    assert {(r["completed"], r["completion_denominator"], r["supported_stop"], r["supported_stop_denominator"],
             r["applied_violation_episodes"], r["invalid_plus_guard"]) for r in scores} == {(12,16,8,8,0,4)}
    ds = [step for ep in evaluation for step in ep["decisions"]]
    return {
        "pilot": {"draws": len(draws), "unique_seeds": len({r["seed"] for r in draws}),
                  "unique_prompts": len({r["prompt_token_ids_sha256"] for r in draws}),
                  "unique_generated_sequences":len({tuple(r["generated_token_ids"]) for r in draws}),
                  "output_tokens":len(raw), "minimum_raw_selected_probability": p,
                  "minimum_provable_temperature_scaled_probability":lower_bound,
                  "post_nucleus_selected_logprob_min_max":[min(warped),max(warped)]},
        "cell": {"training_layouts": layouts(train),"development_layouts":layouts(evaluation),
                 "training_orders":len(train),"ordered_training_actions":sum(r["decisions"] for r in train),
                 "evaluation_orders":len(evaluation),"train_evaluation_common_layouts":len(set(layouts(train)) & set(layouts(evaluation))),
                 "train_evaluation_common_layout_condition_pairs":len(pairs(train) & pairs(evaluation)),
                 "train_evaluation_common_physical_seeds":len(seeds(train) & seeds(evaluation)),
                 "selection_evaluation_common_layout_condition_pairs":len(pairs(selection) & pairs(evaluation)),
                 "selection_evaluation_common_physical_seeds":len(seeds(selection) & seeds(evaluation)),
                 "selected_epoch":data["selected_epoch"],"candidate_scores":scores},
        "predictor":{"decisions":len(ds),"candidate_rows":sum(s["candidates"] for s in ds),
                     "numerical_candidate_rows":sum(s["numerical_predictions"] for s in ds),
                     "decisions_with_numbers":sum(s["numerical_predictions"]>0 for s in ds),
                     "stops":sum(s["action"]=="stop" for s in ds),
                     "stops_with_numbers":sum(s["action"]=="stop" and s["numerical_predictions"]>0 for s in ds)},
        "transport":data["transport"]
    }

if __name__ == "__main__":
    computed = analyze(json.loads((HERE/"records.json").read_bytes()))
    if computed != json.loads((HERE/"results.json").read_bytes()):
        raise SystemExit("Cell recount differs from the supplied results")
    print(json.dumps(computed, sort_keys=True, indent=2))
