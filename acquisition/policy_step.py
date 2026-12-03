"""Matched actor-input interventions and greedy single-decision acquisition.

The caller supplies the verified base/adapter actor and its admitted numerical profile.
Cases, traces and expected policy identities are available under experiments/.
"""
from copy import deepcopy
from types import SimpleNamespace


def actor_view(record, variant, stop_description=None):
    """Construct the actor-visible payload independent of any archived decision label."""
    view = deepcopy(record["view"])
    if variant == "original":
        return view
    if variant == "scan":
        if "front_planar_range_scan" in view["observation"]:
            raise ValueError("Original view already contains the intervention")
        view["observation"]["front_planar_range_scan"] = deepcopy(record["scan"])
    elif variant == "stop_text":
        tool = next(tool for tool in view["tools"] if tool["name"] == "stop")
        if "description" in tool or not stop_description:
            raise ValueError("Expected a new stop description")
        tool["description"] = stop_description
    else:
        raise ValueError(f"Unknown intervention: {variant}")
    return view


def sample_decision(actor, record, variant, *, request_id, phase, expected_identity,
                    adapted, token_dir, stop_description=None):
    """Generate one action with the original greedy decoding settings and token checks.

    The result describes the generated decision and its JSON-schema validity.
    No tool is applied to the scene by this function.
    """
    from jsonschema import Draft202012Validator
    from pilam.v14.track_a.sdpa_backend import fused_attention

    if actor.identity != expected_identity:
        raise ValueError("Active actor differs from the specified historical identity")
    if phase not in ("initial", "late", "reset"):
        raise ValueError("Unknown phase")
    late = phase == "late"
    if phase == "reset" and not adapted:
        raise ValueError("The reset comparison used the transferred adapter")
    changed_variant = "stop_text" if phase == "initial" else "scan"
    if variant not in ("original", changed_variant):
        raise ValueError("Intervention is outside the original phase")
    view = actor_view(record, variant, stop_description)
    request = {
        "request_id": request_id,
        "episode_id": "reset-diagnostic" if phase == "reset" else "decision-probe",
        "decision_index": int(late),
        "expected_behavior_policy_sha256": expected_identity,
        "mode": "greedy",
        "sampling_seed": 4242,
        "policy_view": view,
    }
    # The numerical context accepts an adapter wrapper or an equivalent bare model.
    wrapper = actor.model if adapted else SimpleNamespace(get_base_model=lambda: actor.model)
    with fused_attention(wrapper, "EFFICIENT_ATTENTION"):
        response = actor.act(request, token_dir, max_new=256,
                             context=12288 if late else 8192, max_decisions=20)
    trace = response["trace"]
    if variant == "original" and trace["prompt_token_ids"] != record["original_prompt_ids"]:
        raise ValueError("Original prompt tokens differ from the recorded input")
    action = response["proposed_action"]
    tool = next((t for t in view["tools"] if action and t["name"] == action["name"]), None)
    valid = bool(tool and Draft202012Validator(tool["parameters"]).is_valid(action["arguments"]))
    return response, valid
