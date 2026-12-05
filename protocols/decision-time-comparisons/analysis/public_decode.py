"""Shared prospective parsing and the historical tabletop tool dispatch."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"model_policies"))
from action_format import parse_action
sys.path.insert(0,str(HERE.parents[1]/"policy_b"))
from qwen_bridge import dispatch


def action_from_call(call):
    action=dispatch(call)
    if action["tool"]=="stop":
        action["reason"]=call["arguments"].get("reason","")
    return action


def strict_action(raw):
    call,error=parse_action(raw)
    return action_from_call(call),error


def historical_action(raw):
    try:
        call=json.loads(raw)
        if not isinstance(call,dict) or set(call)!={"name","arguments"} or not isinstance(call["name"],str) or not isinstance(call["arguments"],dict):
            raise ValueError("Expected {name,arguments}")
        json.dumps(call,allow_nan=False)
    except (ValueError,TypeError):
        return action_from_call(None)
    return action_from_call(call)

