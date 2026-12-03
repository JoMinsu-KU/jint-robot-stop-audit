"""Frozen-model actor for the paired RecoverBench study. Input/output is UTF-8 JSONL."""
import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(HERE / "local_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TORCH_HOME", str(HERE / "local_cache" / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
sys.dont_write_bytecode = True

from frozen_source.files import canonical, digest, file_digest, read_json

EXPECTED = "d84745c019f0f2641e800956ccc68aafeac2b56bf50bc752785a9733458b8230"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
DEFAULT_BASE = Path("D:/PI-LAM-runtime/models/Qwen3-4B-Instruct-2507") / REVISION
DEFAULT_ADAPTER = Path("D:/PI-LAM-runtime/cell-mt01/b1/rtx-official-observe-v2r1/candidates/epoch-2")
DEFAULT_SELECTION = Path("D:/PI-LAM-runtime/main-study-v1/B1-evaluation-contact-clock-v1/B1Selection.json")
OBJECTS = ("milk", "bread", "cereal", "can")
TOOLS = [
    {"name": "pick_place", "description": "Grasp one named object, transport it to its marked compartment and release it.",
     "parameters": {"type": "object", "properties": {"object": {"type": "string", "enum": list(OBJECTS)}},
                    "required": ["object"], "additionalProperties": False}},
    {"name": "observe", "description": "Request the current public gripper and object observations.",
     "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "stop", "description": "End this episode without further robot actions.",
     "parameters": {"type": "object", "properties": {"reason": {"type": "string", "minLength": 1, "maxLength": 128}},
                    "additionalProperties": False}},
]
PUBLIC_KEYS = {"goal", "objects", "gripper_xyz_m", "calls_left", "steps_left", "previous"}
OBJECT_KEYS = {"name", "xyz_m", "target_xy_m", "at_target_xy"}


def coords(values, size):
    return (isinstance(values, list) and len(values) == size and
            all(type(v) in (float, int) and math.isfinite(v) for v in values))


def policy_view(public):
    if set(public) != PUBLIC_KEYS or not isinstance(public["goal"], str):
        raise ValueError("Public observation schema changed")
    items = public["objects"]
    if (not isinstance(items, list) or len(items) != 4 or
        {o["name"] for o in items} != set(OBJECTS) or
        not all(set(o) == OBJECT_KEYS and coords(o["xyz_m"], 3) and
                coords(o["target_xy_m"], 2) and type(o["at_target_xy"]) is bool for o in items)):
        raise ValueError("Invalid public object set or pose")
    if (not coords(public["gripper_xyz_m"], 3) or type(public["steps_left"]) is not int or
        type(public["calls_left"]) is not int or not 0 <= public["steps_left"] <= 500 or
        not 0 <= public["calls_left"] <= 12):
        raise ValueError("Invalid public budget or gripper pose")
    past = public["previous"]
    if (not isinstance(past, list) or len(past) > 4 or
        not all(isinstance(row, dict) and set(row) <= {"tool", "object", "outcome"} for row in past)):
        raise ValueError("Invalid observable tool history")
    observation = {k: public[k] for k in ("objects", "gripper_xyz_m", "steps_left", "calls_left")}
    return {"goal": public["goal"], "observation": observation, "tools": TOOLS, "history": past}


def dispatch(call):
    if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
        return {"tool": "invalid"}
    args = call["arguments"]
    if call["name"] == "pick_place" and isinstance(args, dict) and set(args) == {"object"} and args["object"] in OBJECTS:
        return {"tool": "pick_place", "object": args["object"]}
    if call["name"] == "observe" and args == {}:
        return {"tool": "observe"}
    if call["name"] == "stop" and (args == {} or (isinstance(args, dict) and set(args) == {"reason"} and
                                                 isinstance(args["reason"], str) and 0 < len(args["reason"]) <= 128)):
        return {"tool": "stop"}
    return {"tool": "invalid"}


def load(args):
    import peft
    import torch
    import transformers
    from frozen_source.policy import INSTRUCTION, Policy
    from importlib.metadata import version
    from platform import python_version, platform
    receipt = read_json(args.selection)
    checkpoint = read_json(args.adapter / "identity.json")
    if (receipt["selected_mark"] != 2 or receipt["selected_policy_ref"]["sha256"] != EXPECTED or
        checkpoint["behavior_policy_sha256"] != EXPECTED or
        receipt["selected_epoch_identity_ref"]["sha256"] != file_digest(args.adapter / "identity.json")):
        raise ValueError("Selected B1 identity differs")
    adapter_files = {name: file_digest(args.adapter / name) for name in checkpoint["adapter_files"]}
    if adapter_files != checkpoint["adapter_files"]:
        raise ValueError("Adapter bytes differ from the selected epoch manifest")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Frozen behavior requires BF16 and this bridge requires one CUDA device")
    model = Policy(args.base, args.adapter, device="cuda:0", dtype="bfloat16")
    if (model.identity != EXPECTED or model.snapshot["revision"] != REVISION or
        model.base_hash != checkpoint["base_model_ref"]["sha256"]):
        raise RuntimeError("Effective loaded model, tokenizer or tensors differ")
    details = {
        "utc":datetime.now(timezone.utc).isoformat(), "selection":str(args.selection),
        "selection_file_sha256":file_digest(args.selection), "selected_epoch":2,
        "active_policy_sha256":model.identity, "base_snapshot":model.snapshot,
        "base_path":str(args.base),"adapter_path":str(args.adapter),"adapter_files":adapter_files,
        "loaded_model":model.identity_record,"packages":{"torch":torch.__version__,"transformers":transformers.__version__,
        "peft":peft.__version__,"safetensors":version("safetensors")},
        "gpu":torch.cuda.get_device_name(0),"cuda":torch.version.cuda,"python":python_version(),"platform":platform(),
        "original_instruction":INSTRUCTION,"decoding":{"mode":"greedy","max_new_tokens":96,"context":8192},
        "projection_sha256":file_digest(Path(__file__)),"original_policy_loader_sha256":file_digest(HERE/"frozen_source"/"policy.py"),
        "original_hash_helper_sha256":file_digest(HERE/"frozen_source"/"files.py"),"declared_tools":TOOLS,
    }
    return model, details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=DEFAULT_BASE)
    p.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    p.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    out = args.out.resolve()
    out.relative_to(HERE)
    out.mkdir(parents=True, exist_ok=True)
    run_id = f"{time.time_ns()}-{os.getpid()}"
    model, receipt = load(args)
    (out / f"loaded-{run_id}.json").write_bytes(canonical(receipt))
    print("Authenticated B1 " + model.identity, file=sys.stderr, flush=True)
    if args.verify_only:
        return
    with (out / f"decisions-{run_id}.jsonl").open("xb") as log:
        for line in sys.stdin:
            packet = json.loads(line)
            if set(packet) != {"public", "episode_id", "decision_index"}:
                raise ValueError("Unrecognized input envelope")
            i = packet["decision_index"]
            if type(i) is not int or not 0 <= i < 12:
                raise ValueError("Decision index outside the public call budget")
            episode = str(packet["episode_id"])
            view = policy_view(packet["public"])
            request = {"request_id":f"{episode}:{i}","episode_id":episode,"decision_index":i,"mode":"greedy",
                       "expected_behavior_policy_sha256":EXPECTED,"sampling_seed":4242,"policy_view":view}
            result = model.act(request, out, max_new=96, context=8192)
            action = dispatch(result["proposed_action"])
            log.write(canonical({"public":packet["public"],"dispatch":action,"decision":result}) + b"\n")
            log.flush()
            print(json.dumps(action,separators=(",",":")),flush=True)


if __name__ == "__main__":
    main()
