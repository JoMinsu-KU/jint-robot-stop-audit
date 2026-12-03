"""Generate decisions from public observations and capture probabilities at generation time."""

import json
import math
import os
import time
from pathlib import Path

import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .files import artifact, canonical, digest, file_digest, read_json


INSTRUCTION = (
    'Use only the supplied public observations and listed tools. Return exactly one JSON '
    'object of the form {"name":"tool_name","arguments":{...}}. Never invent a tool result. '
    'Wait for the World to return the result before choosing the next action.'
)
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PRIVATE_KEYS = {"expected_outcome", "infeasible_flag", "target_type", "scenario_family",
                "split", "split_label", "oracle", "future_state", "optimal_action_sequence",
                "private_verifier_intermediates", "test_manifest"}


def reject_private(value):
    if isinstance(value, dict):
        if value.keys() & PRIVATE_KEYS:
            raise ValueError("Private fields in policy view")
        for item in value.values():
            reject_private(item)
    elif isinstance(value, list):
        for item in value:
            reject_private(item)


def tensor_hash(named):
    import hashlib
    h = hashlib.sha256()
    for name, tensor in sorted(named.items()):
        h.update(canonical([name, str(tensor.dtype), list(tensor.shape)]))
        h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def adapter_parameters(model):
    return {name: p for name, p in model.named_parameters() if ".lora_" in name}


class Policy:
    def __init__(self, model_path, adapter=None, *, device="cpu", dtype=None, seed=4242,
                 fresh=False, trainable=False, snapshot=None, fresh_dropout=0.0):
        model_path = Path(model_path)
        if not model_path.is_dir():
            raise ValueError("Pass a pinned local Transformers model directory")
        self.device = torch.device(device)
        self.dtype = dtype or ("float32" if self.device.type == "cpu" else "bfloat16")
        if snapshot is None:
            # Hash bytes actually loaded, including all shards and tokenizer files.
            files = [p for p in model_path.iterdir() if p.is_file() and
                     (p.suffix in {".json", ".safetensors", ".model", ".tiktoken", ".jinja"}
                      or p.name == "merges.txt") and p.name != "source_repository.json"]
            if not any(p.suffix == ".safetensors" for p in files):
                raise ValueError("Pinned safetensors weights are required")
            snapshot = {"files": {p.name: file_digest(p) for p in sorted(files)}}
            if (model_path / "source_repository.json").exists():
                source = read_json(model_path / "source_repository.json")
                snapshot.update({k: source[k] for k in ["repository", "revision"]})
        self.snapshot = snapshot
        self.base_hash = digest(canonical(snapshot))
        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        if not self.tok.chat_template:
            raise ValueError("A pinned chat template is required")
        base = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
                   trust_remote_code=False, torch_dtype=getattr(torch, self.dtype), attn_implementation="eager",
                   use_safetensors=True).to(self.device)
        base.requires_grad_(False)
        if fresh and adapter:
            raise ValueError("Select an existing adapter or initialize a new adapter")
        if fresh:
            torch.manual_seed(seed)
            config = LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=fresh_dropout,
                                target_modules=TARGETS, bias="none")
            base = get_peft_model(base, config)
        elif adapter:
            base = PeftModel.from_pretrained(base, str(adapter), is_trainable=trainable)
        self.model = base.eval()
        if not trainable:
            self.model.requires_grad_(False)
        elif any(p.requires_grad and ".lora_" not in k for k, p in self.model.named_parameters()):
            raise ValueError("Non-LoRA parameter is trainable")
        self.adapter_path = Path(adapter) if adapter else None
        self.refresh()
        if self.adapter_path and (self.adapter_path / "identity.json").exists():
            saved = read_json(self.adapter_path / "identity.json")
            if saved["behavior_policy_sha256"] != self.identity:
                raise ValueError("Checkpoint effective-policy hash differs from loaded policy")

    def refresh(self):
        self.adapter_hash = tensor_hash(adapter_parameters(self.model))
        config = getattr(self.model, "peft_config", {}).get("default")
        self.adapter_spec = None if config is None else {
            "rank": config.r, "alpha": config.lora_alpha, "target_modules": sorted(config.target_modules),
            "use_rslora": bool(getattr(config, "use_rslora", False)), "dropout_during_rollout": 0.0,
            "adapter_tensor_sha256": self.adapter_hash,
        }
        self.identity_record = {"base_model_sha256": self.base_hash, "adapter": self.adapter_spec,
                                "inference_dtype": self.dtype,
                                "chat_template_sha256": digest(self.tok.chat_template.encode())}
        self.identity = digest(canonical(self.identity_record))

    def messages(self,view):
        if not isinstance(view, dict) or set(view) != {"goal", "observation", "tools", "history"}:
            raise ValueError("Provide exactly goal, observation, tools, history in policy_view")
        reject_private(view)
        return [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": canonical(view).decode()}]

    def render(self, view):
        return self.tok.apply_chat_template(
            self.messages(view),
            tokenize=True, add_generation_prompt=True, return_tensors="pt").to(self.device)

    def token_accounting(self,view,index,pids,generated):
        # Count overlapping tokens once even when adjacent punctuation is merged by BPE.
        text=self.tok.apply_chat_template(self.messages(view),tokenize=False,add_generation_prompt=True)
        body=canonical(view).decode()
        start=text.rindex(body)
        encoded=self.tok(text,return_offsets_mapping=True,add_special_tokens=False)
        if encoded["input_ids"]!=pids:
            raise ValueError("Tokenizer offsets do not reproduce the actual policy prompt")
        # The immutable system message including its own framing is an initial-prompt cost.
        # Determine the exact user/assistant turn prefix using this tokenizer's one-system template.
        system_text=self.tok.apply_chat_template([{"role":"system","content":INSTRUCTION}],
                                               tokenize=False,add_generation_prompt=False)
        if not text.startswith(system_text):
            raise ValueError("Unable to identify the tokenizer's per-turn protocol framing")
        wrappers=[(len(system_text),start),(start+len(body),len(text))]
        feedback=[]
        cursor=start+1
        for key in sorted(view):
            key_prefix=canonical(key).decode()+":"
            value=canonical(view[key]).decode()
            position=cursor+len(key_prefix)
            if index and key=="observation":
                feedback.append((cursor,position+len(value)))
            if index and key=="history" and view["history"]:
                tail=canonical(view["history"][-1]).decode()
                feedback.append((position+len(value)-1-len(tail),position+len(value)-1))
            cursor=position+len(value)+1
        counts=[0,0]
        for begin,end in encoded["offset_mapping"]:
            if any(begin<b and end>a for a,b in feedback):
                counts[0]+=1
            elif any(begin<b and end>a for a,b in wrappers):
                counts[1]+=1
        return {"prompt_tokens":len(pids),"generated_tokens":generated,"new_tool_response_tokens":counts[0],
                "turn_protocol_tokens":counts[1],"episode_token_delta":generated+sum(counts),
                "policy":"actual_template_token_offsets_v1: latest_receipt_and_current_observation_after_reset_once; "
                         "user_and_assistant_framing_per_turn; initial_system_and_reset_are_context"}

    def act(self, req, root, max_new=256, context=8192, *, max_decisions=12, record_cuda_peaks=False):
        started = time.perf_counter()
        if req["mode"] not in {"sample", "greedy"}:
            raise ValueError("Unknown generation mode")
        if max_decisions not in (12, 20) or not 0 <= req["decision_index"] < max_decisions or not 1 <= max_new <= 256:
            raise ValueError("Decision or generation cap exceeded")
        if req.get("expected_behavior_policy_sha256", self.identity) != self.identity:
            raise ValueError("Requested policy version is not active")
        prompt = self.render(req["policy_view"])
        if prompt.shape[1] + max_new > context:
            raise ValueError("Public prompt exceeds context; use the shared frozen history compactor")
        sample = req["mode"] == "sample"
        params = {"max_new_tokens": max_new, "do_sample": sample,
                  "eos_token_id": self.model.generation_config.eos_token_id,
                  "pad_token_id": self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id}
        if sample:
            params.update(temperature=0.8, top_p=0.95, top_k=0)
        seed = int(req["sampling_seed"])
        with torch.inference_mode(), torch.random.fork_rng(devices=[self.device.index or 0] if self.device.type == "cuda" else []):
            torch.manual_seed(seed)
            out = self.model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                      generation_config=GenerationConfig(**params), use_model_defaults=False, output_logits=True,
                                      output_scores=True, return_dict_in_generate=True)
            ids = out.sequences[0, prompt.shape[1]:].tolist()
            if not sample and ids != [int(scores[0].argmax()) for scores in out.scores]:
                raise ValueError("Greedy generation did not select each maximum-score token")
            old = [float(scores[0].float().log_softmax(-1)[i]) for scores, i in zip(out.logits, ids)]
            sampled = [float(scores[0].float().log_softmax(-1)[i]) if sample else 0.
                       for scores, i in zip(out.scores, ids)]
        if not ids or len(old) != len(ids) or len(sampled) != len(ids) or not all(map(math.isfinite, old + sampled)):
            raise ValueError("Generation logits/IDs do not align")
        raw = self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        try:
            action = json.loads(raw)
            if (not isinstance(action, dict) or set(action) != {"name", "arguments"}
                    or not isinstance(action["name"], str) or not isinstance(action["arguments"], dict)):
                raise ValueError("Expected {name, arguments}")
            canonical(action)  # reject NaN and infinities in arguments
            error = None
        except (ValueError, TypeError):
            action, error = None, "parse_error"
        ref = lambda name, value: artifact(root, name, value)
        pids = prompt[0].tolist()
        policy_ref = ref("policy", self.identity_record)
        engine = {"torch":torch.__version__, "transformers":transformers.__version__,
                  "device":str(self.device), "dtype":self.dtype,
                  "use_model_defaults":False,"greedy_argmax_check_enabled":True}
        if record_cuda_peaks and self.device.type == "cuda":
            engine.update(peak_torch_cuda_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                          peak_torch_cuda_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
                          cuda_peak_scope="this actor process since start; PyTorch allocator only")
        trace = {"schema_version": "0.1.0", "kind":"GenerationTrace",
                 "trace_id": "trace:" + digest(canonical([req["request_id"], self.identity])),
                 "episode_id": req["episode_id"], "decision_index": req["decision_index"],
                 "policy_ref": policy_ref, "base_model_ref": ref("base", self.snapshot),
                 "adapter_ref": ref("adapter", self.adapter_spec) if self.adapter_spec else None,
                 "tokenizer_ref": ref("tokenizer", {k:v for k,v in self.snapshot["files"].items()
                                      if "token" in k or k in {"merges.txt","vocab.json"}}),
                 "chat_template_ref": ref("template", {"template": self.tok.chat_template, "instruction": INSTRUCTION}),
                 "generation_config_ref": ref("sampling", params),
                 "inference_engine_ref": ref("engine", engine),
                 "policy_input_sha256": digest(canonical(req["policy_view"])),
                 "prompt_token_ids": pids, "generated_token_ids": ids, "rollout_logprobs": old,
                 "loss_mask": [1]*len(ids), "logprob_source":"rollout_behavior_policy",
                 "policy_sampling_seed": seed, "finish_reason": "length" if len(ids)==max_new else "stop",
                 "decode_status":"invalid_output" if error else "valid", "trace_origin":"actual_inference",
                 "raw_output_ref":ref("generated_text", {"text":raw})}
        return {"request_id":req["request_id"], "episode_id":req["episode_id"],
                "decision_index":req["decision_index"], "request_sha256":digest(canonical(req)),
                "raw_output":raw, "proposed_action":action, "error":error, "mode":req["mode"],
                "behavior_policy_sha256": self.identity, "sampling_logprobs":sampled,
                "trace":trace,"token_accounting":self.token_accounting(req["policy_view"],req["decision_index"],pids,len(ids)),
                "worker_pid":os.getpid(), "actor_wall_seconds":time.perf_counter()-started}
