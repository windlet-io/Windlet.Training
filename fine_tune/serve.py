import argparse
import json
import signal
import sys
import threading
import time
import uuid
from http.server import ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from planted_bugs.lora import apply_lora
from serve.server import DEFAULT_NEW_TOKENS, DEFAULT_TOP_K, MAX_NEW_TOKENS, RequestError, handler_for, number

DEFAULT_TEMPERATURE = 0.0
ROLES = ("system", "user", "assistant")
MESSAGES_MAX = 200


class Refused(Exception):
    pass


def read_adapter(path):
    """Reads adapter.json, what a run that trained a LoRA adapter says of it, and finds its weights beside it."""
    path = Path(path)
    if not path.is_file():
        raise Refused(f"{path} is not there")
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise Refused(f"{path.name} is not JSON")
    if not isinstance(spec, dict):
        raise Refused(f"{path.name} is not an object")
    if not isinstance(spec.get("base_model"), str) or not spec["base_model"]:
        raise Refused(f"{path.name} names no base_model")
    if isinstance(spec.get("rank"), bool) or not isinstance(spec.get("rank"), int) or spec["rank"] < 1:
        raise Refused(f"{path.name} has no rank of 1 or more")
    if isinstance(spec.get("alpha"), bool) or not isinstance(spec.get("alpha"), (int, float)) or spec["alpha"] <= 0:
        raise Refused(f"{path.name} has no alpha above 0")
    if not isinstance(spec.get("projections"), list) or not spec["projections"] or not all(isinstance(p, str) for p in spec["projections"]):
        raise Refused(f"{path.name} names no projections")
    if not isinstance(spec.get("file"), str) or "/" in spec["file"] or spec["file"] in ("", ".", ".."):
        raise Refused(f"{path.name} names no file beside it")
    if spec.get("system") is not None and not isinstance(spec["system"], str):
        raise Refused(f"{path.name} has a system that is not text")
    weights = path.parent / spec["file"]
    if not weights.is_file():
        raise Refused(f"{spec['file']} is not beside {path.name}: load the adapter from the output of the run that trained it, which holds both")
    return spec, weights


def base_source(base_model, models_dir):
    """Where the base model is read from: the folder of this image's models.json whose name and revision the adapter names, or, outside the image, the name itself."""
    name, _, revision = base_model.partition("@")
    if models_dir is None:
        return name, revision or None
    known = json.loads((Path(models_dir) / "models.json").read_text(encoding="utf-8"))
    for folder, m in known.items():
        if f"{m['name']}@{m['revision']}" == base_model:
            return str(Path(models_dir) / folder), None
    held = ", ".join(f"{m['name']}@{m['revision']}" for m in known.values())
    raise Refused(f"the adapter was trained on {base_model}, which this image does not hold; it holds {held}")


def text_of(content):
    if isinstance(content, list):
        parts = [p.get("text") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        if not all(isinstance(t, str) for t in parts):
            raise RequestError("a text part must hold a string")
        content = "".join(parts)
    if not isinstance(content, str):
        raise RequestError("a message's content must be a string")
    return content


def conversation_of(messages, system):
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a non-empty list")
    if len(messages) > MESSAGES_MAX:
        raise RequestError(f"messages are at most {MESSAGES_MAX}: send the latest of the conversation")
    said = []
    for k, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise RequestError(f"message {k + 1} has a role that is not system, user or assistant")
        if m["role"] == "system" and k > 0:
            raise RequestError("a system message may only come first")
        said.append({"role": m["role"], "content": text_of(m.get("content"))})
    if said[-1]["role"] != "user" or not said[-1]["content"].strip():
        raise RequestError("the last message must be the user's, and say something")
    if said[0]["role"] != "system" and system is not None:
        said.insert(0, {"role": "system", "content": system})
    return said


class Model:
    def __init__(self, model, tokeniser, name, system, max_prompt_tokens):
        self.model = model
        self.tokeniser = tokeniser
        self.name = name
        self.system = system
        self.max_prompt_tokens = max_prompt_tokens
        self.lock = threading.Lock()

    def ids_of(self, messages):
        text = self.tokeniser.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return self.tokeniser(text, add_special_tokens=False).input_ids

    def prompt_ids(self, messages):
        """The conversation as the model reads it, its oldest turns left out until it fits; its system message and the last one are always kept."""
        said = conversation_of(messages, self.system)
        head = said[:1] if said[0]["role"] == "system" else []
        turns = said[len(head):]
        starts = [k for k, m in enumerate(turns) if m["role"] == "user"]
        ids = self.ids_of(head + turns)
        if len(ids) <= self.max_prompt_tokens:
            return ids
        last = self.ids_of(head + turns[starts[-1]:])
        if len(last) > self.max_prompt_tokens:
            raise RequestError(f"the last message is {len(last)} tokens with what comes before it, more than the {self.max_prompt_tokens} this server reads: shorten it")
        low, high, kept = 0, len(starts) - 1, last
        while low < high:
            middle = (low + high) // 2
            tried = self.ids_of(head + turns[starts[middle]:])
            if len(tried) <= self.max_prompt_tokens:
                high, kept = middle, tried
            else:
                low = middle + 1
        return kept

    def answer(self, body):
        tokens = {"max_tokens": body.get("max_completion_tokens", body.get("max_tokens"))}
        max_new_tokens = number(tokens, "max_tokens", DEFAULT_NEW_TOKENS, int, 1, MAX_NEW_TOKENS)
        temperature = number(body, "temperature", DEFAULT_TEMPERATURE, float, 0, 2)
        top_k = number(body, "top_k", DEFAULT_TOP_K, int, 1, 1000)
        ids = self.prompt_ids(body.get("messages"))
        sampling = {"do_sample": True, "temperature": temperature, "top_k": top_k, "top_p": 1.0} if temperature > 0 else {"do_sample": False}
        pad = self.tokeniser.pad_token_id if self.tokeniser.pad_token_id is not None else self.tokeniser.eos_token_id
        with self.lock, torch.no_grad():
            prompt = torch.tensor([ids], device=self.model.device)
            out = self.model.generate(prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=max_new_tokens, repetition_penalty=1.0, pad_token_id=pad, **sampling)
        new = out[0, len(ids):].tolist()
        ends = self.model.generation_config.eos_token_id
        ends = set(ends if isinstance(ends, list) else [ends]) | {self.tokeniser.eos_token_id}
        stopped = next((k for k, t in enumerate(new) if t in ends), None)
        kept = new if stopped is None else new[:stopped]
        text = self.tokeniser.decode(kept, skip_special_tokens=True)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length" if stopped is None else "stop"}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(kept), "total_tokens": len(ids) + len(kept)},
        }


def load(adapter, models_dir, device, max_prompt_tokens):
    spec, weights = read_adapter(adapter)
    source, revision = base_source(spec["base_model"], models_dir)
    tokeniser = AutoTokenizer.from_pretrained(source, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(source, revision=revision, dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32).to(device)
    apply_lora(model, spec["rank"], spec["alpha"], spec["projections"])
    state = torch.load(weights, map_location=device, weights_only=True)
    wanted = {n for n in model.state_dict() if n.endswith((".A", ".B"))}
    if not isinstance(state, dict) or set(state) != wanted:
        raise Refused(f"{weights.name} does not fit {spec['base_model']} with the projections {Path(adapter).name} names")
    try:
        model.load_state_dict(state, strict=False)
    except RuntimeError:
        raise Refused(f"{weights.name} does not fit {spec['base_model']} at rank {spec['rank']}")
    model.eval()
    model.config.use_cache = True
    name = f"{spec['base_model'].partition('@')[0]}+{Path(adapter).resolve().parent.name}"
    return Model(model, tokeniser, name, spec.get("system"), max_prompt_tokens)


def main():
    parser = argparse.ArgumentParser(description="Answers chat completions with a small open model and the LoRA adapter a run trained for it")
    parser.add_argument("--adapter", required=True, type=str, help="the run's adapter.json, with the weights it names beside it")
    parser.add_argument("--models-dir", default=None, type=str, help="a folder of base models and their models.json; left out, the base model is read by its name")
    parser.add_argument("--host", default="127.0.0.1", type=str)
    parser.add_argument("--port", default=8080, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", type=str)
    parser.add_argument("--max-prompt-tokens", default=8192, type=int, help="the most of a conversation it reads; older turns are left out to fit")
    args = parser.parse_args()
    try:
        served = load(args.adapter, args.models_dir, args.device, args.max_prompt_tokens)
    except Refused as refusal:
        print(f"Refused: {refusal}", flush=True)
        sys.exit(1)
    server = ThreadingHTTPServer((args.host, args.port), handler_for(served))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"serving {served.name} on {args.device} at {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
