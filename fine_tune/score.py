"""Scores a fine-tuned adapter, on its base model, on a text: bits per byte over a full pass of the share held out.

The text, its cut and its output are score.py's, so an adapter and a couch checkpoint scored on one file and share read
on one scale: the bits the model is charged for the scored text over its UTF-8 bytes.
- The text is tokenised by the base model's own tokeniser, with no special tokens. Its first token has nothing before
  it, so it is charged log2(vocabulary), a uniform guess, as couch's first character is; every later token -log2 of the
  probability the model gives it after the tokens before it, at most --context of them.
- The pass is score.py's: windows of --context tokens, each starting half a window after the one before, each counting
  only the tokens no earlier window counted.
- The tokenisers fine-tune's base models use are byte-level, so every character is known and coverage is 1; a tokeniser
  that has to put its unknown token in the text is refused rather than scored on what it dropped.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import score as couch
from fine_tune.serve import Refused as AdapterRefused
from fine_tune.serve import base_source, read_adapter
from planted_bugs.lora import apply_lora

CONTEXT = 1024


def tokens(text):
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"--context is a whole number of 1 or more, the most tokens a token is predicted from, not {text}")
    return value


def parser():
    parser = argparse.ArgumentParser(description="Scores a fine-tuned adapter on its base model on a text: bits per byte over a full pass of the share it holds out")
    parser.add_argument("--adapter", required=True, help="the run's adapter.json, with the weights it names beside it")
    parser.add_argument("--eval-data-path", required=True, help="the UTF-8 text to score it on")
    parser.add_argument("--held-out", default=1.0, type=couch.share, help="the share at the file's end to score, above 0 and at most 1; left out, 1, the whole file")
    parser.add_argument("--models-dir", default=None, help="a folder of base models and their models.json; left out, the base model is read by its name")
    parser.add_argument("--context", default=CONTEXT, type=tokens, help="the most tokens a token is predicted from")
    parser.add_argument("--output-dir", default="/output", help="where score.json is written")
    return parser


def load(adapter, models_dir, device):
    if not Path(adapter).is_file():
        raise couch.Refused(f"--adapter names no file: there is nothing at {adapter}. Give the path of an adapter.json under /input.")
    try:
        spec, weights = read_adapter(adapter)
        source, revision = base_source(spec["base_model"], models_dir)
    except AdapterRefused as refused:
        raise couch.Refused(f"--adapter {adapter} is not an adapter this scorer can read: {refused}.") from None
    tokeniser = AutoTokenizer.from_pretrained(source, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(source, revision=revision, dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32).to(device)
    apply_lora(model, spec["rank"], spec["alpha"], spec["projections"])
    try:
        state = torch.load(weights, map_location=device, weights_only=True)
    except (torch.OutOfMemoryError, MemoryError):
        raise
    except Exception:
        raise couch.Refused(f"--adapter {adapter}: {weights.name} is not adapter weights this scorer can read: give the adapter.json of the run's own output, beside the {weights.name} it wrote.") from None
    wanted = {n for n in model.state_dict() if n.endswith((".A", ".B"))}
    if not isinstance(state, dict) or set(state) != wanted:
        raise couch.Refused(f"--adapter {adapter}: {weights.name} does not fit {spec['base_model']} with the projections it names.")
    try:
        model.load_state_dict(state, strict=False)
    except RuntimeError:
        raise couch.Refused(f"--adapter {adapter}: {weights.name} does not fit {spec['base_model']} at rank {spec['rank']}.") from None
    model.eval()
    return model, tokeniser


def token_bits(model, ids, context, device):
    if not ids:
        return 0.0
    bits = math.log2(model.config.vocab_size)
    n = len(ids)
    if n == 1:
        return bits
    length = min(context, n - 1)
    tokens = torch.tensor(ids, dtype=torch.long, device=device)
    offsets = torch.arange(length, device=device)
    nats = torch.zeros((), dtype=torch.float64, device=device)
    with torch.no_grad():
        for start, first in couch.windows(n, length, max(1, context // 2)):
            index = start + offsets
            logits = model(tokens[index].unsqueeze(0)).logits[0].float()
            target = torch.log_softmax(logits, dim=-1).gather(-1, tokens[index + 1].unsqueeze(-1)).squeeze(-1)
            nats -= target[first:].sum(dtype=torch.float64)
    return bits + nats.item() / math.log(2)


def score(adapter, eval_data_path, held_out, models_dir, context, device):
    text = couch.held_out_of(couch.read_text(eval_data_path), held_out)
    if not text:
        raise couch.Refused(f"The text to score is empty: the last {held_out} of {eval_data_path} holds no characters. Raise --held-out, or give a longer text with --eval-data-path.")
    model, tokeniser = load(adapter, models_dir, device)
    ids = tokeniser(text, add_special_tokens=False).input_ids
    if tokeniser.unk_token_id is not None and tokeniser.unk_token_id in ids:
        raise couch.Refused(f"The base model's tokeniser has no token for some of {eval_data_path}'s characters, so it cannot be scored on all of it: score it on a text it can read whole.")
    total_bytes = len(text.encode("utf-8"))
    bits = token_bits(model, ids, max(1, min(context, model.config.max_position_embeddings)), device)
    return {"bits_per_byte": bits / total_bytes, "coverage": 1, "characters": len(text), "bytes": total_bytes, "tokens": len(ids)}


def main(argv=None):
    args = parser().parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        result = score(args.adapter, args.eval_data_path, args.held_out, args.models_dir, args.context, device)
    except couch.Refused as refused:
        print(refused, file=sys.stderr, flush=True)
        return 2
    bits_per_byte = round(result["bits_per_byte"], 5)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stored = {"adapter": args.adapter, "eval": args.eval_data_path, "held_out": args.held_out, "bits_per_byte": bits_per_byte, "coverage": result["coverage"], "characters": result["characters"], "bytes": result["bytes"], "tokens": result["tokens"]}
    (output_dir / "score.json").write_text(json.dumps(stored, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(couch.LINE + json.dumps({"step": 0, "bits_per_byte": bits_per_byte, "coverage": result["coverage"], "characters": result["characters"]}) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
