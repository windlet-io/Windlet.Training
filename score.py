"""Scores a couch checkpoint on a text: bits per byte over a full pass of the share of it held out.

The scored text is the last --held-out share of the file by characters, cut where couch cuts its validation data
(int((1 - share) * characters)), so 0.1 scores what couch held out of the same text. The file is read as couch reads
it, UTF-8 with its line endings made "\\n".

Every character is charged bits, and bits_per_byte is their sum over the UTF-8 bytes of the scored text:
- A character the model knows is charged -log2 of the probability the model gives it after the known characters
  before it, at most block_size of them. The first known character has nothing before it and the model has no
  start-of-text token, so it is charged log2(vocabulary), a uniform guess.
- A character the model never learned is charged 8 bits per UTF-8 byte of it and left out of the context, so the
  characters after it are predicted from the known ones around it.

The pass is a full one, nothing sampled: windows of block_size known characters, each starting half a block after
the one before (the last one ends at the text's end), and each counts only the characters no earlier window counted.
The first window predicts its characters from 1 to block_size characters before them; every later character is
predicted from at least block_size - block_size // 2 + 1 characters before it, three quarters of a block on average.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch

from generate import load_model

LINE = "windlet-training/1 "
WINDOWS_PER_BATCH = 64


class Refused(Exception):
    pass


def share(text):
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"--held-out is a number above 0 and at most 1, the share at the file's end to score, not {text}")
    return value


def parser():
    parser = argparse.ArgumentParser(description="Scores a couch checkpoint on a text: bits per byte over a full pass of the share it holds out")
    parser.add_argument("--model", required=True, help="the checkpoint.pt to score")
    parser.add_argument("--eval-data-path", required=True, help="the UTF-8 text to score it on")
    parser.add_argument("--held-out", default=1.0, type=share, help="the share at the file's end to score, above 0 and at most 1; left out, 1, the whole file (couch holds out its last 0.1)")
    parser.add_argument("--output-dir", default="/output", help="where score.json is written")
    return parser


def held_out_of(text, held_out):
    return text[int((1 - held_out) * len(text)):]


def load(path, device):
    if not Path(path).is_file():
        raise Refused(f"--model names no file: there is nothing at {path}. Give the path of a checkpoint.pt under /input.")
    try:
        return load_model(path, device)
    except torch.OutOfMemoryError:
        raise
    except Exception:
        raise Refused(f"--model {path} is not a model this scorer can read: it scores couch checkpoints (checkpoint.pt); a fine-tuned adapter (adapter.json) is scored by adapter-score.") from None


def read_text(path):
    try:
        with open(path, encoding="utf-8") as file:
            return file.read()
    except FileNotFoundError:
        raise Refused(f"--eval-data-path names no file: there is nothing at {path}. Give the path of a text under /input.") from None
    except UnicodeDecodeError:
        raise Refused(f"--eval-data-path {path} is not UTF-8 text, which is what the scorer reads: save it as UTF-8 and score again.") from None


def windows(n, length, stride):
    """(start, first) of each window of `length` inputs over n tokens: it predicts tokens start+1 .. start+length and counts those from offset `first` on."""
    spans = []
    covered = 0
    start = 0
    while covered < n - 1:
        start = min(start, n - 1 - length)
        spans.append((start, covered - start))
        covered = start + length
        start += stride
    return spans


def known_bits(model, ids, vocab_size, device):
    if not ids:
        return 0.0
    bits = math.log2(vocab_size)
    n = len(ids)
    if n == 1:
        return bits
    block_size = model.config.block_size
    length = min(block_size, n - 1)
    spans = windows(n, length, max(1, block_size // 2))
    tokens = torch.tensor(ids, dtype=torch.long, device=device)
    offsets = torch.arange(length, device=device)
    nats = torch.zeros((), dtype=torch.float64, device=device)
    with torch.no_grad():
        for i in range(0, len(spans), WINDOWS_PER_BATCH):
            batch = spans[i : i + WINDOWS_PER_BATCH]
            starts = torch.tensor([start for start, _ in batch], device=device)
            firsts = torch.tensor([first for _, first in batch], device=device)
            index = starts[:, None] + offsets
            log_probabilities = torch.log_softmax(model(tokens[index]).float(), dim=-1)
            target = log_probabilities.gather(-1, tokens[index + 1].unsqueeze(-1)).squeeze(-1)
            counted = offsets[None, :] >= firsts[:, None]
            nats -= torch.where(counted, target, torch.zeros_like(target)).sum(dtype=torch.float64)
    return bits + nats.item() / math.log(2)


def score(model_path, eval_data_path, held_out, device):
    text = held_out_of(read_text(eval_data_path), held_out)
    if not text:
        raise Refused(f"The text to score is empty: the last {held_out} of {eval_data_path} holds no characters. Raise --held-out, or give a longer text with --eval-data-path.")
    model, tokeniser, _ = load(model_path, device)
    known = tokeniser.char_to_id_map
    ids = [known[c] for c in text if c in known]
    unknown_bits = sum(8 * len(c.encode("utf-8")) for c in text if c not in known)
    total_bytes = len(text.encode("utf-8"))
    bits = known_bits(model, ids, tokeniser.vocab_size, device) + unknown_bits
    return {"bits_per_byte": bits / total_bytes, "coverage": len(ids) * 100000 // len(text) / 100000, "characters": len(text), "bytes": total_bytes}


def main(argv=None):
    args = parser().parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        result = score(args.model, args.eval_data_path, args.held_out, device)
    except Refused as refused:
        print(refused, file=sys.stderr, flush=True)
        return 2
    bits_per_byte = round(result["bits_per_byte"], 5)
    coverage = result["coverage"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stored = {"model": args.model, "eval": args.eval_data_path, "held_out": args.held_out, "bits_per_byte": bits_per_byte, "coverage": coverage, "characters": result["characters"], "bytes": result["bytes"]}
    (output_dir / "score.json").write_text(json.dumps(stored, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(LINE + json.dumps({"step": 0, "bits_per_byte": bits_per_byte, "coverage": coverage, "characters": result["characters"]}) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
