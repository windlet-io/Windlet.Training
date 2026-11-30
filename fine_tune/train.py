import argparse
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from optimiser import AdamW, clip_gradients
from planted_bugs.lora import apply_lora, save_adapter_spec, save_lora_adapter
from train import bounded, get_learning_rate

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
IGNORE = -100
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ROLES = ("system", "user", "assistant")
METRICS = "windlet-training/1 "


class Refused(SystemExit):
    pass


def read_examples(path, val_share=0.0, seed=0):
    """Reads a JSON Lines file of examples, each a chat {"messages": [{"role", "content"}, ...]} or a pair {"prompt", "completion"}, with an optional "split" of train or val, and refuses one that is not, naming its line. Examples with no split are shared out: val_share of them, picked by the seed, to val, the rest to train."""
    train, val, unsplit = [], [], []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").split("\n"), start=1):
        line = line.removesuffix("\r")
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise Refused(f"line {number} is not JSON: {error.msg}")
        fault = example_fault(row)
        if fault:
            raise Refused(f"line {number} {fault}")
        example = {"line": number, "messages": messages_of(row)}
        {"train": train, "val": val, None: unsplit}[row.get("split")].append(example)
    held = set(random.Random(seed).sample(range(len(unsplit)), round(len(unsplit) * val_share)))
    for k, example in enumerate(unsplit):
        (val if k in held else train).append(example)
    val.sort(key=lambda e: e["line"])
    train.sort(key=lambda e: e["line"])
    if not train:
        raise Refused("no example is left to train on: give it examples with split train, or with no split and a Validation share below 0.5")
    if not val:
        raise Refused('no example is kept back to score on: mark some "split": "val", or leave split out and set a Validation share, so the run can show whether it learned the task or only its examples')
    return train, val


def shared_system(rows):
    """The system message every training example starts with, when they all start with the same one, so a server answers with it as the run learned; else None."""
    first = {r["messages"][0]["content"] if r["messages"][0]["role"] == "system" else None for r in rows}
    return first.pop() if len(first) == 1 else None


def messages_of(row):
    if "messages" in row:
        return row["messages"]
    return [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["completion"]}]


def example_fault(row):
    if not isinstance(row, dict):
        return "is not an object with messages, or with prompt and completion"
    if row.get("split") not in ("train", "val", None):
        return 'has a split that is not train or val: say "split": "train" or "split": "val", or leave it out'
    if "messages" not in row and ("prompt" in row or "completion" in row):
        if not isinstance(row.get("prompt"), str) or not isinstance(row.get("completion"), str):
            return "has a prompt or completion that is not text: a pair gives both, each as text"
        return "ends with an empty completion" if not row["completion"].strip() else None
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return "has no messages list of at least a user message and the assistant's answer, nor a prompt and completion"
    for k, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in ROLES or not isinstance(message.get("content"), str):
            return f"has a message {k + 1} that is not {{\"role\": system, user or assistant, \"content\": text}}"
        if message["role"] == "system" and k > 0:
            return f"has a system message at {k + 1}: only the first message may be the system's"
    turns = [m["role"] for m in messages if m["role"] != "system"]
    if turns[0] != "user":
        return "does not start with the person's message: after an optional system message, the user speaks first"
    if any(a == b for a, b in zip(turns, turns[1:])):
        return "has two messages of the same role in a row: the user and the assistant take turns"
    if messages[-1]["role"] != "assistant":
        return "does not end with the assistant's answer, the message it learns to write"
    if not messages[-1]["content"].strip():
        return "ends with an empty answer"
    return None


def render(tokeniser, messages, prompt=False):
    return tokeniser.apply_chat_template(messages, add_generation_prompt=prompt, tokenize=False)


def encode(messages, tokeniser):
    """The conversation's token ids and, for each, whether the loss counts it: the tokens of every assistant message and of the end of its turn, nothing the person or the system wrote."""
    text = render(tokeniser, messages)
    spans = []
    for k, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        start = render(tokeniser, messages[:k], prompt=True)
        end = render(tokeniser, messages[: k + 1])
        if not text.startswith(start) or not text.startswith(end):
            raise Refused("the model's chat template does not write this conversation turn by turn, so its answers cannot be told from its prompts")
        spans.append((len(start), len(end)))
    encoded = tokeniser(text, add_special_tokens=False, return_offsets_mapping=True)
    counted = [any(a < e and b > s for s, e in spans) for a, b in encoded.offset_mapping]
    return encoded.input_ids, counted


def prompt_ids(messages, tokeniser):
    return tokeniser(render(tokeniser, messages[:-1], prompt=True), add_special_tokens=False).input_ids


def encoded_examples(rows, tokeniser, max_length):
    kept, long = [], []
    for row in rows:
        ids, counted = encode(row["messages"], tokeniser)
        if len(ids) > max_length:
            long.append(row["line"])
        elif any(counted):
            kept.append((ids, counted))
    return kept, long


def make_batches(items, max_tokens, rng):
    batches = [[]]
    for item in sorted(items, key=lambda item: len(item[0])):
        if batches[-1] and (len(batches[-1]) + 1) * len(item[0]) > max_tokens:
            batches.append([])
        batches[-1].append(item)
    rng.shuffle(batches)
    return batches


def counted_logits(model, batch, pad_id):
    width = max(len(ids) for ids, _ in batch)
    ids = torch.tensor([ids + [pad_id] * (width - len(ids)) for ids, _ in batch], device=model.device)
    mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in batch], device=model.device)
    labels = torch.tensor([[i if c else IGNORE for i, c in zip(ids, counted)] + [IGNORE] * (width - len(ids)) for ids, counted in batch], device=model.device)
    hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
    targets = labels[:, 1:]
    keep = targets != IGNORE
    return model.lm_head(hidden[keep]).float(), targets[keep]


@torch.no_grad()
def answer(model, tokeniser, rows, pad_id, max_tokens, max_new_tokens):
    said = {}
    prompts = [(prompt_ids(r["messages"], tokeniser), i) for i, r in enumerate(rows)]
    for batch in make_batches(prompts, max_tokens, random.Random(0)):
        width = max(len(ids) for ids, _ in batch)
        ids = torch.tensor([[pad_id] * (width - len(p)) + p for p, _ in batch], device=model.device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p, _ in batch], device=model.device)
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.0, pad_token_id=pad_id)
        for k, (_, i) in enumerate(batch):
            said[i] = tokeniser.decode(out[k, width:], skip_special_tokens=True).strip()
    return [said[i] for i in range(len(rows))]


def exact(said, rows):
    return sum(s == r["messages"][-1]["content"].strip() for s, r in zip(said, rows)) / len(rows) if rows else 0.0


@torch.no_grad()
def evaluate(model, tokeniser, val_items, answered, pad_id, max_tokens, max_new_tokens):
    model.eval()
    model.config.use_cache = True
    loss_sum = tokens = 0
    for batch in make_batches(val_items, max_tokens, random.Random(0)):
        logits, targets = counted_logits(model, batch, pad_id)
        loss_sum += F.cross_entropy(logits, targets, reduction="sum").item()
        tokens += len(targets)
    said = answer(model, tokeniser, answered, pad_id, max_tokens, max_new_tokens) if answered else []
    model.config.use_cache = False
    model.train()
    result = {"val_loss": loss_sum / tokens}
    if answered:
        result["val_exact"] = exact(said, answered)
    return result, said


def metrics(step, values):
    print(METRICS + json.dumps({"step": step, **{k: round(v, 5) for k, v in values.items()}}), flush=True)


@dataclass
class Fitted:
    step: int
    best: float
    best_step: int
    stopped_early: bool
    result: dict
    before: list
    said: list


def fit(model, trainable, encoded, evaluator, args, output, *, pad_id):
    """Trains the adapter for args.steps, scoring it before its first step and every evaluation interval, keeping adapter.pt at its lowest validation loss, and ending itself once Patience evaluations pass without a lower one."""
    optimiser = AdamW(trainable, weight_decay=0.0)
    eval_interval = args.eval_interval or max(10, args.steps // 10)
    rng = random.Random(args.seed)
    result, before = evaluator(model)
    metrics(0, result)
    best, best_step, since_best, said = result["val_loss"], 0, 0, before
    save_lora_adapter(model, output)
    step, loss_sum, tokens, stopped = 0, 0.0, 0, False
    while step < args.steps and not stopped:
        for batch in make_batches(encoded, args.max_tokens, rng):
            lr = get_learning_rate(step, warm_up_steps=min(20, args.steps // 5 + 1), max_steps=args.steps, max_learning_rate=args.lr, min_learning_rate=args.lr / 10)
            logits, targets = counted_logits(model, batch, pad_id)
            loss = F.cross_entropy(logits, targets, reduction="sum")
            (loss / len(targets)).backward()
            clip_gradients(trainable, 1.0)
            optimiser.learning_rate = lr
            optimiser.step()
            optimiser.zero_grad()
            step += 1
            loss_sum += loss.item()
            tokens += len(targets)
            if step % 10 == 0 or step == args.steps:
                metrics(step, {"loss": loss_sum / tokens, "lr": lr})
                loss_sum, tokens = 0.0, 0
            if step % eval_interval == 0 or step == args.steps:
                result, said = evaluator(model)
                metrics(step, result)
                if result["val_loss"] < best:
                    best, best_step, since_best = result["val_loss"], step, 0
                    save_lora_adapter(model, output)
                else:
                    since_best += 1
                stopped = bool(args.patience) and since_best >= args.patience and step < args.steps
            if stopped or step >= args.steps:
                break
    if stopped:
        print(
            f"Stopped early at step {step} of {args.steps}: the validation loss has not fallen below {best:.4f}, reached at step {best_step}, "
            f"in {since_best} evaluations (patience {args.patience}). adapter.pt holds that step's adapter.",
            flush=True,
        )
    return Fitted(step, best, best_step, stopped, result, before, said)


def base_model(args):
    """The base model's folder and name: --model names one in --models-dir, whose models.json says where each came from, or is a folder or Hugging Face name itself."""
    if args.models_dir is None:
        return args.model, args.model
    known = json.loads((Path(args.models_dir) / "models.json").read_text())
    if args.model not in known:
        raise Refused(f"--model {args.model} is not one of this image's base models: {', '.join(known)}")
    return str(Path(args.models_dir) / args.model), f"{known[args.model]['name']}@{known[args.model]['revision']}"


def train(args):
    started = time.time()
    train_rows, val_rows = read_examples(args.input_data_path, args.val_share, args.seed)
    folder, model_name = base_model(args)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokeniser = AutoTokenizer.from_pretrained(folder)
    pad_id = tokeniser.pad_token_id if tokeniser.pad_token_id is not None else tokeniser.eos_token_id
    encoded, long_train = encoded_examples(train_rows, tokeniser, args.max_length)
    val_items, long_val = encoded_examples(val_rows, tokeniser, args.max_length)
    for name, lines in (("training", long_train), ("validation", long_val)):
        if lines:
            shown = ", ".join(map(str, lines[:10])) + (f" and {len(lines) - 10} more" if len(lines) > 10 else "")
            print(f"Left out {len(lines)} {name} examples longer than {args.max_length} tokens, Longest example: lines {shown}", flush=True)
    if not encoded or not val_items:
        raise Refused(f"no {'training' if not encoded else 'validation'} example is {args.max_length} tokens or shorter: shorten them or raise Longest example")
    kept_val = [r for r in val_rows if r["line"] not in set(long_val)]
    answered = kept_val[: args.eval_answers]
    longest_answer = max((len(tokeniser(r["messages"][-1]["content"], add_special_tokens=False).input_ids) for r in answered), default=0)
    max_new_tokens = min(longest_answer + 16, args.max_length)
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device)
    trainable = apply_lora(model, args.rank, 2 * args.rank, PROJECTIONS)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    print(f"{model_name}: {len(encoded)} training and {len(val_items)} validation examples, {len(answered)} of them answered at each evaluation, loaded in {time.time() - started:.0f} s", flush=True)

    done = fit(model, trainable, encoded, lambda m: evaluate(m, tokeniser, val_items, answered, pad_id, args.max_tokens, max_new_tokens), args, output, pad_id=pad_id)

    shown = range(min(args.samples, len(answered)))
    samples = [{"line": answered[i]["line"], "messages": answered[i]["messages"][:-1], "answer": answered[i]["messages"][-1]["content"], "before": done.before[i], "after": done.said[i]} for i in shown]
    (output / "samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
    peak = round(torch.cuda.max_memory_allocated() / 1e9, 1) if device == "cuda" else None
    save_adapter_spec(output, base_model=model_name, rank=args.rank, alpha=2 * args.rank, projections=PROJECTIONS, system=shared_system(train_rows))
    (output / "result.json").write_text(json.dumps({"model": model_name, "steps": done.step, "best_step": done.best_step, "best_val_loss": round(done.best, 5), "stopped_early": done.stopped_early, "lr": args.lr, "rank": args.rank, "seconds": round(time.time() - started), "peak_gb": peak, **done.result}, indent=2))
    for sample in samples:
        print(f"\nline {sample['line']}: answer {sample['answer']!r}\n  before {sample['before']!r}\n  after  {sample['after']!r}")
    print(f"\n{done.step} steps in {time.time() - started:.0f} s" + (f", peak {peak} GB" if peak is not None else ""), flush=True)


def parser():
    parser = argparse.ArgumentParser(description="LoRA fine-tune of a small open chat model on a JSON Lines file of your own chat examples")
    parser.add_argument("--input-data-path", required=True, help='a JSON Lines file, one example per line: {"messages": [{"role": "system" | "user" | "assistant", "content": "..."}, ...]} ending with the assistant\'s answer, or {"prompt": "...", "completion": "..."}; each may say "split": "train" | "val"')
    parser.add_argument("--output-dir", default="./runs/fine-tune")
    parser.add_argument("--model", default=MODEL, help="the base model: one of --models-dir's, or a folder or Hugging Face name when that is left out")
    parser.add_argument("--models-dir", default=None, help="a folder of base models, one folder each, beside a models.json of {folder: {name, revision}}")
    parser.add_argument("--val-share", type=bounded("--val-share", float, 0.0, 0.5), default=0.1, help="the share of the examples with no split kept back to score on, 0 to 0.5")
    parser.add_argument("--steps", type=bounded("--steps", int, 1, 5000), default=100, help="the run's total steps")
    parser.add_argument("--lr", type=bounded("--lr", float, 1e-6, 1e-2), default=2e-4)
    parser.add_argument("--rank", type=bounded("--rank", int, 1, 64), default=16, help="the adapter's rank")
    parser.add_argument("--max-tokens", type=bounded("--max-tokens", int, 256, 262144), default=16384, help="tokens in one batch, padding counted")
    parser.add_argument("--max-length", type=bounded("--max-length", int, 64, 16384), default=2048, help="the longest example kept, in tokens; longer ones are left out and named")
    parser.add_argument("--eval-interval", type=bounded("--eval-interval", int, 0, 5000), default=0, help="steps between evaluations; 0, a tenth of the run and at least 10")
    parser.add_argument("--eval-answers", type=bounded("--eval-answers", int, 0, 500), default=20, help="how many val examples it answers at each evaluation, scored as val_exact")
    parser.add_argument("--patience", type=bounded("--patience", int, 0, 50), default=0, help="evaluations without a lower validation loss before the run ends itself, 0 for off")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    return parser


if __name__ == "__main__":
    train(parser().parse_args())
