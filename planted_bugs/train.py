import argparse
import hashlib
import json
import os
import random
import re
import shutil
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from optimiser import AdamW, clip_gradients
from planted_bugs.lora import apply_lora, save_adapter_spec, save_lora_adapter
from train import bounded, get_learning_rate

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
IGNORE = -100
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj")

METRICS = "windlet-training/1 "
LAST = "adapter-last.pt"
TRAINER = "planted-bugs"
SYSTEM = (
    "You review code. One line of the function below may contain a small bug: an inverted or wrong comparison, "
    "a wrong logical operator, a flipped boolean, a dropped negation, a dropped null check or an off-by-one. "
    "Answer with `Line: N`, the number of the line with the bug, or `Line: none` when the function has no bug."
)
NUMBER = re.compile(r"\s*(\d+)")


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "val"]


def prompt_ids(row, tokeniser):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["code"]}]
    head = tokeniser.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return tokeniser(head + "Line:", add_special_tokens=False).input_ids


def answer_ids(row, tokeniser):
    text = f" {row['bug_line']}" if row["bug_line"] else " none"
    return tokeniser(text, add_special_tokens=False).input_ids + [tokeniser.eos_token_id]


def encode(row, tokeniser):
    prompt = prompt_ids(row, tokeniser)
    return prompt + answer_ids(row, tokeniser), len(prompt)


def make_batches(items, max_tokens, rng):
    batches = [[]]
    for item in sorted(items, key=lambda item: len(item[0])):
        if batches[-1] and (len(batches[-1]) + 1) * len(item[0]) > max_tokens:
            batches.append([])
        batches[-1].append(item)
    rng.shuffle(batches)
    return batches


def left_padded(sequences, pad_id, device):
    width = max(len(s) for s in sequences)
    ids = torch.tensor([[pad_id] * (width - len(s)) + s for s in sequences], device=device)
    mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in sequences], device=device)
    return ids, mask


def answer_logits(model, batch, pad_id):
    ids, mask = left_padded([ids for ids, _ in batch], pad_id, model.device)
    labels = torch.full_like(ids, IGNORE)
    width = ids.shape[1]
    for k, (sequence, prompt_length) in enumerate(batch):
        start = width - len(sequence) + prompt_length
        labels[k, start:] = ids[k, start:]
    hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
    targets = labels[:, 1:]
    keep = targets != IGNORE
    return model.lm_head(hidden[keep]).float(), targets[keep], keep


def auc(scores, labels):
    positives = [s for s, l in zip(scores, labels) if l]
    negatives = [s for s, l in zip(scores, labels) if not l]
    return sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives) / (len(positives) * len(negatives))


@torch.no_grad()
def answers(model, tokeniser, rows, pad_id, max_tokens):
    said = {}
    for batch in make_batches([(prompt_ids(r, tokeniser), i) for i, r in enumerate(rows)], max_tokens, random.Random(0)):
        ids, mask = left_padded([ids for ids, _ in batch], pad_id, model.device)
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=6, do_sample=False, pad_token_id=pad_id)
        for k, (_, i) in enumerate(batch):
            said[i] = tokeniser.decode(out[k, ids.shape[1] :], skip_special_tokens=True).strip()
    return [said[i] for i in range(len(rows))]


def named_line(answer):
    match = NUMBER.match(answer)
    return int(match.group(1)) if match else None


@torch.no_grad()
def evaluate(model, tokeniser, val, pad_id, none_id, max_tokens):
    model.eval()
    model.config.use_cache = True
    loss_sum = tokens = 0
    p_bug = {}
    for batch in make_batches([(*encode(r, tokeniser), i) for i, r in enumerate(val)], max_tokens, random.Random(0)):
        logits, targets, keep = answer_logits(model, [(ids, length) for ids, length, _ in batch], pad_id)
        loss_sum += F.cross_entropy(logits, targets, reduction="sum").item()
        tokens += len(targets)
        rows_of = keep.sum(dim=1).cumsum(0) - keep.sum(dim=1)
        probabilities = F.softmax(logits[rows_of], dim=-1)[:, none_id]
        for k, (_, _, i) in enumerate(batch):
            p_bug[i] = 1.0 - probabilities[k].item()
    said = answers(model, tokeniser, val, pad_id, max_tokens)
    model.config.use_cache = False
    model.train()
    planted = [i for i, r in enumerate(val) if r["bug_line"]]
    clean = [i for i, r in enumerate(val) if not r["bug_line"]]
    pairs = defaultdict(dict)
    for i, r in enumerate(val):
        pairs[r["pair"]]["planted" if r["bug_line"] else "clean"] = p_bug[i]
    return {
        "val_loss": loss_sum / tokens,
        "val_found": sum(named_line(said[i]) == val[i]["bug_line"] for i in planted) / len(planted),
        "val_false_alarm": sum(named_line(said[i]) is not None for i in clean) / len(clean),
        "val_pair_ranked": sum((p["planted"] > p["clean"]) + 0.5 * (p["planted"] == p["clean"]) for p in pairs.values()) / len(pairs),
        "val_auc": auc([p_bug[i] for i in range(len(val))], [bool(r["bug_line"]) for r in val]),
    }, said


def pick_samples(val, count):
    by_repo = defaultdict(list)
    for r in val:
        if r["bug_line"]:
            by_repo[r["repo"]].append(r)
    chosen, mutations = [], set()
    while len(chosen) < count and any(by_repo.values()):
        for rows in by_repo.values():
            fresh = next((r for r in rows if r["mutation"] not in mutations), rows[0] if rows else None)
            if fresh is None or len(chosen) >= count:
                continue
            rows.remove(fresh)
            chosen.append(fresh["pair"])
            mutations.add(fresh["mutation"])
    return [i for i, r in enumerate(val) if r["pair"] in chosen]


def metrics(step, values):
    print(METRICS + json.dumps({"step": step, **{k: round(v, 5) for k, v in values.items()}}), flush=True)


def data_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trainable_names(model):
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]


@dataclass
class Progress:
    best: float
    best_step: int
    since_best: int = 0
    before: list = field(default_factory=list)
    epoch_state: tuple | None = None
    batch: int = 0
    loss_sum: float = 0.0
    tokens: int = 0
    stopped: bool = False


def save_last(output, model, optimiser, progress, *, rank, data, next_step, result, said, patience):
    names = trainable_names(model)
    parameters = dict(model.named_parameters())
    torch.save(
        {
            "trainer": TRAINER,
            "rank": rank,
            "data": data,
            "adapter": {name: parameters[name].detach() for name in names},
            "optimiser": {"t": optimiser.t, "ms": dict(zip(names, optimiser.ms)), "vs": dict(zip(names, optimiser.vs))},
            "next_step": next_step,
            "result": result,
            "said": said,
            "patience": patience,
            "progress": asdict(progress),
            "rng": {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
        },
        Path(output) / f"{LAST}.tmp",
    )
    os.replace(Path(output) / f"{LAST}.tmp", Path(output) / LAST)


def find_last(resume):
    resume = Path(resume)
    found = [resume] if resume.is_file() else sorted(resume.rglob(LAST))
    if not found:
        raise SystemExit(f"--resume: no {LAST} under {resume}, so there is no planted-bugs run to continue: name the output of a run this trainer wrote")
    return found[-1]


def resumed(resume, *, steps):
    path = find_last(resume)
    last = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(last, dict) or last.get("trainer") != TRAINER:
        raise SystemExit(f"--resume: {path} is not a planted-bugs run's: name the output of a run this trainer wrote")
    if steps <= last["next_step"]:
        raise SystemExit(f"--resume: the run stopped at step {last['next_step']}, so --steps, the total, must be more than {last['next_step']}")
    return path, last


def rank_of(given, last):
    if last is None:
        return given or 16
    if given is not None and given != last["rank"]:
        print(f"--rank {given} is for a new run: this run continues the adapter at its own rank, {last['rank']}", flush=True)
    return last["rank"]


def restore_adapter(model, adapter):
    names = trainable_names(model)
    if set(names) != set(adapter):
        raise SystemExit("--resume: the run's adapter does not fit this model: continue it on the model it was trained on")
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name in names:
            parameters[name].copy_(adapter[name])


def restore_state(model, optimiser, last):
    optimiser.t = last["optimiser"]["t"]
    for name, m, v in zip(trainable_names(model), optimiser.ms, optimiser.vs):
        m.copy_(last["optimiser"]["ms"][name])
        v.copy_(last["optimiser"]["vs"][name])
    torch.set_rng_state(last["rng"]["cpu"].cpu())
    if torch.cuda.is_available():
        states = last["rng"]["cuda"][: torch.cuda.device_count()]
        if states:
            torch.cuda.set_rng_state_all([state.cpu() for state in states])


def best_adapter(last, carried):
    if carried is not None and carried.exists():
        return torch.load(carried, map_location="cpu", weights_only=True)
    print(f"--resume: the run left no adapter.pt beside its {LAST}, so this run continues the adapter of its last evaluation", flush=True)
    return last["adapter"]


def fit(model, trainable, encoded, val, evaluator, args, output, *, rank, data, pad_id, last=None, carried=None):
    """Trains the adapter to args.steps from a new run or from a run's last state. On the same data it carries on as one uninterrupted run would; on other data it takes the run's best adapter with a new optimiser, and counts its best and patience from an evaluation on that data."""
    patience = args.patience if args.patience is not None else (last["patience"] if last is not None else 0)
    optimiser = AdamW(trainable, weight_decay=0.0)
    eval_interval = args.eval_interval or max(10, args.steps // 10)
    samples = pick_samples(val, args.samples)
    rng = random.Random(args.seed)
    step = first_step = last["next_step"] if last is not None else 0
    if last is not None and last["data"] == data:
        restore_adapter(model, last["adapter"])
        restore_state(model, optimiser, last)
        progress = Progress(**last["progress"])
        progress.stopped = progress.stopped and patience == last["patience"]
        result, said = last["result"], last["said"]
        if carried is not None and carried.exists() and carried.resolve() != (Path(output) / "adapter.pt").resolve():
            shutil.copyfile(carried, Path(output) / "adapter.pt")
        save_last(output, model, optimiser, progress, rank=rank, data=data, next_step=step, result=result, said=said, patience=patience)
    else:
        if last is not None:
            restore_adapter(model, best_adapter(last, carried))
        result, said = evaluator(model)
        metrics(step, result)
        progress = Progress(best=result["val_loss"], best_step=step, before=said, epoch_state=rng.getstate())
        save_lora_adapter(model, output)
        save_last(output, model, optimiser, progress, rank=rank, data=data, next_step=step, result=result, said=said, patience=patience)
    stopped = progress.stopped
    model.train()
    while step < args.steps and not stopped:
        rng.setstate(progress.epoch_state)
        batches = make_batches(encoded, args.max_tokens, rng)
        for index in range(progress.batch, len(batches)):
            lr = get_learning_rate(step, warm_up_steps=min(20, args.steps // 5 + 1), max_steps=args.steps, max_learning_rate=args.lr, min_learning_rate=args.lr / 10)
            logits, targets, _ = answer_logits(model, batches[index], pad_id)
            loss = F.cross_entropy(logits, targets, reduction="sum")
            (loss / len(targets)).backward()
            clip_gradients(trainable, 1.0)
            optimiser.learning_rate = lr
            optimiser.step()
            optimiser.zero_grad()
            step += 1
            progress.loss_sum += loss.item()
            progress.tokens += len(targets)
            if step % 10 == 0 or step == args.steps:
                metrics(step, {"loss": progress.loss_sum / progress.tokens, "lr": lr})
                progress.loss_sum, progress.tokens = 0.0, 0
            if step % eval_interval == 0 or step == args.steps:
                result, said = evaluator(model)
                metrics(step, result)
                if result["val_loss"] < progress.best:
                    progress.best, progress.best_step, progress.since_best = result["val_loss"], step, 0
                    save_lora_adapter(model, output)
                else:
                    progress.since_best += 1
                progress.batch = index + 1
                progress.stopped = stopped = bool(patience) and progress.since_best >= patience and step < args.steps
                save_last(output, model, optimiser, progress, rank=rank, data=data, next_step=step, result=result, said=said, patience=patience)
            if stopped or step >= args.steps:
                break
        progress.epoch_state, progress.batch = rng.getstate(), 0
    if stopped:
        print(
            f"Stopped early at step {step} of {args.steps}: the validation loss has not fallen below {progress.best:.4f}, reached at step {progress.best_step}, "
            f"in {progress.since_best} evaluations (patience {patience}). adapter.pt holds that step's adapter; continue this run with a higher patience, or 0 to train to its last step.",
            flush=True,
        )
    before = {i: progress.before[i] for i in samples}
    return {"step": step, "first_step": first_step, "best_step": progress.best_step, "stopped_early": stopped, "result": result, "said": said, "before": before, "samples": samples}


def train(args):
    started = time.time()
    last_path, last = resumed(args.resume, steps=args.steps) if args.resume else (None, None)
    rank = rank_of(args.rank, last)
    torch.manual_seed(args.seed)
    tokeniser = AutoTokenizer.from_pretrained(args.model)
    pad_id = tokeniser.pad_token_id if tokeniser.pad_token_id is not None else tokeniser.eos_token_id
    none_id = tokeniser(" none", add_special_tokens=False).input_ids[0]
    train_rows, val = load(args.input_data_path)
    encoded = [encode(r, tokeniser) for r in train_rows]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    trainable = apply_lora(model, rank, 2 * rank, PROJECTIONS)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    continuing = f"; continuing the run that stopped at step {last['next_step']}" if last is not None else ""
    print(f"{len(train_rows)} training and {len(val)} validation functions from {len({r['repo'] for r in train_rows + val})} repositories, loaded in {time.time() - started:.0f} s{continuing}", flush=True)

    done = fit(model, trainable, encoded, val, lambda m: evaluate(m, tokeniser, val, pad_id, none_id, args.max_tokens), args, output,
               rank=rank, data=data_digest(args.input_data_path), pad_id=pad_id, last=last, carried=last_path.parent / "adapter.pt" if last_path is not None else None)

    said, before = done["said"], done["before"]
    rows = [{"repo": val[i]["repo"], "path": val[i]["path"], "licence": val[i]["licence"], "code": val[i]["code"], "bug_line": val[i]["bug_line"], "mutation": val[i]["mutation"], "before": before[i], "after": said[i]} for i in done["samples"]]
    (output / "samples.json").write_text(json.dumps(rows, indent=2))
    save_adapter_spec(output, base_model=os.environ.get("BASE_MODEL", args.model), rank=rank, alpha=2 * rank, projections=PROJECTIONS, system=SYSTEM)
    (output / "result.json").write_text(json.dumps({"model": args.model, "steps": done["step"], "first_step": done["first_step"], "best_step": done["best_step"], "stopped_early": done["stopped_early"], "lr": args.lr, "rank": rank, "seconds": round(time.time() - started), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1), **done["result"]}, indent=2))
    for row in rows:
        truth = row["bug_line"] or "none"
        print(f"\n{row['repo']} {row['path']} ({row['mutation'] or 'no bug'}): answer {truth}, before {row['before']!r}, after {row['after']!r}")
    print(f"\n{done['step'] - done['first_step']} steps in {time.time() - started:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-data-path", default=str(Path(__file__).parent / "data" / "planted-bugs.jsonl"))
    parser.add_argument("--output-dir", default="./runs/planted-bugs")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--steps", type=bounded("--steps", int, 1, 5000), default=50, help="the run's total steps, counted from the start of a run it continues")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=bounded("--rank", int, 1, 64), default=None, help="the adapter's rank for a new run, 1 to 64, 16 when left out; a resume keeps the run's own and says so when given another")
    parser.add_argument("--max-tokens", type=int, default=24576)
    parser.add_argument("--eval-interval", type=bounded("--eval-interval", int, 0, 5000), default=0, help="steps between evaluations; 0, a tenth of the run and at least 10")
    parser.add_argument("--patience", type=bounded("--patience", int, 0, 50), default=None, help="evaluations without a lower validation loss before the run ends itself, 0 for off; left out, 0, or the run's own on a resume")
    parser.add_argument("--resume", default=None, help=f"a run's output, or a folder above it, whose newest {LAST} it continues")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    return parser


if __name__ == "__main__":
    train(parser().parse_args())
