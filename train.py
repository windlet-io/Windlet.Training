import argparse
import dataclasses
import json
import math
import os
import shutil
from datetime import datetime
from pathlib import Path

import torch

from generate import generate
from model import GPT, ModelConfig, cross_entropy
from optimiser import AdamW, clip_gradients
from tokeniser import Tokeniser

DEFAULT_DATA_PATH = Path.home() / "training-data" / "text" / "shakespeare.txt"


def load_data(file_path=DEFAULT_DATA_PATH):
    file_content = file_path.read_text()
    tokeniser = Tokeniser(file_content)
    encoded_data = torch.tensor(tokeniser.encode(file_content), dtype=torch.long)
    training_data_length = int(0.9 * len(encoded_data))
    training_data = encoded_data[:training_data_length]
    validation_data = encoded_data[training_data_length:]
    return training_data, validation_data, tokeniser


def get_batch(data, block_size, batch_size, device):
    offsets = torch.randint(len(data) - block_size - 1, (batch_size,))
    inputs = []
    targets = []
    for offset in offsets:
        inputs.append(data[offset : offset + block_size])
        targets.append(data[offset + 1 : offset + 1 + block_size])
    x = torch.stack(inputs).to(device)
    y = torch.stack(targets).to(device)
    return x, y


def get_learning_rate(
    step,
    warm_up_steps=100,
    max_steps=5000,
    max_learning_rate=1e-3,
    min_learning_rate=1e-4,
) -> float:
    if step < warm_up_steps:  # warmup
        return max_learning_rate * (step + 1) / warm_up_steps
    if step >= max_steps:  # finished
        return min_learning_rate
    else:  # cosine decay
        progress = (step - warm_up_steps) / (max_steps - warm_up_steps)
        return (
            min_learning_rate
            + (max_learning_rate - min_learning_rate)
            * (1 + math.cos(math.pi * progress))
            / 2
        )


def estimate_loss(model, data, config, batch_size, device, n_batches=20):
    with torch.no_grad():
        model.eval()
        total_loss = 0.0
        for _ in range(n_batches):
            x, y = get_batch(data, config.block_size, batch_size, device)
            logits = model(x)
            loss = cross_entropy(logits, y)
            total_loss += loss.item()
        model.train()
        return total_loss / n_batches


def make_directory(output_dir):
    directory = Path(output_dir) / datetime.now().strftime("%Y%m%d-%H%M%S")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def log_losses(stats, path):
    file_name = "losses.json"
    file_path = Path(path) / file_name
    file_path.write_text(json.dumps(stats, indent=2))


def save_checkpoint(model, config, tokeniser, step, path):
    file_name = "checkpoint.pt"
    file_path = Path(path) / file_name
    obj = {
        "state": model.state_dict(),
        "config": dataclasses.asdict(config),
        "tokeniser": tokeniser.chars,
        "step": step,
    }
    torch.save(obj, file_path)


def save_last(directory, model, optimiser, config, tokeniser, *, next_step, evaluated, best_validation, best_step=None, since_best=0, patience=0):
    torch.save(
        {
            "state": model.state_dict(),
            "config": dataclasses.asdict(config),
            "tokeniser": tokeniser.chars,
            "next_step": next_step,
            "evaluated": evaluated,
            "best_validation": best_validation,
            "best_step": best_step,
            "since_best": since_best,
            "patience": patience,
            "weight_decay": optimiser.weight_decay,
            "optimiser": {"t": optimiser.t, "ms": optimiser.ms, "vs": optimiser.vs},
            "rng": {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
        },
        Path(directory) / "last.pt.tmp",
    )
    os.replace(Path(directory) / "last.pt.tmp", Path(directory) / "last.pt")


def find_last(resume):
    resume = Path(resume)
    found = [resume] if resume.is_file() else sorted(resume.rglob("last.pt"))
    if not found:
        raise SystemExit(f"--resume: no last.pt under {resume}, so there is no run to continue: name the output of a run this trainer wrote")
    return found[-1]


def resumed(resume, tokeniser, max_steps, device):
    path = find_last(resume)
    last = torch.load(path, map_location=device, weights_only=True)
    if last["tokeniser"] != tokeniser.chars:
        raise SystemExit("--resume: the text's characters differ from the run it continues: give it the text that run trained on")
    if max_steps <= last["next_step"]:
        raise SystemExit(f"--resume: the run stopped at step {last['next_step']}, so --max-steps, the total, must be more than {last['next_step']}")
    return path, last


def bounded(flag, kind, least, most):
    def parse(text):
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{flag} is a {'whole number' if kind is int else 'number'} from {least} to {most}, not {text}")
        if not least <= value <= most:
            raise argparse.ArgumentTypeError(f"{flag} is from {least} to {most}, not {text}")
        return value

    return parse


def train(
    max_steps=5000,
    batch_size=64,
    device="cuda",
    eval_interval=100,
    output_dir="./runs",
    config=None,
    input_data_path=DEFAULT_DATA_PATH,
    learning_rate=1e-3,
    warm_up_steps=100,
    resume=None,
    dropout=None,
    weight_decay=None,
    patience=None,
):
    """dropout, weight_decay and patience left out (None) are the run's own on a resume, and the model's 0.1, 0.01 and 0 (off) on a new run."""
    data_path = Path(input_data_path)
    training, validation, tokeniser = load_data(data_path)
    last = None
    if resume is not None:
        last_path, last = resumed(resume, tokeniser, max_steps, device)
        config = ModelConfig(**last["config"])
    elif config is None:
        config = ModelConfig(vocab_size=tokeniser.vocab_size)
    if dropout is not None:
        config = dataclasses.replace(config, dropout=dropout)
    if weight_decay is None and last is not None:
        weight_decay = last.get("weight_decay")
    if patience is None:
        patience = last.get("patience", 0) if last is not None else 0
    directory = make_directory(output_dir)
    max_norm = 1.0
    model = GPT(config).to(device)
    optimiser = AdamW(model.parameters()) if weight_decay is None else AdamW(model.parameters(), weight_decay=weight_decay)
    stats = []
    lowest_validation_average = float("inf")
    best_step = None
    since_best = 0
    first_step = 0
    skip_evaluation = False
    if last is not None:
        model.load_state_dict(last["state"])
        optimiser.t = last["optimiser"]["t"]
        for kept, saved in zip(optimiser.ms + optimiser.vs, last["optimiser"]["ms"] + last["optimiser"]["vs"]):
            kept.copy_(saved)
        first_step = last["next_step"]
        skip_evaluation = last["evaluated"]
        best = last_path.parent / "checkpoint.pt"
        if best.exists():
            shutil.copyfile(best, directory / "checkpoint.pt")
            lowest_validation_average = last["best_validation"]
            best_step = last["best_step"] if "best_step" in last else torch.load(best, map_location="cpu", weights_only=True)["step"]
            since_best = last.get("since_best", 0)
        torch.set_rng_state(last["rng"]["cpu"].cpu())
        if torch.cuda.is_available():
            states = last["rng"]["cuda"][: torch.cuda.device_count()]
            if states:
                torch.cuda.set_rng_state_all([state.cpu() for state in states])
    for step in range(first_step, max_steps):
        lr = get_learning_rate(
            step,
            warm_up_steps=warm_up_steps,
            max_steps=max_steps,
            max_learning_rate=learning_rate,
            min_learning_rate=learning_rate / 10,
        )
        if step % eval_interval == 0 and not (skip_evaluation and step == first_step):
            validation_average = estimate_loss(
                model, validation, config, batch_size, device
            )
            training_average = estimate_loss(
                model, training, config, batch_size, device
            )
            if validation_average < lowest_validation_average:
                lowest_validation_average = validation_average
                best_step = step
                since_best = 0
                save_checkpoint(model, config, tokeniser, step, directory)
            else:
                since_best += 1
            stats.append(
                {
                    "step": step,
                    "train": training_average,
                    "val": validation_average,
                    "lr": lr,
                }
            )
            print(
                f"Step {step}, training: {training_average:.3f} validation: {validation_average:.3f}"
            )
            print(f"\n--- step {step} sample ---")
            sample = generate(model, tokeniser, "\n", 200)
            print(sample)

            # Windlet log
            print("windlet-training/1 " + json.dumps({"step": step, "loss": float(training_average), "val_loss": float(validation_average), "lr": float(lr), "sample": sample}), flush=True)
            save_last(directory, model, optimiser, config, tokeniser, next_step=step, evaluated=True, best_validation=lowest_validation_average, best_step=best_step, since_best=since_best, patience=patience)
        if step % eval_interval == 0 and patience and since_best >= patience:
            if skip_evaluation and step == first_step:
                save_last(directory, model, optimiser, config, tokeniser, next_step=step, evaluated=True, best_validation=lowest_validation_average, best_step=best_step, since_best=since_best, patience=patience)
            print(
                f"Stopped early at step {step} of {max_steps}: the validation loss has not fallen below {lowest_validation_average:.3f}, "
                f"reached at step {best_step}, in {since_best} evaluations (patience {patience}). The checkpoint holds that step's weights; "
                "continue this run with a higher patience, or 0 to train to its last step.",
                flush=True,
            )
            log_losses(stats, directory)
            return model, tokeniser

        x, y = get_batch(training, config.block_size, batch_size, device)
        logits = model(x)
        loss = cross_entropy(logits, y)
        loss.backward()
        clip_gradients(model.parameters(), max_norm)
        optimiser.learning_rate = lr
        optimiser.step()
        optimiser.zero_grad()
    save_last(directory, model, optimiser, config, tokeniser, next_step=max_steps, evaluated=False, best_validation=lowest_validation_average, best_step=best_step, since_best=since_best, patience=patience)
    log_losses(stats, directory)
    return model, tokeniser


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-data-path", default=DEFAULT_DATA_PATH, type=str)
    parser.add_argument("--output-dir", default="./runs", type=str)
    parser.add_argument("--max-steps", default=5000, type=int)
    parser.add_argument("--learning-rate", default=1e-3, type=float)
    parser.add_argument("--warm-up-steps", default=100, type=int)
    parser.add_argument("--resume", default=None, type=str)
    parser.add_argument("--dropout", default=None, type=bounded("--dropout", float, 0.0, 0.5), help="share of activations dropped while training, 0 to 0.5; left out, 0.1, or the run's own on a resume")
    parser.add_argument("--weight-decay", default=None, type=bounded("--weight-decay", float, 0.0, 0.5), help="how hard weights are pulled toward zero at each step, 0 to 0.5; left out, 0.01, or the run's own on a resume")
    parser.add_argument("--patience", default=None, type=bounded("--patience", int, 0, 50), help="evaluations without a lower validation loss before the run ends itself, 0 for off; left out, 0, or the run's own on a resume")
    args = parser.parse_args()
    train(input_data_path=args.input_data_path, output_dir=args.output_dir, max_steps=args.max_steps, learning_rate=args.learning_rate, warm_up_steps=args.warm_up_steps, resume=args.resume,
          dropout=args.dropout, weight_decay=args.weight_decay, patience=args.patience)
