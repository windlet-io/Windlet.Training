import inspect
import json
import math
from functools import partial
from pathlib import Path

import pytest
import torch

from generate import load_model
from model import GPT, ModelConfig, cross_entropy
from tokeniser import Tokeniser
from optimiser import AdamW
from train import get_batch, get_learning_rate, load_data, save_checkpoint, train

WARM_UP_STEPS = 10
MAX_STEPS = 110
MAX_LEARNING_RATE = 1.0
MIN_LEARNING_RATE = 0.1


@pytest.fixture
def batch():
    training_data = torch.arange(1000)
    x, y = get_batch(training_data, ModelConfig.block_size, 64, "cpu")
    return x, y


@pytest.fixture
def x(batch):
    x, _ = batch
    return x


@pytest.fixture
def y(batch):
    _, y = batch
    return y


def test_get_batch_shape(x, y):
    assert x.shape == y.shape == (64, 256)


def test_get_batch_targets_are_next_token(x, y):
    assert torch.equal(y, x + 1)


def test_loss_decreases_with_gradient_descent():
    torch.manual_seed(0)
    training, _, tokeniser = load_data()
    config = ModelConfig(
        vocab_size=tokeniser.vocab_size,
        n_layer=2,
        n_head=2,
        n_embedding_dimension=64,
        block_size=64,
    )
    gpt = GPT(config)
    losses = []
    for _ in range(20):
        x, y = get_batch(training, config.block_size, 32, "cpu")
        logits = gpt(x)
        loss = cross_entropy(logits, y)
        loss.backward()
        with torch.no_grad():
            for p in gpt.parameters():
                assert p.grad is not None
                p -= 0.1 * p.grad
                p.grad = None
        losses.append(loss.item())

    assert losses[-1] < losses[0]
    assert losses[-1] < 3.6


learning_rate = partial(
    get_learning_rate,
    warm_up_steps=WARM_UP_STEPS,
    max_steps=MAX_STEPS,
    max_learning_rate=MAX_LEARNING_RATE,
    min_learning_rate=MIN_LEARNING_RATE,
)


def test_lr_starts_linear():
    assert learning_rate(0) == MAX_LEARNING_RATE / WARM_UP_STEPS


def test_lr_peaks_at_warm_up():
    assert learning_rate(WARM_UP_STEPS) == pytest.approx(MAX_LEARNING_RATE)


def test_lr_ends_at_min_lr():
    assert learning_rate(MAX_STEPS) == MIN_LEARNING_RATE
    assert learning_rate(MAX_STEPS + 10) == MIN_LEARNING_RATE


def test_decay_midpoint_is_average_of_max_and_min():
    midpoint = (WARM_UP_STEPS + MAX_STEPS) // 2
    assert learning_rate(midpoint) == pytest.approx(
        (MAX_LEARNING_RATE + MIN_LEARNING_RATE) / 2
    )


def test_lr_never_increases_after_warm_up():
    rates = [learning_rate(step) for step in range(WARM_UP_STEPS, MAX_STEPS + 10)]
    assert all(later <= earlier for earlier, later in zip(rates, rates[1:]))


def test_train_saves(tmp_path):
    torch.manual_seed(0)
    max_steps = 3
    config = ModelConfig(
        vocab_size=65,
        n_layer=2,
        n_head=2,
        n_embedding_dimension=64,
        block_size=64,
    )
    assert not any(tmp_path.iterdir())
    train(
        config=config,
        max_steps=max_steps,
        eval_interval=1,
        device="cpu",
        output_dir=tmp_path,
    )
    assert len(list(tmp_path.glob("*/losses.json"))) == 1
    assert len(list(tmp_path.glob("*/checkpoint.pt"))) == 1
    checkpoint = torch.load(list(tmp_path.glob("*/checkpoint.pt"))[0])
    assert checkpoint["step"] < max_steps


def test_train_follows_the_learning_rate_and_warm_up_it_is_given(tmp_path):
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=65,
        n_layer=2,
        n_head=2,
        n_embedding_dimension=64,
        block_size=64,
    )
    train(
        config=config,
        max_steps=6,
        eval_interval=1,
        device="cpu",
        output_dir=tmp_path,
        learning_rate=0.5,
        warm_up_steps=2,
    )
    losses = json.loads(next(tmp_path.glob("*/losses.json")).read_text())
    rates = [entry["lr"] for entry in losses]
    assert rates[0] == pytest.approx(0.25)
    assert rates[2] == pytest.approx(0.5)
    assert rates[-1] == pytest.approx(0.05 + 0.45 * (1 + math.cos(math.pi * 3 / 4)) / 2)


def test_train_keeps_its_learning_rate_by_default():
    assert inspect.signature(train).parameters["learning_rate"].default == 1e-3
    assert inspect.signature(train).parameters["warm_up_steps"].default == 100


def test_save_checkpoint_then_load_model_returns_input(tmp_path):
    config = ModelConfig(
        vocab_size=4, block_size=8, n_layer=1, n_head=1, n_embedding_dimension=8
    )
    model = GPT(config)
    tokeniser = Tokeniser("abc\n")
    save_checkpoint(model, config, tokeniser, 7, tmp_path)
    loaded_model, loaded_tokeniser, step = load_model(
        tmp_path / "checkpoint.pt", device="cpu"
    )
    assert step == 7
    assert loaded_tokeniser.chars == tokeniser.chars
    assert loaded_model.config == model.config
    loaded_dict = loaded_model.state_dict()
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, loaded_dict[name])


def small_config():
    return ModelConfig(vocab_size=65, n_layer=1, n_head=1, n_embedding_dimension=16, block_size=16)


def lines_of(captured):
    return [json.loads(line[len("windlet-training/1 "):]) for line in captured.splitlines() if line.startswith("windlet-training/1 ")]


def test_train_keeps_where_it_stopped_with_the_optimiser_beside_the_best_checkpoint(tmp_path):
    torch.manual_seed(0)
    train(config=small_config(), max_steps=3, eval_interval=1, device="cpu", output_dir=tmp_path)
    last = torch.load(next(tmp_path.glob("*/last.pt")), weights_only=True)
    assert last["next_step"] == 3
    assert last["optimiser"]["t"] == 3
    assert len(last["optimiser"]["ms"]) == len(last["optimiser"]["vs"]) == len(list(GPT(small_config()).parameters()))
    assert set(last) >= {"state", "config", "tokeniser", "best_validation", "rng"}
    assert next(tmp_path.glob("*/checkpoint.pt")).exists()


def test_a_run_resumed_from_its_last_evaluation_ends_with_the_weights_of_one_run(tmp_path, monkeypatch, capsys):
    import train as module

    torch.manual_seed(0)
    whole, _ = train(config=small_config(), max_steps=8, eval_interval=2, device="cpu", output_dir=tmp_path / "whole")
    capsys.readouterr()

    saved = module.save_last

    def stopped_at_four(*args, **kwargs):
        saved(*args, **kwargs)
        if kwargs["next_step"] == 4:
            raise SystemExit("deadline")

    monkeypatch.setattr(module, "save_last", stopped_at_four)
    torch.manual_seed(0)
    with pytest.raises(SystemExit, match="deadline"):
        train(config=small_config(), max_steps=8, eval_interval=2, device="cpu", output_dir=tmp_path / "first")
    first = lines_of(capsys.readouterr().out)
    monkeypatch.setattr(module, "save_last", saved)

    torch.manual_seed(123)
    resumed, _ = train(max_steps=8, eval_interval=2, device="cpu", output_dir=tmp_path / "second", resume=tmp_path / "first")
    second = lines_of(capsys.readouterr().out)

    assert [line["step"] for line in first] == [0, 2, 4]
    assert [line["step"] for line in second] == [6]
    for name, tensor in whole.state_dict().items():
        assert torch.equal(tensor, resumed.state_dict()[name]), name
    assert torch.load(next((tmp_path / "second").glob("*/last.pt")), weights_only=True)["optimiser"]["t"] == 8


def test_a_finished_run_continues_on_the_same_schedule_from_the_step_it_ended(tmp_path, capsys):
    torch.manual_seed(0)
    train(config=small_config(), max_steps=4, eval_interval=2, device="cpu", output_dir=tmp_path / "first", learning_rate=0.5, warm_up_steps=1)
    capsys.readouterr()
    train(max_steps=8, eval_interval=2, device="cpu", output_dir=tmp_path / "second", resume=tmp_path / "first", learning_rate=0.5, warm_up_steps=1)
    second = lines_of(capsys.readouterr().out)
    assert [line["step"] for line in second] == [4, 6]
    assert second[0]["lr"] == pytest.approx(get_learning_rate(4, warm_up_steps=1, max_steps=8, max_learning_rate=0.5, min_learning_rate=0.05))


def test_a_resumed_run_keeps_the_best_checkpoint_it_started_from_until_it_does_better(tmp_path):
    torch.manual_seed(0)
    train(config=small_config(), max_steps=4, eval_interval=1, device="cpu", output_dir=tmp_path / "first")
    best = torch.load(next((tmp_path / "first").glob("*/checkpoint.pt")), weights_only=True)
    last = torch.load(next((tmp_path / "first").glob("*/last.pt")), weights_only=True)
    last_path = next((tmp_path / "first").glob("*/last.pt"))
    torch.save({**last, "best_validation": -1.0}, last_path)
    train(max_steps=7, eval_interval=1, device="cpu", output_dir=tmp_path / "second", resume=tmp_path / "first")
    kept = torch.load(next((tmp_path / "second").glob("*/checkpoint.pt")), weights_only=True)
    assert kept["step"] == best["step"]
    assert last["best_validation"] < float("inf")


def test_a_resume_with_no_best_checkpoint_beside_it_writes_one_at_its_first_evaluation(tmp_path):
    torch.manual_seed(0)
    train(config=small_config(), max_steps=4, eval_interval=1, device="cpu", output_dir=tmp_path / "first")
    next((tmp_path / "first").glob("*/checkpoint.pt")).unlink()
    last_path = next((tmp_path / "first").glob("*/last.pt"))
    torch.save({**torch.load(last_path, weights_only=True), "best_validation": -1.0}, last_path)
    train(max_steps=5, eval_interval=1, device="cpu", output_dir=tmp_path / "second", resume=tmp_path / "first")
    assert torch.load(next((tmp_path / "second").glob("*/checkpoint.pt")), weights_only=True)["step"] == 4


def test_a_resume_from_a_read_only_output_can_replace_the_best_checkpoint_it_carried(tmp_path):
    torch.manual_seed(0)
    train(config=small_config(), max_steps=4, eval_interval=1, device="cpu", output_dir=tmp_path / "first")
    last_path = next((tmp_path / "first").glob("*/last.pt"))
    torch.save({**torch.load(last_path, weights_only=True), "best_validation": float("inf")}, last_path)
    next((tmp_path / "first").glob("*/checkpoint.pt")).chmod(0o444)
    train(max_steps=5, eval_interval=1, device="cpu", output_dir=tmp_path / "second", resume=tmp_path / "first")
    assert torch.load(next((tmp_path / "second").glob("*/checkpoint.pt")), weights_only=True)["step"] == 4


def test_a_write_cut_off_leaves_the_last_point_it_had(tmp_path, monkeypatch):
    import train as module

    torch.manual_seed(0)
    train(config=small_config(), max_steps=2, eval_interval=1, device="cpu", output_dir=tmp_path)
    last_path = next(tmp_path.glob("*/last.pt"))

    def cut_off(obj, path):
        Path(path).write_bytes(b"PK")
        raise SystemExit("deadline")

    monkeypatch.setattr(module.torch, "save", cut_off)
    model = GPT(small_config())
    with pytest.raises(SystemExit, match="deadline"):
        module.save_last(last_path.parent, model, AdamW(model.parameters()), small_config(), Tokeniser("ab"), next_step=9, evaluated=True, best_validation=1.0)
    monkeypatch.undo()
    assert torch.load(last_path, weights_only=True)["next_step"] == 2


def test_a_resume_on_a_node_with_fewer_gpus_restores_the_random_state_of_those_it_has(tmp_path, monkeypatch):
    import train as module

    torch.manual_seed(0)
    train(config=small_config(), max_steps=2, eval_interval=1, device="cpu", output_dir=tmp_path / "first")
    last_path = next((tmp_path / "first").glob("*/last.pt"))
    last = torch.load(last_path, weights_only=True)
    torch.save({**last, "rng": {**last["rng"], "cuda": [torch.get_rng_state(), torch.get_rng_state()]}}, last_path)
    restored = []
    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(module.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(module.torch.cuda, "get_rng_state_all", lambda: [])
    monkeypatch.setattr(module.torch.cuda, "set_rng_state_all", restored.extend)
    train(max_steps=3, eval_interval=1, device="cpu", output_dir=tmp_path / "second", resume=tmp_path / "first")
    assert len(restored) == 1


def test_a_resume_is_refused_in_plain_words_when_it_has_nothing_to_continue(tmp_path):
    with pytest.raises(SystemExit, match="no last.pt"):
        train(max_steps=8, device="cpu", output_dir=tmp_path / "out", resume=tmp_path)
    torch.manual_seed(0)
    train(config=small_config(), max_steps=2, eval_interval=1, device="cpu", output_dir=tmp_path / "first")
    with pytest.raises(SystemExit, match="max-steps"):
        train(max_steps=2, device="cpu", output_dir=tmp_path / "out", resume=tmp_path / "first")
    other = tmp_path / "other.txt"
    other.write_text("abcdefghij " * 100)
    with pytest.raises(SystemExit, match="characters"):
        train(max_steps=8, device="cpu", output_dir=tmp_path / "out", resume=tmp_path / "first", input_data_path=other)
