import dataclasses
import json
import math
import re

import pytest
import torch

from model import GPT, ModelConfig, cross_entropy
from score import LINE, main, parser, windows
from tokeniser import Tokeniser
from train import save_checkpoint


def checkpoint(tmp_path, chars, block_size=8, uniform=False, text=None):
    torch.manual_seed(0)
    tokeniser = Tokeniser(chars)
    config = ModelConfig(vocab_size=tokeniser.vocab_size, block_size=block_size, n_layer=1, n_head=1, n_embedding_dimension=16)
    model = GPT(config)
    if uniform:
        with torch.no_grad():
            model.token_embedding.weight.zero_()
    if text is not None:
        learn(model, tokeniser, text)
    save_checkpoint(model, config, tokeniser, 0, tmp_path)
    return tmp_path / "checkpoint.pt"


def learn(model, tokeniser, text):
    data = torch.tensor(tokeniser.encode(text))
    block_size = model.config.block_size
    x = torch.stack([data[i : i + block_size] for i in range(len(data) - block_size)])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in range(len(data) - block_size)])
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(150):
        loss = cross_entropy(model(x), y)
        loss.backward()
        optimiser.step()
        optimiser.zero_grad()
    model.eval()


def scored(tmp_path, capsys, model, text, *flags):
    data = tmp_path / "eval.txt"
    data.write_text(text, encoding="utf-8")
    assert main(["--model", str(model), "--eval-data-path", str(data), "--output-dir", str(tmp_path / "out"), *flags]) == 0
    out = capsys.readouterr().out
    stored = json.loads((tmp_path / "out" / "score.json").read_text(encoding="utf-8"))
    return out, stored


def test_a_model_scores_a_finite_positive_bits_per_byte_and_keeps_it_in_score_json(tmp_path, capsys):
    model = checkpoint(tmp_path, "abcdef \n")
    _, stored = scored(tmp_path, capsys, model, "abc def\n" * 20)
    assert math.isfinite(stored["bits_per_byte"]) and stored["bits_per_byte"] > 0
    assert stored["model"] == str(model) and stored["eval"] == str(tmp_path / "eval.txt") and stored["held_out"] == 1.0
    assert stored["characters"] == 160 and stored["bytes"] == 160 and stored["coverage"] == 1.0


def test_a_model_that_guesses_uniformly_scores_log2_of_its_vocabulary_per_character(tmp_path, capsys):
    chars = "abcé\n"
    text = "abcé\nbaé\n" * 9
    _, stored = scored(tmp_path, capsys, checkpoint(tmp_path, chars, uniform=True), text)
    characters, total_bytes = len(text), len(text.encode("utf-8"))
    assert total_bytes > characters
    assert stored["bits_per_byte"] == pytest.approx(math.log2(len(chars)) * characters / total_bytes, abs=1e-4)


def test_a_model_that_learned_the_text_scores_far_fewer_bits_than_a_uniform_guess(tmp_path, capsys):
    text = "abcd" * 50
    _, stored = scored(tmp_path, capsys, checkpoint(tmp_path, "abcd", text=text), text)
    assert stored["bits_per_byte"] < 0.5 < math.log2(4)


def test_held_out_scores_the_last_share_of_the_file(tmp_path, capsys):
    text = "€€ab€€ab" + "abababab"
    _, whole = scored(tmp_path, capsys, checkpoint(tmp_path, "ab", uniform=True), text)
    _, half = scored(tmp_path, capsys, tmp_path / "checkpoint.pt", text, "--held-out", "0.5")
    assert whole["characters"] == 16 and whole["coverage"] == 0.75
    assert half["characters"] == 8 and half["bytes"] == 8 and half["coverage"] == 1.0 and half["held_out"] == 0.5
    assert half["bits_per_byte"] == pytest.approx(1.0, abs=1e-4)


def test_unknown_characters_lower_coverage_and_are_charged_8_bits_per_byte(tmp_path, capsys):
    text = "ab€a"
    _, stored = scored(tmp_path, capsys, checkpoint(tmp_path, "ab\n", uniform=True), text)
    assert stored["coverage"] == 0.75 and stored["characters"] == 4 and stored["bytes"] == 6
    assert stored["bits_per_byte"] == pytest.approx((3 * math.log2(3) + 3 * 8) / 6, abs=1e-4)


def test_the_printed_line_is_one_training_line_of_the_image_contract(tmp_path, capsys):
    out, stored = scored(tmp_path, capsys, checkpoint(tmp_path, "ab\n"), "ab€a\nba\n" * 40, "--held-out", "0.25")
    assert out.endswith("\n") and out.count("\n") == 1 and out.startswith(LINE) and len(out) - 1 <= 4096
    line = json.loads(out[len(LINE) :])
    assert type(line["step"]) is int and line["step"] == 0
    for name, value in line.items():
        assert re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name)
        assert type(value) in (int, float) and math.isfinite(value)
    assert line == {"step": 0, "bits_per_byte": stored["bits_per_byte"], "coverage": stored["coverage"], "characters": stored["characters"]}


@pytest.mark.parametrize("n, block_size", [(2, 8), (9, 8), (10, 8), (100, 8), (101, 7), (50, 1), (1000, 64)])
def test_the_windows_count_every_character_after_the_first_once_with_at_least_half_a_block_before_it(n, block_size):
    length = min(block_size, n - 1)
    stride = max(1, block_size // 2)
    counted = []
    for start, first in windows(n, length, stride):
        assert 0 <= start and start + length <= n - 1
        for offset in range(first, length):
            position = start + 1 + offset
            counted.append(position)
            assert offset + 1 == position or offset + 1 >= block_size - stride + 1
    assert counted == list(range(1, n))


def write_adapter(path):
    path.write_text(json.dumps({"base_model": "Qwen/Qwen2.5-0.5B-Instruct"}))


def write_without_tokeniser(path):
    config = ModelConfig(vocab_size=3, block_size=4, n_layer=1, n_head=1, n_embedding_dimension=8)
    torch.save({"state": GPT(config).state_dict(), "config": dataclasses.asdict(config), "step": 0}, path)


@pytest.mark.parametrize("name, write", [("adapter.json", write_adapter), ("checkpoint.pt", write_without_tokeniser)])
def test_a_model_it_cannot_read_is_refused_in_words(tmp_path, capsys, name, write):
    write(tmp_path / name)
    (tmp_path / "eval.txt").write_text("abc", encoding="utf-8")
    assert main(["--model", str(tmp_path / name), "--eval-data-path", str(tmp_path / "eval.txt"), "--output-dir", str(tmp_path / "out")]) == 2
    captured = capsys.readouterr()
    assert "couch checkpoints (checkpoint.pt); a fine-tuned adapter (adapter.json) is scored by adapter-score" in captured.err and captured.err.count("\n") == 1
    assert captured.out == "" and not (tmp_path / "out").exists()


def test_an_empty_text_to_score_is_refused_in_words(tmp_path, capsys):
    model = checkpoint(tmp_path, "ab")
    (tmp_path / "eval.txt").write_text("", encoding="utf-8")
    assert main(["--model", str(model), "--eval-data-path", str(tmp_path / "eval.txt"), "--output-dir", str(tmp_path / "out")]) == 2
    assert "empty" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--model", "--eval-data-path"])
def test_a_missing_file_is_refused_naming_its_flag(tmp_path, capsys, flag):
    files = {"--model": str(checkpoint(tmp_path, "ab")), "--eval-data-path": str(tmp_path / "eval.txt")}
    (tmp_path / "eval.txt").write_text("ab", encoding="utf-8")
    files[flag] = str(tmp_path / "missing")
    assert main(["--model", files["--model"], "--eval-data-path", files["--eval-data-path"], "--output-dir", str(tmp_path / "out")]) == 2
    assert f"{flag} names no file" in capsys.readouterr().err


def test_a_model_that_knew_nearly_every_character_never_reads_as_knowing_all(tmp_path, capsys):
    model = checkpoint(tmp_path, "ab")
    (tmp_path / "eval.txt").write_text("ab" * 50000 + "z", encoding="utf-8")
    assert main(["--model", str(model), "--eval-data-path", str(tmp_path / "eval.txt"), "--output-dir", str(tmp_path / "out")]) == 0
    stored = json.loads((tmp_path / "out" / "score.json").read_text())
    assert stored["coverage"] < 1


def test_coverage_is_the_share_known_cut_to_five_places_never_below_it(tmp_path, capsys):
    model = checkpoint(tmp_path, "ab")
    (tmp_path / "eval.txt").write_text("a" * 29 + "z" * 71, encoding="utf-8")
    assert main(["--model", str(model), "--eval-data-path", str(tmp_path / "eval.txt"), "--output-dir", str(tmp_path / "out")]) == 0
    assert json.loads((tmp_path / "out" / "score.json").read_text())["coverage"] == 0.29


@pytest.mark.parametrize("bad", ["0", "1.5", "-0.1", "nan", "half"])
def test_held_out_is_refused_in_plain_words_out_of_its_range(bad, capsys):
    assert parser().parse_args(["--model", "m", "--eval-data-path", "e", "--held-out", "0.1"]).held_out == 0.1
    with pytest.raises(SystemExit):
        parser().parse_args(["--model", "m", "--eval-data-path", "e", "--held-out", bad])
    assert "--held-out is" in capsys.readouterr().err
