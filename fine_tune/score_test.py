import json
import math
from types import SimpleNamespace

import pytest
import torch

import score as couch
from fine_tune.score import load, main, parser, score, token_bits
from fine_tune.serve_test import trained

TEXT = "To be, or not to be, that is the question:\nWhether 'tis nobler in the mind to suffer\n" * 3


def text_file(tmp_path, text=TEXT):
    path = tmp_path / "eval.txt"
    path.write_text(text, encoding="utf-8", newline="")
    return path


def direct_bits(model, ids):
    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0].float()
    log_probabilities = torch.log_softmax(logits, dim=-1)
    nats = -sum(log_probabilities[k, ids[k + 1]].item() for k in range(len(ids) - 1))
    return math.log2(model.config.vocab_size) + nats / math.log(2)


class Bigram:
    """A model whose next token depends on the last one alone, so a token's probability is the same whatever its context."""

    def __init__(self, vocab_size):
        torch.manual_seed(3)
        self.table = torch.randn(vocab_size, vocab_size)
        self.config = SimpleNamespace(vocab_size=vocab_size, max_position_embeddings=4096)

    def __call__(self, ids):
        return SimpleNamespace(logits=self.table[ids])


def test_an_adapter_is_charged_log2_of_the_vocabulary_for_its_first_token_and_its_own_probability_for_every_other(tmp_path):
    model, tokeniser = load(trained(tmp_path), None, "cpu")
    ids = tokeniser("To be, or not to be", add_special_tokens=False).input_ids
    assert token_bits(model, ids, 1024, "cpu") == pytest.approx(direct_bits(model, ids), rel=1e-6)


def test_every_token_is_counted_once_whatever_the_context_and_the_windows_it_makes():
    model = Bigram(40)
    ids = torch.randint(0, 40, (97,), generator=torch.Generator().manual_seed(5)).tolist()
    whole = token_bits(model, ids, 4096, "cpu")
    for context in (1, 2, 3, 8, 50, 96):
        assert token_bits(model, ids, context, "cpu") == pytest.approx(whole, rel=1e-9)
    assert token_bits(model, ids[:1], 8, "cpu") == pytest.approx(math.log2(40))
    assert token_bits(model, [], 8, "cpu") == 0.0


def test_it_scores_the_held_out_share_couch_s_scorer_scores_and_reads_on_its_scale(tmp_path, capsys):
    adapter = trained(tmp_path)
    path = text_file(tmp_path)
    out = tmp_path / "scored"
    assert main(["--adapter", str(adapter), "--eval-data-path", str(path), "--held-out", "0.25", "--output-dir", str(out)]) == 0
    held = couch.held_out_of(couch.read_text(path), 0.25)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith(couch.LINE)]
    assert len(lines) == 1
    line = json.loads(lines[0][len(couch.LINE):])
    assert set(line) == {"step", "bits_per_byte", "coverage", "characters"} and line["step"] == 0
    assert line["characters"] == len(held) and line["coverage"] == 1
    stored = json.loads((out / "score.json").read_text(encoding="utf-8"))
    assert stored["bytes"] == len(held.encode("utf-8")) and stored["bits_per_byte"] == line["bits_per_byte"]
    model, tokeniser = load(adapter, None, "cpu")
    ids = tokeniser(held, add_special_tokens=False).input_ids
    assert line["bits_per_byte"] == pytest.approx(direct_bits(model, ids) / len(held.encode("utf-8")), abs=1e-5)


def test_the_text_is_read_as_couch_reads_it_its_line_endings_made_newlines(tmp_path):
    adapter = trained(tmp_path)
    crlf = score(adapter, text_file(tmp_path, TEXT.replace("\n", "\r\n")), 1.0, None, 1024, "cpu")
    lf = score(adapter, text_file(tmp_path, TEXT), 1.0, None, 1024, "cpu")
    assert crlf == lf


@pytest.mark.parametrize(
    ("given", "said"),
    [
        (lambda tmp_path: tmp_path / "missing.json", "--adapter names no file"),
        (lambda tmp_path: (tmp_path / "checkpoint.pt").write_bytes(b"\x80\x02not json") and tmp_path / "checkpoint.pt", "is not an adapter this scorer can read"),
    ],
)
def test_it_refuses_in_words_what_is_not_an_adapter(tmp_path, capsys, given, said):
    path = text_file(tmp_path)
    assert main(["--adapter", str(given(tmp_path)), "--eval-data-path", str(path), "--output-dir", str(tmp_path / "out")]) == 2
    assert said in capsys.readouterr().err
    assert not (tmp_path / "out" / "score.json").exists()


def test_it_refuses_in_words_weights_that_are_not_a_torch_file(tmp_path, capsys):
    adapter = trained(tmp_path)
    (adapter.parent / "adapter.pt").write_bytes(b"not torch weights")
    assert main(["--adapter", str(adapter), "--eval-data-path", str(text_file(tmp_path)), "--output-dir", str(tmp_path / "out")]) == 2
    assert "adapter.pt is not adapter weights this scorer can read" in capsys.readouterr().err


@pytest.mark.parametrize("raised", [MemoryError, torch.OutOfMemoryError])
def test_running_out_of_memory_while_reading_the_weights_is_not_taken_for_a_bad_file(tmp_path, monkeypatch, raised):
    adapter = trained(tmp_path)

    def short_of_memory(*args, **kwargs):
        raise raised("out of memory")

    monkeypatch.setattr(torch, "load", short_of_memory)
    with pytest.raises(raised):
        main(["--adapter", str(adapter), "--eval-data-path", str(text_file(tmp_path)), "--output-dir", str(tmp_path / "out")])


def test_a_context_of_one_token_or_more_is_taken_as_given():
    assert parser().parse_args(["--adapter", "a.json", "--eval-data-path", "e.txt", "--context", "1"]).context == 1
    assert parser().parse_args(["--adapter", "a.json", "--eval-data-path", "e.txt"]).context == 1024


@pytest.mark.parametrize("context", ["0", "-5", "many"])
def test_it_refuses_a_context_under_one_token(tmp_path, capsys, context):
    with pytest.raises(SystemExit) as stopped:
        main(["--adapter", "a.json", "--eval-data-path", "e.txt", "--context", context])
    assert stopped.value.code == 2
    assert "--context is a whole number of 1 or more" in capsys.readouterr().err


def test_it_refuses_an_adapter_whose_base_model_the_image_does_not_hold(tmp_path, capsys):
    adapter = trained(tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    (models / "models.json").write_text(json.dumps({"other": {"name": "Qwen/Other", "revision": "abc"}}), encoding="utf-8")
    assert main(["--adapter", str(adapter), "--eval-data-path", str(text_file(tmp_path)), "--models-dir", str(models), "--output-dir", str(tmp_path / "out")]) == 2
    assert "this image does not hold" in capsys.readouterr().err


def test_it_refuses_an_empty_share_and_a_missing_text(tmp_path, capsys):
    adapter = trained(tmp_path)
    assert main(["--adapter", str(adapter), "--eval-data-path", str(text_file(tmp_path, "")), "--held-out", "0.1", "--output-dir", str(tmp_path / "out")]) == 2
    assert "The text to score is empty" in capsys.readouterr().err
    assert main(["--adapter", str(adapter), "--eval-data-path", str(tmp_path / "none.txt"), "--output-dir", str(tmp_path / "out")]) == 2
    assert "--eval-data-path names no file" in capsys.readouterr().err
