import json
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import planted_bugs.train as module
from planted_bugs.lora import apply_lora
from planted_bugs.train import LAST, PROJECTIONS, auc, fit, named_line, parser, pick_samples, rank_of, resumed


def row(pair, repo, bug_line, mutation):
    return {"pair": pair, "repo": repo, "bug_line": bug_line, "mutation": mutation}


def test_named_line_reads_the_number_and_nothing_else():
    assert named_line("12") == 12
    assert named_line(" 7\n") == 7
    assert named_line("none") is None
    assert named_line("") is None


def test_auc_is_the_share_of_planted_scored_above_clean_with_ties_as_half():
    assert auc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]) == 1.0
    assert auc([0.1, 0.9], [True, False]) == 0.0
    assert auc([0.5, 0.5], [True, False]) == 0.5


def test_pick_samples_returns_both_rows_of_each_chosen_pair():
    val = [row(0, "a", None, None), row(0, "a", 3, "eq-ne"), row(1, "b", None, None), row(1, "b", 5, "lt-le")]
    assert pick_samples(val, 1) == [0, 1]
    assert pick_samples(val, 2) == [0, 1, 2, 3]


def test_pick_samples_prefers_mutations_not_yet_shown():
    val = [row(0, "a", 3, "eq-ne"), row(1, "b", 4, "eq-ne"), row(2, "b", 5, "lt-le")]
    assert pick_samples(val, 2) == [0, 2]


VAL = [row(0, "a", None, None), row(0, "a", 3, "eq-ne")]


def tiny():
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64))
    model.config.use_cache = False
    trainable = apply_lora(model, 2, 4, PROJECTIONS)
    return model, trainable


def items():
    generator = torch.Generator().manual_seed(1)
    return [(torch.randint(1, 32, (6 + k % 3,), generator=generator).tolist(), 4) for k in range(8)]


def scripted(losses, scored=None):
    left = list(losses)

    def evaluator(model):
        if scored is not None:
            scored.append({name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad})
        return {"val_loss": left.pop(0)}, ["none", f"{len(left)}"]

    return evaluator


def settings(**kwargs):
    return SimpleNamespace(**({"steps": 10, "lr": 1e-2, "max_tokens": 20, "eval_interval": 3, "samples": 1, "seed": 0, "patience": 0} | kwargs))


def run(path, losses, data="a", last=None, carried=None, scored=None, **kwargs):
    model, trainable = tiny()
    path.mkdir(parents=True, exist_ok=True)
    return fit(model, trainable, items(), VAL, scripted(losses, scored), settings(**kwargs), path, rank=2, data=data, pad_id=0, last=last, carried=carried)


def stored(path):
    return torch.load(path / LAST, map_location="cpu", weights_only=True)


def adapter(path):
    return torch.load(path / "adapter.pt", map_location="cpu", weights_only=True)


def same(one, other):
    return set(one) == set(other) and all(torch.equal(one[name], other[name]) for name in one)


def lines(out, key):
    return [json.loads(line[len(module.METRICS):]) for line in out.splitlines() if line.startswith(module.METRICS) and key in line]


def steps_of(out):
    return [line["step"] for line in lines(out, "val_loss")]


def cut_at(monkeypatch, at):
    saved = module.save_last

    def stopped(*args, **kwargs):
        saved(*args, **kwargs)
        if kwargs["next_step"] == at:
            raise SystemExit("deadline")

    monkeypatch.setattr(module, "save_last", stopped)
    return lambda: monkeypatch.setattr(module, "save_last", saved)


LOSSES = [3.0, 2.0, 2.5, 1.5, 1.8]


def test_a_run_cut_off_mid_epoch_and_resumed_on_the_same_data_ends_as_one_run_would(tmp_path, monkeypatch, capsys):
    whole_run = run(tmp_path / "whole", LOSSES)
    whole_out = capsys.readouterr().out
    assert steps_of(whole_out) == [0, 3, 6, 9, 10]

    put_back = cut_at(monkeypatch, 6)
    with pytest.raises(SystemExit, match="deadline"):
        run(tmp_path / "first", LOSSES)
    put_back()
    capsys.readouterr()
    _, last = resumed(tmp_path / "first", steps=10)
    done = run(tmp_path / "second", LOSSES[3:], last=last, carried=tmp_path / "first" / "adapter.pt")
    out = capsys.readouterr().out

    assert steps_of(out) == [9, 10]
    assert (done["first_step"], done["step"], done["best_step"]) == (6, 10, 9)
    assert same(stored(tmp_path / "whole")["adapter"], stored(tmp_path / "second")["adapter"])
    assert same(adapter(tmp_path / "whole"), adapter(tmp_path / "second"))
    assert done["before"] == whole_run["before"], "the answers before training are the run's first, not the resume's"
    assert lines(out, '"loss"')[-1] == lines(whole_out, '"loss"')[-1], "the loss charted at step 10 averages the same steps as one run's"

def test_a_resume_on_the_same_data_trains_in_training_mode_though_the_model_was_loaded_for_inference(tmp_path, monkeypatch):
    run(tmp_path / "first", LOSSES[:3], steps=6)
    _, last = resumed(tmp_path / "first", steps=10)
    model, trainable = tiny()
    model.eval()
    modes, answer_logits = [], module.answer_logits
    monkeypatch.setattr(module, "answer_logits", lambda m, batch, pad_id: (modes.append(m.training), answer_logits(m, batch, pad_id))[1])
    (tmp_path / "second").mkdir()

    fit(model, trainable, items(), VAL, scripted(LOSSES[3:]), settings(), tmp_path / "second", rank=2, data="a", pad_id=0, last=last, carried=tmp_path / "first" / "adapter.pt")

    assert modes and all(modes), "from_pretrained leaves a model in eval mode, where gradient checkpointing is off and a long batch runs out of memory"


def test_a_resume_on_the_same_data_keeps_the_best_adapter_it_started_from_until_it_does_better(tmp_path, monkeypatch, capsys):
    put_back = cut_at(monkeypatch, 3)
    with pytest.raises(SystemExit, match="deadline"):
        run(tmp_path / "first", [3.0, 2.0])
    put_back()
    _, last = resumed(tmp_path / "first", steps=10)
    run(tmp_path / "second", [2.5, 2.6, 2.7], last=last, carried=tmp_path / "first" / "adapter.pt")
    assert same(adapter(tmp_path / "first"), adapter(tmp_path / "second"))
    assert stored(tmp_path / "second")["progress"]["best_step"] == 3


def test_a_resume_on_other_data_continues_the_run_s_best_adapter_and_counts_its_best_and_patience_from_an_evaluation_there(tmp_path, capsys):
    first = run(tmp_path / "first", [3.0, 2.0, 2.5, 2.6], steps=9)
    assert first["best_step"] == 3
    capsys.readouterr()
    path, last = resumed(tmp_path / "first", steps=15)
    assert not same(last["adapter"], adapter(tmp_path / "first")), "the last evaluation's adapter is not the best"
    scored = []
    done = run(tmp_path / "second", [9.0, 9.5], data="b", last=last, carried=path.parent / "adapter.pt", steps=15, patience=1, scored=scored)
    assert same(scored[0], adapter(tmp_path / "first")), "its first evaluation scores the best adapter on the new data"
    out = capsys.readouterr().out
    assert steps_of(out) == [9, 12]
    assert done["best_step"] == 9 and done["stopped_early"]
    assert "Stopped early at step 12 of 15" in out and "reached at step 9" in out
    assert same(adapter(tmp_path / "second"), adapter(tmp_path / "first")), "it starts from the run's best adapter and keeps it while it does no better"
    assert stored(tmp_path / "second")["data"] == "b"


def test_a_run_resumed_into_its_own_folder_on_the_same_data_carries_on_there(tmp_path, monkeypatch, capsys):
    put_back = cut_at(monkeypatch, 3)
    with pytest.raises(SystemExit, match="deadline"):
        run(tmp_path / "run", [3.0, 2.0])
    put_back()
    best = adapter(tmp_path / "run")
    path, last = resumed(tmp_path / "run", steps=10)
    done = run(tmp_path / "run", [2.5, 2.6, 2.7], last=last, carried=path.parent / "adapter.pt")
    assert done["step"] == 10 and same(adapter(tmp_path / "run"), best)


def test_a_resume_on_other_data_with_no_best_adapter_beside_it_says_it_continues_the_last(tmp_path, capsys):
    run(tmp_path / "first", LOSSES, steps=6)
    (tmp_path / "first" / "adapter.pt").unlink()
    path, last = resumed(tmp_path / "first", steps=12)
    capsys.readouterr()
    run(tmp_path / "second", [1.0, 0.9, 0.8], data="b", last=last, carried=path.parent / "adapter.pt", steps=12)
    assert "left no adapter.pt beside its adapter-last.pt, so this run continues the adapter of its last evaluation" in capsys.readouterr().out


def test_a_run_with_patience_ends_itself_and_a_resume_at_the_same_patience_ends_before_another_step(tmp_path, capsys):
    done = run(tmp_path / "first", [3.0, 2.0, 2.5, 2.6, 1.0], patience=2)
    out = capsys.readouterr().out
    assert done["stopped_early"] and done["step"] == 9 and steps_of(out) == [0, 3, 6, 9]
    assert "Stopped early at step 9 of 10" in out and "reached at step 3" in out

    _, last = resumed(tmp_path / "first", steps=12)
    again = run(tmp_path / "again", [], last=last, steps=12, patience=None)
    assert again["stopped_early"] and again["step"] == 9 and steps_of(capsys.readouterr().out) == []
    _, kept = resumed(tmp_path / "again", steps=12)
    assert kept["next_step"] == 9 and kept["progress"]["stopped"], "the order that ended at once can be continued in turn"

    on = run(tmp_path / "on", [1.0, 0.5], last=last, steps=12, patience=5)
    assert not on["stopped_early"] and on["step"] == 12 and on["best_step"] == 12
    assert steps_of(capsys.readouterr().out) == [12]


def test_a_run_whose_patience_runs_out_at_its_last_step_finished_rather_than_stopped_early(tmp_path, capsys):
    done = run(tmp_path / "run", [1.0, 0.5, 0.4, 0.45, 0.46], patience=2)
    assert done["step"] == 10 and not done["stopped_early"]
    assert "Stopped early" not in capsys.readouterr().out


def test_patience_off_trains_to_the_last_step_however_the_validation_loss_goes_and_keeps_the_adapter_it_started_with(tmp_path, capsys):
    model, _ = tiny()
    untrained = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    done = run(tmp_path / "run", [1.0, 2.0, 3.0, 4.0, 5.0], patience=0)
    assert done["step"] == 10 and not done["stopped_early"] and done["best_step"] == 0
    assert same(adapter(tmp_path / "run"), untrained)
def test_a_resume_is_refused_in_plain_words_when_it_has_nothing_it_can_continue(tmp_path):
    with pytest.raises(SystemExit, match=f"no {LAST} under"):
        resumed(tmp_path, steps=10)
    torch.save({"state": {}, "next_step": 5}, tmp_path / "last.pt")
    with pytest.raises(SystemExit, match="is not a planted-bugs run's"):
        resumed(tmp_path / "last.pt", steps=10)
    run(tmp_path / "run", LOSSES, steps=6)
    with pytest.raises(SystemExit, match="stopped at step 6, so --steps, the total, must be more than 6"):
        resumed(tmp_path / "run", steps=6)


def test_a_resume_keeps_the_run_s_rank_and_says_so_when_given_another(tmp_path, capsys):
    run(tmp_path / "run", LOSSES, steps=6)
    _, last = resumed(tmp_path / "run", steps=12)
    capsys.readouterr()
    assert rank_of(None, None) == 16 and rank_of(32, None) == 32
    assert rank_of(None, last) == 2 and rank_of(2, last) == 2 and capsys.readouterr().out == ""
    assert rank_of(16, last) == 2
    assert "--rank 16 is for a new run: this run continues the adapter at its own rank, 2" in capsys.readouterr().out


def test_a_run_that_finished_with_its_patience_spent_trains_on_to_an_evaluation_when_continued(tmp_path, capsys):
    run(tmp_path / "run", [1.0, 0.5, 0.4, 0.45, 0.46], patience=2)
    _, last = resumed(tmp_path / "run", steps=14)
    capsys.readouterr()
    done = run(tmp_path / "on", [0.47, 0.48], last=last, steps=14, patience=2)
    out = capsys.readouterr().out
    assert steps_of(out) == [12]
    assert done["stopped_early"] and done["step"] == 12 and "Stopped early at step 12 of 14" in out


def test_a_run_trained_without_patience_is_not_ended_at_once_when_continued_with_some(tmp_path, capsys):
    run(tmp_path / "run", [1.0, 2.0, 3.0, 4.0, 5.0], patience=0)
    _, last = resumed(tmp_path / "run", steps=14)
    done = run(tmp_path / "on", [0.5, 0.6], last=last, steps=14, patience=3)
    assert done["step"] == 14 and not done["stopped_early"] and done["best_step"] == 12


@pytest.mark.parametrize("flag,good,bad", [("--rank", "16", "0"), ("--rank", "64", "65"), ("--patience", "5", "51"), ("--patience", "0", "2.5"), ("--eval-interval", "0", "-1"), ("--steps", "500", "0")])
def test_the_settings_are_refused_in_plain_words_out_of_their_range(flag, good, bad, capsys):
    assert parser().parse_args([flag, good]) is not None
    with pytest.raises(SystemExit):
        parser().parse_args([flag, bad])
    assert f"{flag} is" in capsys.readouterr().err
