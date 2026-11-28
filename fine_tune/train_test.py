import json
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from fine_tune.example import TRAIN_NAMES, VAL_NAMES, build
from fine_tune.train import METRICS, PROJECTIONS, Refused, base_model, encode, example_fault, fit, parser, read_examples, train
from planted_bugs.lora import apply_lora

TEMPLATE = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"


def tokeniser():
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocabulary = {c: i for i, c in enumerate(sorted(alphabet))}
    tok = Tokenizer(models.BPE(vocab=vocabulary, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>", additional_special_tokens=["<|im_start|>"])
    fast.chat_template = TEMPLATE
    return fast


def chat(user, answer, system=None, split="train"):
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
    return {"messages": messages, "split": split}


def write(path, rows):
    path.write_text("".join((row if isinstance(row, str) else json.dumps(row)) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "row, said",
    [
        ("{not json", "line 2 is not JSON"),
        (json.dumps({"messages": chat("hi", "yo")["messages"], "split": "test"}), "line 2 has a split that is not train or val"),
        (json.dumps({"prompt": "hi", "completion": 3}), "line 2 has a prompt or completion that is not text"),
        (json.dumps({"prompt": "hi", "completion": " "}), "line 2 ends with an empty completion"),
        (json.dumps({"messages": [{"role": "user", "content": "hi"}], "split": "train"}), "line 2 has no messages list"),
        (json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "bot", "content": "yo"}], "split": "val"}), "line 2 has a message 2 that is not"),
        (json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "system", "content": "be brief"}, {"role": "assistant", "content": "yo"}], "split": "val"}), "line 2 has a system message at 2"),
        (json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}, {"role": "user", "content": "bye"}], "split": "val"}), "line 2 does not end with the assistant's answer"),
        (json.dumps(chat("hi", "  ", split="val")), "line 2 ends with an empty answer"),
        (json.dumps({"messages": [{"role": "assistant", "content": "hello"}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}), "line 2 does not start with the person's message"),
        (json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "user", "content": "again"}, {"role": "assistant", "content": "yo"}]}), "line 2 has two messages of the same role in a row"),
    ],
)
def test_an_example_that_is_not_a_chat_with_a_split_is_refused_naming_its_line(tmp_path, row, said):
    path = write(tmp_path / "examples.jsonl", [chat("a", "b"), row, chat("c", "d", split="val")])
    with pytest.raises(Refused, match=said):
        read_examples(path)


def test_examples_are_split_by_their_own_split_and_blank_lines_are_skipped(tmp_path):
    path = write(tmp_path / "examples.jsonl", [chat("a", "b"), "", chat("c", "d", split="val"), chat("e", "f")])
    train_rows, val_rows = read_examples(path)
    assert [r["line"] for r in train_rows] == [1, 4]
    assert [r["line"] for r in val_rows] == [3]


@pytest.mark.parametrize("split, said", [("train", "no example is kept back to score on"), ("val", "no example is left to train on")])
def test_a_file_with_only_one_split_is_refused_in_plain_words(tmp_path, split, said):
    with pytest.raises(Refused, match=said):
        read_examples(write(tmp_path / "examples.jsonl", [chat("a", "b", split=split)]))


def test_a_file_saved_with_a_byte_order_mark_and_text_holding_line_separators_is_read_line_by_line(tmp_path):
    path = tmp_path / "examples.jsonl"
    rows = [chat("a\u2028b", "c\u0085d"), chat("e", "f\u2029g", split="val")]
    path.write_bytes(b"\xef\xbb\xbf" + "\r\n".join(json.dumps(r, ensure_ascii=False) for r in rows).encode("utf-8"))
    train_rows, val_rows = read_examples(path)
    assert [r["line"] for r in train_rows] == [1] and [r["line"] for r in val_rows] == [2]
    assert train_rows[0]["messages"][0]["content"] == "a\u2028b"


def test_a_prompt_and_completion_pair_is_read_as_the_person_s_message_and_the_assistant_s_answer(tmp_path):
    train_rows, _ = read_examples(write(tmp_path / "examples.jsonl", [{"prompt": "2+2", "completion": "4"}, chat("c", "d", split="val")]))
    assert train_rows[0]["messages"] == [{"role": "user", "content": "2+2"}, {"role": "assistant", "content": "4"}]


def test_examples_with_no_split_are_shared_out_by_the_validation_share_the_same_way_each_time(tmp_path):
    path = write(tmp_path / "examples.jsonl", [{"prompt": f"{k}", "completion": "x"} for k in range(20)] + [chat("v", "w", split="val")])
    train_rows, val_rows = read_examples(path, val_share=0.25, seed=3)
    assert (len(train_rows), len(val_rows)) == (15, 6)
    assert [r["line"] for r in val_rows] == [r["line"] for r in read_examples(path, val_share=0.25, seed=3)[1]]
    assert [r["line"] for r in val_rows] == sorted(r["line"] for r in val_rows)
    assert len(read_examples(path, val_share=0.0)[1]) == 1


def test_a_base_model_is_named_from_the_image_s_folder_of_models_and_another_is_refused_naming_them(tmp_path):
    (tmp_path / "models.json").write_text(json.dumps({"small": {"name": "Org/Small", "revision": "abc"}, "big": {"name": "Org/Big", "revision": "def"}}))
    args = parser().parse_args(["--input-data-path", "x", "--models-dir", str(tmp_path), "--model", "small"])
    assert base_model(args) == (str(tmp_path / "small"), "Org/Small@abc")
    with pytest.raises(Refused, match="--model huge is not one of this image's base models: small, big"):
        base_model(parser().parse_args(["--input-data-path", "x", "--models-dir", str(tmp_path), "--model", "huge"]))


def counted_text(tok, messages):
    ids, counted = encode(messages, tok)
    return tok.decode([i for i, c in zip(ids, counted) if c])


def test_the_loss_counts_the_answer_and_the_end_of_its_turn_and_nothing_the_person_or_system_wrote():
    tok = tokeniser()
    text = counted_text(tok, chat("what day is it", "Tuesday", system="answer briefly")["messages"])
    assert text.startswith("Tuesday<|im_end|>")
    assert "day is it" not in text and "briefly" not in text and "assistant" not in text


def test_every_assistant_turn_of_a_conversation_is_learned_and_no_user_turn():
    tok = tokeniser()
    messages = [{"role": "user", "content": "one"}, {"role": "assistant", "content": "ONE"}, {"role": "user", "content": "two"}, {"role": "assistant", "content": "TWO"}]
    text = counted_text(tok, messages)
    assert "ONE" in text and "TWO" in text
    assert "one" not in text and "two" not in text


def test_the_example_keeps_unseen_names_and_phrasings_for_val_and_every_row_is_a_valid_chat():
    rows = build(train=300, val=60)
    assert all(example_fault(r) is None for r in rows)
    val_text = " ".join(r["messages"][1]["content"] for r in rows if r["split"] == "val")
    train_text = " ".join(r["messages"][1]["content"] for r in rows if r["split"] == "train")
    assert not any(name in train_text for name in VAL_NAMES)
    assert not any(name in val_text for name in TRAIN_NAMES)
    for r in rows:
        answer = json.loads(r["messages"][-1]["content"])
        assert set(answer) == {"who", "day", "time", "place"}


def tiny(vocab_size):
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=vocab_size, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512, tie_word_embeddings=False))
    model.config.use_cache = False
    return model


def scripted(losses):
    left = list(losses)

    def evaluator(model):
        return {"val_loss": left.pop(0)}, [f"said {len(left)}"]

    return evaluator


def settings(**kwargs):
    return SimpleNamespace(**({"steps": 12, "lr": 1e-2, "max_tokens": 64, "eval_interval": 3, "seed": 0, "patience": 0} | kwargs))


def items():
    generator = torch.Generator().manual_seed(1)
    return [(torch.randint(1, 32, (6 + k % 3,), generator=generator).tolist(), [False, False, True, True, True, True, True, True, True][: 6 + k % 3]) for k in range(8)]


def fitted(path, losses, **kwargs):
    model = tiny(32)
    trainable = apply_lora(model, 2, 4, PROJECTIONS)
    return model, fit(model, trainable, items(), scripted(losses), settings(**kwargs), path, pad_id=0)


def test_a_run_keeps_the_adapter_of_its_lowest_validation_loss_and_ends_itself_with_patience(tmp_path, capsys):
    _, done = fitted(tmp_path, [3.0, 2.0, 2.5, 2.6, 9.9], patience=2)
    assert (done.step, done.best_step, done.stopped_early) == (9, 3, True)
    assert "Stopped early at step 9 of 12" in capsys.readouterr().out
    assert (tmp_path / "adapter.pt").exists()


def test_patience_off_trains_to_the_last_step(tmp_path):
    _, done = fitted(tmp_path, [3.0, 4.0, 5.0, 6.0, 7.0])
    assert (done.step, done.best_step, done.stopped_early) == (12, 0, False)


def test_a_run_charts_its_loss_and_validation_loss_on_windlet_s_training_lines(tmp_path, capsys):
    fitted(tmp_path, [3.0, 2.0, 1.0, 0.5, 0.4])
    lines = [json.loads(line[len(METRICS):]) for line in capsys.readouterr().out.splitlines() if line.startswith(METRICS)]
    assert [line["step"] for line in lines if "val_loss" in line] == [0, 3, 6, 9, 12]
    assert [line["step"] for line in lines if "loss" in line] == [10, 12]


def saved(tmp_path):
    tok = tokeniser()
    folder = tmp_path / "model"
    tok.save_pretrained(folder)
    model = tiny(len(tok))
    model.generation_config.eos_token_id = tok.eos_token_id
    model.generation_config.pad_token_id = tok.pad_token_id
    model.save_pretrained(folder)
    return folder


def run(tmp_path, rows, *extra):
    data = write(tmp_path / "examples.jsonl", rows)
    args = parser().parse_args(["--input-data-path", str(data), "--output-dir", str(tmp_path / "out"), "--model", str(saved(tmp_path)), "--steps", "4", "--eval-interval", "2", "--max-tokens", "2048", "--max-length", "256", *extra])
    train(args)
    return tmp_path / "out"


def test_a_run_on_a_person_s_own_chat_examples_keeps_its_adapter_its_scores_and_its_answers_before_and_after(tmp_path, capsys):
    rows = [chat(f"say {k}", f"{k}", system="be brief") for k in range(6)] + [chat(f"say {k}", f"{k}", split="val") for k in range(6, 9)]
    out = run(tmp_path, rows, "--eval-answers", "2", "--samples", "1")
    assert (out / "adapter.pt").exists()
    result = json.loads((out / "result.json").read_text())
    assert result["steps"] == 4 and "val_exact" in result and "val_loss" in result
    samples = json.loads((out / "samples.json").read_text(encoding="utf-8"))
    assert [s["line"] for s in samples] == [7]
    assert samples[0]["answer"] == "6" and set(samples[0]) == {"line", "messages", "answer", "before", "after"}
    adapter = json.loads((out / "adapter.json").read_text())
    assert adapter["rank"] == 16 and adapter["file"] == "adapter.pt"
    assert "6 training and 3 validation examples, 2 of them answered" in capsys.readouterr().out


def test_examples_longer_than_the_longest_kept_are_left_out_and_named(tmp_path, capsys):
    rows = [chat("x" * 400, "long"), chat("a", "b"), chat("c", "d", split="val")]
    run(tmp_path, rows)
    assert "Left out 1 training examples longer than 256 tokens, Longest example: lines 1" in capsys.readouterr().out


def test_a_run_whose_every_val_example_is_too_long_is_refused_in_plain_words(tmp_path):
    with pytest.raises(Refused, match="no validation example is 256 tokens or shorter"):
        run(tmp_path, [chat("a", "b"), chat("x" * 400, "long", split="val")])


@pytest.mark.parametrize("flag, good, bad", [("--steps", "100", "0"), ("--rank", "16", "65"), ("--patience", "3", "51"), ("--lr", "0.0002", "1"), ("--max-length", "2048", "10"), ("--val-share", "0.1", "0.6")])
def test_the_settings_are_refused_in_plain_words_out_of_their_range(flag, good, bad, capsys):
    assert getattr(parser().parse_args(["--input-data-path", "x", flag, good]), flag[2:].replace("-", "_")) is not None
    with pytest.raises(SystemExit):
        parser().parse_args(["--input-data-path", "x", flag, bad])
    assert f"{flag} is" in capsys.readouterr().err
