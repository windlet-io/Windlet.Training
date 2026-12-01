import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
import torch
from transformers import AutoModelForCausalLM

from fine_tune.serve import Refused, base_source, load, read_adapter
from fine_tune.train import PROJECTIONS, shared_system
from fine_tune.train_test import chat, saved
from planted_bugs.lora import apply_lora, save_adapter_spec, save_lora_adapter
from serve.server import RequestError, handler_for


def trained(tmp_path, *, system="be brief", rank=2, projections=PROJECTIONS):
    folder = saved(tmp_path)
    model = AutoModelForCausalLM.from_pretrained(folder)
    apply_lora(model, rank, 2 * rank, projections)
    torch.manual_seed(1)
    for name, p in model.named_parameters():
        if name.endswith(".B"):
            p.data.normal_()
    out = tmp_path / "out"
    out.mkdir()
    save_lora_adapter(model, out)
    save_adapter_spec(out, base_model=str(folder), rank=rank, alpha=2 * rank, projections=projections, system=system)
    return out / "adapter.json"


def served(tmp_path, most=8192, **kwargs):
    return load(trained(tmp_path, **kwargs), None, "cpu", most)


def prompt_text(model, messages):
    return model.tokeniser.decode(model.prompt_ids(messages))


def test_a_run_s_adapter_is_loaded_on_its_base_model_and_answers_in_the_contract_s_chat_shape(tmp_path):
    model = served(tmp_path)
    answer = model.answer({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5})
    assert answer["object"] == "chat.completion" and answer["choices"][0]["message"]["role"] == "assistant"
    assert isinstance(answer["choices"][0]["message"]["content"], str)
    assert answer["choices"][0]["finish_reason"] in ("stop", "length") and answer["usage"]["completion_tokens"] <= 5
    saved_b = torch.load(tmp_path / "out" / "adapter.pt", weights_only=True)
    loaded = dict(model.model.named_parameters())
    assert all(torch.equal(loaded[n], t) for n, t in saved_b.items())


def test_with_temperature_zero_the_same_question_gets_the_same_answer(tmp_path):
    model = served(tmp_path)
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "temperature": 0}
    assert model.answer(body)["choices"][0]["message"]["content"] == model.answer(body)["choices"][0]["message"]["content"]


def test_the_system_message_the_run_learned_with_is_said_first_unless_the_conversation_brings_its_own(tmp_path):
    model = served(tmp_path)
    assert prompt_text(model, [{"role": "user", "content": "hi"}]).startswith("<|im_start|>system\nbe brief<|im_end|>")
    own = prompt_text(model, [{"role": "system", "content": "be long"}, {"role": "user", "content": "hi"}])
    assert own.startswith("<|im_start|>system\nbe long") and "be brief" not in own


def test_a_run_with_no_shared_system_message_adds_none(tmp_path):
    model = served(tmp_path, system=None)
    assert prompt_text(model, [{"role": "user", "content": "hi"}]).startswith("<|im_start|>user\nhi")


def test_the_oldest_turns_are_left_out_until_the_conversation_fits_keeping_the_system_message_and_starting_with_the_person(tmp_path):
    model = served(tmp_path, most=90)
    messages = [{"role": "user", "content": "one " * 10}, {"role": "assistant", "content": "ONE"}, {"role": "user", "content": "two"}, {"role": "assistant", "content": "TWO"}, {"role": "user", "content": "three"}]
    text = prompt_text(model, messages)
    assert "one" not in text and "ONE" not in text and "be brief" in text and text.index("system") < text.index("user\ntwo")


def test_as_many_of_the_latest_turns_are_kept_as_fit(tmp_path):
    model = served(tmp_path, system=None, most=60)
    messages = []
    for k in range(9):
        messages += [{"role": "user", "content": f"q{k}"}, {"role": "assistant", "content": f"a{k}"}]
    messages.append({"role": "user", "content": "last"})
    assert len(model.ids_of(messages)) > 60, "the whole conversation does not fit"
    kept = prompt_text(model, messages)
    assert len(model.prompt_ids(messages)) <= 60 and kept.startswith("<|im_start|>user\nq") and "last" in kept
    first = int(kept.split("user\nq", 1)[1].split("<", 1)[0])
    assert len(model.ids_of(messages[2 * (first - 1):])) > 60, "one more turn would not have fit"


def test_a_conversation_opening_with_the_assistant_drops_only_that_when_the_rest_fits(tmp_path):
    model = served(tmp_path, system=None, most=60)
    messages = [{"role": "assistant", "content": "x" * 80}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "last"}]
    assert len(model.ids_of(messages)) > 60 and len(model.ids_of(messages[1:])) <= 60
    assert prompt_text(model, messages).startswith("<|im_start|>user\nq<|im_end|>")


def test_an_empty_system_message_the_run_learned_with_is_said_first_too(tmp_path):
    model = served(tmp_path, system="")
    assert prompt_text(model, [{"role": "user", "content": "hi"}]).startswith("<|im_start|>system\n<|im_end|>")


def test_a_last_message_too_long_to_read_is_refused_in_plain_words(tmp_path):
    model = served(tmp_path, most=40)
    with pytest.raises(RequestError, match="more than the 40 this server reads: shorten it"):
        model.prompt_ids([{"role": "user", "content": "x" * 200}])


@pytest.mark.parametrize(
    "messages, said",
    [
        ([], "messages must be a non-empty list"),
        ([{"role": "bot", "content": "hi"}], "message 1 has a role that is not system, user or assistant"),
        ([{"role": "user", "content": "hi"}, {"role": "system", "content": "x"}, {"role": "user", "content": "hi"}], "a system message may only come first"),
        ([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}], "the last message must be the user's"),
        ([{"role": "user", "content": 3}], "a message's content must be a string"),
        ([{"role": "user", "content": "hi"}] * 201, "messages are at most 200"),
    ],
)
def test_a_conversation_the_server_cannot_read_is_refused_saying_why(tmp_path, messages, said):
    with pytest.raises(RequestError, match=said):
        served(tmp_path).prompt_ids(messages)


def test_an_adapter_json_whose_weights_are_not_beside_it_is_refused_saying_where_to_load_it_from(tmp_path):
    spec = trained(tmp_path)
    (spec.parent / "adapter.pt").unlink()
    with pytest.raises(Refused, match="adapter.pt is not beside adapter.json: load the adapter from the output of the run that trained it"):
        read_adapter(spec)


@pytest.mark.parametrize("field, value, said", [("rank", 0, "no rank"), ("alpha", "x", "no alpha"), ("projections", [], "no projections"), ("file", "../x.pt", "no file beside it"), ("base_model", "", "no base_model"), ("system", 3, "system that is not text")])
def test_an_adapter_json_that_does_not_say_what_a_server_needs_is_refused_naming_what(tmp_path, field, value, said):
    spec = trained(tmp_path)
    s = json.loads(spec.read_text()) | {field: value}
    spec.write_text(json.dumps(s))
    with pytest.raises(Refused, match=said):
        read_adapter(spec)


def test_weights_that_do_not_fit_what_adapter_json_says_are_refused(tmp_path):
    spec = trained(tmp_path)
    spec.write_text(json.dumps(json.loads(spec.read_text()) | {"rank": 4}))
    with pytest.raises(Refused, match="does not fit .* at rank 4"):
        load(spec, None, "cpu", 8192)
    spec.write_text(json.dumps(json.loads(spec.read_text()) | {"rank": 2, "projections": ["q_proj"]}))
    with pytest.raises(Refused, match="does not fit .* with the projections"):
        load(spec, None, "cpu", 8192)


def test_the_base_model_is_the_image_s_folder_of_the_name_and_revision_the_adapter_names_and_another_is_refused_naming_those_held(tmp_path):
    (tmp_path / "models.json").write_text(json.dumps({"small": {"name": "Org/Small", "revision": "abc"}, "coder": {"name": "Org/Coder", "revision": "def"}}))
    assert base_source("Org/Coder@def", tmp_path) == (str(tmp_path / "coder"), None)
    assert base_source("Org/Coder@def", None) == ("Org/Coder", "def")
    with pytest.raises(Refused, match="trained on Org/Coder@zzz, which this image does not hold; it holds Org/Small@abc, Org/Coder@def"):
        base_source("Org/Coder@zzz", tmp_path)


def test_the_system_message_kept_is_the_one_every_training_example_starts_with():
    assert shared_system([chat("a", "b", system="s"), chat("c", "d", system="s")]) == "s"
    assert shared_system([chat("a", "b", system="s"), chat("c", "d", system="t")]) is None
    assert shared_system([chat("a", "b", system="s"), chat("c", "d")]) is None
    assert shared_system([chat("a", "b"), chat("c", "d")]) is None


def post(url, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_the_server_answers_post_v1_chat_completions_and_refuses_a_bad_conversation_with_400(tmp_path):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(served(tmp_path)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions"
        status, body = post(url, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3})
        assert status == 200 and isinstance(body["choices"][0]["message"]["content"], str)
        status, body = post(url, {"messages": [{"role": "assistant", "content": "hi"}]})
        assert status == 400 and "the last message must be the user's" in body["error"]["message"]
    finally:
        httpd.shutdown()
