# Windlet.Training

The images Windlet's Playground offers as its examples, taken from couch with only what they need.

| image | what it runs | Playground |
|---|---|---|
| `gpt` (`Dockerfile`) | `train.py`: trains a small character-level GPT from random weights on a text, Shakespeare to start, with a linear warm-up and cosine decay, and keeps the checkpoint of its lowest validation loss | Train a small GPT from scratch |
| `gpt-serve` (`serve/Dockerfile`) | `serve/server.py`: loads that checkpoint and answers OpenAI-shaped chat completions, see `serve/README.md` | Models, to talk to a trained checkpoint |
| `planted-bugs` (`planted_bugs/Dockerfile`) | `planted_bugs/train.py`: LoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct to name a planted bug's line, see `planted_bugs/README.md` | Fine-tune a model to find a planted bug |
| `fine-tune` (`fine_tune/Dockerfile`) | `fine_tune/train.py`: LoRA fine-tune of a small open chat model, one of three Qwen2.5 it holds, on a person's own examples in JSON Lines, see `fine_tune/README.md` | Fine-tune a small model on your own examples |
| `adapter-serve` (`fine_tune/Dockerfile`, target `serve`) | `fine_tune/serve.py`: loads a LoRA adapter that `fine-tune` or `planted-bugs` trained, by the `adapter.json` beside it, on its base model and answers OpenAI-shaped chat completions, see `fine_tune/README.md` | Models, to talk to a fine-tuned model |
| `score` (`score/Dockerfile`) | `score.py`: scores a `checkpoint.pt` that `train.py` wrote on a text, `--model`, `--eval-data-path`, `--held-out` (the share at the file's end, above 0 and at most 1, default 1; couch holds out its last 0.1) and `--output-dir`, in one full pass: bits per byte, with a character the model never learned charged 8 bits per byte of it and left out of the context, and `coverage`, the share it knew. It prints one `windlet-training/1` line at step 0 and writes `score.json`, and refuses in words any other model | Score a model on a text |
| `adapter-score` (`fine_tune/Dockerfile`, target `score`) | `fine_tune/score.py`: scores a LoRA adapter that `fine-tune` or `planted-bugs` trained, by its `adapter.json`, on its base model, on a text, with `score`'s arguments (`--adapter` for `--model`): the same cut, pass and line, its bits charged per token of the base model's own tokeniser (the first one log2 of its vocabulary, as couch's first character), at most `--context` tokens before each (1024), so an adapter and a couch checkpoint scored on one file and share read on one scale, bits per byte (Windlet.Ui#253) | Score a model on a text |

The seven share `model.py`, `tokeniser.py`, `generate.py`, `optimiser.py` and `train.py`, and the LoRA of `planted_bugs/lora.py`; `gpt-serve` and `score` read the checkpoint `train.py` writes, and `adapter-serve` and `adapter-score` the adapter `planted-bugs` and `fine-tune` write, answering through `serve/server.py`'s HTTP handler, so all are released under one version.

```
uv sync
uv run pytest
curl -o shakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt
uv run python train.py --input-data-path shakespeare.txt --output-dir runs --max-steps 5000
uv run python generate.py runs/<run>/checkpoint.pt --prompt "ROMEO:"
uv run python train.py --input-data-path shakespeare.txt --output-dir runs --max-steps 10000 --resume runs/<run>
```

Beside `checkpoint.pt`, the weights of the lowest validation loss that the Models tab and `gpt-serve` load, a run keeps `last.pt` at every evaluation and when it ends: its weights, the optimiser's state, the random state and the step it would take next. `--resume` takes a run's folder, or any folder above it, and continues from the newest `last.pt` there. It keeps the model's size from that run, and `--max-steps` stays the total, so the learning rate follows the warm-up and cosine to the new total and the `windlet-training/1` lines carry on from that step. `--learning-rate` and `--warm-up-steps` are taken as given, not from the run: give the same ones to follow the same schedule. A run cut off at an evaluation and resumed with the same total, learning rate and warm-up ends with the weights one uninterrupted run would have. `last.pt` is replaced whole, so a run cut off while writing it keeps the one before. The new run's folder starts with the earlier best `checkpoint.pt` and replaces it only when it does better; with no `checkpoint.pt` beside `last.pt`, its first evaluation writes one, and its patience count starts there. It refuses a text with other characters than the run's, and a total that is not past the step it stopped at. On Windlet, a template's `resume` passes `--resume /input/orders/<order id>`, the folder an earlier order's output unpacks to (image contract 1.0). A run that reached its last step and is continued to a larger total does not end as one run of that total would: its cosine had already come down to the floor, and the new total's climbs back up from where it is. Stop a run with a larger total part way instead (stop-job keeps its output) and continue it with the same total.

Three settings keep a run from memorising its text rather than learning from it (Windlet.Ui#225):
- `--dropout`: the share of activations dropped while training, 0 to 0.5.
- `--weight-decay`: how hard each step pulls the weights toward zero, 0 to 0.5.
- `--patience`: how many evaluations may pass without a lower validation loss before the run ends itself, 0 to 50; 0 is off.

Left out, a new run takes 0.1, 0.01 and 0. A resumed run takes the run's own, which `last.pt` keeps, together with the evaluations since the lowest validation loss and its step, so a run with patience that is cut off and resumed ends where one uninterrupted run would, at its stopping evaluation too. A `last.pt` without them takes the trainer's own, the step `checkpoint.pt` holds, and a count that starts at the resume. Given on a resume, each replaces the run's.

A run that ends itself prints `Stopped early at step …`, with the step of its lowest validation loss, whose weights `checkpoint.pt` holds. It keeps `last.pt` at that evaluation: continued with the same patience it ends there again before another step, and with a higher patience, or 0, it trains on.

## Release

Bump `VERSION`, commit, then `scripts/release.sh`: it builds and pushes the seven images to Windlet's registry, `registry.windlet.io/playground/<image>:<version>`, and tags the commit `v<version>`. Only an administrator pushes there: first `docker login registry.windlet.io --username platform-001 --password-stdin`, your agent's admin key piped in from where it is saved. Then put the digests the push prints for the changed images in Windlet.Api's `stacks.json`, run `Windlet.Api/testbed/e2e-image-contract.py` (Windlet.Api's TESTBED.md) on the templates and servers they change, on a card, and commit the pins only when it ends `E2E GREEN`. The registry deletes untagged images every Sunday, so each release keeps its own version tag.
