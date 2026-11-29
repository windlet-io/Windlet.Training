# fine_tune: a small open model learns your own examples

A LoRA fine-tune of a small open chat model on a JSON Lines file of a person's own examples, for the Windlet Playground's "Fine-tune a small model on your own examples" (behavioralstate/spec#377). `planted_bugs` learns one built-in task; this one learns whatever the examples show: a format to answer in, a classification, an extraction, a house style.

## Input

One example per line, in either of the two shapes most open fine-tuning tools read:

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}], "split": "train"}
{"prompt": "...", "completion": "..."}
```

- `messages`: an optional system message first, then user and assistant turns, ending with the assistant's answer. The loss counts every assistant message and the end of its turn, never what the person or the system wrote, so a conversation of several turns teaches every answer in it.
- `prompt` and `completion`: one user message and the answer it should get.
- `split`, optional: `train` to learn from, `val` to score on. Examples without one are shared out by `--val-share`, picked the same way on every run. Keep val back from what train covers, other projects, people or phrasings, so its scores show whether the model learned the task or its examples: mark it yourself when you can.
- A line that is not such an example is refused with its line number. An example longer than `--max-length` tokens is left out, and the run names its line.

## Base models

The image holds three, so a node never downloads one from Hugging Face; `--model` names one, and `models.json` pins each to its revision:

| `--model` | what it is | licence |
|---|---|---|
| `qwen2.5-0.5b-instruct` | the fastest, for a first try or a simple task | Apache-2.0 |
| `qwen2.5-1.5b-instruct` | the default, a general chat model | Apache-2.0 |
| `qwen2.5-coder-1.5b-instruct` | trained on code, for answers in code or JSON | Apache-2.0 |

Outside the image, `--model` is a folder or a Hugging Face name, and `--models-dir` is left out.

## Files

| file | what it does |
|---|---|
| `train.py` | reads and checks the examples, LoRA (rank 16, every projection) with `planted_bugs/lora.py`, evaluates before its first step and every tenth of the run, prints Windlet's `windlet-training/1` lines, keeps the adapter of the lowest validation loss, ends itself with patience |
| `example.py` | writes `data/meetings.jsonl`, the Playground's example: 2,000 messages arranging a meeting to train on and 200 to score on, each answered with one line of JSON, the val ones with names and phrasings the training never sees |
| `models.json` | the base models the image holds, each by its Hugging Face name and revision |
| `Dockerfile` | the image the Playground runs, with the base models baked in |

```
uv run python -m fine_tune.example
uv run python -m fine_tune.train --input-data-path fine_tune/data/meetings.jsonl --model Qwen/Qwen2.5-1.5B-Instruct --steps 100
docker buildx build -f fine_tune/Dockerfile -t registry.windlet.io/playground/fine-tune:<version> --push .
```

Without a GPU it runs on the CPU in float32, slowly: 6 steps of Qwen2.5-0.5B-Instruct on 40 examples took 7.6 minutes.

On a card, measured on windlet.io on 2026-11-29 (image 0.5.0, an RTX 6000 Ada of 48 GB, bfloat16): the template's defaults on `meetings-v1.jsonl` (Qwen2.5-1.5B-Instruct, 200 steps, 16384 batch tokens, rank 16, 20 examples answered at each of 11 evaluations) ran in 582 s, about 2.9 s a step with its evaluations, and peaked at 16.6 GB in tensors (`peak_gb` in `result.json`, PyTorch's `max_memory_allocated`), while the card's own readings showed up to 22.1 GB held (get-job-stats), 93% busy on average. `val_exact` went from 0.55 before its first step to 1.0 at step 20 and stayed there; its lowest validation loss, 0.00001, was at step 140, and `adapter.pt` is 74 MB.

## Settings

- `--steps`: the run's total, 1 to 5000. Each step is one batch of about `--max-tokens` tokens, padding counted.
- `--lr`: the largest learning rate, warmed up over the first steps and eased down a cosine to a tenth of it; 0.0002 to start.
- `--rank`: the adapter's rank, 1 to 64; 16 when left out.
- `--eval-interval`: steps between evaluations, 0 to 5000; 0, the default, is a tenth of the run and at least 10.
- `--patience`: evaluations without a lower validation loss before the run ends itself, 0 to 50; 0 is off. A run that ends itself prints `Stopped early at step …` with the step whose adapter `adapter.pt` holds.
- `--val-share`: the share of the examples with no split kept back to score on, 0 to 0.5; 0.1 when left out.
- `--eval-answers`: how many val examples, the first in the file, it answers at each evaluation, 0 to 500; 20 when left out.
- `--max-length`: the longest example kept, in tokens, 64 to 16384; 2048 when left out.

## Metrics

- `loss`, `val_loss`: cross-entropy on the assistant's tokens.
- `val_exact`: the share of the answered val examples whose answer, greedy and trimmed, is the example's answer exactly. It is the score to watch when an answer is right or wrong, as JSON is; for free text, read the answers.

## Output

In the image the examples are `/input/examples.jsonl` and everything it keeps goes to `/output`:
- `adapter.pt`: the adapter of the lowest validation loss, from the evaluation before its first step on.
- `adapter.json`: the base model and its revision, the rank, alpha and the projections the adapter corrects, what a server needs to load it.
- `samples.json`: for the first `--samples` answered val examples (6), the conversation, the answer wanted, and the model's answer before its first step and after its last.
- `result.json`: its last scores, `steps`, `best_step`, `best_val_loss` and `stopped_early`.

A run is not continued from an earlier one yet: each order starts from the base model.
