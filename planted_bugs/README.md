# planted_bugs: find the one changed line

A short, visible fine-tune for the Windlet Playground, started 2026-11-13 in couch. Asking a model whether a real function had a real bug takes a 27B model and teacher traces; here the bug is planted, so the answer is known exactly and a 1.5B model learns it in minutes.

## Idea

Take a function from a permissively licensed open-source repository and change one operator on one line: `==` to `!=`, `<` to `<=`, `&&` to `||`, `true` to `false`, a dropped `!`, a dropped `+ 1` or `- 1`, a `?.` turned into `.`. Show the model the numbered function and ask for `Line: N`, or `Line: none` when it is the untouched original. Every function appears twice, once clean and once planted, so a model that answers by length or by style cannot score.

An earlier probe asked for a verdict alone (`break` / `no break`) on real bug-fix functions: the AUC rose from 0.60 to 0.87, but the number of added lines in the diff alone scored 0.76, so the model was mostly reading size. The planted pairs remove that shortcut: the two functions of a pair have the same size.

## Data

Built from clones of permissively licensed repositories under `~/training-data/code/public-bugs/clones/`, written to `data/planted-bugs.jsonl`: one row per function with its `split`, `pair`, repository, path, licence, the numbered code, `bug_line` (null when clean) and the mutation. Functions are 6 to 60 lines, from non-test, non-generated files, located with tree-sitter; a mutation is never inside a string or a comment.

- train: 5,035 pairs from 35 repositories, at most 150 per repository.
- val: 300 pairs, 100 from each of zod, Humanizer and Quartz.NET, which the training never sees.

The mix is skewed towards what code has most of: `==` / `!=` and booleans are half of it, off-by-ones under 2%.

It lives in this repository (11.6 MB), because the Windlet Playground offers it as its example by a pinned raw GitHub address. Licences MIT, Apache-2.0, BSD-3-Clause, PostgreSQL; `data/NOTICE` holds each repository's licence text and the commit its functions come from.

## Files

| file | what it does |
|---|---|
| `plant.py` | mines functions from the clones, plants one mutation per function, writes the pairs |
| `lora.py` | wraps each matched linear layer in a frozen copy plus a trainable low-rank correction, and saves only the correction |
| `train.py` | LoRA (rank 16, every projection) on Qwen2.5-Coder-1.5B-Instruct, loss on the answer tokens only; evaluates at step 0 and every tenth of the run, prints Windlet's `windlet-training/1` metric lines, keeps the adapter of the lowest validation loss and the run's last state, ends itself with patience, continues a run with `--resume`, and writes before/after answers for a few val functions |
| `Dockerfile` | the image the Playground runs, with the base model baked in, so a node never downloads it from Hugging Face |

```
uv run --group plant python -m planted_bugs.plant
uv run python -m planted_bugs.train --steps 300
docker buildx build -f planted_bugs/Dockerfile -t registry.windlet.io/playground/planted-bugs:<version> --push .
```

In the image the data is `/input/planted-bugs.jsonl` and everything it keeps goes to `/output`: `adapter.pt` (the adapter of the lowest validation loss, from its first evaluation on), `adapter.json` (its base model by name and revision, from the image's `BASE_MODEL`, its rank, alpha and projections, and the system message it was trained with, what `adapter-serve` loads it by, `fine_tune/README.md`), `adapter-last.pt`, `samples.json` (the answers before its first step and after its last) and `result.json` (its last scores, `steps`, `first_step` where it started, `best_step`, and `stopped_early` when patience ended it before its last step).

## Settings, patience and resume (Windlet.Ui#231)

- `--rank`: the adapter's rank for a new run, 1 to 64; 16 when left out.
- `--eval-interval`: steps between evaluations, 0 to 5000; 0, the default, is a tenth of the run and at least 10.
- `--patience`: how many evaluations may pass without a lower validation loss before the run ends itself, 0 to 50; 0, the default, is off. A run that ends itself prints `Stopped early at step …` with the step of its lowest validation loss, whose adapter `adapter.pt` holds; one whose patience runs out at its last step has finished, not stopped early.
- `--steps`: the run's total, 1 to 5000, counted from the start of a run it continues.

At every evaluation a run replaces `adapter-last.pt` whole: the adapter, the optimiser's state, the step it reached, its rank, a digest of its functions file, its best validation loss and the evaluations since, its patience, its first and last answers, its last scores, where it is in its pass over the data, the loss it is averaging for its next line and the random state. `--resume` takes a run's output, or a folder above it, and continues from the newest `adapter-last.pt` there. It keeps the run's rank, and says so when given another, and refuses a total that is not past the step it reached; `--lr` is taken as given. Patience left out is the run's own; given, it replaces it. It counts the evaluations since the lowest validation loss, the run's included, but a resume ends at once only when the run had ended itself and its patience is unchanged: a run that finished with its patience spent, or one trained without patience, trains on at least to its next evaluation.

- **The same functions file** (by its digest): it carries on as one uninterrupted run would, from the same batch of the same pass, with the run's best adapter, best validation loss and patience count, so a run cut off and continued with the same total ends with the adapter, the charted lines and the answers one run would have. Continued with the same patience, a run that ended itself ends there again before another step; with a higher one, or 0, it trains on.
- **Another functions file**: it continues the run's best adapter, its `adapter.pt`, with a new optimiser, since the moments of the old run's path do not fit the new data. It first evaluates that adapter on the new file's val functions, at the step the run reached, writes it as `adapter.pt`, and counts its best and its patience from there, so the run fine-tunes the best adapter further on new data. With no `adapter.pt` beside `adapter-last.pt` it says so and continues the adapter of the run's last evaluation. The learning rate follows its warm-up and cosine to the new total from that step: a run that reached its last step climbs back up the curve.

On Windlet the template's `resume` passes `--resume /input/orders/<order id>`, the folder an earlier order's output unpacks to (image contract 1.0), and `resume_file` is `adapter-last.pt`.

## Metrics

- `val_found`: share of planted functions where the answer names the planted line.
- `val_false_alarm`: share of clean functions where the answer names any line.
- `val_pair_ranked`: share of pairs where the planted function scores more likely buggy than its clean twin, scored as 1 − p(`none`) at the answer.
- `val_auc`: the same score over all 600 functions.
- `loss`, `val_loss`: cross-entropy on the answer tokens.

## Results, 2026-11-13 (probe, one seed, RTX 5090)

| step | minutes | found line | false alarm | pair ranked | AUC |
|---|---|---|---|---|---|
| 0 | 0 | 0.15 | 1.00 | 0.48 | 0.49 |
| 50 | 2.2 | 0.36 | 0.36 | 0.75 | 0.69 |
| 100 | 4.5 | 0.60 | 0.34 | 0.72 | 0.79 |
| 150 | 6.7 | 0.75 | 0.39 | 0.76 | 0.82 |
| 200 | 8.9 | 0.60 | 0.23 | 0.79 | 0.84 |
| 250 | 11.1 | 0.73 | 0.30 | 0.88 | 0.87 |
| 300 | 13.4 | 0.71 | 0.26 | 0.88 | 0.87 |

Peak 10.8 GB. The base model names a line for every clean function and is right about the planted one 15% of the time; after 250 steps it finds three in four, on repositories it never trained on. Planted bugs are not real bugs: whether this transfers to real bugs is untested.
