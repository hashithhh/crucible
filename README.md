# Crucible

Sole developer: Hashith Alakunta.

[![Tests](https://github.com/hashithhh/crucible/actions/workflows/tests.yml/badge.svg)](https://github.com/hashithhh/crucible/actions/workflows/tests.yml)

I trained a 26.2M-parameter language model from scratch, on one 6 GB laptop GPU, to write short
children's stories in the style of TinyStories. The [tokenizer](tokenizer.py), [transformer](crucible/model.py) and
[training loop](scripts/train.py) are written in this
repository with PyTorch. The tokenizer uses only the standard library.

**Built with AI assistance.** An AI assistant wrote most of the code, including the tokenizer, the transformer
and the training loop. The idea and direction are mine, and I trained the model on my own laptop.
I have not yet rebuilt the transformer from memory. The [results ledger](results/LEDGER.md) says so.

**[Try the tokenizer in your browser](https://hashithhh.github.io/crucible/)** or [download the trained model](https://github.com/hashithhh/crucible/releases/tag/v1.0).

[![The interactive page splitting a sentence into tokens and replaying the merges](docs/images/page.png)](https://hashithhh.github.io/crucible/)

- **Trained in about 2.7 hours** of GPU time on 430M tokens, at a measured 43,662 tokens per second.
- **Experiments, including one I got wrong.** Four experts cut the loss from 1.86 to 1.77 but trained 24% slower.
  My prediction of how much size would help was [wrong](#what-the-experiments-found), and it is reported here.
- **Runs outside this repository.** Bellows, my inference server, runs the trained model. All 4,096
  compared tokens matched this code.

## Results

- **Prediction.** After one epoch of training by token count, the model (S25) reached [1.3383 nats per token](results/c3_result.json)
  on stories set aside for validation. A table that used only the previous token
  scored 3.6190. This measure, called held-out loss, penalizes the model
  when it gives the actual next token a low probability. Lower is better.
  Both scores cover TinyStories only.
- **Story coherence.** At the owner's request, an AI assistant scored
  [9 of 10 continuations](results/LEDGER.md#c4--coherence-of-sampled-text)
  as grammatical, on topic and free of loops. The registered human judge
  did not score them. The assistant set the thresholds without the owner's
  review. The strictest reading gave 7 of 10, exactly the pass mark. Read
  the [ten stories](results/c4_samples.md) and the [reason for each score](results/c4_scores.md).
- **Training speed.** S25 processed [43,662 tokens per second](results/mfu.json)
  on an RTX 4050 Laptop GPU. That's the median across 692 logged intervals.
  The planned T4 measurement was deferred.

## How it works

```text
TinyStories → remove duplicate stories → split by story
            → byte-level tokenizer → training and validation files

512 tokens → 8 transformer layers → next-token probabilities
                                   ├─ compare with the next token to measure loss
                                   └─ sample a token and repeat to write a story
```

The tokenizer learns which adjacent bytes to combine into common pieces of
text. Its [2,048 entries](docs/adr/0001-vocab-size.md) include the raw bytes.
A separate token marks the end of a story. Removing exact duplicates left
[1,799,248 stories and 432,175,881 tokens](results/shard_verification.json)
across both splits. The project kept [S25](docs/adr/0006-model-size-and-data.md)
even though the corpus was 15.3% smaller than the initial estimate.

## What the experiments found

**Which changes helped early learning?** Each [variant](results/phase4_ablations.json)
changed one part of the training setup. After 820 steps, lowering the learning
rate or skipping the gradual warmup raised loss. Routing each token to one of
four specialized networks reduced loss from 1.8552 to 1.7721, but the run took
[28.7 minutes instead of 21.4](docs/phase4-writeup.md). Restricting attention
in alternate layers made little difference. The runs ended too early to rank
the designs over a full epoch.

**How much did size help?** Across [four model sizes](results/phase5_scaling.json),
loss fell from 2.1616 to 1.3383, with smaller gains each time. The [prediction based on Chinchilla](docs/adr/0010-scaling-study.md)
put the exponent describing how fast loss falls between 0.28 and 0.34.
The fitted exponent was **0.7416**, outside that range. With three parameters
fitted to four points and less training data per parameter for S25, the exact
exponent is uncertain.

## Interactive page

The [live page](https://hashithhh.github.io/crucible/), built from [`site/`](site), lets you type text and watch the tokenizer split it, read the ten recorded
stories and explore the experiments. The page does not run the model. To open it locally, run
`python3 -m http.server -d site` and visit [localhost:8000](http://localhost:8000).

## Quick start on Linux

From the repository root, try the saved tokenizer with Python 3.11 or newer.
This works offline with the standard library.

```bash
python3 - <<'PY'
from tokenizer import Tokenizer

tok = Tokenizer()
tok.load("models/tinystories-2048")
ids = tok.encode("Once upon a time")
print(ids, tok.decode(ids))
PY
```

To run the CPU tests in a virtual environment, install the test dependencies
and NumPy for the data and scaling code.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,model]' numpy
CUDA_VISIBLE_DEVICES="" python -m pytest -q
```

To write a story with the trained model, use the same environment. The first run downloads
the [105 MB weights](https://github.com/hashithhh/crucible/releases/tag/v1.0) and checks them.
It runs on a CPU.

```bash
python scripts/try_prompt.py --download --prompt "Once upon a time, a little fox"
```

## Further reading

Read about the [tokenizer](docs/phase1-writeup.md), [training run](docs/phase3-writeup.md),
[ablations](docs/phase4-writeup.md) and [scaling study](docs/phase5-writeup.md).
The [decision records](docs/adr/) explain the design choices. The
[results ledger](results/LEDGER.md) records the from-memory rebuild check
as withdrawn and unrun. See [Contributing](CONTRIBUTING.md) for project rules.
