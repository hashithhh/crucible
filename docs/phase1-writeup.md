# Crucible Phase 1 — a byte-level BPE tokenizer and four lessons from testing it

**Date** 2026-09-25

Phase 1 compared vocabulary sizes for TinyStories and tested how the tokenizer handles
unseen text, special tokens and corpora too small to support the requested vocabulary.

## What it is

A byte-level BPE tokenizer, standard library only — no `regex`, no `tiktoken`, no `tokenizers`.

- Trains on raw text, learns an ordered list of merges
- `encode` / `decode` round-trip every string, including text it has never seen
- cl100k regex pre-tokenisation, so merges never cross word boundaries
- Special tokens that survive `save`/`load`
- Vocabulary: **2,048**, chosen by measurement

The [decision records](adr/) explain the design choices.

---

## The decisions, and the numbers

### Vocabulary size: 2,048

The [sweep](../results/vocab_sweep.json) used 5 MB of TinyStories for training and measured bytes/token on a held-out
500 KB slice — 574 stories from the far end of the file, no overlap with training.

| Vocab | Bytes/token | Gain per doubling | Embedding params (d=512) |
|---|---|---|---|
| 512 | 2.365 | — | 0.26M |
| 1,024 | 3.148 | +33.1% | 0.52M |
| **2,048** | **3.726** | **+18.4%** | **1.05M** |
| 4,096 | 4.078 | +9.4% | 2.10M |
| 8,192 | 4.260 | +4.5% | 4.19M |
| 14,143 (ceiling) | 4.291 | +0.7% | 7.24M |

Compression saturates. The first few hundred merges buy most of what's available, because
language is dominated by a small number of very common sequences.

### Sizing the model to the corpus

The original 100M-parameter plan assumed more data than TinyStories provided. The initial
estimate of 510.5M tokens, at roughly 20 tokens per parameter, suggested a model near 25M.

[ADR-0006](adr/0006-model-size-and-data.md) selected **S25** with 26.2M parameters,
width 512, 8 layers and 8 heads. After deduplication the [measured corpus](../results/shard_verification.json)
contained 432,175,881 tokens, or 16.48 per parameter across both splits. The original
19.5 tokens per parameter was an estimate.

---

## Four lessons from the sweep and tests

### 1. The first compression test was impossible

The first test suite asserted that compression improves monotonically up to vocabulary 600 — 344
merges — on a corpus that was one sentence repeated forty times. That corpus has **24 distinct
byte pairs**. It collapses to a single token after about 90 merges, and then there are no pairs
left to count at all.

Counting bigrams exposed the problem before implementation began.

Merge ceilings turn out to be a property of the corpus, not the algorithm:

| Corpus | Max merges, raw stream | Max merges, cl100k chunks |
|---|---|---|
| One sentence, repeated | 48 | 19 |
| Mixed-Unicode sample | 77 | 60 |
| Lexically varied text | >1,744 | 348 |
| 5 MB TinyStories | — | 13,887 |

The ceiling is not even a property of the corpus alone: confining merges to
word-like chunks (the pre-tokenisation decision below) cut every one of these.
Two test fixtures had to be re-pinned when that landed.

That's also why vocabulary 16,384 and 32,768 were unreachable on a 5 MB sample, and are recorded
as unreachable rather than quietly skipped.

### 2. The knee of the compression curve moved

The first choice of 2,048 came from the point furthest above the line joining the endpoints
of the compression curve. Changing the axis or removing points changed the answer.

| Variant | Knee |
|---|---|
| Full grid, log2 axis | 2,048 |
| Drop the 512 point | 2,048 (margin 0.017) |
| Drop 512, include the ceiling point | **4,096** |
| Linear vocab axis | **4,096** |
| Drop the 8,192 point | 2,048 (margin 0.0042 — a tie) |

The method measures distance from the chord between the **first and last** points, so the lowest
point in the grid has outsized leverage, and 512 was an arbitrary place to start. On a linear
vocabulary axis — arguably the decision-relevant one, since embedding cost is linear in vocabulary
— 4,096 wins most variants.

The smaller vocabulary yields more training tokens from the same text. That consideration
broke the tie in [ADR-0001](adr/0001-vocab-size.md).

### 3. The compression comparison mixed vocabulary sizes

[C1](../results/c1_tiktoken.md) asked whether Crucible used at most 10% more tokens than
`cl100k_base` on the same text. More than 30% extra was the stated failure threshold.
The [ledger](../results/LEDGER.md) records C1 as a retrospective entry. No prior registration
was found, so the comparison had no pass or fail verdict.

| Tokenizer | Vocab | Bytes/token | vs cl100k | Encode MB/s |
|---|---|---|---|---|
| **Ours** | **2,048** | **3.726** | **+13.6% tokens** | 0.33 |
| Ours, at sample ceiling | 14,143 | 4.291 | −1.4% | 0.35 |
| cl100k_base | 100,277 | 4.232 | — | 6.69 |
| o200k_base | 200,019 | 4.263 | −0.7% | 11.23 |

Crucible used 13.6% more tokens, missing the target. The reference vocabulary was 49 times
larger. With the largest vocabulary the sample supported, Crucible used 1.4% fewer tokens.
The comparison cannot isolate the effect of the implementation.

The throughput gap is real and separate: tiktoken is 20–34× faster — a compiled Rust core against
pure Python. At 0.33 MB/s, encoding the 1.9 GB training file takes about 97 minutes on one core.
That's a Phase 3 data-prep cost, and it parallelises across stories.

### 4. The decision survived, but its reasoning inverted

ADR-0001 chose 2,048 over 4,096 *primarily* because a token-limited corpus makes extra tokens
valuable. That was written against a 100M-parameter budget, where both options landed near 25% of
Chinchilla-optimal — hopeless either way, so the token argument carried real weight.

The revised model budget changed the trade-off. These estimates predate deduplication.

| | 2,048 | 4,096 |
|---|---|---|
| Training tokens | 510M | 466M |
| Share of Chinchilla target (~524M) | **97%** | **89%** |
| Embedding, share of params | 4.0% | 7.7% |

The estimated token counts were close to the target for both vocabularies, while the cost of
the embeddings as a share of the smaller model grew about **2.7×**. The amendment kept 2,048
and recorded the change in rationale.

---

## What differs from minbpe

The [source comparison](minbpe-differences.md) followed implementation and testing.
It replaced the planned differential check. No comparison run was used for verification.

| Area | minbpe | Crucible |
|---|---|---|
| Tie-breaking | first pair in scan order | lexicographically smallest pair |
| Pre-tokenisation | older GPT-4 pattern, `regex` package | current cl100k pattern, stdlib `re` |
| Training | full recount every merge | word types × counts, incremental index + heap |
| Special tokens | replace-on-register, `assert` | additive, dense ids, JSON-escaped |
| Exhaustion | incidental `max()` error | deliberate `ValueError` |
| Save/load | pattern stored, not enforced | pattern enforced on load |
| Argument checks | `assert` | `ValueError` |
| Encode strategy | lowest-rank pair, repeat | identical |
| Decode | `errors="replace"` | identical |

On ties, `max()` over a counts dictionary selects the first pair encountered. A different
scan order can change that choice. Sorting ties by the pair itself removes that dependency.

The `assert` one is worth knowing generally: assertions are stripped under `python -O`, so a
library that validates arguments with `assert` silently stops validating in optimised runs.

minbpe wins on readability, and that's not a small thing for a teaching repo.

---

## Verification and later phases

The Phase 2 rebuild from memory (G1/C2) was **withdrawn and unrun** on 2026-09-26.
The [ledger](../results/LEDGER.md) records the registration, the change from a week to
two days and the withdrawal. Nothing was measured. The [scorer](../scripts/score_c2.py)
remains available for a separately registered C2b exercise.

Phase 2 tests covered relative position, cached decoding and causal gradients.
The initial laptop smoke test reached about 40,000 tokens/s, peaking at 3.9 GB at
micro-batch 32. See the [full training run](phase3-writeup.md), [ablations](phase4-writeup.md)
and [scaling study](phase5-writeup.md) for the subsequent measurements.

The measurement scripts are [sweep_vocab.py](../scripts/sweep_vocab.py),
[compare_tiktoken.py](../scripts/compare_tiktoken.py) and [model_budget.py](../scripts/model_budget.py).
Raw outputs are in [results](../results/).
