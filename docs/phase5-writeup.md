# Crucible Phase 5 — a four-point scaling study, and a Chinchilla prediction that didn't hold

**Status:** done. Repo: `github.com/hashithhh/crucible` · **Date:** 2026-09-28

Phase 5 asks how held-out loss changes with model size when each model gets Chinchilla's
compute-optimal share of data, about 20 tokens per parameter, and whether the shape matches
Chinchilla's prediction. Three new models were trained on a laptop GPU in under two hours; the
fourth point is the Phase 3 model.

The [design and prediction](adr/0010-scaling-study.md) were committed before the three new runs.

---

## The runs

| Model | Params | Tokens | Tokens/param | Held-out loss | Time |
|---|---:|---:|---:|---:|---:|
| S3 | 3.7M | 73,465,856 | 20.0 | 2.1616 | 7.7 min |
| S7 | 8.0M | 160,628,736 | 20.0 | 1.6871 | 27.9 min |
| S13 | 14.9M | 298,975,232 | 20.0 | 1.4723 | 78.3 min |
| S25 | 26.2M | 429,981,696 | 16.4 | 1.3383 | Phase 3 |

Same training recipe for every size (ADR-0008), complete validation batches, one run per size. The two short Phase 4
baselines differed by 0.0033. There were no repeat runs at each size to estimate variability here.

The [measured loss reductions](../results/phase5_scaling.json) shrink with each increase
in size, from 0.4745 to 0.2148 to 0.134.

## The prediction

Chinchilla's law is `L = E + A/N^0.34 + B/D^0.28`. Its absolute constants belong to its own data
and tokenizer, so they aren't comparable here. What does carry over is the *shape*: with data
growing in step with size (D = 20N), the law behaves like `L = E + K·N^(−γ)` with γ between 0.28
and 0.34. ADR-0010 recorded that band as the prediction before the three new runs.

**The fit gives γ = 0.7416, with a floor E = 1.0902 nats. The prediction is not confirmed.**

## Is 0.7416 real?

Four points and three fitted parameters leave one degree of freedom, and the floor and exponent
trade off against each other, so this was checked before being believed:

| Floor E held fixed at | Fitted γ | RMS error |
|---:|---:|---:|
| 0.0 | 0.244 | 0.0433 |
| 0.5 | 0.348 | 0.0347 |
| 0.8 | 0.472 | 0.0244 |
| 1.0 | 0.627 | 0.0111 |
| **1.0902 (best fit)** | **0.7416** | **0.0024** |

- At a floor of 0.5 nats the exponent is 0.348, just above the predicted band. Lower floors
  can bring the exponent into range. The tested fits at 0.5 and 0.0
  have much larger errors than the best fit.
- **The under-trained S25 point isn't responsible.** Fitting only the three models trained at
  about 20:1 gives γ = 0.791, steeper still.

TinyStories has a limited vocabulary and recurring story structures. That could explain
why the curve flattens early. Chinchilla's exponents came from web text and models
ranging from 70M to over 16B parameters. This study cannot isolate the effects of
corpus and scale or establish a universal exponent for TinyStories.

## Limitations

- **One degree of freedom.** The exponent is fragile; its sensitivity table is above so nobody has
  to take 0.7416 on trust.
- **One learning rate for all sizes.** Smaller models usually tolerate a higher learning rate, so
  S3 and S7 may be slightly handicapped — which would, if anything, *steepen* the curve, in the
  direction observed.
- **S25 at 16.4 tokens/param**, capped by the corpus. Checked above: removing it doesn't help.
- **Scope was cut on purpose:** no repeat seeds per size, no learning-rate tuning per size, no sizes above
  S25. This is a portfolio-sized study.

## Reproduce

```
python scripts/scale.py            # trains whatever has not finished; resumable
python scripts/scale.py --summary  # refits and rewrites results/phase5_scaling.json
```

Design: `docs/adr/0010-scaling-study.md`. Results, fit and sensitivity: `results/phase5_scaling.json`.
