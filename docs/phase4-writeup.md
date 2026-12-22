# Crucible Phase 4 — four ablations on S25, in 2.24 GPU-hours

**Status:** done. Repo: `github.com/hashithhh/crucible` · **Date:** 2026-09-28

Phase 4 asks what four design choices in the Phase 3 model are actually worth: the learning
rate, the warmup, dense versus mixture-of-experts, and full versus hybrid attention. It was scoped
deliberately small — one short run per question on a 6 GB laptop GPU — and this page is the result.

The [protocol](adr/0009-ablation-protocol.md) was written and committed before any run started.

---

## The protocol

- **Every run is 820 steps** — one eighth of the Phase 3 run, 53.7M tokens, about 21 minutes.
  Same config, same seed, same data order as the baseline; only the thing being tested differs.
- **The metric** is held-out loss at step 820, on complete batches from the
  2,177,071-token validation split.
- **The noise rule, fixed before any run:** the baseline was trained twice with different seeds.
  Their gap is the noise floor, and any variant closer to the baseline than that counts as **no
  difference**.

The two baselines landed at 1.8552 and 1.8585, so **the noise floor is 0.0033** — small enough
that every variant exceeded this observed gap. One pair of seeds cannot establish significance.

## Results

The [results table](../results/phase4_ablations.json) reports the loss differences at step 820.

| Variant | Held-out loss | vs baseline | Verdict | Throughput | Wall-clock |
|---|---:|---:|---|---:|---:|
| **Baseline** (Phase 3 config) | **1.8552** | — | — | 43.5k tok/s | 21.4 min |
| Learning rate 2e-4 (vs 6e-4) | 2.3268 | +0.4716 | worse | 43.6k | 21.0 min |
| No warmup (vs 200 steps) | 2.0478 | +0.1926 | worse | 43.5k | 21.0 min |
| **MoE, 4 experts, top-1** | **1.7721** | **−0.0831** | **better** | **32.9k** | **28.7 min** |
| Hybrid attention (window 128) | 1.8484 | −0.0068 | better, marginally | 43.6k | 21.3 min |

Six runs, 2.24 GPU-hours, none interrupted.

## What each one says

**Learning rate.** ADR-0008 flagged 6e-4 as the riskiest constant. The proposed
alternative, 2e-4, raised loss by 0.4716 at step 820. The shorter schedule rewards
fast initial learning. A full epoch could change the ranking.

**Warmup.** Removing the 200-step warmup raised loss by 0.1926. Without warmup, the first
optimizer steps are taken at a full learning rate while Adam's estimates still rest on a handful
of batches, and the run never makes up the damage within 820 steps. ADR-0009 predicted in advance
that a short run overstates warmup's effect, and that caveat stands.

**MoE.** Each token activates one of four full-width experts. The model has 76.6M
parameters compared with 26.2M in the dense baseline, with similar active computation
plus routing overhead. Loss fell by 0.0831 at the same step count. The experts run as separate small
matrix multiplies. Throughput fell from 43,488 to 32,933 tokens/s. The experiment
did not test whether a dense model could catch up given equal time. The experts were genuinely used: the balancing loss stayed between 1.1× and 1.5× its
perfectly-balanced value, far from the 4× that a collapse onto a single expert would give.

**Hybrid attention.** Alternating full-context layers
with layers that see only the last 128 tokens came out 0.0068 *better* — about twice the noise
floor, which clears the pre-registered rule but is too small to lean on. It ran at
about the baseline's speed, which contradicts ADR-0009's
"less attention compute": this implementation masks the full attention matrix rather than skipping
the hidden part, so no compute is saved. Getting the speed-up would need a kernel that exploits
the window. Here, hybrid attention is a result about *quality*, not efficiency.

## Limitations

- **One seed pair is one sample of the noise.** Results clearly above the floor (learning rate,
  warmup, MoE) are solid for this setup; the hybrid result is at the edge and is reported as
  marginal.
- **Short horizon.** Every number is "at 1/8 of an epoch". It ranks how fast variants learn, not
  where they would finish.
- **Scope was cut on purpose** to keep this a portfolio project: no extra seeds per variant, no
  full-length confirmations, no sweeps. Each of those would be a new decision, not a gap in this one.

## Reproduce

```
python scripts/ablate.py            # runs whatever has not finished; resumable
python scripts/ablate.py --summary  # rebuilds results/phase4_ablations.json
```

Per-run logs and results are in `results/phase4/`; the protocol is
`docs/adr/0009-ablation-protocol.md`.
