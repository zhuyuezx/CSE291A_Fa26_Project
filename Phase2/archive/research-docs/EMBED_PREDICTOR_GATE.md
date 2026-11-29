# Serving-model length predictor + capability routing: prespecified gate

**Recorded:** 2026-11-27, about 05:30 PST, before any result on the seeds
below.

## What was found (development, already-inspected seeds 907/919)

A ridge regressor on the serving model's own last-token prompt embedding
(Qwen3.5-2B Q4_K_M, chat-templated with thinking disabled, via llama-server
`--embeddings --pooling last`), plus class, cap and prompt length, gave a
per-ID log-service MAE of **0.262** on the 1,000 EC2-measured IDs (four-fold,
out-of-fold). The frozen ridge predictor gives 0.380 and the earlier target
was ≤ 0.285. Training used folds ≠ k of those IDs plus local and extension
labels (2,909 rows). Using these out-of-fold predictions as service estimates on
cells 907/919, the per-fold capability score was −4.75% median p95 against the
same score with ridge estimates (5/48 worse), and −7.33% against early ECT.
ECT given the same embedding estimates was −4.04% against ECT, so the
predictor helps every policy. These cells are now inspected; the decision
uses new seeds.

## Candidate E

The per-fold `cap_tauinf` capability score (weights not refitted), with
every service estimate (new and queued requests) computed from the
embedding-predicted output length instead of the ridge length. Early
binding, FIFO worker queues, and the same replay as all earlier gates.

## Evaluation

New seeds **967 and 971** × rates 0.14/0.18/0.23 × steady/bursty × 4 held
folds = 48 cells. The same four-fold out-of-fold predictions are used, so a
request is always predicted by a model that never saw it.

## Gate (E must meet every item)

1. Median paired p95 change **≤ −3%** against each of: early ECT (ridge),
   GoodServe (ridge), and `cap_tauinf` (ridge), with **at most 12/48**
   regression cells against each.
2. Against **ECT given the same embedding estimates** (the predictor-matched
   baseline): median p95 change **≤ −1.5%** with **at most 16/48** regression
   cells, so the routing score adds value beyond the predictor.
3. At the 0.18 bursty target, against `cap_tauinf`: mean p99 and mean latency
   **≤ 1.03×**, and SLO no more than **2 points** lower.

If E passes, it goes to a live implementation. The router obtains the
prompt embedding from a GPU-hosted embedding endpoint; that latency is added
to dispatch overhead and reported. Then come a churn simulation, freezing,
and physical tests (CPU group, GPU group, mixed group; fixed fleet and
join/leave) against ECT, ECT+embedding, GoodServe, FIFO, Round Robin and the
frozen prior. If E fails, it is recorded as a negative result.

## Outcome (recorded 2026-11-27, about 05:45 PST): **gate not passed** (item 1)

Result file: `models/phase2/fengfei-prior-1000-20261125/embed-routing-gate-train-only.json`
(seeds 967/971). Against early ECT: −6.09% (8/48 worse). Against GoodServe:
−16.06% (4). Against `cap_tauinf`: **−1.69% (19)**, which fails item 1.
Against ECT with the same embedding estimates: −2.11% (15), which passes
item 2. At the 0.18 bursty target, p99 was 138.2 vs 139.4 s, mean 38.2 vs
37.7 s and SLO equal, which passes item 3. By load against `cap_tauinf`: 0.14
steady −2.1%, 0.14 bursty −2.5%, 0.18 steady −5.4%, 0.18 bursty −1.2%,
0.23 steady +3.8%, 0.23 bursty +0.8%. The predictor raises the margin over
ECT from −1.4% (ridge, same kind of fresh cells) to −6.1%, but it does not
clear 3% over the frozen learned score on fresh draws. Not promoted alone.

## Next prespecified candidate: EP (recorded before any result on seeds 983/991)

EP combines the two realistic information sources that target different
parts of the decomposed gap, with no new fitted parameter: (a) embedding-
predicted service for new and queued requests (candidate E), and (b) the
progress-aware remainder of each worker's running job (`progress_backlog.py`,
estimate `E[L − d | L > d]` from the training-fold class distribution times
the observed per-token time, capped by `max_tokens − d`; prefill-phase
remainder uses the embedding-predicted length). Weights are the per-fold
`cap_tauinf` weights. Evaluation uses new seeds **983 and 991**, 48 cells, with
the same gate items 1–3. Item 2's matched baseline is ECT given the same
embedding and progress information. E alone and progress alone (P0) are
reported on the same cells as ablations.

## EP outcome (recorded 2026-11-27, about 06:05 PST): **gate not passed** (item 1, against `cap_tauinf` only)

Result file: `models/phase2/fengfei-prior-1000-20261125/embed-progress-gate-train-only.json`
(seeds 983/991, 48 cells).

| Median p95 change (cells worse) | EP | E alone | P0 alone |
| --- | ---: | ---: | ---: |
| vs early ECT | **−8.54% (7)** | −7.39% (11) | −7.25% (6) |
| vs GoodServe | **−13.34% (1)** | −15.57% (3) | −11.66% (2) |
| vs `cap_tauinf` (frozen learned score) | **−1.93% (18)** | −1.53% (18) | −1.92% (19) |
| vs ECT given the same information | **−2.61% (13)** | — | — |

At the 0.18 bursty target, EP vs `cap_tauinf`: p99 137.2 vs 139.8 s, mean 37.5 vs
37.9 s, SLO 47.3% vs 49.0% (within 2 points). Items 2 and 3 pass. Item 1
passes against ECT and GoodServe but fails against our own frozen score.
The two information sources are not additive against the frozen score;
each alone gives about −1.5% to −1.9% and together −1.9%. Against the
external baselines the combined system is clearly stronger than the frozen
score was (−8.5% vs ECT here, against about −1% to −5% for the frozen score on
earlier fresh draws).
