# Bounded-commitment routing: prespecified training-only gate

**Recorded:** 2026-11-26, about 11:55 PST, *before* the full nested screen
(`late_binding_development.py`, 120 candidates per configuration) reported
any held-out result. Only a smoke run with 1–2 candidates, whose numbers
carry no information, had completed. The exploratory scratch screen run
earlier the same day used the frozen in-sample weights and the older
estimate-based commit rule; that is why this gate exists.

Two full runs were stopped before printing any held-out result: the first
used the estimate-based commit rule, which was then corrected to observable
idleness; the second used a scan too slow to finish in time (about 2.5 s per
replay). It was replaced at about 12:30 PST by a vectorized replay. On 48
training-trace replays (rates 0.18 and 0.23) and in the unit tests, that
replay returned results identical to the original scan. The gate below is
unchanged.

## Motivation

All 14 coefficients of the frozen score are applied at arrival (early
binding). A short-predicted job that overruns keeps its worker busy while its
*estimated* remaining work is zero, so later requests commit behind it. The
candidate holds requests centrally and commits a request only when its target
worker is observably idle, or, if `tau > 0`, when the estimated backlog is at
most `tau`. In `wait` mode it waits for the best-scoring worker; in `conserve`
mode it commits to the best-scoring *committable* worker. Late binding itself
is classic (for example, Sparrow and join-idle-queue), so ECT with late
binding is a **mandatory baseline**, not a contribution.

## Protocol

Four request-ID folds of the 1,000 matched training IDs. For each held fold,
14 coefficients are refitted for every configuration (`tau` in {0, 5, 15, 30} s ×
{wait, conserve}, plus the early-binding `tau = inf`) on 300-request traces from
the other three folds. The configuration is chosen per fold by inner training
loss only. The held fold supplies 12 evaluation traces of 400 requests (two
seeds × rates 0.14/0.18/0.23 × steady/bursty), 48 cells in total. No frozen
final-test ID or outcome is read.

## Gate (the per-fold selected candidate must meet every item)

1. Median paired p95 change **≤ −3%** against each of: early ECT, ECT with
   late binding (the better of `wait`/`conserve` at `tau = 0` by median), and the
   nested early-binding 14-coefficient refit (`cap_tauinf`).
2. **At most 12 of 48** cells with a p95 regression against each of those three.
3. At the intended 0.18 requests/s bursty load, the eight-cell mean p99 and
   mean latency are each **no more than 3% above** `cap_tauinf`, and the SLO
   attainment is **no more than 2 percentage points below** it.

If the candidate fails, it is recorded as a negative result. Results of
ECT with late binding are reported either way, because they change the fair
baseline for any claim against early-binding ECT. Passing this simulation
gate only qualifies the method for a churn simulation and a fresh, untouched
physical trace. It is not physical evidence and does not alter the frozen
main comparison.

## Outcome (recorded 2026-11-26, about 12:55 PST): **gate not passed**

Full nested result: `models/phase2/fengfei-prior-1000-20261125/late-binding-crossfold-train-only.json`.
Inner training loss selected `wait` mode with `tau` = 5 s (folds 0, 1) and 15 s
(folds 2, 3). Held-out results over 48 cells:

| Selected candidate vs | Median p95 change | p95 regression cells | Item |
| --- | ---: | ---: | --- |
| Early ECT | −7.88% | 6/48 | passes |
| ECT, late binding, `wait`, `tau = 0` (the better ECT late-binding variant) | −17.41% | 1/48 | passes |
| Early-binding 14-coefficient refit (`cap_tauinf`) | **−1.97%** | **17/48** | **fails items 1 and 2** |

At the 0.18 requests/s bursty target, against `cap_tauinf` the candidate had
p99 ×0.980, mean ×0.892 and SLO +3.5 points, so item 3 passes. Its p95 gain
over the early-binding learned score is too small and too inconsistent, so it
is **not promoted**. It may be reported only as a negative/secondary-metric
ablation.

The more informative finding concerns the baselines. With commit defined by
**observable idleness**, *pure* late binding hurts on this heterogeneous fleet:
ECT `wait`/`tau = 0` was **+11.7%** median p95 versus early ECT (42/48 worse),
and work-conserving ECT `conserve`/`tau = 0` was **+27.8%** (43/48 worse). Every
`conserve` capability configuration was also 19–40% worse than early ECT.
Committing a long generation to whichever worker happens to be idle,
typically the slow-decoding C2, outweighs the benefit of not queuing behind an
uncertain job. The −6.7% ECT gain in the earlier exploratory scratch screen
came from its estimate-based rule, which committed when the *estimated*
backlog reached zero. That rule effectively queues behind nearly finished
jobs; it is not true late binding. Early binding, which lets a request reserve
the right worker in advance, is therefore a strong design for these CPUs.
