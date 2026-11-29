# Rollout with length uncertainty (RO-U): prespecified gate

**Recorded:** 2026-11-27, about 20:15 PST, before any RO-U result.

## Motivation

On the CPU fleet, physical RO-G improved p95 by only 4% vs ECT, and its p99
was worse (`UNIFIED_GATE.md`, physical result). Its worst requests were short
ones that queued behind long requests whose length the predictor had
underestimated, on the slowest decoder. RO-G treats every length as a point
estimate, both for the new request and for queued and running jobs, so the
β guard cannot see the risk.

## Method: RO-U

RO-U is RO-G (K = 16, H = 20, squared cost, ECT base policy in the rollout,
β = 0.25 guard on point estimates, sampled futures from the training pool)
with one change. In every sampled future, the **lengths are sampled from the
predictor's error distribution** instead of fixed at the point estimate:

- Residuals ε = log1p(true length) − log1p(out-of-fold prediction), per
  class, are taken from the training IDs outside the held fold. The true
  length is the median measured output across devices. Classes with fewer
  than 20 IDs use the pooled residuals.
- **New request and queued jobs:** L = clip(expm1(prediction + ε), 1, cap). The
  same draw is used for every candidate device (common random numbers).
- **Running job** that has run e seconds: its total service is resampled until
  it exceeds e (up to 20 draws), and its remainder is the sample minus e. If
  no draw exceeds e, the remainder is 10% of e. A job that has already run
  long is therefore expected to run longer. This gives progress-awareness
  from elapsed time alone.
- **Sampled future requests:** their pool lengths get the same residual noise.

Nothing is tuned: β, K, H and the cost are inherited from RO-G.

## Evaluation and gate

- Fresh seeds **1087/1091**, 48 cells per combination.
- The combinations are the same 9 as `UNIFIED_GATE.md`: CPU, GPU and mixed
  fleets × {fixed, join, leave}, with the fastest device churning at request
  200 and leave at 0.56 × rate.
- The slow-device churn variants used physically (GPU: L4B; mixed: C3) are
  reported as an extra check.

For **every** combination:
1. Median p95 change ≤ −3% against ECT and against GoodServe, each worse in
   ≤ 12/48 cells.
2. On the target cells, p99 and mean within +3% of ECT, and SLO within −2
   points.

Also reported: RO-U vs RO-G on the same cells. If RO-U passes all 9, **and** is
not worse than RO-G on median p95 in more than 2 of the 9 combinations, RO-U
replaces RO-G for the physical tests that have not yet run. Otherwise RO-G
stays frozen.

## Implementation sanity check (development seeds 811/823, CPU fixed fleet, no choice made)

`replay_state` reproduces `simulate.replay` exactly under ECT (maximum
difference 0.0 s). RO-U was −10.34% vs ECT (2 cells worse) and −0.78% vs RO-G.

## Outcome (fresh seeds 1087/1091), about 20:40 PST

ECT consistency is exactly 0.0 in every run. All 9 gate combinations **and**
all 4 slow-device churn checks pass. Changes are median p95 (cells worse out
of 48).

| fleet × scenario | RO-U vs ECT | RO-U vs GoodServe | RO-U vs RO-G | RO-G vs ECT (same cells) |
|---|---|---|---|---|
| CPU fixed | −9.51% (2) | −18.21% (1) | +0.10% (24) | −9.53% (6) |
| CPU join | −13.48% (0) | −12.83% (1) | +1.01% (26) | −13.94% (1) |
| CPU leave | −9.45% (7) | −14.08% (4) | −1.21% (13) | −7.69% (9) |
| GPU fixed | −7.40% (8) | −27.60% (1) | 0.00% (23) | −6.89% (7) |
| GPU join | −7.82% (3) | −7.74% (4) | −0.88% (21) | −6.38% (2) |
| GPU leave | −5.89% (6) | −7.84% (2) | −1.85% (18) | −4.37% (10) |
| mixed fixed | −7.72% (7) | −31.58% (1) | +0.96% (26) | −10.22% (8) |
| mixed join | −14.65% (0) | −14.84% (0) | −1.98% (17) | −13.60% (2) |
| mixed leave | −12.36% (0) | −15.30% (0) | −0.45% (20) | −12.45% (1) |
| GPU slow join (L4B) | −5.29% (12) | −22.36% (1) | 0.00% (22) | −5.87% (11) |
| GPU slow leave (L4B) | −8.89% (7) | −23.02% (3) | 0.00% (21) | −8.60% (5) |
| mixed slow join (C3) | −4.89% (7) | −13.57% (6) | −0.37% (16) | −4.37% (10) |
| mixed slow leave (C3) | −7.79% (8) | −14.24% (4) | −0.04% (23) | −6.53% (7) |

**Replacement rule.** RO-U is worse than RO-G on median p95 in **3** of the 9
gate combinations (CPU fixed +0.10%, CPU join +1.01%, mixed fixed +0.96%). The
prespecified limit is 2, so **RO-G stays frozen** for the remaining physical
tests. All RO-U vs RO-G differences are within ±2%.

**RO-G replicated.** On this independent seed set, RO-G itself passes all 9 gate
combinations and all 4 slow-churn checks, including GPU fixed (−6.89%, 7/48).
Its earlier GPU-fixed failure (16/48 cells worse on seeds 1051/1061) was not
repeated. Across two fresh seed sets, RO-G has passed 17 of 18 gate
combinations.

**Reading.** In simulation, modeling length uncertainty adds nothing
measurable. The simulator's length errors come from the training-distribution
out-of-fold predictor, so they are probably milder than the physical
secondary-chat trace, where long outputs were badly underestimated. The
simulation therefore cannot reproduce the physical failure mode. Judging
whether RO-U helps under that shift would need a physical A/B, which is
outside this gate.
