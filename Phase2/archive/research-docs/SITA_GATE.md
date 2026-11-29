# SITA-E: size-interval assignment with predicted lengths, prespecified gate

**Recorded:** 2026-11-27, about 15:05 PST, before any SITA-E simulation result.

## Motivation

The guarded hindsight golden departs from ECT in 42% of decisions. Mostly it
sends short requests to slow-decoding devices so that fast decoders stay free
for long generations (`GOLDEN_GAP.md`). This is the queueing-theory idea of
Size-Interval Task Assignment (SITA). With high-variance job sizes, SITA cuts
the tail relative to least-work-left (which is ECT). Greedy output lengths are
hardware-independent and predictable from the serving model's prompt embedding
(out-of-fold log-service MAE 0.258), so we can assign by predicted size.

## Method (no learned weights; one scalar chosen on training traffic)

1. Sort the fleet's devices by decode rate (slowest first).
2. Size = embedding-predicted output length L̂. Choose m − 1 cutoffs on L̂
   from the training IDs outside the held fold, so that each size interval
   puts **equal utilization** on its device. Utilization is the interval
   share times the device's mean estimated service in that interval. The
   cutoffs are fully determined by training data, with no tuning.
3. At arrival, the preferred device is the one whose interval contains L̂.
   - If the preferred device's estimated completion is ≤ (1 + α) × the best
     estimated completion, send the request to the preferred device.
   - Otherwise fall back to ECT.
   - Estimated completions use the embedding service estimates.
4. α is chosen per fleet from {0.1, 0.25, 0.5, 1, 2, ∞}. The choice
   minimizes the median p95 ratio to ECT on the **development** seeds 811/823
   (training traffic only). α = ∞ is pure SITA. α = 0 equals ECT and is
   excluded.

## Evaluation

- Fresh seeds **1031/1033**, 48 cells per fleet, with the existing
  slot-mapped simulator on three fleets:
  - CPU (C1, C2, C3)
  - GPU (T4, L4A, L4B)
  - mixed (C2, C3, T4)
- Load matching follows `fleet_sim_gate.py`.

## Gate, for each fleet separately

1. SITA-E median p95 change of ≤ −3% against early ECT, GoodServe and the
   fleet's best existing candidate, each worse in ≤ 12/48 cells. The best
   existing candidates are:
   - CPU: frozen capability prior
   - GPU: EPI
   - mixed: frozen capability prior
2. On the 0.18-equivalent bursty cells, p99 and mean within +3% of ECT, and
   SLO within −2 points.

A fleet that passes gets a physical SITA-E test on a separately frozen plan.
A fleet that fails gets none, and the failure is recorded here.

## Outcome (seeds 1031/1033), about 15:15 PST: **fail on all three fleets**

The simulator-consistency check passed. ECT replayed by `simulate.replay`
matches `cap.replay` exactly, with a maximum relative p95 difference of 0.0.

| fleet | α (dev) | cutoffs L̂ (order) | vs ECT | vs GoodServe | vs best existing | verdict |
|---|---|---|---|---|---|---|
| CPU | 0.25 | 153 / 618 (C2, C1, C3) | −7.07% (10) | −10.71% (5) | prior −0.56% (21) | fail |
| GPU | 0.5 | 110 / 256 (L4A, L4B, T4) | −5.67% (14) | −33.65% (7) | EPI +0.53% (25) | fail |
| mixed | 0.1 | 31 / 200 (C2, C3, T4) | −1.58% (20) | −28.25% (9) | prior −1.02% (19) | fail |

Pure SITA (α = ∞) is far worse than ECT on every fleet: +7% to +51% on the
development seeds.

**Reading.** SITA-E has one parameter and no learned weights. It still reaches
the same level as the frozen prior on the CPU fleet and as EPI on the GPU
fleet: 5–7% better than ECT. Three unrelated one-step rules converge there.
That is evidence that one-step greedy routing saturates near 5–7% below ECT,
while the guarded golden is about 21% below. The rest of the gap is planning.
