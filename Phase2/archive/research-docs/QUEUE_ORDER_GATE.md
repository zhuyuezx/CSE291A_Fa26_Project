# Per-worker queue ordering with aging: prespecified training-only gate

**Recorded:** 2026-11-26, about 15:30 PST, before any held-out result for this
candidate. It follows two train-only diagnostics
(`headroom_diagnostics.py`, `headroom-diagnostics-train-only.json`) on the same
48 development cells used for the earlier gates:

- **Perfect service knowledge** improved the per-fold capability score's median
  p95 by only 6.7% (7/48 worse). That is an upper bound on what better output
  prediction alone could buy.
- **Nonpreemptive shortest-predicted-first ordering inside each worker queue**
  (early binding unchanged) changed median p95 by −2.7% against the capability
  score (14/48 worse). At the 0.18 bursty target, mean fell from 40.4 to 31.5 s
  and SLO rose from 47.4% to 60.1%, but p99 rose from 149 to 208 s because long
  jobs starved.

These diagnostics looked at the evaluation cells, so this gate is decided on
those cells **only after a nested parameter choice**. The diagnostics
motivated the design family; they did not set its parameter.

## Candidate Q

Routing is the per-fold early-binding capability score (`cap_tauinf` weights,
already fitted on the inner folds). Each worker serves its own committed
queue in ascending order of `estimated service − alpha × time waited`
(nonpreemptive; a request still runs entirely on its assigned worker).
`alpha = 0` is pure shortest-first, and a very large `alpha` is FIFO. The score's
backlog for each worker is one of:

- `total`: the running remainder plus all queued estimates, as before;
- `ahead`: the running remainder plus the queued estimates that currently sort
  ahead of the new request.

For each outer fold, `(alpha, backlog)` is chosen from alpha ∈ {0.05, 0.1, 0.2,
0.5, 1, 2} × {total, ahead} by the same tail loss on the inner folds' 300-request
training traces, using that fold's own references. FIFO (`alpha = ∞`) is
included in the grid, so selection can fall back to the frozen behavior.
Weights are **not** refitted in this round.

## Gate (identical thresholds)

1. Median paired p95 change **≤ −3%** against each of: early ECT, GoodServe, and
   `cap_tauinf` (FIFO queues).
2. **At most 12 of 48** cells with a p95 regression against each of those three.
3. At the 0.18 bursty target, the eight-cell mean p99 and mean latency are
   **no more than 3% above** `cap_tauinf`, and the SLO attainment is **no more
   than 2 points below** it.

Item 3 specifically guards against the starvation that the shortest-first
diagnostic showed. Passing qualifies Q for a churn simulation, a live router
implementation, and a fresh physical replication. It is not physical
evidence.

## Outcome (recorded 2026-11-26, about 15:40 PST): **gate not passed**

Result file: `models/phase2/fengfei-prior-1000-20261125/queue-order-crossfold-train-only.json`.
The inner tail loss chose near-FIFO aging (`alpha` = 1, 2, 2, 0.5, all with the
`total` backlog). On the held-out cells Q was −6.26% against early ECT (8 worse)
and −14.19% against GoodServe (2), but **0.00% against `cap_tauinf` (17 worse)**,
so it fails items 1 and 2. No grid point reached −3% against `cap_tauinf`.

There is a clear trade-off across the grid (0.18 bursty target, eight-cell
means; `cap_tauinf`: p95 110.1 s, p99 149.3 s, mean 40.4 s, SLO 47.4%):

| alpha (total backlog) | p95 vs `cap_tauinf` (median, cells worse) | target mean | target SLO | target p99 |
| --- | ---: | ---: | ---: | ---: |
| 0.05 | −1.01% (19) | 32.0 s | 59.3% | 192.3 s |
| 0.2 | +0.11% (24) | 33.2 s | 56.1% | 163.3 s |
| 0.5 | −0.11% (19) | 36.2 s | 52.1% | 147.7 s |
| 2.0 | 0.00% (16) | 38.9 s | 49.4% | 146.7 s |

Aging buys large mean and SLO gains at a roughly fixed p95, paid for in p99
when `alpha` is small. It does not move the primary p95 metric.
