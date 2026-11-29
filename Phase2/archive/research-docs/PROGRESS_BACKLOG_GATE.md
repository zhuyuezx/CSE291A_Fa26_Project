# Progress-aware backlog: prespecified training-only gate

**Recorded:** 2026-11-26, about 17:50 PST, before any result on the evaluation
seeds below.

## Motivation (diagnostics on seeds 907/919, which are excluded from this gate)

`golden_gap.py`: the best-found guarded hindsight schedule is −21.3% median p95
versus ECT. The per-fold capability score closes 13% of that gap.
`info_decomposition.py`: giving the score each worker's *true* remaining work
closes 52%; the running job's true remainder alone closes 36%, and the new
request's true service closes only 14%. A live router can observe how many
tokens the running job has streamed. `progress_backlog.py` turns that
observation into an estimate, `E[L − d | L > d]` from the training-fold class
distribution times the observed per-token time, capped by `max_tokens − d`.
With the frozen weights it closed 22% of the gap (−4.0% vs ECT), but only
−0.24% (23/48 worse) against the capability score. The perfect-information
upper bound for this signal was −4.33% against the score. The weights were
fitted under the old backlog estimate, so this gate refits them.

## Candidate P

The capability score's 14 coefficients are refitted per outer fold with the
same constrained random search (120 candidates) and the same tail loss, on
the inner folds' 300-request traces (seeds 811/823). The only change is that
replay and dispatch use the progress-aware running-job backlog. Queued jobs
keep point estimates; routing stays early binding with FIFO worker queues.
P0, the frozen per-fold weights with the progress backlog, is reported as an
ablation.

## Evaluation

New seeds **941 and 953**, never used before, × rates 0.14/0.18/0.23 ×
steady/bursty × 4 held folds = 48 cells. The held folds reuse measured
training IDs, so these are new arrival and selection draws, not new prompts.

## Gate (identical thresholds to earlier gates; P must meet every item)

1. Median paired p95 change **≤ −3%** against each of: early ECT, GoodServe,
   and `cap_tauinf` (per-fold frozen-protocol weights, plain backlog).
2. **At most 12 of 48** p95 regression cells against each.
3. At the 0.18 bursty target, mean p99 and mean latency **no more than 3%
   above** `cap_tauinf`, and SLO **no more than 2 points below** it.

A pass qualifies P for a live router implementation (the router already
parses streamed `timings.predicted_n`), a churn simulation, freezing and the
secondary physical replication. A fail is recorded as a negative result.

## Outcome (recorded 2026-11-26, about 18:10 PST): **gate not passed**

Result file: `models/phase2/fengfei-prior-1000-20261125/progress-backlog-gate-train-only.json`
(seeds 941/953, 48 cells).

| Candidate | vs early ECT | vs GoodServe | vs `cap_tauinf` |
| --- | ---: | ---: | ---: |
| **P** (refitted, progress backlog) | −4.94% (16 worse) | −15.65% (6) | **−1.76% (16)** |
| P0 (frozen weights, progress backlog) | −5.08% (13) | −14.64% (5) | −2.82% (19) |
| `cap_tauinf` | −2.08% (19) | −13.91% (5) | 0 |

P fails item 1 (−1.76% > −3%) and item 2 (16 > 12 regressions versus ECT and
versus `cap_tauinf`). Item 3 passes: target p99 ×0.997, mean ×1.008, SLO −1.0
points. The progress-aware running-job estimate gives a **consistent but
small** p95 gain of about 2–3% over the frozen score, smaller than the
4.3% perfect-information bound for this signal. Refitting did not help: the
per-fold weights varied widely (for example, the short-request decode price
ranged from 1.05 to 8.31), which indicates that the random search overfits
inner-trace noise. Not promoted.
