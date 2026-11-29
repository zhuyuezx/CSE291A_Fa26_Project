# Multi-objective queue-ordering gate (prespecified)

**Recorded:** 2026-11-26, about 15:50 PST. The user chose this after three
p95-only candidates failed (`LATE_BINDING_GATE.md`, `TAIL_RISK_GATE.md`,
`QUEUE_ORDER_GATE.md`). The aging-order idea and its trade-off were noticed on
the earlier 48 development cells, which are therefore **not used** for this
decision. The gate is evaluated on **new evaluation traces**, generated with
seeds 907 and 919, which no earlier screen used. They resample the same four
held request-ID folds, because no unused measured training IDs remain, so
these traces are new arrival and request-selection draws, not new prompts.

## Candidate M

Routing is unchanged: the per-fold early-binding capability score
(`cap_tauinf` weights fitted on the inner folds). Each worker serves its
committed queue in ascending order of `estimate − alpha × time waited`
(nonpreemptive). The score uses the `total` backlog. For each outer fold,
`alpha` is chosen from {0.05, 0.1, 0.2, 0.5, 1, 2, ∞ (FIFO)} on the inner folds'
300-request training traces (seeds 811 and 823), by a fixed rule:

- Compute, for each `alpha`, the mean over inner traces of the candidate/FIFO
  ratios for p95, p99 and mean latency.
- Feasible means a mean p95 ratio ≤ 1.00 and a mean p99 ratio ≤ 1.02.
- Choose the feasible `alpha` with the lowest mean-latency ratio. FIFO is always
  feasible, so the rule falls back to the frozen behavior.

## Gate on the new 48 cells (M must meet every item)

Against `cap_tauinf` (FIFO queues, the frozen protocol):

1. **p95 not worse:** median paired p95 change ≤ **+1.0%**.
2. **p99 not worse:** median paired p99 change ≤ **+3.0%**, and the 0.18 bursty
   eight-cell mean p99 ≤ **1.03 ×** that of `cap_tauinf`.
3. **Material benefit:** median paired mean-latency change ≤ **−5.0%**, and the
   0.18 bursty eight-cell SLO attainment at least **+2.0 percentage points**.

Against the baselines:

4. Median paired p95 change ≤ **−3%** against both early ECT and GoodServe, with
   at most **12/48** p95 regression cells against each.

If M passes, it goes to a churn simulation and a live router implementation
(per-worker priority release, with unit tests and decision-overhead
measurement). It is then frozen and replicated physically on the never-run
secondary chat plan, next to ECT and the frozen prior, with the user's
confirmation before the remote launch. It does not alter the frozen main
comparison, and its claim would be a multi-objective improvement (mean/SLO
at unchanged tail), not a p95 improvement.

## Outcome (recorded 2026-11-26, about 16:00 PST): **gate not passed**

Result file: `models/phase2/fengfei-prior-1000-20261125/multi-objective-gate-train-only.json`.
The prespecified rule chose `alpha` = 0.5, 0.5, 1, 0.5. On the 48 new cells
(seeds 907/919):

| Item | Requirement | Observed | Pass |
| --- | --- | --- | --- |
| 1 | median p95 change vs `cap_tauinf` ≤ +1.0% | −0.69% | yes |
| 2 | median p99 change ≤ +3.0%; target p99 ≤ 1.03× | +0.73%; 1.027× | yes |
| 3 | median mean change ≤ −5.0%; target SLO ≥ +2.0 pts | **−4.56%**; +4.6 pts | **no** |
| 4 | p95 ≤ −3% vs ECT and GoodServe, ≤ 12/48 worse each | ECT −3.29% with **16/48** worse; GoodServe −8.35% (7) | **no** |

M is **not promoted**. It narrowly misses the mean-latency threshold. It also
fails the baseline item, and that is largely inherited: on these new cells
the frozen-protocol learned score itself (`alpha = ∞`) was only **−1.40%**
against early ECT, with **17/48** cells worse, compared with −5.32% (13/48) on
the earlier development cells. On fresh draws, the learned score's simulated
advantage over ECT is smaller and less consistent than the earlier cells
suggested. This matches the physical main result (−2.9%, descriptive
interval crossing zero).
