# Physical test of EP on the CPU group: prespecified protocol

**Recorded:** 2026-11-27, about 07:45 PST, before any physical EP request.
The user chose to advance EP to physical testing (option B). In simulation EP
was −8.5% median p95 against early ECT and −13.3% against GoodServe, but only
−1.9% against the frozen capability prior (below the 3% development gate;
`EMBED_PREDICTOR_GATE.md`). The physical test therefore compares EP with the
frozen prior directly.

## Frozen inputs

- **Plan:** the never-run secondary chat plan
  (`models/phase2/fengfei-secondary-chat-20261125/plan.json`, SHA-256
  `98fa4de8…`): 1,000 requests at 0.18 requests/s, bursty, last arrival at
  92.5 min. It has zero ID or prompt overlap with the training IDs, the first
  test, and every length-label extension prompt. Its mix is more math- and
  knowledge-heavy than the main test (100 chat, 30 instruction, 60 code).
- **EP bundle:** `models/phase2/fengfei-ep-frozen-20261127/ep-bundle.json`.
  It contains the embedding ridge predictor (fitted on 5,509 training-only
  labels; out-of-fold log-service MAE 0.258 on the EC2-measured IDs), the
  class length distributions for the progress remainder, and the endpoints
  (template at the T4 `:8080`, embedding at the T4 `:8081`). It also pins the
  SHA-256 of the plan, the baseline models and the capability model.
- **Fleet:** C1/C2/C3 (fixed). The T4 serves only templates and embeddings in
  this group and runs no generation.
- **Capability weights:** the frozen `capability.json`, not refitted.

## Policies (run sequentially under the fleet lock, same arrivals)

1. `ect` (ridge estimates)
2. `tail-capability-prior` (frozen learned score)
3. `ep-capability` (**EP**)
4. `ep-ect` (ECT with EP's information)
5. `goodserve-dispatch`

## Primary outcome and reporting

Scheduled-arrival-to-last-token p95. Also reported: p99, mean, SLO ≤ 25 s,
TTFT, worker wait, throughput, router dispatch and decision p95 (including
the embedding call), the embedding latency distribution, completion,
reference-supported quality, and 100-request windows. The paired 50-request
block intervals are descriptive, as before. EP is reported as **better than a
policy on this trace only if** its p95 is lower **and** the block interval of
the difference excludes zero. Otherwise the result is reported as
indistinguishable. No policy, weight or predictor changes after the first EP
request. Join and leave scenarios follow with the same rule, on separately
frozen plans.

## Decision after the fixed-fleet series (2026-11-27, about 15:00 PST)

On this trace neither EP nor EPI (`ep-ect`) was distinguishably better than
early ECT or the frozen capability prior:

| policy | p95 |
|---|---|
| ECT | 77.79 s |
| frozen prior | 69.50 s |
| EP | 74.49 s |
| EPI | 84.54 s |

The frozen prior beat ECT, with a 50-block interval of [−25.5, −0.3] s.

Under the replication-gating rule, the user decided **not** to run CPU join/leave
tests for EP or EPI. The frozen prior's CPU join and leave results already
exist (`FROZEN_CHURN_RESULTS.md`).

## Final CPU fixed-fleet result (all five policies, 1,000/1,000 each, about 15:35 PST)

The trace is the never-run secondary chat plan (`98fa4de8…`). Every run was
verified against the plan: same IDs, same arrivals, 0 failures. The raw
report is in `models/phase2/fengfei-ep-eval-20261127/cpu-fixed-report.json`.

| policy | p95 s | p99 s | mean s | SLO ≤ 25 s | router decision p95 |
|---|---|---|---|---|---|
| ECT | 77.79 | 114.09 | 24.71 | 64.4% | 0.04 ms |
| GoodServe | 87.96 | 118.14 | 27.28 | 59.7% | 0.05 ms |
| **frozen capability prior** | **69.50** | 103.28 | **22.02** | **66.7%** | 0.07 ms |
| EP | 74.49 | **101.40** | 22.97 | 66.5% | 510 ms |
| EPI (`ep-ect`) | 84.54 | 109.15 | 26.47 | 58.3% | 517 ms |

**Decision rule.** EP is better only if its p95 is lower and the paired 50-block
interval excludes zero.

| EP against | p95 change | 50-block interval | verdict |
|---|---|---|---|
| ECT | −4.2% | [−20.8, +6.4] s | indistinguishable |
| GoodServe | −15.3% | [−25.2, +3.4] s | indistinguishable |
| frozen prior | +7.2% | [−4.8, +14.4] s | indistinguishable |
| EPI | −11.9% | [−20.1, +3.6] s | indistinguishable |

**The frozen prior beats ECT on this second independent trace.** Its p95 is
lower by 8.29 s, with a 50-block interval of [−25.5, −0.3] s. It is also 18.5 s
lower than GoodServe, with interval [−33.9, +1.8] s.

**Caveat.** In this CPU series, EP and EPI made the embedding call inside the
router lock. The GPU and mixed fleets use the prefetch implementation. No
CPU join/leave runs for EP or EPI, by the user's decision.
