# CPU routing evaluation status (November 26, 2026)

This is a progress ledger for the `fengfei` branch. The comparison remains
open until the fixed-fleet, C3-withdrawal, and C4-join reports have been
generated from complete raw requests and checked against their frozen plans.
The user approved a **$35** experiment cap; the AWS role cannot read the
account bill, so [the cost projection](FROZEN_EVAL_RUNBOOK.md) is only an
estimate. C4 stays stopped until the C3-withdrawal series finishes.

| Requirement | Current evidence | Status |
| --- | --- | --- |
| Course alignment and recent literature | [Objective](OBJECTIVE.md), [review](../reference/device-routing-literature.md), [adaptation audit](SOTA_ADAPTATION_AUDIT.md) | Defined; a strong novelty claim remains conditional on physical results. |
| Disjoint measured prior | [1,000-ID verification](../models/phase2/fengfei-prior-1000-20261125/verification.json), [frozen model](../models/phase2/fengfei-final-frozen-20261125/capability.json) | Complete for C1/C2/C3. |
| Optimistic p95 headroom | [reconstruction](../models/phase2/fengfei-final-eval-20261125/full-hindsight-diagnostic-refined.json), [assumptions](TAIL_HEADROOM.md) | Best-found diagnostic, not a proven optimum or attainable online bound. |
| Fixed three-CPU full 1,000 | [verified report](FROZEN_MAIN_RESULTS.md), [raw results](../models/phase2/fengfei-final-eval-20261125/), [runbook](FROZEN_EVAL_RUNBOOK.md) | All nine 1,000-request physical policies complete and matched to the frozen plan. The preselected fixed prior is the provisional multi-metric choice, but its small p95 gain is not robustly established. |
| Recent-paper CPU routing adaptations | [400-request table](FROZEN_PREFIX_RESULTS.md), [implementation boundary](SOTA_ADAPTATION_AUDIT.md) | Lodestar, Freshness-Aware, and QUARTZ all 400/400 complete and locally verified. These are not full-system reproductions. |
| Batched online correctness | [full report](FROZEN_MAIN_RESULTS.md), [online diagnostic](ONLINE_POSTHOC_DIAGNOSTIC.md) | Both online policies have nine verified factual 100-request updates. Capability online regressed to 69.93 s p95; direct online reached 64.90 s p95 but had worse p99, mean and SLO than the selected fixed prior. |
| Quality, routing overhead, and uncertainty | [full report](FROZEN_MAIN_RESULTS.md), [quality scorer](quality_comparison.py), [paired trace sensitivity](paired_trace_uncertainty.py) | The fixed-fleet report includes all twelve policies (nine full traces and three 400-request recent-paper adaptations). The full trace has 690/1,000 requests with supported automatic answer scorers. Paired block sensitivity is descriptive and cannot substitute for independent physical repeats. |
| C3 graceful withdrawal | [frozen leave plan](../models/phase2/fengfei-final-frozen-20261125/leave1000-rate10-plan.json), [boundary tests](test_router_churn.py) | All six policies completed 1,000/1,000 (Nov 26). Each was synced and checked locally: complete request IDs and no C3 assignment after index 500; the online run has checkpoints v00–v09. After-withdrawal p95: ECT 96.89 s, FIFO 108.38 s, Round Robin 156.18 s, GoodServe 98.57 s, fixed prior **86.32 s**, prior+online 101.00 s (descriptive, one trace). This is a separate 0.10 requests/s regime. |
| C4 admission | [one-probe collector](collect_quick_cpu_anchor.py), [join report logic](frozen_churn_report.py) | Started Nov 26, 17:21 PST, after the C3 leave series completed. The EC2 start did not restart the model server (a transient `systemd-run` unit), so it was started manually with the current fleet flags: `--threads 2 --parallel 4 --ctx-size 16384 --kv-unified --cache-ram 0 --metrics`, build `b1-44c20b1`, model SHA-256 `aaf42c8b…`. Earlier C4 runs had used no `--kv-unified` (and on Nov 23 `--cache-ram 0` only); the new flags match C1–C3 and the post-OOM C3 fix. The fresh quick anchor was taken after this start, so router estimates reflect this configuration. Historical C4 measurements informed development simulations, so this is not wholly unseen hardware. |
| Final method selection | [fixed-fleet report](FROZEN_MAIN_RESULTS.md), [churn report generator](frozen_churn_report.py) | Fixed-fleet provisional choice documented; final selection remains pending C3 withdrawal and C4 admission. No broad SOTA superiority claim is supported. |

The complete fixed-fleet comparison has ECT at **66.95 s** p95, fixed
14-coefficient capability prior at **65.00 s**, capability online at
**69.93 s**, 12-coefficient direct prior at **65.70 s**, and direct online at
**64.90 s**. The preselected fixed capability prior is the provisional
multi-metric choice: direct online's 0.10 s p95 edge comes with worse p99,
mean latency and 25-second SLO attainment. The fixed prior's 2.9% p95 gain
over ECT has a descriptive block-resampling interval crossing zero; neither
it nor the direct online result establishes a repeatable tail advantage.
The frozen 12-coefficient direct-score prior completed **1,000/1,000** with
**65.70 s p95**, **96.06 s p99**, **19.96 s mean**, **69.9% SLO attainment**,
and **0.065 ms dispatch p95**. Its p95 is 1.25 s below ECT and 0.70 s above
the 14-coefficient capability prior. Paired 50-request block descriptive
intervals cross zero for both comparisons (direct minus ECT
**[-7.32, +4.33] s**; capability minus direct **[-8.51, +2.70] s**), so this
one trace does not establish a reliable p95 difference between the two learned
scores. Churn results remain pending.
Both online ablations completed all nine factual 100-request updates. The
direct-score online run reached **64.90 s p95**, **108.43 s p99**, **20.80 s
mean**, and **69.6% SLO attainment**. Its 0.10 s p95 edge over fixed
capability prior comes with worse p99, mean, and SLO. Checkpoint timing,
observed versions, and the learning curve are in the
[verified report](FROZEN_MAIN_RESULTS.md).
The exploratory request-relative GoodServe adaptation completed 1,000/1,000
with **87.34 s p95**, **55.2% SLO attainment**, and **0.048 ms dispatch p95**;
it does not beat ECT or the fixed prior on this trace. Its 50-request block
descriptive p95-difference interval against ECT is **[+0.59, +28.40] s**.
[Exact trace calculations](TAIL_HEADROOM.md) and
[full request records](../models/phase2/fengfei-final-eval-20261125/main-baselines/goodserve-request-weakest/).

The fifteen locally synced policies (nine full traces, three 400-request
adaptations, and three completed C3-withdrawal replays) total **24.377 scored
machine-fleet hours**, or approximately **$13.76 of EC2 instance compute** at
the recorded fleet rates. This
excludes prior-learning runs, warm-up, idle time,
storage, public IPv4, and other account activity. The school role does not
expose the bill, so the $35 cap is monitored with estimates rather than a
verified account total. [Machine-readable ledger](../models/phase2/fengfei-final-eval-20261125/scored-compute-ledger.json).

At the frozen arrival horizons, the remaining three withdrawal replays and six
C4-admission replays add roughly **$11–13** of scored instance compute, placing
the completed scored series near **$25–27**. Prior collection, warm-up, idle
hours, EBS, public IPv4 and unrelated account use are additional. This
projection does not certify that the actual AWS bill will stay below $35;
C4 remains stopped until the withdrawal series ends.

The completed withdrawal replays have matched request IDs and the same frozen
0.10-request/s arrivals. Each has 1,000 successful responses; request indices
501–999 were assigned only to C1 or C2. Their after-withdrawal results are:

| Policy | Before-withdrawal p95 s | After-withdrawal p95 s | After p99 s | After mean s | After SLO <=25 s % |
| --- | ---: | ---: | ---: | ---: | ---: |
| ECT | 52.93 | 96.89 | 129.46 | 29.27 | 61.1 |
| FIFO | 61.97 | 108.38 | 148.75 | 34.85 | 50.7 |
| Round Robin | 147.51 | 156.18 | 229.10 | 51.92 | 43.3 |

These are preliminary rows, not the complete six-policy churn comparison.
Before and after are different request-index slices with queues carried across
the boundary; their difference is not an isolated effect of withdrawing C3.
An automatic quality check on the same 1,000 IDs found QA exact match of
**58.2% / 58.5% / 58.8%** and multiple-choice accuracy of
**81.1% / 80.0% / 81.1%** for ECT / FIFO / Round Robin, respectively.
Strict GSM8K final-answer accuracy was only **5.0% / 4.3% / 4.3%**;
unsupported tasks remain unscored. This limited scorer coverage does not
establish general answer-quality equivalence.
The descriptive paired 50-request block p95-difference intervals versus ECT
are **[-5.63, +35.94] s** for FIFO and **[+36.71, +84.54] s** for Round Robin.
They resample the recorded latencies without replaying queue interactions or
EC2 drift, so they are not causal confidence intervals.
The final report will add quality, overhead, online update records, and
descriptive paired sensitivity; these 0.10-request/s rows must not be compared
as absolute latencies with the 0.18-request/s fixed-fleet table.

For the exact first 400 requests used by the recent-paper adaptations, the
completed ECT and capability-prior replays have **77.21 s** and **77.40 s**
end-to-end p95, respectively. Their difference is negligible on this prefix;
the prior has **64.2%** versus ECT's **62.0%** 25-second SLO attainment.
The 50-request block descriptive interval for prior minus ECT p95 is
**[-32.32, +12.10] s**, far too wide for a superiority claim.
[Prefix metrics](../models/phase2/fengfei-final-eval-20261125/prefix400-reference.json)
and [paired sensitivity](../models/phase2/fengfei-final-eval-20261125/paired-prefix400-ect-prior-bootstrap.json).

The completed Lodestar-style TTFT MLP CPU adaptation has **149.37 s**
end-to-end p95, **135.71 s** TTFT p95, **39.75%** SLO attainment and
**0.231 ms** router decision p95 on the same 400-request prefix. Its worker
wait p95 is **130.36 s**, versus **60.28 s** for ECT and **59.67 s** for the
prior; mean output length is lower than either reference, so aggregate
output volume alone does not explain the gap. The 50-request block
descriptive p95 difference against ECT is **[+38.04, +81.74] s**. This
is evidence about the explicitly limited CPU routing adaptation, not the
complete Lodestar serving system.
[Raw records](../models/phase2/fengfei-final-eval-20261125/prefix-sota/lodestar-ttft/)
and [paired sensitivity](../models/phase2/fengfei-final-eval-20261125/paired-prefix400-ect-lodestar-bootstrap.json).

Across the original six-policy full-replay diagnostic, mean output length
ranged from **155.36 to 157.70 tokens**. The fixed prior exactly matches ECT's generated
text on **848/1,000** request IDs; on that subset, the observed p95 change is
**-11.5%**. This is only a diagnostic: selecting requests by matching output
and retaining queues created by other requests prevents interpreting the
subset as an isolated causal routing effect. The final report also records
identical-text diagnostics for every completed policy.
