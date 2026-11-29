# Current routing novelty hypothesis and earlier probe study

## Active hypothesis (November 25, 2026)

**Problem.** On a small heterogeneous CPU fleet serving the same LLM, a request that is locally fast on one device can occupy capacity needed by later long generations. The main metric is scheduled-arrival-to-complete-response p95 under a fixed three-device fleet; device join and graceful leave test extension after the main result. The earlier 400-request trace was dominated by short QA and offered little recoverable headroom against GoodServe. A disjoint ten-class, 1,000-request test is frozen. All 1,000 matched training IDs have now been measured and checked separately from that test. [Headroom and protocol](TAIL_HEADROOM.md)

**Method to test.** Fit a small device-neutral score directly against full-trajectory p95, with p99, mean and SLO guards, using only measured training requests and cross-fitted service estimates. A monotone-backlog constraint prevents a larger queue from improving a worker's score when the other state is held fixed. The primary 14-coefficient version prices occupying the fastest decoder for a short request and the fastest prefill worker for a long request, using rates relative to the available fleet. The earlier 12-coefficient score is an ablation. At dispatch, evaluate the score on each available device without a rollout or ECT call. Every 100 completed test requests, update only factual service and output-length scales in a background learner, checkpoint the new snapshot and continue dispatch under the last published version. A training-selected 20% material-change gate suppresses small noisy scale changes; it does not guarantee improvement. For the additional C4 experiment, the score accepts a fresh single 128/32 probe, warm-up, and health checks without a device-ID coefficient. This quick admission protocol was selected after the initial fixed-fleet physical outcomes and is an exploratory extension, not part of the frozen primary comparison. [Capability scorer](tail_capability_policy.py) · [Offline fit](fit_tail_capability_1000.py) · [Online update](online_tail_calibration.py)

**Novelty boundary.** [GoodServe](https://arxiv.org/html/2605.16867) already routes with an SLO-aware heterogeneous capability rule. [Lodestar](https://arxiv.org/html/2606.00946) already learns a shared instance reward and updates asynchronously in batches. [QUARTZ](https://aclanthology.org/2026.findings-acl.1888.pdf) already predicts prefill quantiles and manages router admission for TTFT tails. [Beyond Prediction](https://proceedings.mlr.press/v306/li26n.html) and [Decoupling Readiness from Release](https://arxiv.org/abs/2609.10964) already address tail-aware scheduling and mean-CVaR objectives. Therefore ML, batching, quantiles, CVaR and device addition are not standalone claims. The proposed combination is specific to **directly fitted whole-request p95 under changing heterogeneous device availability, with a monotone capacity safeguard and factual-only continual calibration**. It earns a contribution claim only if disjoint physical tests show a material p95 gain over the strongest feasible adaptations at acceptable full-router overhead, without major p99/quality/SLO regressions. The completed fixed-fleet physical comparison does not meet that gate: its small p95 gain over ECT has a descriptive interval crossing zero, and online calibration regressed. Device-churn evidence is still pending. The recent-paper rows are CPU routing adaptations with explicit omissions, not full-system reproductions; see [the comparison audit](SOTA_ADAPTATION_AUDIT.md).

**Current evidence.** The first complete-training four-fold screen was
invalidated after discovering that its fitter modified a global ECT reference
between folds. The corrected, matched-fold screen favors the 14-feature
capability score over the 12-feature ablation at the intended load: mean
p95 **105.45 versus 108.41 s**, with lower p99 and mean. Across 48 training
traffic cells the capability score improves median p95 by 8.67% versus ECT
and 15.80% versus the GoodServe routing adaptation, but still has 10 and 2
regression cells. In the first three complete physical replays, the prior's
end-to-end p95 was 65.00 s versus 66.95 s for ECT and 91.33 s for the literal
GoodServe CPU adaptation. The 2.91% gain over ECT is modest, although its
p99, mean and SLO improved and dispatch p95 remained below 0.1 ms. The full
online run had **69.93 s p95**, **111.24 s p99**, and **68.4% SLO**, worse
than the frozen prior on all three. Its nine batch updates each took under
0.5 ms to compute, so asynchronous training overhead was small but the
decision changes did not help on this stationary trace. FIFO completed with
**97.35 s p95** and **55.3% SLO**. Round Robin completed the same 1,000
requests with **459.58 s p95** and **43.1% SLO** after equal request counts
overloaded the slow-decoding C2. The exploratory request-relative GoodServe
CPU adaptation completed at **87.34 s p95** and **55.2% SLO**. The Lodestar
TTFT MLP CPU adaptation completed its 400-request prefix with **149.37 s**
end-to-end p95 and **135.71 s** TTFT p95, versus **77.21 s** and **61.45 s**
for ECT on the same prefix. The Freshness-Aware and QUARTZ CPU adaptations
completed at **83.12 s** and **90.30 s** p95; their paired block intervals
against ECT cross zero. The [matched 400-request table](FROZEN_PREFIX_RESULTS.md)
records TTFT, SLO, dispatch and comparison limitations. The preselected
12-coefficient direct-score prior completed 1,000/1,000 at **65.70 s p95**,
between ECT's **66.95 s** and the 14-coefficient prior's **65.00 s**; its
paired p95 difference from either has a descriptive 50-request block interval
crossing zero. Direct-score online completed at **64.90 s p95**, but had worse p99, mean latency and SLO attainment than the fixed capability prior. Join/leave comparisons are pending;
a broad novelty or SOTA performance claim is not established.
[Physical diagnostic](TAIL_HEADROOM.md)
and [complete training gate](TAIL_HEADROOM.md#complete-1000-id-train-only-gate).

A separate post hoc full-trace service reconstruction puts the ECT-output
no-queue p95 at 35.75 s, but its best found feasible hindsight assignment
that preserves ECT's mean, p99, SLO misses and slowest-20 mean has 61.53 s
modeled p95 versus 64.31 s for modeled ECT. The search uses future knowledge
and is not optimality proof; it illustrates limited guarded headroom under
these service assumptions. [Diagnostic](TAIL_HEADROOM.md)

**Independent follow-up boundary.** A training-derived 80th-percentile
output-length floor was explored after the first physical outcomes were
inspected. Quantile service priors are already present in QUARTZ and are not
claimed as our standalone novelty. The candidate and a separate 1,000-ID
math/QA/RAG-heavy plan are frozen; an exact-prompt audit confirms zero overlap
with the original test and training pool. This optional trial is prepared but
has not run, and it cannot retroactively strengthen the preregistered main
result. Because that first secondary plan has only five chat requests, a
second independent plan with 100 unseen chat prompts (98 newly acquired) is
also frozen and staged, but unrun. Its input lengths are similar at the median
and different in the upper quartile; it is a targeted post hoc tail check,
not an exact repeat of the original mix. One follow-up may run only after the
required main and churn tests and budget review. [Secondary protocol](FROZEN_EVAL_RUNBOOK.md#separate-post-hoc-candidate-currently-prepared-but-not-running)

## Archived earlier probe-selection study

> This is an earlier, ECT-based calibration study. The current fixed-fleet p95 diagnosis, recent-work boundary, and full-trace ML failures are in [Tail headroom and learning gate](TAIL_HEADROOM.md). The earlier dispatch candidates and their negative results are [Direct learned routing](DIRECT_POLICY.md) and [Compiled pairwise routing](COMPILED_ROUTING.md). Neither ML routing nor batched online updates alone are novel; the downstream-action hypothesis still requires a measured benefit.

This document covers the earlier service-time calibration experiment. The [direct continual-learning runner](README.md#direct-continual-learning) uses a Bayesian model to score devices and updates it every 1,000 eligible completions during continuous traffic. Its frozen Bayesian prior and fixed ECT are separate comparators.

**Research claim to test.** Under a fixed measurement budget, selecting a device and request shape by its expected effect on a sequence of future queue states can improve whole-request routing across heterogeneous devices serving the same LLM. This extends the team's estimated completion time (ECT) router with a measurement-selection policy. ECT still assigns each arriving request to one worker.

## Closest work

| Work | Decision and evidence it uses | Our proposed decision |
| --- | --- | --- |
| Lodestar | Learns a per-request instance reward such as TTFT from cluster and request features. It studies the feedback between learned routing and cluster state, explores routing choices, and trains asynchronously on a mix of recent and diverse observations. | Choose a new, budgeted device–request measurement by simulating how its result would change dispatch and realized queueing over the window after a batch update. [Lodestar §§3.3, 4.3.2 and Appendix B](https://arxiv.org/html/2606.00946#S4.SS3.SSS2) |
| FleetSieve | Chooses accelerator profiling measurements by their impact on the gap between optimistic and conservative fleet allocations. The downstream decisions include tensor parallelism, replica counts and served load under capacity and tail-latency constraints. | Hold the fleet configuration fixed. Rank a measurement by the expected latency reduction across successive whole-request assignments, with queue states evolving separately under each counterfactual. Charge the device time used by the measurement. [FleetSieve §4](https://arxiv.org/html/2608.19659#S4) |

Offline profiling, batch model updates, online routing feedback, and selecting measurements by downstream decision value all have precedents. The specific hypothesis concerns **the value of propagating dispatch changes through future FIFO queues when deciding what to measure**. Hardware heterogeneity supplies the setting. Routing the same model on every endpoint controls the model variable. [Broader literature review](../reference/device-routing-literature.md)

## Two stages

1. **Offline prior.** Run a matched set of input/output lengths on every endpoint. Fit a small per-device service-time predictor and estimate uncertainty on uncovered request shapes. Fix the initial prior and measurement budget across acquisition policies.
2. **Online batch learning.** Keep dispatch on the current model snapshot. Collect completed-request timings with endpoint, shape, and queue delay recorded separately. At scheduled update epochs, assimilate a batch of these timings. Use observed traffic to construct future scenarios and decide which additional device–shape probe buys the most improvement before the next snapshot. Charge probe occupancy to the device that runs it. In a live run, include any queue delay caused by sharing that device with user traffic.

For a candidate $a=(i,x)$ in one scenario, run ECT twice on the same sampled future arrivals and service times. The first replay uses the current snapshot. The second uses the snapshot updated with the simulated probe result. Each replay maintains its own FIFO queues. The score is the mean difference in cumulative response time divided by expected device-seconds spent probing. Use the same scenarios for all candidates. Real evaluation arrivals, evaluation durations, and unobserved probe results are excluded from scoring. [Research objective and scope](OBJECTIVE.md)

For scenarios $j=1,\ldots,M$, let $L_j(\theta)$ be total response time under the current snapshot, $L_j(\theta_j^a)$ under the snapshot informed by the simulated probe, and $c_j(a)$ the probe occupancy. The score is

$$S(a) = \frac{\sum_{j=1}^{M} [ L_j(\theta) - L_j(\theta_j^a) ]}{\sum_{j=1}^{M} c_j(a)}.$$

The prototype selects among probes that share a fixed reservation cap. A probe exceeding that cap consumes the slot and leaves the snapshot as it was.

If both replays drain all queues before each arrival, the fixed-state and queue replay scores coincide. At each arrival both see the same empty state, so repricing the frozen state produces exactly the same choice and latency as the updated replay. Summing the per-request savings and using the same probe cost completes the argument. The difference between the scores therefore requires a change to a queue state that a later request encounters.

## What would establish the contribution

- **Mechanism.** In the deterministic example, two probes each cost one device-second. Based on immediate benefit the isolated-request probe wins, 0.30 s versus 0.20 s. With queue propagation the burst probe wins, 1.30 s versus 0.30 s in cumulative response time saved. This establishes that the rankings can differ. [Executable example](test_simulate.py)
- **Key ablation.** The fixed-state selector uses the same model, scenarios, and cost but freezes the queued jobs and elapsed time at each decision visited by current ECT. It reprices each frozen state and evaluates only that request. The queue replay selector lets the changed decisions create their own queues. Also compare uniform acquisition, maximum predictive uncertainty, and passive-only learning when completion batches are available.
- **Practical result.** Compare paired, fresh traces at equal device-time budgets. Report mean and p95 response time, deadline attainment, and measured probe time. Look for a repeatable advantage over fixed-state selection and log how many assignments changed. Include a light-load control and a bursty trace at the same realized offered rate. Treat a fully measured table as an information-rich reference.

The first EC2 pilot established a crossover between Arm and x86 service times. Increasing from one to three samples at already covered cells changed zero of 96 audited dispatch choices. The first acquisition experiment therefore withholds entire input-length bands and tests sparse coverage. A practical contribution remains unverified until it improves on the fixed-state selector with unseen measurements and traffic. [EC2 pilot](EXISTING_EC2_PILOT.md)

## First replay using the EC2 measurements

The prototype implements one scheduled update. For each fold it interpolates or extrapolates log service time from two input lengths at each output length. It withholds the third input length from every worker. It samples independent factors of 0.75, 1, or 1.25 for the withheld cells to construct its scoring scenarios. This uncertainty model is a sensitivity assumption. The prospective probe can reveal a withheld cell from the calibration seed and replace that estimate before replay. Evaluation uses the other prompt seed and separately generated arrivals. This replay uses a quiescent measurement slot before evaluation. Passive feedback, repeated deployment updates, and live probe contention are outside this first replay's scope.

The grid has six length pairs. The two prompt-seed folds, three withheld input lengths, two arrival rates (0.075 and 0.15 requests/s), and two arrival patterns produce 24 acquisition conditions. Ten synthetic evaluation traces per condition give 240 paired 64-request replays. Each acquisition method reserves one 25-device-second slot and pays the realized probe time shown below. Every selected probe finishes within its slot. Synthetic traces reuse the same two measurement folds.

| Calibration policy | Mean device-seconds spent | Mean response time (s) | Mean of trace p95s (s) | Within 20 s |
| --- | ---: | ---: | ---: | ---: |
| Prior only | 0.00 | 20.83 | 41.28 | 62.79% |
| Uniform probe | 11.19 | 20.76 | 41.32 | 62.88% |
| Maximum uncertainty | 15.43 | 20.97 | 41.66 | 62.41% |
| Fixed-state probe | 12.29 | 20.68 | 41.13 | 63.00% |
| Queue replay probe | 11.92 | 20.79 | 41.44 | 62.80% |

Queue replay chose a different probe in 13 of the 24 conditions. Across the 240 paired replays its p95 was lower in 18, equal in 193, and higher in 29. The denser burst condition at 0.15 requests/s had a mean paired p95 increase of 1.53 s and accounted for most of the aggregate disadvantage. This pilot shows that the selectors behave differently. The measured-input replay favors the fixed-state selector under these settings. A further test needs independently measured request shapes and repeated measurements to check the uncertainty model, with the fixed-state policy kept as the primary comparator. [Reproduction command](README.md#probe-acquisition-replay)

The live runner supports shared prior calibration, repeated passive updates and an optional active probe at each drained epoch boundary. Tests cover four mock workers, repeated snapshot publication, and the over-budget abort path. A local check with two llama.cpp processes on one host completed 32 routed requests and two active probes. Two subsequent live EC2 blocks completed 108 routed requests. When the second block covered all six shapes, the selectors bought the same measurement and their updated tables agreed on every audited state. The initial live comparison therefore gives no evidence of an incremental routing gain. [Live experiment procedure](README.md#batch-learning-on-existing-instances) · [Two-CPU results](EXISTING_EC2_PILOT.md#two-cpu-batch-learning-comparison)
