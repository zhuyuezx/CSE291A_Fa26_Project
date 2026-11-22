# Selecting calibration probes for future routing queues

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
