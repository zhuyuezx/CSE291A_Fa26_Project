# Direct tail routing method (development specification)

## Problem and evidence boundary

One Qwen3.5-2B request arrives at a time to a fleet of heterogeneous CPU
workers. The router serializes **its own** requests to one whole request at a
time per worker; an admitted request cannot migrate. The worker setup script
allows four llama-server slots, but the router does not use those extra slots.
Independent traffic sent directly to a worker could still interfere with an
experiment, so the one-slot claim is about router admission rather than
exclusive control of the EC2 host. The router sees the prompt length, output
cap, queue contents,
and worker profile. It does not see the request's true output length or the
future arrival stream. The primary objective is scheduled-arrival-to-last-token
p95 over a frozen trace, with p99, slowest-5% mean, mean, SLO attainment,
completion, quality, and dispatch overhead reported alongside it.

The candidate was selected using measured training requests and repeated-prompt
simulations. On the first completed frozen 1,000-request three-CPU physical
comparison, the 14-parameter fixed prior has 65.00 s p95 versus ECT's 66.95 s;
the same policy with online updates regresses to 69.93 s. FIFO, Round Robin,
and both GoodServe CPU adaptations have completed. The three recent-paper CPU
adaptations have also completed on the first 400 requests. The 12-coefficient
direct-score prior ablation completed at 65.70 s p95 on 1,000 requests versus
65.00 s for the 14-coefficient prior; its nine-update online variant reached
64.90 s p95, with worse p99, mean and SLO attainment than the fixed
14-coefficient prior. Device churn comparisons remain. Broader superiority is
not established. The online failure is analyzed in
[the post hoc diagnostic](ONLINE_POSTHOC_DIAGNOSTIC.md).
The separate [final plan](../models/phase2/fengfei-final-frozen-20261125/plan.json)
is excluded from all training and algorithm selection.
The [pre-evaluation selection record](../models/phase2/fengfei-final-frozen-20261125/selection.json)
fixes the search, trace horizon, constraints and online publication gate.
The [train-only amendment](../models/phase2/fengfei-final-frozen-20261125/selection-amendment.json)
records a corrected cross-fold baseline and promotes the 14-feature capability
version before any frozen physical latency outcome was inspected.

## Offline prior and direct score

For a request with predicted input and output demand, worker `j` has estimated
service `s_j` from prefill and decode throughput. Its visible queue has estimated
remaining work `q_j`; the currently running job contributes only its predicted
remaining work. Let `T > 0` be a tail threshold fitted from training traces,
`L` indicate an output cap of at least 512 tokens, `s_min = min_j s_j`, and
`q_min = min_j q_j`. The 12-parameter ablation minimizes:

```
S_j = w0*s_j + w1*q_j + w2*s_j*q_j/T
    + w3*max(0, s_j+q_j-T) + w4*L*s_j + w5*L*q_j
    + w6*(s_j-s_min) + w7*1[q_j<0.001]
    + w8*q_j^2/T + w9*s_j^2/T + w10*(q_j-q_min)
    + w11*L*(s_j-s_min).
```

The primary 14-parameter policy adds device-relative opportunity prices. Let
`p_j` and `d_j` be the worker's measured prefill and decode rates, and let
`p_max` and `d_max` be the maxima among **currently available** workers:

```
S_cap,j = S_j + w12*(1-L)*d_j/d_max + w13*L*p_j/p_max,
where w12,w13 >= 0.
```

The first added term discourages occupying the fastest decoder with a short
request; the second discourages occupying the fastest prefill worker with a
long generation. Both coefficients are learned from whole-trajectory loss.
The rates and maxima are recomputed when a worker joins or leaves, so the
score contains no worker identity. These added terms do not depend on queue
length, preserving the queue monotonicity property below. They add `O(K)`
arithmetic after service and queue extraction.

There is no ECT decision call and no worker identifier in this score. The
coefficients are chosen by a seeded search over complete training-only traffic
replays. The fit minimizes p95 relative to the stronger of ECT and a GoodServe
dispatch adaptation on each training trace, with penalties for p99, slowest-5%
mean, mean, and SLO regressions. Cross-fold development separates measured
request IDs before fitting the service prior and scoring the policy. The final
fit uses all 1,000 matched training IDs; its saved weights and code must be
frozen before physical evaluation.

The deployed predictor is small: 14 dispatch coefficients, 23 coefficients
for a ridge output-length prior, 10 class medians used by that prior, and
measured per-worker prefill/decode rates. It does not run a transformer or
another LLM at dispatch. Physical decision and dispatch latency are measured
in the matched comparison rather than inferred from parameter count.

The constrained search requires `w0,w1 > 0`, `w2,w3,w5,w10 >= 0`, `w8 >= 0.1`,
and `w7 <= 0`; the capability version also requires `w12,w13 >= 0`.
**Queue monotonicity proposition.** Fix a policy snapshot, request shape,
available fleet, service estimates, and every backlog except worker `j`'s.
Assume `s_i,q_i >= 0`, `T > 0`, `L` is 0 or 1, and the coefficient constraints
above. If `q_j` increases by `delta > 0`, then for every other worker `k`,
`S_cap,j - S_cap,k` increases by at least `(w1 + w10)*delta > 0`.

To see this, subtract the two scores. Their common `-w10*q_min` terms cancel.
The `s_min` terms and capability normalizers are fixed because only a queue
changed. The remaining `q_j` terms have nonnegative increments:
`w1*q_j`, `w2*s_j*q_j/T`, `w3*max(0,s_j+q_j-T)`, `w5*L*q_j`,
`w8*q_j^2/T`, and `w10*q_j`. Also `w7*1[q_j<0.001]` cannot decrease
when `q_j` grows because `w7 <= 0`. Worker `k`'s remaining terms are fixed.
Thus a worker cannot gain rank by accumulating its own predicted backlog.
The result holds for any positive number of available workers, including
after a join or leave, but only while the fitted snapshot and service
estimates are held fixed. It is a scorer safety property, **not** a p95
optimality, stability, or generalization theorem.

Scoring is `O(K)` for `K` workers after computing `s_min` and `q_min`.
Current queue-state extraction sums admitted jobs, so the full decision is
`O(K + total queued jobs)` plus locking, logging, and networking. A local
choose-only benchmark is not a substitute for the physical router decision
p95.

## Online update and admission of a new worker

The deployed online variant keeps the 14 score coefficients frozen. Each
completed request supplies **only its chosen worker's** prefill time, decode
time, and output length. For each complete window of 100 request indices, a
background thread updates shrinkage estimates of per-worker prefill/decode
scales (50 pseudo-observations) and per-class output scale (20
pseudo-observations). Ratios are clipped to `[0.5, 2]`, and an immutable
snapshot is published atomically. The published scale remains at 1 unless its
shrunken estimate differs by at least 20%; every checkpoint also records the
raw estimate and observation count. This material-change gate was selected on
training-only drift and stationary simulations to reduce noisy updates; it is
not a hypothesis-test guarantee. A decision captures one version and records
it with the request. Dispatch does not wait for training; delayed completions
or background work can cause some requests after a window boundary to use the
previous version. Update wall time and CPU time are saved with every version.

A new worker can be scored immediately from a small, separately reported
hardware throughput anchor and its empty queue, without a new worker-specific
score coefficient. Subsequent chosen-worker completions can recalibrate the
anchor. A leaving worker is excluded from new assignments while previously
admitted work drains. This experiment measures graceful withdrawal, not a
machine crash. The fourth-worker anchor, readiness time, and any extra cost
must be reported; no unmeasured worker is treated as a free oracle.

The one-probe anchor is noisy. On the earlier **training** anchor grids for
C1–C3, a single 128-input/32-output probe's prefill rate differed from the
eight-probe grid median by **-9.5% to +6.5%** across the two available seeds;
the decode-rate difference was **+2.5% to +4.6%**. This is a small sensitivity
check, not an error bound for C4. C4's earlier grid is excluded from **this
calculation and the scored router's runtime input**, but it was used in
training-only join simulations during method development. The scored join
uses one newly acquired C4 probe shared by all policies. This tests low-probe
admission of a newly available machine, **not** generalization to a hardware
type whose performance was entirely unseen during research.
[C1–C3 calculation](../models/phase2/fengfei-final-eval-20261125/quick-anchor-C1C3-sensitivity.json).

## What is and is not supported yet

The corrected 1,000-ID, four-fold development screen favors the 14-feature
capability score over the 12-feature ablation at the intended bursty load and
under modeled C4 admission and C3 withdrawal. It still regresses in some
traffic cells; repeated training prompts and modeled C4 service limit
transfer. The current online calibrator has no robust benefit on stationary
training traces and worsened the target cell under injected C3 slowdown. It
also regressed in the completed frozen physical main comparison.
These screens are in [the headroom log](TAIL_HEADROOM.md).

This score family has a provable queue monotonicity property and measurable
running cost. It has no formal guarantee of lower full-trace p95 than ECT or
any published system. That claim depends on the frozen physical comparison.
GoodServe, Lodestar, Freshness-Aware, and QUARTZ are implemented here as
explicitly labeled routing adaptations to the one-slot CPU setting; their
full published systems have additional mechanisms and different assumptions.

The physical trace records two separate router timing fields. `router_dispatch_s`
measures the time from entering the router's reservation path until a device
has been selected, including FIFO admission waiting. `router_decision_s`
subtracts that FIFO admission wait to isolate routing computation and lock
contention. `queue_s` measures router arrival through upstream execution start,
so it also includes already assigned work waiting on a worker. These fields
must not be conflated when comparing p95 dispatch overhead.
