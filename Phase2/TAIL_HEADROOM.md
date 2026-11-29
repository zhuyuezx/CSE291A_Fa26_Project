# Routing headroom and next learning gate (November 25, 2026)

## Frozen physical evaluation (three CPUs, November 25-26)

All nine matched 1,000-request fixed-fleet replays and three 400-request
recent-paper CPU adaptations are complete on the same three CPU endpoints and
frozen arrivals. The [verified full report](FROZEN_MAIN_RESULTS.md) is the
authoritative complete table. The analysis below records the first-run
diagnostics; all 3,000 responses in the initial three-policy comparison succeeded.
The 14-coefficient prior reduced ECT's end-to-end p95 from **66.95 to 65.00 s**
(-2.91%), p99 from **112.44 to 103.40 s**, and mean from **21.01 to 19.10 s**.
Its 25-second SLO attainment rose from **68.7% to 72.6%**. Router dispatch
p95 increased from **0.041 to 0.070 ms**. The literal decode-capability
GoodServe dispatch adaptation recorded **91.33 s p95** and **57.7% SLO**.
The later exploratory request-relative GoodServe adaptation completed
**1,000/1,000** with **87.34 s p95**, **110.16 s p99**, **28.47 s mean**, and
**55.2% SLO**. Its dispatch p95 was **0.048 ms**. Compared with ECT, its
observed p95 difference was **+20.40 s**; the descriptive 50-request block
interval was **[+0.59, +28.40] s**. Its improved p95 over the literal
GoodServe adaptation did not make it competitive with the learned prior on
this physical trace. [Raw paired sensitivity](../models/phase2/fengfei-final-eval-20261125/paired-ect-goodserve-request-weakest-bootstrap.json).
FIFO subsequently completed **1,000/1,000** requests with **97.35 s**
end-to-end p95, **130.54 s** p99, **29.66 s** mean and **55.3%** SLO.
Its router dispatch p95 was **73.64 s** because FIFO holds a request in the
central admission queue until a worker is free; the FIFO router's decision
computation p95 was **0.064 ms**. The dispatch statistic must not be read as
73.64 seconds of ML computation. Its raw records and full frozen-plan check
are under [main-baselines/fifo](../models/phase2/fengfei-final-eval-20261125/main-baselines/fifo/).
Round Robin completed **1,000/1,000** requests with **459.58 s** p95,
**104.37 s** mean, and **43.1%** SLO attainment. Its equal request counts
created very unequal work: C2's worker-wait p95 was **517.93 s**, versus
**43.84 s** under ECT and **35.38 s** under the capability prior. These
per-device figures describe the same full trace but do not isolate hardware
noise or output-length differences.
The candidate's p95 advantage over ECT is modest; churn tests are pending.
The three recent-work adaptations finished on the first 400 requests, as
reported in the full table. The online variant finished and regressed, as detailed
below. A single trace is descriptive,
and these are CPU routing adaptations rather than full GoodServe replication.

Split at the future C4 admission index, the fixed-fleet prior and ECT had
similar p95 on requests 0–500 (**71.80 versus 72.25 s**), while on requests
501–999 the prior had **48.71 versus 58.60 s** and the online variant had
**63.71 s**. This is a descriptive partition of the same physical runs, not
evidence that an update or fleet change caused the difference; C4 was absent
in all three of these runs. It supplies the fixed-three reference for the
upcoming matched C4 join comparison.

| Fixed C1/C2/C3 policy, request IDs 501–999 | End-to-end p95 s | SLO ≤25 s % | Throughput req/s |
| --- | ---: | ---: | ---: |
| ECT | 58.60 | 74.9 | 0.169 |
| FIFO | 64.10 | 65.5 | 0.165 |
| Round Robin | 369.43 | 46.1 | 0.148 |
| GoodServe decode-capability adaptation | 72.06 | 65.1 | 0.169 |
| Capability prior | 48.71 | 79.2 | 0.169 |
| Capability prior + online | 63.71 | 76.0 | 0.169 |

These are segments of separate complete replays, not runs restarted from an
empty queue at request 501. [Validated segment metrics](../models/phase2/fengfei-final-eval-20261125/fixed-three-after501-reference.json).
For this predeclared event boundary, a paired 50-request block resample of
recorded after-501 latencies gives a descriptive prior-minus-ECT p95 interval
of **[-17.42, -1.03] s** and online-minus-prior **[1.66, 18.97] s**.
These intervals do not simulate queue changes or hardware reruns, and the
segment analysis was performed after viewing the full-run outcomes; they do
not replace the primary full-1,000 comparison.
[Prior/ECT calculation](../models/phase2/fengfei-final-eval-20261125/paired-after501-ect-prior-bootstrap.json)
and [online/prior calculation](../models/phase2/fengfei-final-eval-20261125/paired-after501-prior-online-bootstrap.json).

A paired request-index block-bootstrap sensitivity check quantifies how small
the observed p95 difference is relative to variation within this one trace.
It uses the same nearest-rank p95 definition as the benchmark report; the
after-event slice begins at request ID 501 and contains 499 requests.
For prior minus ECT, the observed difference was **-1.95 s**; resampling
25-, 50-, or 100-request blocks gave descriptive 95% intervals of
**[-11.60, 2.36]**, **[-12.24, 1.66]**, and **[-11.51, 1.27] s**. Every
interval includes zero. This is **not** a run-to-run confidence interval or
a causal test: resampling recorded latencies does not replay queue interactions
or EC2 performance noise. It reinforces that the main-trace p95 gain is not
yet a robust superiority claim. [Method](paired_trace_uncertainty.py) and
[saved calculation](../models/phase2/fengfei-final-eval-20261125/paired-ect-prior-bootstrap.json).
For context, FIFO minus ECT was **+30.40 s** on the same trace; the 50-request
block interval was **[2.97, 42.99] s**, still subject to the same replay and
resampling limitations.
[FIFO calculation](../models/phase2/fengfei-final-eval-20261125/paired-ect-fifo-bootstrap.json).

In the first three runs, the prior beat ECT in 7 of 10 consecutive 100-request
window p95 values but regressed by 25.9% in window 3. Among the 848 requests
with exactly the same response text in the ECT and prior runs, p95 was
**64.59 versus 57.17 s**. This is a post-hoc diagnostic, not an isolated
routing effect: the chosen subset and queue interference can change the
comparison. Reference-supported QA exact match was **58.18%** for both;
multiple-choice accuracy was **81.11% ECT** versus **80.56% prior**.
The route shift matches the score's opportunity-price mechanism: among 570
short-cap requests, ECT assigned **130** to the fastest decoder C3 and **296**
to the fast-prefill/slow-decode C2; the prior assigned **26** and **452**.
Among 430 long-cap requests, C3 assignments rose from **231 to 259**. This is
an observed assignment pattern, not proof that this one mechanism caused the
overall p95 difference.

The first three complete runs also show uneven task effects. The prior's
within-class p95 was **28.08 versus 40.08 s** for 250 short RAG requests and
**78.22 versus 88.95 s** for 80 instruction requests, but **118.73 versus
113.10 s** for 100 chat requests and **55.29 versus 35.19 s** for 30
summarization requests (prior versus ECT). The online variant raised short
RAG p95 to **53.47 s**. These are post hoc, class-conditioned outcomes from
interacting queues; the small classes have unstable p95 estimates, and the
numbers do not identify which routing decision caused a difference. The final
report computes the same descriptive breakdown for every full-run policy.
In chat, ECT and prior assigned almost the same number of requests to C3
(66 and 65) and C1 (33 and 34), yet their class p95 values differed. The
policy can change when those requests reach a worker by placing intervening
short jobs differently; the runs can also generate different output lengths.
For short RAG, the prior sent 196 of 250 requests to C2 versus ECT's 95,
with worker-wait p95 **26.78 versus 37.29 s**. These counts are consistent
with a queue externality but are not a causal decomposition.
[Complete raw runs and diagnostic](../models/phase2/fengfei-final-eval-20261125/three-way-diagnostic.json)
[routing counts](../models/phase2/fengfei-final-eval-20261125/route-mechanism.json),
and [frozen plan](../models/phase2/fengfei-final-frozen-20261125/plan.json).

The GoodServe paper orders deadline-feasible GPUs by decode capability and
reports that stronger GPUs are faster for every request. These CPUs have
crossed prefill and decode rankings. After the literal GoodServe replay had
finished, a second CPU adaptation was recorded as an **exploratory robustness
check**: among feasible
workers, choose the one with the largest predicted service time for this
specific request. On 48 training-only traffic cells its median p95 was
**1.08% lower** than the literal decode ordering, but at the intended
0.18-rps bursty load its mean p95 was **115.54 s versus 114.01 s**. Both
adaptations therefore remain visible in the main physical comparison, with
the later variant explicitly labeled exploratory. Its addition did not change
the candidate weights or the frozen test plan.
[Baseline amendment](../models/phase2/fengfei-final-frozen-20261125/baseline-amendment.json)
and [train-only screen](../models/phase2/fengfei-prior-1000-20261125/goodserve-variant-train-only.json).

A separate train-only model calculation on the frozen 1,000-request shapes gives **21.93 s p95** for the minimum predicted isolated service time across the three CPUs (p99 **33.90 s**). It assumes every request can use its fastest worker without queuing, and it inherits output-length and throughput prediction errors. Thus it is a conditional optimistic floor, **not** an achievable scheduler result or a rigorous lower bound on unknown true request durations. The observed prior p95 of 65.00 s does not imply that the entire 43.07-second difference is recoverable. [Reproducible calculation](frozen_headroom_estimate.py) and [frozen result](../models/phase2/fengfei-final-eval-20261125/predicted-noqueue-floor.json).

An explicit factor sensitivity check keeps the same frozen inputs but scales
all predicted output lengths by 0.75–1.25 (capped by each request) and all
worker throughput rates by 0.8–1.2. The resulting isolated-service p95
ranges from **15.61 to 33.03 s**; with output length fixed, a 20% throughput
slowdown raises it from **21.93 to 27.41 s**. These factors illustrate model
sensitivity, not probabilities or a confidence interval. None of these
no-queue values accounts for feasible fleet capacity.
[Scenario calculations](../models/phase2/fengfei-final-eval-20261125/predicted-noqueue-sensitivity.json).

A second **post hoc** diagnostic fixes each request's output token count to
what the ECT physical run actually produced, then estimates service on all
three workers from the train-measured throughput rates. On this constructed
matrix, the no-queue p95 is **35.75 s** (35.71–35.76 s if token counts from
the other completed policies are substituted). Replaying ECT's actual routes
gives **64.31 s p95** and **20.70 s mean**, versus **66.95 s** and
**21.01 s** physically; chat p95 is underpredicted by about 4.9 s. Thus
the model is reasonably close in aggregate but is not exact.

> **Correction (2026-11-26, about 18:40 PST).** The guarded 61.53 s result below
> came from an unconverged search: its best schedule was the warm-start
> itself (iteration 0). Rerunning the same guarded search on the same service
> matrix with 40,000 iterations per restart, from five starts including the
> physical ECT, prior and GoodServe routes
> ([golden_physical.py](golden_physical.py),
> `models/phase2/fengfei-final-eval-20261125/golden-physical-posthoc.json`),
> found **47.10 s p95** with 308 SLO misses, 20.55 s mean, 96.67 s p99 and
> 110.10 s slowest-20 mean. None of these is worse than modeled ECT (64.31 s
> p95, 310 misses, 20.70 s mean). This best was found at iteration 39,991, so
> the search was still improving. The guarded hindsight headroom on this trace
> is therefore **at least 26.8%** below ECT, not 4.3%. The unconstrained search
> found 47.52 s. Modeled prior p95 is 65.38 s, so the online methods close
> almost none of this gap. The train-only `golden_gap.py` screen gives a
> consistent −21.3% median on simulated cells. These remain future-aware,
> best-found schedules under a modeled service matrix, not attainable online
> results.

A future-aware search found a feasible **51.34 s p95** assignment without
other quality-of-service guards, but it had **462** modeled 25-second SLO
misses and **24.76 s** mean, compared with ECT's **310** misses and
**20.70 s** mean. A separately searched assignment that does not worsen
modeled ECT's SLO misses, mean, p99, or slowest-20 mean had **61.53 s p95**,
**306** misses, and **20.52 s** mean. The saved assignments were independently
replayed and their metrics matched. These are **best found** schedules across
6,000-, 12,000-, and warm-started 4,000-iteration searches, not exact optima.
The search sees future arrivals and ECT-run output lengths; different routing
can change generated length, throughput and queues. The apparent gap between
the physical prior's **65.00 s** and a modeled oracle is therefore not a
reliable forecast of attainable improvement. This diagnostic explains why
p95 alone can be improved by harming many other requests and why the
unconstrained no-queue floor is too optimistic.
[Reconstruction and search](frozen_full_hindsight.py) and
[saved refined result](../models/phase2/fengfei-final-eval-20261125/full-hindsight-diagnostic-refined.json).

### Complete frozen online replay (same three CPUs)

The 14-parameter prior plus nine factual-only background updates completed all **1,000/1,000** requests. Its end-to-end p95/p99/mean were **69.93/111.24/21.63 s**, versus **65.00/103.40/19.10 s** for the frozen prior and **66.95/112.44/21.01 s** for ECT. The online policy met the 25-second SLO on **68.4%**, versus **72.6%** prior and **68.7%** ECT. Its router dispatch p95 was **0.073 ms**, compared with **0.070 ms** for prior and **0.041 ms** for ECT. All nine versions v01?v09 contain 100 valid training indices and monotonically extend through index 899; no test request is used in a decision before its completion is observed. Maximum update-thread wall time was **0.470 ms**, and total update-thread CPU time across nine batches was **3.885 ms**, excluding JSON checkpoint I/O. The online variant therefore failed to improve the stationary main trace despite negligible fitting overhead.

The same paired block-bootstrap sensitivity check gives prior-to-online p95
change of **+4.93 s**. The descriptive 95% interval is **[0.08, 14.98] s**
with 50-request blocks and **[-0.10, 14.68] s** with 100-request blocks.
This reinforces the observed regression while showing that a single replay
does not tightly establish its magnitude.
[Calculation](../models/phase2/fengfei-final-eval-20261125/paired-prior-online-bootstrap.json).

Online generation quality remained similar to prior on supported references: QA exact **58.2%**, GSM8K final-number **5.8%**, boxed math **27.3%**, multiple choice **80.6%**. The online run's mean output length was **156.19** versus prior **157.70**, so raw latency differences alone do not isolate routing. On request-index windows 200?299 and 500?599, online p95 was **91.58 vs 65.58 s** and **66.11 vs 46.51 s** relative to prior. On window 800?899 it improved (**37.16 vs 42.24 s**), demonstrating variable effects. A post-hoc inspection identified one long instruction response on C2 followed by several short C2 requests with long waits. That is a mechanism hypothesis, not proof that one route caused the aggregate result. The online policy must remain a negative ablation in the final table; the fixed prior is currently the better deployable choice on this stationary fleet. [Online raw run](../models/phase2/fengfei-final-eval-20261125/main-capability/tail-capability-online/result.json), [frozen prior raw run](../models/phase2/fengfei-final-eval-20261125/main-capability/tail-capability-prior/result.json), and [ECT raw run](../models/phase2/fengfei-final-eval-20261125/main-baselines/ect/result.json).

## Additional representative train-only headroom screen

Using 734 matched training IDs, a four-trace, 400-request, 0.18-rps bursty
screen measured ECT p95 values of **162.58, 170.08, 102.87, and 104.18 s**.
The no-queue lower bounds were **37.07, 37.05, 36.28, and 36.82 s**. A
future-aware feasible search that also guarded p99 and slowest-5% mean found
p95 values of **127.62, 129.72, 69.00, and 76.31 s**. The no-queue bounds
ignore capacity competition, and the searched schedules use future information.
The search is not an exact optimum; these numbers are not forecasts of live
online performance. [Result and assumptions](../models/phase2/fengfei-headroom-20261125/representative-headroom-partial400.json)
and [search implementation](representative_headroom.py).

## Complete 1,000-ID train-only gate

The three CPUs each completed all 666 newly selected training requests without
failed attempts. Combined with 334 older matched requests, verification found
exactly 1,000 unique training IDs and no overlap with the frozen final plan.
The shared service prior selected ridge output-length prediction by four-fold
validation: mean absolute service error was **7.68 s**, versus **7.89 s** for
class medians. The three workers reported one model file SHA-256 and identical
llama.cpp build and prompt-template fingerprints. [Verification](../models/phase2/fengfei-prior-1000-20261125/verification.json),
[prior](../models/phase2/fengfei-final-frozen-20261125/shared-prior.json), and
[model integrity](../models/phase2/fengfei-prior-1000-20261125/model-integrity.json).

The first complete-training four-fold screen had a scorer-state bug: fitting
fold 0 modified the module-level ECT baseline weight vector used in later
folds. Its percentages are invalid and retained only as an audit artifact.
The baseline vector is now copied before fitting, with a regression test. The
original frozen model was fitted after constructing all its training references,
so this particular cross-fold state leak did not affect its saved weights.
[Invalidated screen](../models/phase2/fengfei-prior-1000-20261125/full-1000-crossfold-development-pre-baseline-fix.json)
and [regression test](test_tail_shape_global_baseline.py).

On the corrected complete-training four-fold screen, the original 12-feature
score changed median p95 by **-4.11% versus ECT** and **-12.66% versus the
GoodServe routing adaptation** across 48 traffic cells, with 13 and 6
regressions respectively. At the intended 0.18-rps bursty load, eight-cell
mean p95 was **108.41 s** for the score, **116.08 s** for ECT and **114.01 s**
for GoodServe. The corresponding p99 values were **146.54, 152.26 and
148.73 s**. [Corrected 12-feature screen](../models/phase2/fengfei-prior-1000-20261125/full-1000-crossfold-development.json).

An independently fitted 14-feature version added two device-relative rates:
the fast decoder occupancy price for short requests and fast prefill occupancy
price for long requests. It changed median p95 by **-8.67% versus ECT** and
**-15.80% versus GoodServe**, with 10 and 2 regression cells. On the same
target-rate bursty cells, its mean p95/p99/mean were **105.45/139.09/38.51 s**
against **108.41/146.54/39.14 s** for the original score. It had one p95
regression versus each baseline across those eight cells, while the original
had zero versus ECT and three versus GoodServe. This supports freezing the
capability score as the primary candidate and retaining the original as a
preselected ablation. Both screens use repeated measured training prompts and
are not physical evidence. [Capability screen](../models/phase2/fengfei-prior-1000-20261125/full-1000-capability-crossfold.json)
and [scorer](tail_capability_policy.py).

On train-ID-only churn simulations using the same four folds, the capability
score improved the nominal C4-join after-join mean p95 to **79.07 s**, versus
**81.02 s** for the 12-feature ablation, **83.15 s** for ECT and **86.09 s**
for GoodServe. When C4 actual service was 0.8 times its eight-probe estimate,
the capability mean remained below ECT but its median paired p95 change was
**+1.14%**, a robustness caveat. For graceful C3 withdrawal at the separately
chosen 0.10-rps load, after-leave mean p95 was **170.61 s** capability,
**175.67 s** ablation, **185.03 s** ECT and **193.85 s** GoodServe. C4 times
here are modeled from a small anchor with sensitivity factors, and repeated
train prompts are not a substitute for physical join/leave evidence.
[Capability join](../models/phase2/fengfei-prior-1000-20261125/capability-join-train-only.json),
[12-feature join](../models/phase2/fengfei-prior-1000-20261125/direct-join-train-only.json),
[capability leave](../models/phase2/fengfei-prior-1000-20261125/capability-leave-rate10-train-only.json),
and [12-feature leave](../models/phase2/fengfei-prior-1000-20261125/direct-leave-rate10-train-only.json).

The original 100-request batch recalibrator with a 20% publication gate did
**not** reliably improve the 14-feature policy in complete-training screens.
Across 48 stationary 1,000-request cells, median online p95 changed by
**+0.012%** versus its frozen prior and 24 cells regressed; at the intended
bursty load the eight-cell mean improved from **105.45 to 104.68 s** but three
cells regressed. Under an injected twofold C3 slowdown after request 500,
target-load mean p95 instead worsened from **190.82 to 204.79 s**, with six of
eight cells regressing. This is a failure of the current online update, not a
reason to claim continual-learning benefit. The physical online run remains
an ablation unless a revised train-only update rule passes a separate gate.
[Stationary screen](../models/phase2/fengfei-prior-1000-20261125/capability-online-stationary-train-only.json)
and [drift screen](../models/phase2/fengfei-prior-1000-20261125/capability-online-drift-train-only.json).

A limited, prespecified diagnostic tested whether the failure was caused by
keeping nominal hardware-capability rates after a slowdown or by noisy output
length feedback. Recomputing capability from updated effective throughputs
reduced the target drift p95 from **204.79 to 198.47 s**, still above the
**190.82 s** frozen prior. Freezing output-length updates eliminated almost
all stationary changes but target drift p95 remained **200.89 s**. Weaker
worker shrinkage (10 pseudo-observations) worsened median drift p95 by more
than 3%; stronger shrinkage (200) mostly suppressed updates and left target
drift p95 near the prior with mixed cells. None passed a robust online-benefit
gate. The deployed 50/20 pseudo-observation, 20%-threshold updater therefore
remains an explicitly negative/uncertain ablation rather than a promoted
method. [Dynamic capability](../models/phase2/fengfei-prior-1000-20261125/capability-online-drift-dynamiccap.json),
[output freeze](../models/phase2/fengfei-prior-1000-20261125/capability-online-drift-nooutput.json),
and [shrinkage checks](../models/phase2/fengfei-prior-1000-20261125/capability-online-drift-wprior200.json).

An additional train-only check replaced cumulative worker residuals with the
median of each worker's most recent 20 factual completions, required at least
10 observations, suppressed changes below 30%, and froze output-length
updates. This reacted more strongly to drift but worsened stationary median
p95 by **0.27%** (27/48 regressions), with target-load mean p95 rising from
**105.45 to 107.91 s**. Under the twofold C3 slowdown, target-load mean p95
was **194.65 s**, better than the original online updater's **204.79 s** but
still above the frozen prior's **190.82 s**; 29/48 cells regressed. It is not
promoted to the physical protocol. [Stationary check](../models/phase2/fengfei-prior-1000-20261125/online-window20-stationary-train-only.json)
and [drift check](../models/phase2/fengfei-prior-1000-20261125/online-window20-drift-train-only.json).

Requiring *both* prefill and decode residual medians to exceed 1.5 prevented
all stationary updates in this screen. With the injected slowdown, it still
regressed in 25/48 cells. Re-estimating all jobs already waiting in each
device queue after a snapshot change did not resolve that instability:
target-load mean p95 was **191.31 s**, compared with **190.82 s** for the
frozen prior. These variants remain train-only diagnostics.
[Joint gate](../models/phase2/fengfei-prior-1000-20261125/online-jointgate-drift-train-only.json)
and [queue rescore](../models/phase2/fengfei-prior-1000-20261125/online-jointgate-rescore-drift-train-only.json).

A fixed 133-ID training holdout tested the original 334 IDs plus prefixes of
100, 300 and 666 new IDs, always fitting outside that fixed holdout. The
candidate's target-rate bursty mean p95 values were **78.90, 80.40, 77.25,
83.22 s** at those four budgets. Service MAE improved slightly from **7.07 to
6.91 s**, but routing p95 did not improve monotonically. More measurements
alone have therefore not established a better dispatcher. [Fixed-holdout
ablation](../models/phase2/fengfei-prior-1000-20261125/fixed-holdout-data-scaling.json).

## Scope and status

The setting is **one model, whole-request execution, three heterogeneous CPU workers, one nonpreemptive FIFO execution slot per worker**. The primary metric is end-to-end p95. The other required metrics are SLO compliance, mean/throughput, decision p95, output quality, and behavior when workers join or leave. The old matched 400-request run is **exploratory development evidence**. A selected policy now has a disjoint frozen physical test, but its modest observed p95 gain does not establish repeatable superiority; the device-churn comparison remains underway.

## What is the optimistic limit?

Let request $i$ arrive at $a_i$, take service $s_{ij}$ on worker $j$, and complete at $c_i$. With no migration or parallel execution, $c_i-a_i\geq\min_j s_{ij}$ for any dispatcher. Thus the 95th ordered value of $\{\min_j s_{ij}\}$ is a **no-queue lower bound** for a *specified* service matrix. This lower bound assumes every request can simultaneously use its fastest worker, so it ignores capacity competition. It is not a feasible schedule.

The eight old physical replays cover all 400 requests. The normalized service matrix fixes each request's output token count to the median across runs; 353 requests had identical output token counts in all eight replays. All three workers were observed for 316 requests, two for 82, and one for two. Missing worker times were estimated by a ridge fit on the disjoint 334-request measured training set. Four-fold missing-predictor absolute p95 errors were 2.68 s on C1, 0.47 s on C2, and 2.30 s on C3. For this constructed matrix:

| Diagnostic | End-to-end p95 (s) | Meaning |
|---|---:|---|
| Physical GoodServe adaptation | 36.29 | Best measured policy on the old 400 trace |
| Physical fixed ECT | 36.84 | Measured baseline |
| Greedy with each request's true modeled service, no future arrivals | 36.39 | Feasible in the model, but uses unavailable knowledge |
| Hindsight feasible search, with mean and SLO no worse than GoodServe in the model | 34.06 | Best *found* schedule; bounds the modeled optimum from above, but is not an attainable online result |
| Hindsight search restricted to **physically observed** request/device pairs, same mean/SLO constraints | 33.94 | Stronger feasible diagnostic; no imputed service was selected, but future arrivals and all service times are known |
| No-queue lower bound, modeled service matrix | 28.40 | 22% below GoodServe; capacity ignored |
| Missing entries set to zero, no queue | 19.95 | Extreme mathematical relaxation, not a meaningful performance target |

The modeled replay reproduces physical GoodServe p95 as 36.30 s and ECT as 36.87 s. The hindsight search is stochastic and may miss a better schedule. It found no p95 gain when additionally constrained to ECT's lower mean latency; this is **not** a proof that such a schedule is impossible. The 34.06 s hindsight result has mean 7.68 s and 27/400 SLO misses; modeled GoodServe has mean 7.84 s and 28 misses. These are simulated outcomes using normalized service, not new physical measurements. [Service reconstruction](oracle_headroom.py) · [Hindsight search](oracle_search.py) · [Machine-readable evidence](../models/phase2/fengfei-headroom-20261125/oracle-search.json)

The observed-pair-only search improved the best found p95 to **33.94 s** (6.5% below modeled GoodServe) with mean **7.30 s** and **27/400** SLO misses. Its choices use no imputed worker time, but each chosen service is still a median from prior runs normalized to a common output length. It remains a *hindsight* schedule. [Observed-pair restriction](oracle_observed_search.py) · [Result](../models/phase2/fengfei-headroom-20261125/oracle-observed-search.json)

That schedule increased p99 from **57.94 to 59.18 s** and the slowest 20 requests' mean from **50.13 to 51.28 s**. A second observed-pair search required p99 and slowest-20 mean to be no worse than GoodServe as well as the mean/SLO guards. Its best found p95 was **36.25 s**, only **0.16%** below GoodServe, with p99 unchanged and mean 7.50 s. This is a search result, not a proof that a larger fair p95 gain is impossible. It demonstrates how a p95-only objective can improve one percentile by pushing a few users farther into the tail. [Tail-guarded search](../models/phase2/fengfei-headroom-20261125/oracle-observed-tail-guard.json)

For the constructed full service matrix **without p99/tail-fairness constraints**, the unknown optimal p95 is therefore somewhere in **[28.40, 33.94] s**: the left end ignores queue capacity, and the right end is a feasible hindsight assignment. This interval is conditional on the constructed service matrix, not a confidence interval for a live fleet. An online algorithm has less information than the hindsight schedule and may be unable to approach 33.94 s. The 36.25 s tail-guarded search is a different constrained problem.

The gap to the no-queue number cannot be claimed as recoverable by routing: the fastest CPU is shared and its long generations compete. Conversely, the feasible hindsight result shows that there is some assignment headroom on this particular trace. Perfect knowledge of the **current** request alone does not solve the future congestion problem: its greedy p95 was 36.39 s, close to GoodServe. The 20 slowest ECT requests were all chat with a 1,024-token cap; their mean queue delay was 6.30 s. A useful policy must improve the placement and capacity interactions of these long generations without sacrificing the many short requests.

An additional modeled load sweep rescaled only the **old 400 development trace's arrival times**, keeping its normalized service matrix fixed. GoodServe's p95 stayed near **36.1–36.5 s** from 0.12 through 0.30 requests/s; ECT stayed near 36.3–36.5 through 0.25 and rose to 48.6 at 0.30. This shows that choosing a higher offered rate on this old workload would mainly make ECT weaker; it would not create an easy improvement over GoodServe. The sweep is not a new physical run and cannot establish behavior of the frozen ten-class final mix. [Load-sweep evidence](../models/phase2/fengfei-headroom-20261125/old400-rate-sweep.json)

## What we learned from ML failures

The earlier H8 counterfactual action-value regressor, tree, and ranker improved their local labels but failed the development p95 gate. Compiling those local labels into pairwise thresholds cost only 2.2 microseconds p95 for **choose-only** locally, but yielded a median 0.38% p95 improvement against ECT and regressed in 14/32 measured-training replay cells. A shared-queue deferral heuristic also regressed. [Direct policy](DIRECT_POLICY.md) · [Compiled policy](COMPILED_ROUTING.md)

The next experiment optimized a six-parameter nonlinear action score **directly on complete training-only trajectories**, with four-fold separation of measured request IDs. Inputs are predicted service, current estimated backlog, long-output flag and worker-specific offsets. The fast path is a few arithmetic operations. Its first version obtained a median 2.36% p95 improvement versus ECT in 32 held-out development replays, but regressed in 12; the low-load steady cell regressed by 7.25%. After normalizing output token counts and penalizing regression, the full model improved median p95 by 3.52% with 10/32 regressions. A compact version improved by 2.61% with 12/32 regressions. Replacing the 25 s risk hinge by a p95 threshold learned on each training fold reduced the full model's gain to 1.95% with 12/32 regressions. **These are simulator development results, not physical SOTA gains.** [Policy search](dispatch_tail_search.py) · [Full-model evidence](../models/phase2/fengfei-headroom-20261125/tail-search-full.json)

A pure-Python arithmetic implementation matched NumPy decisions on 11,000 synthetic states. Its local choose-only p95 was **2.5–2.8 µs** across four fitted folds, excluding queue-state extraction, locks, logging and network. This meets a narrow computation microbenchmark only; it does not establish a low **full router** dispatch p95. [Fast path](tail_policy_fast.py)

When the full-trace training loss also penalized p99 and the slowest-5%-mean regression, the held-out development median p95 improvement fell to **0.0%**; two folds retained the baseline weights and 8/32 cells still regressed. The current six-parameter family therefore does not solve the fair-tail objective. [Tail-guarded ML screen](../models/phase2/fengfei-headroom-20261125/tail-search-tail-guard.json)

The four development folds each contain only about 84 measured requests and are much more chat heavy than the old 400 trace: 89/334 measured training requests are chat, versus 56/400 in the old physical test. A hindsight search on those short, heavily loaded development traces found a median 31.7% p95 gain while preserving each trace's mean and SLO, but this **does not transfer as a 31.7% expectation** to the old 400-request mix; the old trace's best found feasible gain was 6.2% relative to GoodServe. The mismatch is a problem with the current development protocol. The nominal `rag-enterprise` mix gives 15% weight to short RAG, yet the old test has 298/400 short RAG (286 BoolQ), 56 chat and 46 tool, with no other classes. The selection pool had exhausted several other eligible classes, so the realized mix drifted substantially. A final plan must validate achieved class counts before running. [Development headroom](development_headroom.py) · [Evidence](../models/phase2/fengfei-headroom-20261125/development-headroom.json)

As a direct transfer check, the full-trace policy was fitted on all 334 measured training IDs and replayed on the modeled old 400 trace. Its p95 was **36.37 s**, versus **36.39 s** for the same estimator with ECT and **36.30 s** for the historical GoodServe assignment. This is another failure to beat the strongest baseline at the target load, and the 84 imputed worker outcomes make it diagnostic rather than a physical comparison. [Old-trace probe](old_trace_diagnostic.py) · [Result](../models/phase2/fengfei-headroom-20261125/old-trace-diagnostic.json)

A work-conserving shared queue with bounded reordering was also probed on the same modeled trace. The window-tail rule matched GoodServe's 36.30 s p95 both with training-predicted and perfect current service, while its SLO fraction was lower than GoodServe's. It therefore does not justify changing the architecture just to reorder waiting work. [Shared-queue diagnostic](shared_queue_diagnostic.py) · [Result](../models/phase2/fengfei-headroom-20261125/shared-queue-diagnostic.json)

## Literature boundary

- [QUARTZ (Findings of ACL 2026)](https://aclanthology.org/2026.findings-acl.1888.pdf) already predicts service-time quantiles and routes for TTFT tail/SLOs. Quantile prediction alone is not novel.
- [Beyond Prediction (ICML 2026)](https://proceedings.mlr.press/v306/li26n.html) already targets LLM tail latency via distribution-aware priority and preemption. We cannot claim generic tail-aware scheduling as novel.
- [Decoupling Readiness from Release (2026 preprint)](https://arxiv.org/abs/2609.10964) already uses a mean-CVaR objective and online work estimates for agentic workflow tail latency. A CVaR loss by itself is not a novelty claim; its workflow turn-release setting differs from our whole-request heterogeneous device routing.
- [GoodServe](https://arxiv.org/html/2605.16867), [Lodestar](https://arxiv.org/html/2606.00946), [LYREO](https://arxiv.org/html/2609.17193), and [ACHQ](https://proceedings.mlr.press/v238/jali24a/jali24a.pdf) cover heterogeneous service, learned routing, delayed feedback, and structured queue policies. Our differentiator, if it survives testing, must be a **measured full-trace p95 objective for small heterogeneous whole-request CPU fleets with a compiled, batch-updated policy**, plus evidence under joins/leaves and a low full-router overhead. The current prototypes have not established that claim. Adaptations of other papers in our code are not their full published systems.

## Next locked gate

The next algorithmic hypothesis is a **whole-trace counterfactual tail critic**. For a candidate device choice at an observed queue state, replay the remaining development trace with that one choice forced and an otherwise fixed continuation policy. Use a smoothed count of requests near the training-derived p95 threshold, plus mean, SLO and p99 guards, as its *action label*. Train a small shared hardware-feature model to estimate the **marginal future tail effect** of each action. This differs from the failed H8 label (which optimizes eight-request mean/SLO), from QUARTZ's quantile of the **current** request's prefill, and from LYREO's long-term **mean** objective. It is still only a hypothesis: offline hindsight labels can be noisy and the continuation policy can create distribution shift. Train it on measured development IDs, validate on disjoint IDs, then distill only if the full router remains fast. In the online phase, collect chosen-device completions in batches of 100, refit in a background process, and publish an immutable policy snapshot atomically; the next 100 requests continue under the old snapshot until the new one is ready. This preserves a nonblocking dispatch path but must include background CPU cost in accounting.

1. Build representative 400–1,000-request development traces with the intended workload mix, especially the short QA/RAG requests scarce in the 334 matched training measurements. A [frozen training expansion](../models/phase2/fengfei-prior-1000-20261125/plan.json) adds 666 new train IDs to reach exactly 1000 distinct IDs across ten classes (SHA-256 `ff80e8e4c58f88e713691d415d095e3abb43efa732ec9a8a28f7d784253beed8`). Obtain matched per-worker service for the new IDs. Use only development data for model choice. If the old 400-run outcomes are used to fill this gap, label those 400 IDs as development forever.
2. Compare a full-trace learned policy with ECT, FIFO, Round Robin, GoodServe, Lodestar, QUARTZ-style quantile routing, and at least one other feasible recent scheduling adaptation on the *same* traces and generation settings. Report where a paper's assumptions differ from our worker model.
3. Require a stable paired p95 improvement at the intended 0.18 requests/s mix, no severe low-load regression, and low measured **full router** decision p95 before a new physical run. Freeze weights and code. The [disjoint final test plan](../models/phase2/fengfei-final-frozen-20261125/plan.json) is already locked to 1000 unique requests across ten exact class quotas, excluding 1440 previously selected pool IDs (SHA-256 `295d7fda887c44a9a706bbd89b1f731a51ad589f593adc4bd711fa3c39c8ca4d`). Do not train, inspect outcomes, or tune hyperparameters on those IDs. Report paired uncertainty and all required metrics, including fourth-worker join and worker loss.
4. If the intended mix has little recoverable headroom or the candidate fails this gate, report that limitation. A novel label or a tuned development metric cannot guarantee superiority over strong baselines.

The additional 666-request collection is running as a resumable three-worker run: [collector](collect_prior_1000.py) and [validator](verify_prior_1000.py). Using the original 334-request output-length prior, estimated serial service work was 2.53 h on C1, 4.38 h on C2, and 2.02 h on C3 when run concurrently; this is a planning estimate, not a measured wall-time or bill. C1 and C2 began first. After the user confirmed C3 was running, we found its former transient model service had not survived reboot, restored the original Qwen3.5-2B server and verified private connectivity from the router, then started C3. The collection writes a durable per-request journal on the router and will be checked and copied into this project when complete.

At C3 request 123, its server was killed by the Linux OOM killer (7.6 GiB anonymous RSS). Its old deployment command lacked C1/C2's `--kv-unified --cache-ram 0` flags. The first 122 C3 records were retained under `collection/C3-pre-oom-20261125` on the router for audit, then C3 was restarted with the matching cache flags, the same model/build, 16,384 context and four slots. The C3 preflight again matched the workers' prompt-template fingerprint, and its 666-request journal was restarted from zero so the fitted prior will not mix C3 configurations. C1/C2 collection continued. [Corrected worker setup](setup_prior_cpu_worker.sh)

An initial **whole-trace counterfactual tail critic** was implemented in [tail_externality_critic.py](tail_externality_critic.py) and tested on the old 334 train IDs, with four-fold request-ID separation. It fits a tiny shared linear correction to current estimated completion time using labels from three forced assignments followed by ECT continuation over the rest of each training trace. The objective charges mean, SLO violations, and tail exceedance to discourage p95 gaming. Inner-training selection chose zero correction in three of four folds; held-out median p95 change was **0.0%**, with 3/32 regression cells. This is another failed development screen, not evidence of superiority. Its labels and current 13-feature scorer will be revisited only if the representative 1000-ID train set reveals learnable tail externalities. [Development evidence](../models/phase2/fengfei-headroom-20261125/tail-critic-old334.json)

Two capacity-reservation variants also failed the same old-334 training-only screen. A static learned shadow price for future tail-critical request shapes tied ECT's median p95 but was **2.51% worse than GoodServe**; a state-dependent, distributional next-arrival lookahead likewise tied ECT and was **2.65% worse than GoodServe**, with 23/32 GoodServe regression cells. These are candidate screens on short, class-skewed folds, so neither conclusively rules out the ideas on the representative 1000-ID development set. They do rule out claiming improvement now. [Static policy](tail_opportunity_policy.py) · [Dynamic policy](tail_distributional_lookahead.py) · [Static evidence](../models/phase2/fengfei-headroom-20261125/tail-opportunity-old334.json) · [Dynamic evidence](../models/phase2/fengfei-headroom-20261125/tail-dynamic-old334.json)

A [quality audit](quality_comparison.py) on the old matched 400 physical replay checked exact text agreement and supported QA exact match/F1 against the provided references. GoodServe's text agreed with ECT on **96.75%** of requests, and QA exact match differed by only one of 298 QA requests (75.84% versus 75.50%). FIFO and Round Robin showed more text variation despite identical generation settings. This is a diagnostic on the old skewed trace; code execution, instruction following and tool-call correctness were not scored by this audit. [Quality evidence](../models/phase2/fengfei-headroom-20261125/old400-quality-diagnostic.json)

The first clean C1/C2/C3 snapshot contains **50 matched new train IDs**. A four-fold mixed-traffic replay using those 50 plus the older 334 train IDs gave ECT p95 of 105.58, 117.84, 121.33, and 108.41 s on four bursty 400-request traces at 0.18 requests/s. The no-queue lower bounds were 38.33, 36.89, 36.04, and 35.37 s. A future-aware feasible search found 79.23, 88.04, 65.30, and 82.54 s with no worse mean or SLO misses than ECT; adding p99 and slowest-20 guards yielded 92.18, 97.03, 70.43, and 82.39 s. These are **very preliminary conditional diagnostics**: the trace repeats a small number of measured train prompts, the search knows future arrivals and all device outcomes, and a 4,000-step heuristic is not an optimum certificate. They suggest more capacity-interaction headroom in the ten-class mix than the old RAG-heavy physical 400, but cannot predict a deployable gain. [Reproducible diagnostic](representative_headroom.py) · [Train-only result](../models/phase2/fengfei-headroom-20261125/representative-headroom-partial50.json)

The 50 matched requests produced identical output-token counts across workers in 23 cases. The median cross-worker output-token spread was 2.5 and the p95 spread 129 tokens. Simulated service comparisons therefore normalize measured decode times to a common median output length; this removes most length differences but cannot make divergent generated text equivalent. The final physical replay must report output quality and actual tokens alongside latency. [Snapshot](../models/phase2/fengfei-prior-1000-20261125/collection-snapshot-50/snapshot.json)

For the fourth recent-method comparison, a routing-only QUARTZ adaptation now uses a train-fitted 95th prefill residual plus expected waiting work on each CPU. The published QUARTZ also has a SGLang admission heap, prefix/KV telemetry and fairness mechanisms, which this one-slot CPU benchmark cannot reproduce. Its result will be labeled **quartz-ttft routing adaptation**, not the full QUARTZ system. [Baseline code](dispatch_benchmark.py) · [Training code](fit_sota_1000.py)

An exploratory **direct learned score** was added to avoid making the main policy an ECT rule with a small correction. Its 12 shared coefficients score each worker from predicted service, queue work, request shape and their interactions; no worker ID or future state is used at dispatch. They are fitted against whole-trace p95 with mean, SLO, p99 and slowest-5% guards. On four-fold simulation from the 100-new-ID prefix plus 334 older train IDs, 30-candidate fitting yielded median p95 changes of **-8.98% vs ECT** and **-10.93% vs the GoodServe dispatch adaptation** across 48 held-out cells. However it regressed in 16/48 and 8/48 cells respectively, and one fold's 0.23 requests/s cell was severely unstable. The method is promising at the target 0.18 rate but **fails the cross-regime robustness gate** and is not ready for physical testing. This screen repeats measured training prompts and is not a final test. [Policy](tail_shape_policy.py) · [Cross-fold screen](tail_shape_development.py) · [Result](../models/phase2/fengfei-headroom-20261125/shape-policy-partial100.json)

A monotone-backlog version constrains every queue-dependent coefficient to be nonnegative, gives idle workers a nonpositive score bonus, and forces a positive quadratic backlog term. This implements a capacity safety property: holding all other workers' states fixed, increasing one worker's estimated queue cannot make that worker's score better. On the same preliminary screen, median p95 changed **-8.99% vs ECT** and **-8.20% vs GoodServe**; its worst held-out p95 ratio to ECT was 1.14, versus 3.99 for the unconstrained policy. It still regressed in 13/48 ECT cells and 9/48 GoodServe cells, so the complete 1,000-ID screen remains necessary. This is a monotonicity property of the scorer, not a proof of optimal routing or queue stability under arbitrary arrivals. [Constrained result](../models/phase2/fengfei-headroom-20261125/shape-stable-partial100.json)

The scorer has an allocation-free Python implementation with identical choices to its NumPy development form on 10,000 random states. A local 10,000-call measurement, including construction of three small dictionaries, had **11.1 microseconds choose-only p95**. The physical [router integration](dispatch_tail_shape.py) records the actual estimated completion time in the HTTP header and the learned score separately in its audit. Full-router dispatch p95 must still be measured. For fair 1,000-request baselines, [benchmark](dispatch_benchmark.py) now accepts an explicit client timeout and maximum in-flight count: the representative train-only simulator projects Round Robin p95 above 1,000 s, so the old 900 s timeout and 64-client cap would censor or delay its requests. The actual resource cost and delivery lag must be audited during physical replay.

The [online calibration path](online_tail_calibration.py) now collects only factual, chosen-device server timings and output lengths. Every complete index window of 100 submits a background update of per-worker prefill/decode scale and per-class output-length scale; the router captures one immutable snapshot per decision, while requests continue under the previous version until publication. It saves versions, valid indices and update wall/CPU time. This is a **component update of the learned routing model**, while the 12 full-trace policy coefficients stay frozen; it is not a claim that counterfactual action values can be learned without exploration. The [physical runner](dispatch_tail_shape.py) supports prior and online policies under the same trace. A synthetic out-of-order batch test passed. Its predictive effect and actual router overhead remain unmeasured until the complete matched training set is fitted.

The same [benchmark runner](dispatch_benchmark.py) is prepared for a **C4 join at a frozen request index** or a separate **graceful C1/C2/C3 leave**. A leave stops new assignments while admitted work drains; it is not a crash or hard failure. FIFO, Round Robin, ECT, GoodServe's dispatch adaptation, and the proposed direct prior/online policies can be replayed under identical churn timing. For the scored join, all policies use one freshly collected C4 short probe, warm-up, and health checks. The device-neutral direct score then scores C4 without refitting its 14 weights. C4 compatibility and network health must be rechecked when it is started. The user raised the experiment budget cap to $35 on November 25; actual billing remains unavailable under this account role.

With **200 clean new matched training IDs** (534 train IDs total), the monotone direct policy trained with 120 candidates had median held-out p95 changes of **-9.88% vs ECT** and **-14.33% vs GoodServe's dispatch adaptation** over 48 simulated traffic cells; 12 and 5 cells respectively regressed. At the target 0.18 requests/s, the 16 cells averaged 97.39 s p95 for the candidate, 108.36 s for ECT and 108.14 s for GoodServe. Candidate p99, slowest-5%-mean, mean latency and SLO fraction also improved on average in those target-rate cells. Its worst p95 ratio to ECT over the full 48-cell sweep was 1.13, so it still lacks a universal no-regression guarantee. These are train-only replays with repeated requests, not the final physical result. [200-ID candidate screen](../models/phase2/fengfei-headroom-20261125/shape-stable-partial200.json)

The 200-ID hindsight diagnostic gave ECT p95s of 99.51, 100.41, 152.15 and 147.03 s on four 400-request bursty traces, and feasible future-aware schedules found 74.25, 67.65, 81.09 and 105.23 s with mean/SLO guards. The no-queue floors were 36.89, 36.36, 37.05 and 36.51 s. These are conditional best-found diagnostics, not online achievable bounds. [Headroom screen](../models/phase2/fengfei-headroom-20261125/representative-headroom-partial200.json)

The train-only 1,000-request capacity planner estimated Round Robin p95 between roughly 1,000 and 3,000 seconds and at most 157 simultaneous unfinished client requests across four folds. FIFO and ECT remained below roughly 355 seconds maximum response. These figures justify an explicit 5,400-second client timeout and 256 in-flight slots for the frozen physical protocol; the load generator's actual release lag, resource use and failures still need checking. [Capacity planner](plan_replay_capacity.py) · [Planning result](../models/phase2/fengfei-headroom-20261125/capacity-plan-partial200.json)

An equal-budget test added two hardware-capability opportunity features to the direct scorer, so it could explicitly reserve the fastest decoder or prefill worker for a matching request shape. With the same 534 measured train IDs and 120 candidate evaluations per fold, that 14-feature version achieved a median simulated p95 change of **-5.18% vs ECT** and **-11.10% vs GoodServe**, with 14/48 and 7/48 regression cells. The simpler 12-feature monotone scorer achieved -9.88% and -14.33%, with 12/48 and 5/48 regressions. We therefore retain the simpler version for the next complete-training gate. These are development simulations on repeated measured prompts, not physical improvements. [Capability variant](tail_capability_policy.py) · [Equal-budget result](../models/phase2/fengfei-headroom-20261125/capability-partial200-120.json)

A delayed-feedback, chosen-device-only simulation checked the online calibration path on the same 534-ID development pool. The fixed 12-feature prior and its batch-updated counterpart were replayed on 48 held-out traffic cells, with actual completion times determining when each 100-index batch became available. The online variant changed median p95 by **-0.04%** relative to the prior and regressed in **17/48** cells. It therefore does **not** establish an online benefit in this stationary setting. The simulation reuses measured prompts and normalizes output length; it is not a physical result. The calibration path remains a prespecified ablation, and any stronger online update must pass a new train-only gate before the frozen physical evaluation. [Online screen](online_tail_development.py) · [Evidence](../models/phase2/fengfei-headroom-20261125/online-partial200.json)

The fixed four fold models from the 534-ID screen were also replayed over **1,000-request** development traces, matching the final test horizon while still using only held-out training IDs. Across 48 cells the candidate changed median p95 by **-6.44% vs ECT** and **-10.07% vs GoodServe**; 12 ECT cells and 2 GoodServe cells regressed. In the eight target-rate bursty cells, mean p95 was **115.47 s** for the candidate, **133.35 s** for ECT and **132.70 s** for GoodServe. This is encouraging horizon robustness but still repeats measured prompts and cannot predict the physical final result. [1,000-request screen](tail_shape_long_trace.py) · [Evidence](../models/phase2/fengfei-headroom-20261125/shape-stable-1000horizon-partial200.json)

A separate synthetic-drift screen doubled C3 service time for requests numbered 500 onward and gave the online updater only chosen-device completions. Over 48 training-only 1,000-request cells, online calibration improved median p95 by **2.70%** relative to the frozen prior, but still regressed in 16 cells; the most congested 0.23 requests/s bursty regime was worse on average. At the intended 0.18 bursty rate, the eight-cell mean p95 changed from **182.48 to 180.07 s**. This is a deliberately injected slowdown applied by request index, not a measured AWS fault or proof of reliable drift adaptation. [Drift diagnostic](online_tail_development.py) · [Evidence](../models/phase2/fengfei-headroom-20261125/online-c3-drift-partial200.json)

At the 1,000-request horizon, the same unchanged batch calibrator improved median p95 by **1.01%** across 48 stationary development cells, but regressed in 19 and increased the eight target-rate bursty cells' mean p95 from **115.47 to 116.06 s**. A small sensitivity screen of weaker (10 worker / 5 class pseudocounts) and stronger (200 / 100) shrinkage did not improve the target-rate bursty mean in either stationary or injected-C3-slowdown traces, so the original 50 / 20 pseudocounts remain the prespecified online ablation. These are training-only simulator outcomes, not physical results. [1,000-request online screen](../models/phase2/fengfei-headroom-20261125/online-1000horizon-partial200.json)

Increasing the same 534-ID monotone scorer search from 120 to 400 candidates reduced median p95 vs ECT from -9.88% to **-10.22%** on the 400-request development cells; GoodServe median changed from -14.33% to **-14.08%**, with 3 instead of 5 GoodServe regression cells. On the separate 1,000-request horizon check, the 400-candidate model improved median p95 and reduced GoodServe regressions to 1/48, but the **primary 0.18 bursty mean p95 worsened** from 115.47 to 117.65 s. We therefore retain 120 candidates for the final fit, according to the primary target-rate criterion, rather than selecting the larger search by aggregate median alone. This is another train-only sensitivity check. [400-candidate screen](../models/phase2/fengfei-headroom-20261125/shape-stable-partial200-400cand.json) · [Long-horizon check](../models/phase2/fengfei-headroom-20261125/shape-stable-1000horizon-partial200-400cand.json)

The frozen final plan contains 1,000 distinct test requests: 330 QA with exact/F1 references, 139 GSM8K final-number requests, 180 multiple-choice, 11 boxed-math exact answers, and 30 summaries with word ROUGE-L F1 can be scored deterministically. The quality audit now covers these **690/1,000** requests and records exact text agreement across every request. The remaining 310 include code execution, instruction-following, tool-call AST, and open chat; those require separate task-specific judges and must be labeled unscored rather than treated as correct. [Quality scorer](quality_comparison.py)

The 300-new-ID snapshot (634 matched train IDs in total) produced a 120-candidate monotone policy with 400-request development median p95 changes of **-13.15% vs ECT** and **-11.40% vs GoodServe**; 13/48 and 10/48 cells regressed. Its separate 1,000-request horizon check had median changes **-6.54% vs ECT** and **-12.09% vs GoodServe**, with 10/48 and 3/48 regressions. At the target-rate bursty setting, eight-cell mean p95 was **115.29 s** for the candidate, **129.31 s** for ECT, and **127.51 s** for GoodServe. The held-out folds change as new train IDs are added, so percentages across the 200- and 300-new-ID screens are **not a paired learning-curve comparison**. The full 666-new-ID gate is still required. [300-ID screen](../models/phase2/fengfei-headroom-20261125/shape-stable-partial300.json) · [Long-horizon check](../models/phase2/fengfei-headroom-20261125/shape-stable-1000horizon-partial300.json)

A train-only graceful-leave capacity check showed that withdrawing one CPU at the main 0.18 requests/s rate overloads the remaining two in the repeated-prompt model: after-leave p95 ranges from roughly 372 s (C2 exits) to 1,174 s (C3 exits) for ECT. This mostly measures capacity loss, not routing adaptability. At a separate 0.10 requests/s bursty rate, removing the fast-decode C3 at request 501 gave eight-cell after-leave mean p95 **174.80 s ECT**, **176.25 s GoodServe**, and **160.70 s direct candidate**. The result is simulated and rate-specific; a physical leave experiment should use its own frozen lower-rate plan and report that it is a different load regime from the main 0.18 test. [Graceful-leave simulator](tail_leave_development.py) · [Main-rate evidence](../models/phase2/fengfei-headroom-20261125/leave-partial300.json) · [0.10-rate evidence](../models/phase2/fengfei-headroom-20261125/leave-0.10-partial300.json)

The historical C4 hardware anchor used eight dedicated probes totaling **132.47 seconds of C4 execution**. Its fixed 128-target-input/32-output seed-0 probe took **5.99 seconds**; the one-probe prefill and decode rates differed from the eight-probe medians by less than 10% in the [contract test](test_quick_cpu_anchor.py). The scored join will acquire one *fresh* probe and record total wall time including warm-up and health checks; all policies reuse its immutable estimate. This is a protocol amendment made after observing fixed-fleet physical results, before any scored join. It reduces probing time but does not claim zero-probe generalization or guarantee low latency for a short-lived device. [Anchor collector](collect_quick_cpu_anchor.py) and [historical grid](../models/phase2/fengfei-prior-4cpu-20261122/anchors-c3-c4.json).

A separate train-ID-only C4 join simulation at request 501 uses that eight-point anchor for expected service and tests actual C4 service at 0.8, 1.0, and 1.2 times its anchor estimate. At the nominal factor, the direct candidate's mean after-join p95 was **77.50 s** against **76.57 s ECT** and **80.44 s GoodServe** across eight repeated-prompt traces. At the faster 0.8 factor, ECT was also better (73.59 vs 75.79 s); at the slower 1.2 factor, the candidate was slightly better (78.79 vs 79.69 s). This is an identified generalization weakness and a sensitivity check, not physical evidence or a reason to tune on the frozen final test. [Join simulator](tail_join_development.py) and [results](../models/phase2/fengfei-headroom-20261125/join-partial300.json).

At a later **734-ID matched training snapshot** (334 old + 400 new), the unchanged constrained 12-feature search with 120 proposals showed a smaller cross-fold 400-request median p95 gain: **2.74% versus ECT** and **4.41% versus GoodServe**, with p95 regressions in 15 and 13 of 48 cells. On 1,000-request repeated-prompt evaluation traces, the median gains were **1.35%** and **7.72%**, with regressions in 16 and 11 of 48 cells; at the target 0.18 bursty rate, mean p95 was **143.00 s** versus **150.30 s ECT** and **151.24 s GoodServe**. This weaker and uneven development result prevents treating the earlier partial-200/300 gains as stable. Cross-fold partitions and sampled request mixes change as the measured pool grows, so the snapshots are not a paired learning curve. The fixed 133-ID holdout planned after complete collection is the proper data-scaling check. [400-prefix fit](../models/phase2/fengfei-headroom-20261125/shape-stable-partial400.json) and [1,000-request diagnostic](../models/phase2/fengfei-headroom-20261125/shape-stable-partial400-long1000.json).

The earlier cross-fold screen fitted on **300-request trajectories**, whereas the deployment fitter used **400-request trajectories** and the physical target has 1,000 requests. Keeping the same 734 measured IDs, folds, seeds, rates, and 1,000-request simulated evaluation, fitting on 400 requests improved the median p95 comparison to **-10.46% versus ECT** and **-12.72% versus GoodServe**, with 12 and 2 regressions in 48 cells. At 0.18 bursty, the candidate's mean p95/p99/mean were **134.47/171.24/46.75 s**, versus **155.66/200.42/57.21 s ECT** and **151.24/193.66/57.59 s GoodServe**. This is a paired development-screen improvement from matching the training horizon more closely to the evaluation horizon; it remains a repeated-prompt simulation. All eight 0.14 steady cells regressed versus ECT, so the proposed policy is currently a high-load candidate rather than a universal winner. [400-trained/1,000-evaluated screen](../models/phase2/fengfei-headroom-20261125/shape-stable-partial400-train400-eval1000.json).

Training on 1,000-request trajectories with the same 734 IDs, folds, 120 search proposals, and 1,000-request evaluation did **not** improve the target cell: candidate mean p95/p99/mean became **135.92/177.83/47.44 s**. It had 10 ECT and 1 GoodServe p95 regression cells versus 12 and 2 for 400-request training, but the target and aggregate median p95 gains were slightly smaller. The 400-request fitting horizon remains the proposed choice pending the complete 1,000-ID development gate. [1,000-trained/1,000-evaluated screen](../models/phase2/fengfei-headroom-20261125/shape-stable-partial400-train1000-eval1000.json).

An additional service-monotonicity constraint required every service-dependent coefficient to be nonnegative, so a worker becoming slower cannot improve its relative score and an empty-queue tie selects the fastest predicted service. The property passed randomized scorer tests. With the same 734 IDs, 400-request fit and 1,000-request evaluation, this constrained ablation reduced 0.14-steady mean p95 only from **53.93 to 53.26 s** and still regressed versus ECT in all eight low-load cells. At the target 0.18-bursty rate it **worsened** mean p95 from **134.47 to 141.69 s** and p99 from **171.24 to 178.03 s**. We therefore retain only backlog monotonicity for the main candidate. [Ablation](../models/phase2/fengfei-headroom-20261125/shape-stable-service-monotone-partial400-train400-eval1000.json) · [Property test](test_tail_shape_monotonicity.py).

The C1/C3 matched-training audit found identical prompt-token counts on all 666 new IDs but equal output-token counts on only **368/666** and equal full response text on **286/666**. The exact GGUF SHA-256 on both workers was `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`, and both reported llama.cpp build `b1-44c20b1` and context 16,384. A small train-ID-only repeatability probe reran six prompts on each idle worker: **12/12 same-worker repeats reproduced the exact original text and output length**, including one math, chat and instruction prompt per worker. This supports a device-dependent generation difference rather than routine within-worker randomness on those six prompts; it does not prove all 666 are deterministic. The frozen physical comparison must report per-policy output length and reference quality alongside latency. [Matched journals](../models/phase2/fengfei-prior-1000-20261125/collection) · [Repeatability probe](probe_repeatability.py) · [Probe records](../models/phase2/fengfei-prior-1000-20261125/repeatability.json).

On the first 400 matched new training IDs, device mean output lengths were close (**237.50 C1, 237.56 C2, 235.78 C3** tokens), but reference scores varied by device on the small scored subsets. GSM8K final-number accuracy was **14/25 C1, 14/25 C2, 16/25 C3**; boxed-math exact was **12/34, 10/34, 14/34**; multiple choice was the same **45/67** on all three. QA exact was **10/90, 9/90, 9/90**. These samples are too small to infer a quality ranking, but they demonstrate why the frozen comparison needs score breakdowns, not merely aggregate latency or identical-model labels. [Training quality audit](training_quality_audit.py) · [400-ID evidence](../models/phase2/fengfei-prior-1000-20261125/quality-audit-400.json).

For that 734-ID, 400-trained candidate, the original online calibration changed simulated target-rate bursty mean p95 from **134.47 to 135.75 s** and regressed in 5 of 8 target cells. A prespecified 20% material-change publication gate produced **133.62 s** and regressed in 1 of 8 target cells; across all 48 stationary cells it left the median p95 unchanged and had 14 regressions. With C3 service doubled after request 500, the same gate changed target-rate mean p95 from **201.29 to 201.14 s** and regressed in 4 of 8 target cells. These small, variable effects do not establish that online adaptation reliably improves static or drifting systems. The 20% gate is a training-selected robustness choice, and its update cost and decision-version lag must be measured in the physical run. [Ungated stationary](../models/phase2/fengfei-headroom-20261125/online-partial400-train400-eval1000.json) · [Gated stationary](../models/phase2/fengfei-headroom-20261125/online-partial400-gate0p2.json) · [Gated drift](../models/phase2/fengfei-headroom-20261125/online-drift-partial400-gate0p2.json).

### Exploratory quick C4 admission amendment (November 25)

After the first fixed-fleet physical outcomes, before any scored C4 join, we changed the C4 admission protocol from its historical eight-probe grid to one fresh 128/32 seed-0 probe plus warm-up and health checks. All join policies share the resulting hardware rates and exact anchor SHA-256. The change is exploratory; the fixed-fleet primary protocol and frozen candidate weights remain unchanged. The C4 probe and health-check wall time will be reported separately from scored request latency.

On train-only repeated-prompt join simulations with 1,000 measured training IDs, using the historical single probe for *estimated* C4 service and the old full grid for simulated *actual* C4 service, the nominal after-join mean p95 across eight traces was **78.93 s** for the 14-parameter candidate, **82.38 s** for ECT, and **85.99 s** for the GoodServe adaptation. Under C4 service multipliers 0.8/1.0/1.2, the candidate yielded **78.50/78.93/80.17 s**, versus ECT **78.93/82.38/86.95 s**. This is sensitivity evidence only; no physical C4 join has run. [Training-only quick-anchor screen](../models/phase2/fengfei-prior-1000-20261125/capability-join-quick-train-only.json).

### Exploratory output-tail feature after online diagnostic

After inspecting the first 300 requests of the frozen online replay, request 226 exposed an output-length tail: an instruction request had a 1,024-token response versus about 183 tokens predicted from training, and its placement on C2 preceded several short requests with long C2 queue waits. The current frozen policy and its online run were **not changed**. A new train-only prototype instead adds a class-conditional 90th-percentile excess-output shadow cost to the already fitted 14-parameter score. The feature idea came after viewing partial final-test outcomes, so this is exploratory and any new performance claim would require a fresh untouched test.

Across 48 cross-fitted, repeated-prompt training cells, shadow weight 0.4 changed mean p95 from **119.23 to 115.18 s** and the intended 0.18-rps bursty mean from **105.45 to 101.44 s**, but regressed in **20/48 cells**. It is therefore not a robust replacement for the frozen candidate. The study identifies a plausible output-tail externality and a failed robustness gate, not a verified final-test gain. [Prototype](tail_output_risk_development.py) and [training-only results](../models/phase2/fengfei-prior-1000-20261125/output-risk-exploratory.json).

### Exploratory active-job survival estimate

The router can observe that an active request has *not* completed after its predicted service duration. Its original queue estimator then assigns that active job zero predicted remaining work, which can attract short requests behind an unexpectedly long generation. A train-only prototype replaced that value by either a small positive floor or a class-conditional output-length survival quantile; ECT received the same state estimate as the candidate for a fair comparison. The plain prototype exactly reproduced the existing scorer on one checked fold.

The proposed survival correction failed the robustness screen on 48 cross-fitted repeated-prompt training cells. With a 90th-percentile conditional residual after half the predicted service, candidate mean p95 rose from **119.23 to 126.49 s** and regressed in **34/48** cells. A 1-second active-work floor made the intended 0.18-rps bursty mean p95 **104.56 versus 105.45 s**, but regressed in **26/48** cells overall. ECT survival variants also showed frequent regressions. The zero-residual behavior is a real estimator limitation; these simple fixes are not reliable enough to deploy. This feature idea arose after viewing partial final results, so a future redesign also requires a fresh untouched test. [Simulator](conditional_survival_development.py) and [train-only screen](../models/phase2/fengfei-prior-1000-20261125/conditional-survival-floor-exploratory.json).

### Conditional routing headroom at the target load

To separate service time from routing opportunity, a new cross-fitted **training-only** comparison uses eight 1,000-request repeated-prompt traces at 0.18 requests/s with the intended burst pattern. Each held-out training request has a matched measured potential service time on all three CPUs. The mean p95 is **36.81 s** for the per-request minimum service time with all queueing removed, **95.38 s** for a myopic router that knows the current request's three potential service times, **105.45 s** for the learned fixed prior, and **116.08 s** for ECT using the same estimated service inputs. The learned prior beats ECT in **7/8** cells; the clairvoyant myopic rule beats the learned prior in **7/8**. The 36.81 s figure is an optimistic lower bound only within this measured replay, under the normalized common output length; it is not a valid bound on the distinct physical test. The 95.38 s rule has unavailable counterfactual information and is not a global p95 optimum. Its roughly 10 s gap to the prior shows that better service uncertainty handling has room to help on these development traces, but gives no expected physical gain. [Calculation](oracle_headroom_development.py) and [eight-cell evidence](../models/phase2/fengfei-prior-1000-20261125/oracle-headroom-train-only.json).

A four-fold, 1,000-ID training-only output-prediction screen compared the ridge prior with a 32-tree shallow random forest and an 80-step shallow histogram gradient booster, all using class, prompt length, and output cap. Mean absolute log output errors were **0.500 ridge**, **0.503 forest**, and **0.515 booster**. Local one-request Python prediction averaged **10 μs**, **2,482 μs**, and **913 μs**, respectively. These local timings include library call overhead and are not router latency measurements; a compiled tree could be faster. With these available features and samples, the nonlinear models added overhead without improving held-out output prediction. This does not rule out richer causal features or a better uncertainty model, but it argues against replacing the ridge with a generic forest solely for model complexity. [Screen](output_model_capacity_screen.py) and [four-fold evidence](../models/phase2/fengfei-prior-1000-20261125/output-model-capacity-train-only.json).

An exploratory follow-up after seeing the physical test tried **512-word
TF-IDF features plus numeric demand features** in a ridge output-length
predictor. Four-fold training-ID error improved from **0.500 to 0.484** mean
absolute log tokens; requests with an output more than twice the prediction
fell from **133 to 111**. In the 48 repeated training-trace routing cells,
however, mean p95 improved only **119.23 to 118.17 s**, with **22/48** cells
regressing. At the target 0.18-rps bursty load it improved **105.45 to
104.17 s**, but regressed in **4/8** cells. Local one-query text transform
and prediction averaged **0.96 ms**, versus about **0.01 ms** for the numeric
ridge. These timings are not full-router measurements, and the TF-IDF alpha
was selected on these same folds. This modest, unstable routing benefit does
not justify adding lexical inference to the frozen low-overhead policy.
[Prediction screen](text_output_prior_screen.py),
[routing replay](text_output_routing_screen.py),
[saved predictions](../models/phase2/fengfei-prior-1000-20261125/text-output-prior-train-only.json),
and [saved routing cells](../models/phase2/fengfei-prior-1000-20261125/text-output-routing-train-only.json).

The ridge systematically underpredicts some long outputs on matched training IDs: chat has median observed **909.5** versus median predicted **525.6** tokens, and instruction has **33/100** held-out cases more than twice its prediction. An exploratory service-estimate change raised only long-cap requests to at least their training-class 80th-percentile output length, while keeping the frozen 14-feature route weights. Across 48 cross-fitted development cells, mean p95 changed from **119.23 to 117.27 s**, with **15/48 regressions**; in the eight target-rate bursty cells, **105.45 to 102.14 s**, with **2/8 regressions**. Mean p99 in the target cells changed from **139.09 to 132.50 s**, but SLO fraction slipped from **0.453 to 0.448**. Giving ECT the same altered service prior changed its target p95 from **116.08 to 113.08 s**. The improvement is therefore modest, workload-dependent, and not solely a new routing-score gain. It is a post hoc exploratory candidate, not part of the frozen physical comparison; any performance claim requires a new independent test with enough long-generation prompts. [Cross-fitted screen](quantile_service_development.py) and [all cells](../models/phase2/fengfei-prior-1000-20261125/quantile-service-exploratory.json).

A focused diagnostic on the same eight target-load training cells had exactly
100 chat requests per cell. The class-conditional q80 prior changed the
14-coefficient policy's mean chat p95 from **126.42 to 122.97 s** and
non-chat p95 from **100.17 to 95.90 s**, with **2/8** chat and **3/8**
non-chat regressions. Giving q80 to ECT changed its chat p95 from **133.26
to 133.83 s**. The q80 learned policy beat q80 ECT on chat p95 in all eight
cells, but these cells repeat measured training prompts and use modeled
cross-device service. This screen motivates the separately frozen chat-rich
follow-up; it is not physical evidence.
[Diagnostic](quantile_chat_diagnostic.py) and
[cell records](../models/phase2/fengfei-prior-1000-20261125/quantile-chat-train-only.json).

To test whether the changed service prior simply needed new score weights,
we refitted the 14-coefficient capability score with the same 120-proposal
search budget on each outer training fold, using 80th-percentile long-output
service estimates throughout fit and evaluation. Across 48 held-out
training-ID traffic cells, the old weights with the new service prior had
mean p95 **117.27 s**; refitted weights had **117.44 s** and regressed in
**20/48** cells. At the intended 0.18-rps bursty load, their mean p95 values
were **102.14** and **102.19 s**, with **3/8** refit regressions. The refit
slightly increased target SLO fraction from **44.8% to 45.4%**, but did not
establish a tail gain. The optional secondary candidate therefore retains
the previously frozen 14 weights; a larger optimizer is not justified by
these training-only data. [Nested cross-fold refit](quantile_refit_development.py)
and [all 48 cells](../models/phase2/fengfei-prior-1000-20261125/quantile-refit-full-train-only.json).
