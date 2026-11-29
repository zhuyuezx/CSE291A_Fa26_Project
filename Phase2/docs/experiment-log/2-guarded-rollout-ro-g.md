# One method for every fleet and churn scenario: guarded rollout (RO-G), prespecified gate

> Historical log, kept as written. File paths, scripts and policy ids are those of the time (e.g. `dispatch_fleet_seq.py`, `ro-seq` = RO-S, `ro-ect` = RO-G, `models/phase2/...`); README.md maps them to the current layout.

**Recorded:** 2026-11-27, about 16:20 PST, before any RO-G result.

## Why

The user requires **one** routing method that works on all three fleets
(CPU, GPU, mixed CPU+GPU) and under device join and leave. Per-fleet winners
do not show generality. In fresh-seed simulation, RO-E (`ROLLOUT_GATE.md`)
is the only candidate that beats ECT and GoodServe on all three fixed fleets:
−11.3%, −6.9% and −12.9% vs ECT.

Its CPU failure was p99. A diagnosis on **development seeds only** (811/823)
found the cause: the worst RO-E requests are long (predicted 500–1,024 tokens).
The rollout placed them on devices whose estimated completion was 2–3× the
best, because the squared cost over 20 sampled future requests outweighs the
one new request.

## Method: RO-G

RO-E is unchanged (K = 16, H = 20, squared cost, ECT base policy, embedding
estimates, sampled futures from the training pool) except for one addition.
The candidate devices for the new request are restricted to available devices
whose estimated completion is ≤ (1 + β) × the best estimated completion.

β is a **single value for all fleets**, chosen from {0.1, 0.25, 0.5, 1.0} on
development seeds 811/823 (fixed fleets only):
- Among the β values whose target-cell p99 on every fleet is within +3% of
  ECT, pick the one that minimizes the worst fleet's median p95 ratio to ECT.
- If none qualifies, pick the β with the smallest worst-fleet p99 excess.

Under churn, both the rollout futures and the candidates use only the
currently available devices.

## Scenarios (simulation, 400 requests per cell)

- **Fixed:** all three devices, rates load-matched to 0.14/0.18/0.23 requests/s
  on the CPU fleet.
- **Join:** the fastest-decoding device is absent until request 200 and
  eligible from 200. The rates are the same as fixed.
- **Leave:** the fastest-decoding device receives no new requests from request
  200; its queue drains. The rates are 0.56 × fixed, matching the CPU
  physical leave plan (0.10 vs 0.18).

Fleets: CPU (C1, C2, C3), GPU (T4, L4A, L4B), mixed (C2, C3, T4). Each uses
the slot-mapped measured service times.

## Gate (fresh seeds 1051/1061, 48 cells per fleet × scenario, 9 combinations)

For **every** fleet × scenario:
1. RO-G median p95 change ≤ −3% against ECT and against GoodServe. Both
   are restricted to available devices. Each comparison may be worse in at
   most 12/48 cells.
2. On the 0.18-equivalent bursty cells, p99 and mean within +3% of ECT, and
   SLO within −2 points.

The frozen prior and EPI are reported on the fixed fleets for reference.

If all 9 pass, RO-G is the unified method. It then gets physical tests:
- the fixed fleet on each of the three fleets
- join and leave on the fleets the budget allows

If any combination fails, that failure is reported and no physical claim of
generality is made.

## β selection (development seeds 811/823, fixed fleets), about 16:35 PST

| β | CPU vs ECT | GPU vs ECT | mixed vs ECT | target p99 RO-G / ECT (CPU, GPU, mixed) | p99 rule |
|---|---|---|---|---|---|
| 0.1 | −7.77% (4) | −4.71% (13) | −3.55% (12) | 144.4/152.1, 71.7/82.6, 66.4/70.7 | ok |
| **0.25** | −7.66% (7) | −8.00% (8) | −6.48% (4) | 147.2/152.1, 66.1/82.6, 59.0/70.7 | ok |
| 0.5 | −9.55% (2) | −6.15% (9) | −8.59% (4) | 149.5/152.1, 67.9/82.6, 66.8/70.7 | ok |
| 1.0 | −9.66% (5) | −6.20% (12) | −9.56% (4) | 160.7/152.1, … | fails (CPU) |

Under the prespecified rule (worst-fleet median p95 among p99-qualifying β),
the choice is **β = 0.25**, with worst fleet −6.48%. The next best is β = 0.5,
with worst fleet −6.15%. β is now frozen for evaluation and for the physical
tests.

## Outcome (fresh seeds 1051/1061, β = 0.25), about 16:55 PST: **8 of 9 pass; GPU fixed fails**

The simulator-consistency check passed: ECT agrees with `cap.replay` to 1e-14.

| fleet × scenario | vs ECT | vs GoodServe | target p99 RO-G / ECT | mean | SLO | verdict |
|---|---|---|---|---|---|---|
| CPU fixed | −10.50% (5) | −18.79% (2) | 199.5 / 223.1 | 51.2 / 62.5 | 41.7% / 37.0% | pass |
| CPU join | −12.99% (3) | −13.02% (3) | 673.2 / 731.8 | 247.8 / 291.1 | 8.3% / 4.4% | pass |
| CPU leave | −9.73% (3) | −13.82% (3) | 228.1 / 277.5 | 54.3 / 62.2 | 47.7% / 46.2% | pass |
| GPU fixed | −5.92% (**16**) | −21.36% (7) | 104.5 / 118.1 | 27.6 / 31.2 | 57.7% / 53.2% | **fail** (item 1: 16 > 12 cells) |
| GPU join | −7.89% (2) | −6.24% (5) | 1284.2 / 1256.5 | 305.9 / 325.8 | 14.8% / 14.8% | pass |
| GPU leave | −9.53% (5) | −11.62% (2) | 904.3 / 931.3 | 238.8 / 253.4 | 46.7% / 46.5% | pass |
| mixed fixed | −7.16% (8) | −18.30% (3) | 93.1 / 120.2 | 28.7 / 32.6 | 55.7% / 50.0% | pass |
| mixed join | −9.72% (3) | −9.03% (4) | 1021.1 / 1067.2 | 268.3 / 288.3 | 14.8% / 14.9% | pass |
| mixed leave | −11.95% (6) | −12.28% (3) | 702.4 / 763.4 | 199.9 / 224.3 | 47.2% / 46.6% | pass |

**Reference on the fixed fleets.**

| fleet | RO-G vs frozen prior | RO-G vs EPI |
|---|---|---|
| CPU | −9.18% (7) | −8.51% (8) |
| GPU | −5.06% (16) | −0.24% (23) |
| mixed | −4.82% (12) | −4.89% (10) |

**Reading.**
- One method with one frozen β beats ECT and GoodServe on the median in all 9
  combinations. It improves p99, mean and SLO everywhere except GPU join,
  where p99 is +2.2% (within the +3% rule).
- The prespecified gate still fails on GPU fixed. There the median gain is
  −5.9%, but 16 of 48 cells are worse (the limit is 12), so the strict claim
  "works on every fleet and scenario" is **not** established in simulation.
- The join and leave cells on the GPU and mixed fleets are heavily overloaded
  while the fastest device is absent. The large p99 values reflect that load,
  and they apply to every policy alike.

## Physical RO-G protocol (recorded about 17:05 PST, before any physical join/leave RO-G request)

The user chose to advance RO-G (β = 0.25, frozen) to physical tests. The
simulated GPU-fixed failure is reported as a limitation.

**Physical churn scenarios.** These switch to a *slower* device joining or
leaving at request 500 of 1,000, at the fixed-fleet rate:
- GPU fleet: L4B joins or leaves.
- Mixed fleet: C3 joins or leaves.

Without the T4, the GPU fleet would be unboundedly overloaded, and one policy
would need many hours to drain. A simulation check on fresh seeds 1063/1069,
using the same slow-device definition (churn at request 200 of 400, rate
factor 1.0), passed all four combinations:

| scenario | vs ECT | vs GoodServe | target p99 RO-G / ECT |
|---|---|---|---|
| GPU, L4B joins | −9.67% (6) | −22.98% (3) | 79.5 / 98.4 s |
| GPU, L4B leaves | −6.68% (7) | −19.28% (5) | 84.8 / 101.5 s |
| mixed, C3 joins | −6.52% (5) | −13.32% (3) | 93.6 / 103.2 s |
| mixed, C3 leaves | −6.41% (9) | −10.38% (7) | 90.3 / 97.9 s |

**Physical runs.** All run sequentially on the frozen plans:

| fleet | plan | runs |
|---|---|---|
| CPU fixed | secondary chat | RO-G (`ro-ect`); compared with the completed ECT, GoodServe, prior, EP and EPI runs |
| GPU fixed | GPU plan | RO-G; compared with the completed ECT, EPI, GoodServe, prior, FIFO and RR runs |
| mixed fixed | mixed plan | ECT, RO-G, GoodServe, frozen prior |
| GPU join / leave | GPU plan | ECT, RO-G, GoodServe |
| mixed join / leave | mixed plan | ECT, RO-G, GoodServe |

**Shared settings.**
- Embeddings and templates come from the T4G for every RO-G run.
- RO-G uses the same frozen pool (`ro-pool.json`, `0025f703…`) everywhere.

**Decision rule** (as in `PHYSICAL_EP_PROTOCOL.md`): RO-G is better than a policy
only if its p95 is lower and the paired 50-request block interval excludes
zero. Join and leave runs also report the before and after segments.

## Physical result: CPU fixed fleet (about 17:30 PST, 1,000/1,000, same frozen secondary-chat plan)

| policy | p95 s | p99 s | mean s | SLO | decision p50 / p95 |
|---|---|---|---|---|---|
| **RO-G** | 74.67 | 127.95 | 22.75 | 66.2% | 51 / 576 ms |
| ECT | 77.79 | 114.09 | 24.71 | 64.4% | ~0 |
| GoodServe | 87.96 | 118.14 | 27.28 | 59.7% | ~0 |
| frozen prior | 69.50 | 103.28 | 22.02 | 66.7% | 0.1 ms |
| EP | 74.49 | 101.40 | 22.97 | 66.5% | 45 / 510 ms |
| EPI | 84.54 | 109.15 | 26.47 | 58.3% | 45 / 517 ms |

**Verdicts** (paired 50-block interval):

| RO-G against | p95 change | interval | verdict |
|---|---|---|---|
| GoodServe | −15.1% | [−25.2, −0.1] s | **better** |
| ECT | −4.0% | [−21.4, +8.5] s | indistinguishable |
| frozen prior | +7.4% | [−7.2, +22.4] s | indistinguishable |
| EP | +0.2% | | indistinguishable |
| EPI | −11.7% | | indistinguishable |

**Diagnosis (post hoc, descriptive).**
- RO-G's 100-request window p95 beats ECT in 6 of 10 windows (for example 52 vs
  89 s and 76 vs 106 s).
- It loses in the 600–800 burst. Its worst requests are mostly very short
  ones (2–5 output tokens) that queued 130 s or more on C2, the slowest decoder.
- Long requests that the length predictor underestimated (for example 1,024
  output tokens) were placed on C2 as if short. Short requests then piled up
  behind them. The β guard compares estimated completions, so it cannot
  catch a misprediction.
- RO-G runs with the plain elapsed-time remainder (`use_progress=False`) to
  match the simulator. A streamed-progress remainder would expose the
  blocked device once decoding passes the estimate. That is a new variant
  and needs its own fresh-seed gate before any physical use.
- The GPU and mixed physical runs continue with the frozen RO-G.

## Physical result: GPU fixed fleet (2026-11-28, about 10:00 UTC, 1,000/1,000, frozen GPU plan)

The first RO-G attempt was cut off by the account's daily spend limit at
582/1,000. It was rerun from scratch as `attempt-02`, and the partial
`attempt-01` was deleted. The policy, plan, pool, β and endpoints are
unchanged. Baselines are the completed `fixed/` runs.

| policy | p95 s | p99 s | mean s | SLO | decision p95 ms |
|---|---|---|---|---|---|
| **RO-G** | 74.91 | 96.56 | 25.40 | 59.7% | 744 (p50 78) |
| ECT | 84.46 | 145.50 | 30.06 | 53.8% | 0.05 |
| GoodServe | 84.53 | 114.72 | 34.14 | 41.1% | 0.05 |
| EPI | 73.50 | 151.02 | 27.15 | 58.2% | 730 |
| frozen prior | 88.56 | 146.12 | 28.26 | 58.2% | 0.08 |
| FIFO | 77.57 | 94.13 | 29.63 | 50.1% | 0.10 |

Requests per device under RO-G: T4 408, L4A 334, L4B 258.

**Verdicts** (paired 50-block interval; `ep_physical_report.py --candidate ro-ect`):

| RO-G against | p95 change | interval | verdict |
|---|---|---|---|
| ECT | −11.3% | [−48.4, +3.7] s | indistinguishable |
| GoodServe | −11.4% | [−27.4, +0.2] s | indistinguishable |
| EPI | +1.9% | [−10.9, +7.3] s | indistinguishable |
| frozen prior | −15.4% | [−27.5, +2.5] s | indistinguishable |
| FIFO | −3.4% | [−11.4, +9.1] s | indistinguishable |

**Reading.**
- On this fleet, RO-G has the best p99 among the score-based policies
  (96.6 s, against 145.5 s for ECT) and the best mean and SLO fraction of
  every policy.
- Its p95 is 11% below ECT and GoodServe, close to the simulated −5.9% to
  −6.9%. The single trace cannot separate the two; the GoodServe interval
  only just touches zero (+0.2 s).
- Unlike the CPU fleet, there is no tail penalty here.

## Physical result: GPU fleet, L4B joins at request 500 (2026-11-28, 11:33 UTC, 1,000/1,000 each)

| policy | p95 s | p99 s | mean s | SLO | before 500: p95 / p99 | after 500: p95 / p99 / max |
|---|---|---|---|---|---|---|
| **RO-G** | 84.95 | 91.18 | 31.29 | 47.4% | 82.3 / 91.2 | 86.2 / 91.2 / 98.9 |
| ECT | 80.20 | 106.02 | 31.10 | 46.3% | 72.0 / 85.4 | 88.7 / 116.1 / 163.3 |
| GoodServe | 88.89 | 104.40 | 37.93 | 32.3% | 78.5 / 86.2 | 94.5 / 109.0 / 156.5 |

Requests per device: RO-G T4 450, L4A 407, L4B 143; ECT 505 / 365 / 130;
GoodServe 454 / 411 / 135.

| RO-G against | p95 change | block-50 interval | verdict |
|---|---|---|---|
| ECT | +5.9% | [−12.1, +16.3] s | indistinguishable |
| GoodServe | −4.4% | [−13.0, +4.2] s | indistinguishable |

**Reading.**
- This is the first physical combination where RO-G's p95 is above ECT's.
  The difference is not separable.
- The loss is in the two-device phase. Before L4B joins, RO-G sends more work
  to the slow L4A to keep the T4 free: p95 82.3 vs 72.0 s.
- After the join, RO-G has the better p95 (86.2 vs 88.7 s) and a much shorter
  tail: p99 91.2 vs 116.1 s, and its slowest request takes 98.9 vs 163.3 s.
- Its p99 over the whole run is the best of the three policies (−14% against
  ECT), as on the GPU fixed fleet.
- The simulator predicted −9.7% p95 for this slow-device join. The fresh-seed
  checks in `ROX_GATE.md` had already flagged slow-device churn as borderline
  for RO-G.

## Protocol: second GPU fixed-fleet trace (recorded 2026-11-28, about 12:20 UTC, before any trace-2 request)

**Why.** One 1,000-request trace per fleet leaves block intervals of ±20–40 s.
On the GPU fixed fleet RO-G was −11.3% against ECT, but the interval reached
+3.7 s. The user is away while the GPU fleet would otherwise sit idle, so the
idle time buys a second trace.

**Plan.**
- `trace2/plan.json` (sha `0668c122…`) holds the same 1,000 fresh GPU-holdout
  prompts at the same load-matched rate (0.5557 rps, bursty).
- It uses a new arrival seed (2611281), so arrival order and times are new.
  There are only 152 spare prompts, too few for a disjoint set.
- `trace2/ep-bundle-gpu.json` is the GPU bundle rebound to this plan's sha.
  The predictor, class lengths and endpoints are unchanged.
- Policies, in order: ECT, RO-G (β = 0.25, same pool), GoodServe. They start
  automatically after the GPU leave runs.

**Decision rule (fixed now).**
- Per trace: the usual rule.
- Pooled over the two traces: concatenate each policy's 2,000 rows (trace 1,
  then trace 2) and apply the same paired 50-block bootstrap
  (`paired_trace_uncertainty.compare`). Blocks can wrap across the trace
  boundary; this is a minor dependence approximation.
- RO-G is better than ECT on the GPU fixed fleet only if the pooled p95 is
  lower and the pooled interval excludes zero. The same rule applies against
  GoodServe.

## Physical result: GPU fleet, L4B leaves at request 500 (2026-11-28, about 13:10 UTC, 1,000/1,000 each)

| policy | p95 s | p99 s | mean s | SLO | before 500: p95 / p99 | after 500: p95 / p99 / max | after-500 SLO |
|---|---|---|---|---|---|---|---|
| **RO-G** | 123.68 | 144.20 | 45.93 | 40.8% | 59.1 / 75.4 | 135.4 / 146.8 / 160.0 | 5.6% |
| ECT | 105.53 | 133.63 | 45.59 | 39.0% | 71.6 / 85.8 | 126.0 / 134.9 / 144.6 | 7.6% |
| GoodServe | 123.73 | 134.97 | 54.40 | 29.8% | 80.0 / 94.6 | 128.9 / 136.5 / 148.6 | 4.0% |

Requests per device: RO-G T4 460, L4A 406, L4B 134; ECT 493 / 365 / 142.

| RO-G against | p95 change | block-50 interval | verdict |
|---|---|---|---|
| ECT | +17.2% | [−7.7, +29.2] s | indistinguishable |
| GoodServe | −0.04% | [−22.1, +13.4] s | indistinguishable |

**Reading.**
- With three devices (before the leave), RO-G is clearly ahead: p95 59.1 vs
  71.6 s and SLO 76% vs 70%.
- After L4B leaves, the T4 + L4A pair is overloaded at the unchanged rate:
  SLO falls to 4–8% for every policy and queues grow. Here RO-G is behind:
  p95 135.4 vs 126.0 s.
- As in the join run, the weak phase is the **T4 + one slow L4** pair. RO-G
  sends about 40 more requests to the L4A (decode about 15 vs 118 tok/s) to
  keep the T4 free. Under sustained overload that costs more than it saves.
- The simulator's slow-device leave check predicted −6.7% (seeds 1063/1069).
  The fresh-seed RO-X checks had flagged it as borderline (RO-G 13/48 cells
  worse on seeds 1103/1109).
- RO-S's simulated gains are largest in exactly these overloaded churn
  phases. That is a reason to test RO-S on this case physically, if the user
  agrees.

## Physical result: second GPU fixed-fleet trace and pooled verdict (2026-11-28, about 14:45 UTC)

**Trace 2** (`trace2/plan.json`, 1,000/1,000 each):

| policy | p95 s | p99 s | mean s | SLO |
|---|---|---|---|---|
| RO-G | 93.77 | 149.29 | 29.52 | 56.4% |
| ECT | 93.28 | 170.01 | 31.23 | 52.0% |
| GoodServe | 100.29 | 136.54 | 37.38 | 42.0% |

On trace 2, RO-G vs ECT: +0.5% p95, interval [−45.8, +16.3] s. RO-G vs
GoodServe: −6.5% p95, interval [−29.6, +4.8] s. Both are indistinguishable.

**Pooled over traces 1 and 2** (2,000 rows per policy; `pooled_compare.py`, preregistered rule):

| policy | p95 s | p99 s | mean s | SLO |
|---|---|---|---|---|
| RO-G | 82.90 | 131.99 | 27.46 | 58.1% |
| ECT | 88.13 | 152.47 | 30.65 | 52.9% |
| GoodServe | 90.72 | 128.17 | 35.76 | 41.5% |

| RO-G against | pooled p95 change | block-50 interval | verdict |
|---|---|---|---|
| ECT | −5.9% | [−29.6, +5.7] s | indistinguishable |
| GoodServe | −8.6% | [−21.0, +0.1] s | indistinguishable (by 0.1 s) |

**Reading.**
- The second trace shrinks RO-G's p95 edge over ECT on the GPU fixed fleet
  from 11% (trace 1) to 6% (pooled). That is close to the simulated 6–7%.
- Its mean latency (−10%), SLO fraction (+5 points) and p99 (−13%) advantages
  over ECT hold on both traces.
- By the preregistered rule, none of these differences is separable yet.
