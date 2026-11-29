# Transfer of frozen EP to GPU and mixed CPU+GPU fleets: prespecified gate

**Recorded:** 2026-11-27, about 08:55 PST. This was written before any
GPU-fleet or mixed-fleet simulation result was computed. The only result
already seen is the CPU self-check, where all three slots map back to C1–C3
and the old seeds are used, to verify the slot mapping.

## Question

EP is frozen, with these pieces fitted only on CPU training data:
- the 14 capability weights for each fold
- the embedding ridge length predictor
- the class remainder distributions

Does EP still beat the external baselines on other hardware **without any
refit**? The method is device-neutral by construction: devices enter only
through prefill/decode rates normalized by the fleet maximum. Output
lengths under greedy decoding are hardware-independent (validated on EC2
CPUs, the T4, the L4-3Q slices and the laptop).

## Fleets (fixed before results)

| fleet | slot C1 | slot C2 | slot C3 | embedding endpoint |
|---|---|---|---|---|
| **GPU** | T4 (g4dn.xlarge) | L4-3Q slice A (g6f.large) | L4-3Q slice B (g6f.xlarge) | T4G (g5g.xlarge), dedicated |
| **Mixed** (primary) | C2 (CPU, prefill-strong) | C3 (CPU, decode-strong) | T4 (GPU) | T4G, dedicated |

Each device's measurements of the same 1,000 training IDs replace the CPU
service times. If an L4 slice has not finished all 1,000 IDs, the run waits
for it; no substitution.

## Simulation protocol

- Use `fleet_sim_gate.py`: the existing fixed-fleet replay, the same 4
  request-ID folds, and fold-specific CPU-fitted capability weights
  (`tail-risk-crossfold-train-only.json`, `cap_tauinf`).
- Use the out-of-fold embedding predictions from the 5,509-label predictor.
- Fresh seeds **1009/1013**: 48 cells (2 seeds × 3 rates × steady/bursty ×
  4 folds).
- Arrival rates are scaled so the offered load equals the CPU fleet's at
  0.14/0.18/0.23 requests/s. Capacity is the sum over devices of 1 / mean
  training service time.
- The device rates come from the medians of each device's training
  measurements, and the health round trip is 2 ms.

## Gate (same thresholds as the CPU development gate)

1. EP median p95 change of ≤ −3% against **early ECT** and against
   **GoodServe**, with each comparison worse in ≤ 12/48 cells.
2. EP median p95 change of ≤ −1.5% against **ECT given EP's information**
   (ect_EP), worse in ≤ 16/48 cells.
3. No major loss against the frozen capability prior on the 0.18-equivalent
   bursty cells: p99 and mean within +3%, SLO fraction within −2 points.

The frozen capability prior (cap_tauinf) comparison is reported, but it is
not required for the physical step. This follows the user's choice (option B)
for the CPU group.

**Outcome rule:**
- A fleet that passes gets a physical fixed-fleet test, then join and leave
  scenarios on separately frozen plans. The plans are drawn from the fresh
  GPU-holdout pool, which has zero overlap with all previous prompts.
- A fleet that fails is reported as a failure of transfer, and no physical
  EP test is run for it. Baseline-only physical runs remain allowed for
  characterizing the fleet.
- No weights, predictor, rates or fleet composition change after the first
  result is seen.

## Outcome: mixed fleet (C2, C3, T4), seeds 1009/1013, about 09:20 PST

**Fail.** The rate scale is 3.05× the CPU fleet (0.43/0.55/0.70 requests/s).

| EP against | median p95 change | cells worse (/48) | gate |
|---|---|---|---|
| early ECT | −1.57% | 18 | fail (needs ≤ −3%, ≤ 12) |
| GoodServe | −24.76% | 8 | pass |
| ECT with EP information | −0.28% | 23 | fail |
| frozen capability prior | −1.27% | 19 | reported |

Item 3 passes. On the 0.18-equivalent bursty cells EP has p95 44.6 s, p99 55.1 s,
mean 17.8 s and SLO 72.4%. The frozen prior has 46.0 s, 56.4 s, 18.4 s and 70.2%.
ECT has 45.6 s, 58.0 s, 18.9 s and 69.5%.

The T4 is about 4–11× faster than either CPU. ECT is already within a couple of
percent of every learned rule here, while GoodServe's decode-weakest choice is
far worse. Per the outcome rule, no physical EP test is run on this fleet.

A golden-gap search on the same fleet (`fleet_golden.py`) is running. It will
show whether this is a method limitation or an absence of headroom.

### Golden gap on the mixed fleet (same 48 cells, 6,000 search iterations)

| schedule | median p95 vs ECT | guarded gap closed |
|---|---|---|
| guarded hindsight golden | −11.63% | 1.00 |
| unconstrained hindsight golden | −24.57% | — |
| capability prior with oracle service times | −2.33% | 0.40 |
| frozen capability prior | −1.28% | 0.12 |
| GoodServe | +34.3% | −1.23 |

Doubling the search budget changes the guarded golden by a median of 0.0%, so
the search has converged.

**Reading.**
- The mixed fleet has about **half the CPU fleet's headroom**: −11.6%
  compared with −21.3% (`GOLDEN_GAP.md`).
- Perfect service-time information inside the frozen one-step score
  recovers only 2.3 points. EP's −1.6% is about 14% of the gap.
- Most of the remaining headroom therefore needs **look-ahead** rather than
  better prediction, that is, keeping the dominant T4 available for
  requests that are about to arrive.
- A one-step greedy router with any length predictor is close to its
  ceiling here.

This is recorded as a hypothesis for future work, not a tested method. Pure
late binding already failed on the CPU fleet (`LATE_BINDING_GATE.md`).

## Exploratory (not a gate fleet): C2, C3 and L4-3Q slice A, seeds 1009/1013

This fleet was added after the mixed-fleet result, so it is **exploratory
only**. The L4 slice prefills 6–9× faster than the CPUs but decodes about
as slowly as C2. The rate scale is 0.97× the CPU fleet.

| comparison | median p95 change | cells worse (/48) |
|---|---|---|
| EP vs early ECT | −7.64% | 9 |
| EP vs GoodServe | −11.20% | 6 |
| EP vs frozen capability prior | −4.70% | 10 |
| EP vs ECT with EP information | +0.04% | 24 |
| frozen capability prior vs ECT | 0.00% | 22 |

On the 0.18-equivalent bursty cells:

| policy | p95 | p99 | mean | SLO |
|---|---|---|---|---|
| EP | 106.0 s | 143.1 s | 36.5 s | 50.4% |
| frozen prior | 112.8 s | 153.2 s | 40.5 s | 46.3% |
| ECT | 116.4 s | 167.1 s | 42.7 s | 43.4% |

**Reading.** The whole gain on this fleet comes from EP's information:
hardware-independent embedding length prediction plus the progress-aware
running remainder. ECT given the same information is equal, and the
CPU-fitted capability score adds nothing here. The transferable part of EP
is therefore its information, not its learned weights.

## Outcome: GPU fleet (T4, L4-3Q A, L4-3Q B), seeds 1009/1013, about 11:30 PST

**Fail, on item 2 only.** The rate scale is 3.09× the CPU fleet (0.43/0.56/0.71 requests/s).

| EP against | median p95 change | cells worse (/48) | gate |
|---|---|---|---|
| early ECT | −6.69% | 9 | pass |
| GoodServe | −39.27% | 3 | pass |
| ECT with EP information (ect_EP) | +1.59% | 30 | **fail** |
| frozen capability prior | −3.86% | 15 | reported |

Item 3 passes. On the 0.18-equivalent bursty cells:

| policy | p95 | p99 | mean | SLO |
|---|---|---|---|---|
| EP | 47.06 s | 58.16 s | 15.74 s | 76.1% |
| ect_EP | 45.95 s | 63.10 s | 17.18 s | 72.1% |
| frozen prior | 49.70 s | 68.52 s | 18.18 s | 70.8% |
| ECT | 50.41 s | 82.59 s | 19.45 s | 68.3% |

Per the outcome rule, there is **no physical EP test on the GPU fleet**. As on
the exploratory C2+C3+L4 fleet, EP's information is what transfers. The
CPU-fitted capability score does not help, and here slightly hurts p95
(while it helps p99, mean and SLO).

## Next prespecified candidate: EPI (ECT + EP information), recorded before its evaluation

**EPI** is ECT applied with EP's information:
- embedding length estimates for new and queued requests
- the progress-aware running remainder

It has no learned scoring weights. It is exactly the `ep-ect` policy, which is
already part of the CPU physical series.

It was singled out after seeing the 1009/1013 results. It is therefore
evaluated only on **fresh seeds 1019/1021**, never used before, with fixed
thresholds, on the two transfer fleets:
- GPU fleet (T4, L4A, L4B)
- mixed fleet (C2, C3, T4)

Gate, for each fleet separately:
1. EPI median p95 change ≤ −3% against early ECT and against GoodServe, with
   each comparison worse in ≤ 12/48 cells.
2. On the 0.18-equivalent bursty cells, EPI p99 and mean within +3% of ECT,
   and SLO within −2 points.

A fleet that passes gets a physical EPI test. That test runs with ECT,
GoodServe, FIFO, RR and the frozen prior as comparators, on a plan frozen
from the GPU-holdout pool. A fleet that fails gets none. The CPU-fleet
evidence for EPI comes from the physical `ep-ect` run already in progress.

## Outcome: EPI gate, fresh seeds 1019/1021, about 11:45 PST

| fleet | EPI vs ECT | EPI vs GoodServe | EPI vs frozen prior | item 2 | verdict |
|---|---|---|---|---|---|
| GPU (T4, L4A, L4B) | −5.12% (11/48) | −27.05% (1/48) | −7.45% (9/48) | pass | **pass** |
| mixed (C2, C3, T4) | −2.15% (17/48) | −23.07% (3/48) | −1.32% (17/48) | pass | fail |

On the GPU target cells:
- EPI: p95 49.67 s, p99 64.35 s, mean 19.46 s, SLO 66.1%
- ECT: p95 54.84 s, p99 74.26 s, mean 21.12 s, SLO 64.0%

**The GPU fleet advances to a physical EPI test. The mixed fleet does not.**

## Physical GPU-fleet EPI test: frozen inputs

- **Plan.** The 1,000 primary GPU-holdout rows, frozen with `freeze_fleet_plan.py`:
  - seed 2611271, bursty
  - rate 0.18 × 3.0873 = 0.5557 requests/s (train-only load matching)
- **Fleet.** T4 (g4dn) 172.31.11.54, L4A (g6f.large) 172.31.56.6, L4B (g6f.xlarge) 172.31.48.197.
  - Device rates come from the anchor grids collected on 2026-11-27.
- **EPI information.**
  - Endpoints: template and embedding at the T4G (g5g) `:8080` / `:8081`, off the fleet. T4G does no generation during the test.
  - Predictor and class remainder: the same frozen predictor (SHA-256 `4045b73c…`).
- **Policies.** Run sequentially, with identical arrivals: `ect`, `ep-ect` (EPI),
  `goodserve-dispatch`, `fifo`, `round-robin`, `tail-capability-prior`.
- **Start time.** After the CPU series' `ep-ect` run finishes. The T4 serves the CPU
  series' embeddings until then.
- **Decision rule.** Same as `PHYSICAL_EP_PROTOCOL.md`: EPI is better than a policy
  only if its p95 is lower and the paired 50-request block interval excludes zero.

### Implementation note, recorded before the GPU test started (about 12:55 PST)

`router.reserve` computes service estimates inside the router lock. In
`EmbedProgressRouter`, that includes the embedding HTTP call. The CPU physical
series measured a p95 router decision time of 510 ms. During that time, other
requests' routing and completion bookkeeping wait.

For the GPU fleet (0.556 requests/s, roughly 2–3 s service on the T4), that
would systematically handicap EPI. `dispatch_fleet.py` therefore uses
`PrefetchEmbedProgressRouter`. It calls the same cached `predicted_length`
before taking the lock and is otherwise identical: same predictions, same
decisions. A unit check confirmed an identical choice and service estimate,
and that the embedding is no longer called with the lock held.

The embedding time still counts in each request's own `router_decision_s`.
The CPU series' `ep-capability` and `ep-ect` ran with the original in-lock
call. This difference is reported alongside the CPU results.
