# RO-X gate: a stronger rollout method than frozen RO-G?

> Historical log, kept as written. File paths, scripts and policy ids are those of the time (e.g. `dispatch_fleet_seq.py`, `ro-seq` = RO-S, `ro-ect` = RO-G, `models/phase2/...`); README.md maps them to the current layout.

Recorded 2026-11-28, about 02:55 PST. The gate below was fixed **before** any
fresh-seed result was read. Development used seeds 811/823 only.

## Development screen (seeds 811/823; `rog_refine_dev.py`)

All methods keep RO-G's β = 0.25 guard, training future pool, ECT base policy
inside rollouts (K = 16, H = 20) and common random numbers per decision. They
use only quantities a live router observes. The screen's RO-G reproduces
`unified_gate.py` exactly (p95 94.025 s on the check cell).

| method | new mechanism |
|---|---|
| RO-P | streamed-progress remainder for the running job: Lhat − d tokens while d < Lhat, then the training-class E[L − d \| L > d] |
| RO-UP | RO-U + progress: sampled lengths for new, queued and future requests (embedding prediction + training-class residual); the running job's total length sampled conditioned on L > d tokens streamed |
| RO-C | CVaR objective: mean of the worst 10% of sampled completions instead of the sum of squares |
| RO-PC | RO-P waits + RO-C objective |
| RO-R | robust length: new request priced at the class residual's 75th percentile |

Median p95 change against RO-G over 48 development cells (cells worse in
parentheses):

| fleet × scenario | RO-P | RO-UP | RO-C | RO-PC | RO-R |
|---|---|---|---|---|---|
| CPU fixed | −0.93 (15) | −1.21 (16) | +0.70 (26) | +3.33 (35) | −0.98 (17) |
| CPU join | −0.24 (22) | −2.88 (15) | +9.57 (43) | +9.14 (44) | −1.99 (15) |
| CPU leave | −0.16 (24) | −0.70 (22) | +8.42 (35) | +7.72 (35) | −0.84 (15) |
| GPU fixed | −0.63 (17) | +0.32 (26) | +3.18 (33) | +2.94 (35) | +1.66 (31) |
| GPU join | −0.16 (22) | −1.22 (18) | +10.53 (48) | +10.19 (48) | +0.09 (25) |
| GPU leave | +0.11 (24) | −1.98 (19) | +9.43 (42) | +9.42 (44) | −1.03 (21) |
| mixed fixed | +0.67 (26) | −0.65 (20) | +0.07 (24) | +0.00 (23) | +2.06 (35) |
| mixed join | +0.90 (29) | −0.81 (17) | +9.90 (46) | +10.48 (46) | −1.76 (12) |
| mixed leave | +0.24 (25) | −1.55 (18) | +10.47 (43) | +8.01 (43) | −2.10 (17) |

**Reading (development only).**
- The CVaR objective is a clear negative result. Optimizing the sampled tail
  directly is too noisy with K = 16 futures, and it gives up the mean.
- Streamed progress alone (RO-P) ties RO-G in simulation.
- RO-UP is the only method that is better than RO-G in 8 of 9 combinations.
  Its gains are small (−0.7% to −2.9%). It also reduces the GPU-fixed cells
  worse than ECT from 8 to 5; GPU fixed was RO-G's failing gate item.
- **Selected candidate: RO-UP.** No parameter was tuned; RO-UP has none
  beyond RO-G's frozen ones and the training residual pools.

## Gate (fresh seeds 1103/1109, never used before)

Cells, simulator, baselines and scenarios are as in `UNIFIED_GATE.md`: CPU,
GPU and mixed fleets; fixed, fastest-device join and leave (churn at request
200 of 400, leave rate factor 0.56); plus the slow-device churn of the
physical protocol (GPU L4B, mixed C3; rate factor 1.0). That is 13
combinations.

RO-UP replaces RO-G as the frozen method only if **all** hold:

1. **The unified gate.** In all 13 combinations: median p95 change ≤ −3%
   against ECT and against GoodServe, with at most 12 of 48 cells worse; at
   the target cell, p99 and mean ≤ 1.03× ECT and SLO fraction ≥ ECT − 0.02.
2. **Better than RO-G.** Median p95 change against RO-G ≤ −0.5% in at least
   9 of 13 combinations, and > +1.0% in none.
3. **No tail trade.** At the target cell, RO-UP's p99 ≤ 1.02× RO-G's in at
   least 11 of 13 combinations.

If item 1 or 2 fails, RO-G stays frozen, and RO-UP is reported as a
development finding only. Passing makes RO-UP the single method for the
remaining physical runs (mixed fleet and its churn) only after the user
agrees. Runs already completed with RO-G are not replaced.

## Outcome (fresh seeds 1103/1109, about 03:10 PST): **gate not passed; RO-G stays frozen**

Median p95 change over 48 cells (cells worse in parentheses):

| combination | RO-UP vs ECT | RO-UP vs GoodServe | RO-UP vs RO-G | RO-G vs ECT | item 1 |
|---|---|---|---|---|---|
| CPU fixed | −16.36% (2) | −24.30% (0) | −1.46% (20) | −14.75% (1) | pass |
| CPU join | −13.87% (2) | −12.91% (1) | −2.20% (17) | −12.44% (7) | pass |
| CPU leave | −18.19% (2) | −22.80% (2) | −2.43% (15) | −14.81% (3) | pass |
| GPU fixed | −8.03% (6) | −24.74% (0) | +0.37% (25) | −6.03% (4) | pass |
| GPU join | −6.49% (3) | −8.73% (4) | −1.36% (19) | −7.53% (7) | pass |
| GPU leave | −8.99% (1) | −10.19% (1) | −1.34% (19) | −7.17% (2) | pass |
| mixed fixed | −8.39% (5) | −24.73% (0) | −0.75% (19) | −6.67% (7) | pass |
| mixed join | −16.53% (0) | −16.11% (0) | −0.62% (21) | −14.44% (0) | pass |
| mixed leave | −17.60% (1) | −18.29% (0) | −1.24% (17) | −14.73% (0) | pass |
| GPU, L4B joins | −9.46% (5) | −20.20% (4) | 0.00% (23) | −7.22% (6) | pass |
| GPU, L4B leaves | −4.96% (**13**) | −16.45% (7) | **+1.22%** (35) | −7.01% (13) | **fail** |
| mixed, C3 joins | −4.44% (7) | −13.67% (4) | +0.93% (28) | −5.45% (8) | pass |
| mixed, C3 leaves | −2.25% (16) | −13.20% (7) | −0.01% (23) | −3.59% (15) | **fail** |

- Item 1: 11 of 13. Both slow-device *leave* combinations fail.
- Item 2: 8 of 13 at ≤ −0.5% (9 needed); GPU L4B leave is +1.22% (> +1.0%).
- Item 3: 12 of 13.

**Reading.**
- RO-UP is better than RO-G on the nine main combinations (−0.6% to −2.4% in
  8 of 9, again with the GPU-fixed exception). It is not better when a slow
  device leaves, so it does not replace RO-G. This is reported as a
  development finding.
- **New information about RO-G itself.** On these fresh seeds RO-G would also
  fail the slow-device leave combinations on the cells-worse rule (13 and 15
  of 48). The earlier slow-churn checks (seeds 1063/1069 and 1087/1091) passed
  all four. Slow-device leave is therefore a borderline case for the rollout
  family, which matters for the physical leave runs.
- Rollout refinements now saturate at about 1–2% beyond RO-G, as one-step
  rules did at 5–7% beyond ECT.

# Second round: RO-S and RO-V (recorded about 03:45 PST, before any fresh-seed result)

`rox2_dev.py` adds `replay_order()`, an event-driven simulator in which the
router keeps each worker's waiting list and may insert a request at any
position (nonpreemptive, whole-request). With end-of-list insertion it equals
`simulate.replay` (max difference 3.8e-12 s over all development cells).
Router-side waiting lists already exist in the live router (one request per
worker), so reordering is physically implementable.

- **RO-S (Sequence).** RO-G's guarded rollout chooses the device. Inside that
  device's waiting list the new request goes to the position that minimizes
  `c_new^q + Σ_overtaken [(r_j + s_new)^q − r_j^q]`, where `r_j` is an
  overtaken request's age plus its estimated completion. The device choice
  adds the squared-cost change of that position to the rollout cost. The age
  term is built-in aging: old requests are expensive to overtake.
- **RO-V (Value-learned).** Gradient-boosted regression of the realized
  relative advantage of each guarded candidate over the next 30 requests (ECT
  continuation, true outcomes), trained only on training-fold traffic with
  separate trace seeds (7001/7013/7019/7027) and random churn; about 9,000 to
  10,000 decisions per fold.

**Development screen (seeds 811/823), median p95 change against RO-G**
(cells worse in parentheses). The last column counts combinations that pass
the unified gate's item 1 on development seeds:

| method | CPU fixed / join / leave | GPU fixed / join / leave | mixed fixed / join / leave | dev passes |
|---|---|---|---|---|
| RO-G | reference | reference | reference | 8/9 |
| RO-V | −0.18 / +2.81 / +0.88 | +1.68 / +4.25 / +1.01 | +0.63 / +8.75 / +5.33 | — |
| RO-S q=2 | −0.57 / −5.52 / −6.37 | −0.33 / −15.21 / −24.34 | −0.28 / −11.94 / −13.98 | 6/9 |
| RO-S q=3 | −1.22 / −4.11 / −6.08 | −1.52 / −15.35 / −23.68 | −1.46 / −12.32 / −14.22 | 7/9 |
| RO-S q=4 | −0.33 / −4.30 / −5.09 | −1.27 / −15.82 / −22.24 | −1.23 / −12.05 / −12.73 | 8/9 |

- RO-V is a negative result: learned hindsight advantage does not beat the
  Monte Carlo rollout, and it is clearly worse under churn.
- RO-S with q=2 cuts mean latency to 0.39–0.74× ECT, but long requests
  starve: p99 rises up to 1.10× ECT when overloaded. A higher q protects them.
- **Selection rule (fixed now):** the q with the most development passes;
  ties go to the better worst-combination median against RO-G. **q = 4**
  (8/9; its one failure, GPU join p99 1.056× ECT, is also an RO-G failure on
  these seeds at 1.048×).

## RO-S gate (fresh seeds 1117/1123, never used)

Same 13 combinations and items as the RO-UP gate above, with RO-S (q = 4) as
the candidate:

1. Unified gate in all 13 combinations: median p95 ≤ −3% against ECT and
   GoodServe with at most 12 of 48 cells worse; target-cell p99 and mean ≤
   1.03× ECT, SLO ≥ ECT − 0.02.
2. Better than RO-G: median p95 ≤ −0.5% in at least 9 of 13 combinations and
   > +1.0% in none.
3. No tail trade against RO-G: target-cell p99 ≤ 1.02× RO-G in at least 11 of
   13 combinations.

If all pass, RO-S replaces RO-G as the single method. That requires a
live-router implementation of router-side insertion before any physical run,
and the user's agreement. Otherwise RO-G stays frozen.

## RO-S outcome (fresh seeds 1117/1123, about 04:00 PST): **items 1–2 pass 13/13, item 3 fails (8/13); gate not passed, RO-G stays frozen**

Simulator consistency: 3.9e-12 s.

| combination | RO-S vs ECT | vs GoodServe | vs RO-G | p99 / ECT | p99 / RO-G | mean / ECT | SLO vs ECT | RO-G vs ECT (item 1) |
|---|---|---|---|---|---|---|---|---|
| CPU fixed | −14.58% (7) | −18.91% (2) | −2.30% (8) | 0.854 | 0.959 | 0.683 | +10.9 pts | −10.59% (7) pass |
| CPU join | −19.01% (1) | −20.57% (0) | −5.23% (8) | 0.962 | **1.045** | 0.640 | +4.0 | −13.26% (2) pass |
| CPU leave | −16.38% (4) | −19.54% (2) | −4.47% (9) | 0.931 | **1.022** | 0.678 | +5.6 | −6.67% (8) pass |
| GPU fixed | −8.04% (8) | −22.79% (2) | −1.68% (11) | 0.904 | 1.012 | 0.753 | +11.4 | −4.68% (9) pass |
| GPU join | −24.21% (0) | −23.63% (0) | −18.91% (0) | 1.004 | 0.999 | 0.498 | +14.4 | −7.21% (4) pass |
| GPU leave | −24.69% (0) | −25.21% (0) | −16.14% (1) | 1.018 | 1.006 | 0.507 | +4.6 | −8.87% (3) pass |
| mixed fixed | −8.80% (4) | −17.33% (1) | −2.26% (15) | 0.929 | **1.045** | 0.800 | +8.6 | −6.05% (8) pass |
| mixed join | −22.72% (0) | −23.53% (0) | −12.31% (2) | 0.922 | 0.985 | 0.541 | +11.9 | −12.30% (0) pass |
| mixed leave | −24.06% (0) | −23.33% (0) | −14.23% (0) | 0.978 | **1.058** | 0.587 | +3.2 | −10.46% (3) pass |
| GPU, L4B joins | −8.37% (9) | −13.97% (1) | −4.25% (7) | 0.896 | 0.940 | 0.725 | +14.7 | −3.03% (**17**) fail |
| GPU, L4B leaves | −8.96% (11) | −14.34% (4) | −2.47% (14) | 0.960 | **1.068** | 0.737 | +12.8 | −3.88% (11) pass |
| mixed, C3 joins | −7.87% (8) | −10.48% (4) | −3.54% (11) | 0.946 | 1.002 | 0.775 | +12.4 | −5.04% (11) pass |
| mixed, C3 leaves | −10.19% (9) | −13.55% (4) | −6.70% (9) | 0.926 | 1.015 | 0.761 | +12.2 | −2.61% (12) **fail** |

- Item 1 (unified gate): **13/13**. RO-G itself passes only 11/13 on these seeds.
- Item 2 (better than RO-G): **13/13** at ≤ −0.5%, none above +1.0%. The
  gains range from −1.7% to −18.9%.
- Item 3 (p99 ≤ 1.02× RO-G): **8/13**. It fails in CPU join, CPU leave, mixed
  fixed, mixed leave and GPU slow leave (1.022–1.068×). In every combination
  RO-S's p99 is still at or below 1.018× ECT.

**Reading.** RO-S is better than RO-G on median p95 in every combination, and
it lowers mean latency by 20–50% and raises the SLO fraction by 3–15 points
against ECT. It gives back part of RO-G's p99 advantage in 5 of 13
combinations. By the prespecified rule, RO-S does not replace RO-G. Any
change to that decision would be a post-hoc choice and must be reported as
such.

# Third round: RO-S with tail protection (user chose option A; recorded about 04:40 PST, before any fresh-seed result)

This is the third fresh-seed gate in the RO-X series, and it is reported as
such. Candidates trade some of RO-S's gain for the tail. `m` limits how many
queued requests a new request may overtake.

**Development screen (seeds 811/823, all 13 combinations)**

| candidate | item 1 | item 3 (p99 ≤ 1.02× RO-G) | item 2 | worst vs RO-G | median vs RO-G | max p99 / RO-G |
|---|---|---|---|---|---|---|
| q=4 (previous) | 12/13 | 10/13 | 12/13 | −0.33% | −4.30% | 1.037 |
| q=6 | 12/13 | 12/13 | 11/13 | 0.00% | −3.51% | 1.022 |
| q=8 | 12/13 | 12/13 | 11/13 | 0.00% | −2.63% | 1.021 |
| **q=4, m=1** | **13/13** | 11/13 | 11/13 | −0.17% | −3.14% | 1.124 |
| q=4, m=2 | 12/13 | 11/13 | 12/13 | −0.11% | −4.21% | 1.056 |
| q=6, m=2 | 12/13 | 12/13 | 10/13 | 0.00% | −2.51% | 1.022 |

RO-G itself passes item 1 in 10 of 13 development combinations.

**Selection rule** (stated to the user before the screen ran): most item-1
passes, then item 3, then item 2, then the best worst-combination median
against RO-G. Selected: **q = 4, m = 1** (`roS4m1`). It is the only
candidate to pass item 1 in all 13 combinations, and it meets items 2 and 3
on development seeds. Its single worst p99 ratio (1.124) is noted.

## Gate (fresh seeds 1129/1151, never used)

The three items and the replacement rule are exactly as in the second round.
Passing all three makes RO-S (q = 4, m = 1) the single method. A live
router-side insertion implementation is needed before any physical run, and
the user must agree.

## Third-round outcome (fresh seeds 1129/1151, about 04:50 PST): **all three items pass. RO-S (q = 4, m = 1) qualifies to replace RO-G**

Simulator consistency: 2.5e-12 s.

| combination | RO-S vs ECT | vs GoodServe | vs RO-G | p99 / ECT | p99 / RO-G | mean / ECT | SLO vs ECT | RO-G vs ECT (item 1) |
|---|---|---|---|---|---|---|---|---|
| CPU fixed | −9.27% (3) | −17.17% (1) | 0.00% (15) | 0.899 | 0.980 | 0.785 | +8.8 pts | −9.47% (4) pass |
| CPU join | −22.69% (0) | −23.69% (0) | −6.01% (6) | 0.863 | 0.985 | 0.749 | +7.1 | −18.50% (2) pass |
| CPU leave | −15.82% (2) | −20.72% (1) | −5.90% (5) | 0.897 | 1.011 | 0.767 | +4.8 | −10.40% (8) pass |
| GPU fixed | −8.16% (5) | −22.65% (2) | −1.29% (11) | 0.896 | 0.960 | 0.807 | +6.9 | −7.39% (7) pass |
| GPU join | −15.07% (0) | −15.35% (0) | −4.66% (7) | 1.002 | 0.999 | 0.863 | +2.4 | −9.69% (0) pass |
| GPU leave | −10.02% (1) | −10.88% (0) | −4.15% (8) | 0.982 | 0.990 | 0.883 | +0.9 | −4.49% (3) pass |
| mixed fixed | −6.34% (8) | −26.16% (1) | −0.76% (21) | 0.945 | 0.983 | 0.851 | +9.7 | −4.54% (11) pass |
| mixed join | −19.33% (0) | −19.80% (0) | −6.12% (9) | 0.867 | 0.965 | 0.793 | +1.8 | −14.93% (0) pass |
| mixed leave | −19.65% (1) | −21.46% (1) | −3.03% (12) | 0.894 | 0.983 | 0.833 | +1.0 | −15.84% (2) pass |
| GPU, L4B joins | −7.87% (6) | −18.94% (1) | −1.42% (13) | 0.845 | 0.926 | 0.813 | +11.1 | −5.93% (7) pass |
| GPU, L4B leaves | −8.06% (5) | −17.78% (2) | −1.33% (15) | 0.889 | 1.009 | 0.820 | +8.1 | −6.77% (8) pass |
| mixed, C3 joins | −6.38% (6) | −15.78% (2) | −2.68% (10) | 1.003 | 0.994 | 0.862 | +9.2 | −4.52% (9) pass |
| mixed, C3 leaves | −7.08% (9) | −11.49% (5) | −3.22% (11) | 0.965 | 1.000 | 0.853 | +8.9 | −2.56% (13) **fail** |

- Item 1: **13/13** (RO-G: 12/13 on these seeds).
- Item 2: **12/13** at ≤ −0.5% against RO-G (CPU fixed is 0.00%); none above +1.0%.
- Item 3: **13/13**; the worst p99 ratio to RO-G is 1.011.

**Reading.**
- Limiting a new request to overtaking at most one queued request keeps RO-S's
  tail at RO-G's level. It still improves median p95 by 0.8–6.1% over RO-G,
  lowers mean latency to 0.75–0.88× ECT and raises the SLO fraction by 1–11
  points.
- This is the third fresh-seed gate in the RO-X series (RO-UP failed; RO-S
  q = 4 failed item 3; RO-S q = 4, m = 1 passed). All three are reported.

**Next steps (per the rule):**
1. Implement router-side insertion in a new live router (new files only;
   nothing a running job imports is modified).
2. Check that it makes the same decisions as the simulator.
3. Wait for the user's agreement before any physical RO-S run.
Physical runs already completed with RO-G stand as RO-G results.

## Live RO-S implementation (about 04:55 PST; nothing a running job imports was modified)

- `sequence_router.py`: `SequenceRolloutRouter(RolloutRouter)`.
  - RO-G's rollout chooses the device, with the same guard, pool, K, H and
    plain elapsed-time remainder as the physical RO-G.
  - `insertion()` chooses the waiting-list position with q = 4, m = 1. The
    running or about-to-start head is never overtaken.
  - A request's age is measured from when it reached the router.
  - Embedding is prefetched outside the router lock.
- `dispatch_fleet_seq.py`: a copy of `dispatch_fleet.py` that adds policy
  `ro-seq` (`--ro-seq-q 4 --ro-seq-m 1`). The manifest records
  `ro_seq: {q, m}`, so RO-S results go in their own directories.
- **Checks.**
  - `insertion()` matches `rox2_dev.best_position()` on 9,000 random queue
    states (m ∈ {none, 1, 2}): 0 mismatches.
  - A 60-request concurrent smoke test with stub endpoints completed with no
    deadlock, all queues drained and 40 real insertions.
  - Both files are on the router and import in the fleet venv:
    `sequence_router.py` `0f04870c…`, `dispatch_fleet_seq.py` `34a7552a…`.

## Proposed physical RO-S runs (need the user's agreement; not started)

- **GPU fleet (L4s on):**
  - RO-S on the frozen GPU plan and on the trace-2 plan. Compare with the
    ECT, RO-G and GoodServe runs on each plan, per trace and pooled.
  - RO-S for L4B join and L4B leave. Compare with the completed runs.
  - Four runs, about 2 hours.
- **Mixed fleet (C2, C3, T4):** ECT, RO-G, RO-S and GoodServe fixed, then
  C3 join and leave with the same four policies.
- **Decision rule:** unchanged. A policy is better only if its p95 is lower and
  the paired 50-block interval excludes zero; pooled over traces where two
  exist.

**User agreement (2026-11-28, about 13:20 UTC).** The user agreed to the four
GPU RO-S runs. `run_ros_gpu.sh` waits for trace 2 to finish, then runs
`ro-seq` (q = 4, m = 1, β = 0.25, same pool) in this order:

1. GPU plan → `fixed-ros/`
2. trace-2 plan → `trace2-ros/`
3. L4B joins at request 500 → `join-L4B-ros/`
4. L4B leaves at request 500 → `leave-L4B-ros/`

Each run is compared with the completed ECT, RO-G and GoodServe runs on the
same plan and scenario, using the usual block rule. The fixed fleet is also
pooled over the two traces.

## Physical RO-S result 1/4: GPU fixed fleet, trace 1 (2026-11-28, about 15:12 UTC, 1,000/1,000)

Same frozen GPU plan and endpoints as the completed `fixed/` and `fixed-rog/`
runs. `ro-seq`: q = 4, m = 1, β = 0.25, same pool.

| policy | p95 s | p99 s | mean s | SLO | decision p95 ms |
|---|---|---|---|---|---|
| **RO-S** | **71.99** | **88.04** | **22.53** | **67.5%** | 768 |
| RO-G | 74.91 | 96.56 | 25.40 | 59.7% | 744 |
| EPI | 73.50 | 151.02 | 27.15 | 58.2% | 730 |
| FIFO | 77.57 | 94.13 | 29.63 | 50.1% | 0.10 |
| ECT | 84.46 | 145.50 | 30.06 | 53.8% | 0.05 |
| GoodServe | 84.53 | 114.72 | 34.14 | 41.1% | 0.05 |

| RO-S against | p95 change | block-50 interval | verdict |
|---|---|---|---|
| ECT | −14.8% | [−57.6, −1.7] s | **better** |
| GoodServe | −14.8% | [−30.7, −4.9] s | **better** |
| RO-G | −3.9% | [−14.6, +7.2] s | indistinguishable |
| EPI | −2.1% | [−21.2, +5.2] s | indistinguishable |
| FIFO | −7.2% | [−14.8, +6.6] s | indistinguishable |

- This is the first separable physical improvement over ECT and GoodServe in
  this study.
- RO-S also has the best p99 (88.0 s, −39% vs ECT), the best mean (−25%) and
  the best SLO fraction (+13.7 points vs ECT) of all six policies.
- Requests per device: T4 402, L4A 308, L4B 290.
- Reordering is not logged directly. Counting requests that started before an
  earlier-arriving request on the same device gives 187 of 1,000 (T4 82,
  L4A 52, L4B 53).

## Physical RO-S result 2/4: GPU fixed fleet, trace 2, and the pooled verdict (about 15:43 UTC)

**Trace 2** (1,000/1,000):

| policy | p95 s | p99 s | mean s | SLO |
|---|---|---|---|---|
| **RO-S** | **72.46** | **96.54** | **23.77** | **63.5%** |
| RO-G | 93.77 | 149.29 | 29.52 | 56.4% |
| ECT | 93.28 | 170.01 | 31.23 | 52.0% |
| GoodServe | 100.29 | 136.54 | 37.38 | 42.0% |

On trace 2, RO-S against each policy (p95 change, block-50 interval):

| RO-S against | p95 change | block-50 interval | verdict |
|---|---|---|---|
| RO-G | −22.7% | [−30.1, +0.5] s | indistinguishable |
| ECT | −22.3% | [−68.8, +3.4] s | indistinguishable |
| GoodServe | −27.8% | [−51.5, −7.1] s | **better** |

**Pooled over traces 1 and 2** (preregistered rule, 2,000 rows per policy):

| policy | p95 s | p99 s | mean s | SLO |
|---|---|---|---|---|
| **RO-S** | **72.40** | **91.03** | **23.15** | **65.5%** |
| RO-G | 82.90 | 131.99 | 27.46 | 58.1% |
| ECT | 88.13 | 152.47 | 30.65 | 52.9% |
| GoodServe | 90.72 | 128.17 | 35.76 | 41.5% |

| RO-S against | pooled p95 change | block-50 interval | verdict |
|---|---|---|---|
| ECT | **−17.9%** | [−49.4, −2.7] s | **better** |
| GoodServe | **−20.2%** | [−35.6, −9.9] s | **better** |
| RO-G | −12.7% | [−22.7, +0.4] s | indistinguishable (by 0.4 s) |

**Reading.**
- On the GPU fixed fleet, RO-S is separably better than ECT and GoodServe.
  This holds on trace 1 and on the pooled 2,000 requests.
- RO-S is stable across the two traces (p95 72.0 and 72.5 s); RO-G, ECT and
  GoodServe all moved by 9–19 s between traces.
- Its p99 is 40% below ECT and 31% below RO-G, so the reordering did not cost
  tail latency on hardware.
- The pooled gain over ECT (−17.9%) exceeds the simulated −8.2%.

## Physical RO-S result 3/4: GPU fleet, L4B joins at request 500 (about 16:14 UTC, 1,000/1,000)

| policy | p95 s | p99 s | mean s | SLO | before 500: p95 / p99 | after 500: p95 / p99 |
|---|---|---|---|---|---|---|
| **RO-S** | **79.54** | 91.14 | **29.20** | **50.2%** | 76.6 / 86.4 | **83.1** / 96.8 |
| RO-G | 84.95 | 91.18 | 31.29 | 47.4% | 82.3 / 91.2 | 86.2 / 91.2 |
| ECT | 80.20 | 106.02 | 31.10 | 46.3% | **72.0** / 85.4 | 88.7 / 116.1 |
| GoodServe | 88.89 | 104.40 | 37.93 | 32.3% | 78.5 / 86.2 | 94.5 / 109.0 |

Requests per device under RO-S: T4 441, L4A 401, L4B 158.

| RO-S against | p95 change | block-50 interval | verdict |
|---|---|---|---|
| RO-G | −6.4% | [−14.4, −0.4] s | **better** |
| GoodServe | −10.5% | [−19.3, −0.8] s | **better** |
| ECT | −0.8% | [−15.4, +12.1] s | indistinguishable |

**Reading.**
- In the case where RO-G lost to ECT, RO-S recovers to ECT's level. Its p95
  is separably better than RO-G and GoodServe, and it has the best mean and
  SLO fraction.
- Over the whole run, RO-S has the best mean latency, SLO fraction and p95,
  and its p99 ties the best (RO-G).
- RO-S is still behind ECT in the two-device phase (p95 76.6 vs 72.0 s) but
  narrows the gap RO-G had (82.3 s). After the join it is best (83.1 vs
  88.7 s for ECT).

## Physical RO-S result 4/4: GPU fleet, L4B leaves at request 500 (about 16:46 UTC, 1,000/1,000)

| policy | p95 s | p99 s | mean s | SLO | before 500: p95 / p99 | after 500: p95 / p99 | after-500 SLO |
|---|---|---|---|---|---|---|---|
| **RO-S** | **96.26** | **128.78** | **39.42** | **43.6%** | 62.0 / 73.1 | **113.9** / 140.3 | 8.0% |
| RO-G | 123.68 | 144.20 | 45.93 | 40.8% | 59.1 / 75.4 | 135.4 / 146.8 | 5.6% |
| ECT | 105.53 | 133.63 | 45.59 | 39.0% | 71.6 / 85.8 | 126.0 / 134.9 | 7.6% |
| GoodServe | 123.73 | 134.97 | 54.40 | 29.8% | 80.0 / 94.6 | 128.9 / 136.5 | 4.0% |

| RO-S against | p95 change | block-50 interval | verdict |
|---|---|---|---|
| ECT | −8.8% | [−25.6, −0.7] s | **better** |
| RO-G | −22.2% | [−36.5, −3.1] s | **better** |
| GoodServe | −22.2% | [−37.1, −4.8] s | **better** |

## GPU-fleet physical summary for RO-S (about 16:50 UTC)

| combination | RO-S vs ECT | RO-S vs GoodServe | RO-S vs RO-G |
|---|---|---|---|
| fixed, pooled over 2 traces | **better** (−17.9%) | **better** (−20.2%) | −12.7%, n.s. |
| fixed, trace 1 | **better** (−14.8%) | **better** (−14.8%) | −3.9%, n.s. |
| fixed, trace 2 | −22.3%, n.s. | **better** (−27.8%) | −22.7%, n.s. |
| L4B joins | −0.8%, n.s. | **better** (−10.5%) | **better** (−6.4%) |
| L4B leaves | **better** (−8.8%) | **better** (−22.2%) | **better** (−22.2%) |

- RO-S has the lowest p95 in all five GPU comparisons, and it is never
  separably worse than any policy.
- It has the best mean, SLO fraction and p99 in all five. In the join run its
  p99 is level with RO-G's: 91.1 vs 91.2 s.
- The weak phase for RO-G (the T4 paired with one slow L4) no longer loses to
  ECT. After the leave, RO-S is best: 113.9 vs 126.0 s for ECT.
- Remaining physical work: the mixed fleet (T4, C2, C3), fixed and with C3
  joining and leaving, with ECT, RO-G, RO-S and GoodServe.

## Protocol: physical mixed fleet, fixed (recorded 2026-11-28, about 21:30 UTC, before any mixed request)

- Fleet: C2, C3 and T4. Frozen mixed plan (rate 0.5493, seed 2611272), mixed
  EP bundle (embeddings from the T4G), frozen RO pool and β = 0.25.
- `run_mixed_ros.sh` waits until both C2 and C3 pass their health checks,
  then runs in one directory (`fixed-ros/`, `dispatch_fleet_seq.py`):
  1. ECT
  2. RO-S (q = 4, m = 1)
  3. RO-G
  4. GoodServe
- RO-S comes second so the key comparison finishes first if the day's budget
  runs short.
- Decision rule unchanged: RO-S is better than a policy only if its p95 is
  lower and the paired 50-request block interval excludes zero.
- C3 join and leave follow on another day.

**Deployment incident and restart (about 21:40–21:46 UTC).**
- After the stop/start, C3's model server did not come back, because it had
  been a transient `systemd-run` unit.
- I first recreated it from the older Nov-25 09:36 command line. That command
  lacks `--kv-unified --cache-ram 0 --metrics`, so the runner recorded C3's
  context as 4096.
- The journal shows that every C3 run from Nov 25 10:07 to Nov 28 used the v2
  unit, which has those flags.
- The first mixed attempt was therefore stopped after 41 ECT requests and
  archived as `fixed-ros-c3-wrong-config-20261128` on the router. It is not
  used in any analysis.
- C3 was restarted with the exact v2 command (same unit name, restart policy
  and flags). It now reports build b1-44c20b1, model sha `aaf42c8b…` and
  context 16384.
- The mixed run restarted at about 21:45 UTC. The deployment it recorded
  matches the earlier CPU runs: C2, C3 and T4 all at context 16384.

## Physical RO-S result: mixed fleet, fixed (2026-11-28, about 22:46 UTC, 1,000/1,000)

Fleet: T4, C2, C3; frozen mixed plan. RO-G and GoodServe are still running.

| policy | p50 s | p95 s | p99 s | mean s | SLO |
|---|---|---|---|---|---|
| **RO-S** | **12.9** | 56.0 | 123.3 | **19.2** | **76.6%** |
| ECT | 15.1 | **55.4** | **117.3** | 20.5 | 70.1% |

- RO-S against ECT on p95: +1.1%, block-50 interval [−10.9, +17.5] s, not
  separable (a tie).
- RO-S lowers median latency (−15%) and mean latency (−6%), and raises the
  SLO fraction by 6.5 points.
- Its p99 is 5% higher than ECT's.
- Requests per device: T4 504, C3 230, C2 266. Requests that started before
  an earlier-arriving request on the same device: 168 (T4 109, C3 28, C2 31).
- **Reading.** On the T4-dominated mixed fleet RO-S does not improve the tail
  over ECT. It helps typical requests. The simulator predicted −6.3% p95 for
  this fleet (seeds 1129/1151); the physical result is weaker than that.

**Mixed fixed, RO-G added (about 23:30 UTC).** RO-G: p95 60.91 s, p99 130.0 s,
mean 20.1 s, SLO 74.9%. RO-S against RO-G: −8.0% p95, block-50 interval
[−8.3, +3.4] s, not separable. GoodServe is still running.

**Mixed fixed complete (about 23:51 UTC).** GoodServe: p95 60.66 s, p99 88.1 s,
mean 28.0 s, SLO 48.6%. RO-S against GoodServe: −7.7% p95, interval
[−18.8, +36.7] s, not separable.

| policy | p50 s | p95 s | p99 s | mean s | SLO |
|---|---|---|---|---|---|
| **RO-S** | **12.9** | 56.0 | 123.3 | **19.2** | **76.6%** |
| ECT | 15.1 | **55.4** | 117.3 | 20.5 | 70.1% |
| RO-G | 13.2 | 60.9 | 130.0 | 20.1 | 74.9% |
| GoodServe | 25.6 | 60.7 | **88.1** | 28.0 | 48.6% |

On the mixed fleet no policy is separably better than another on p95. RO-S
has the best median, mean and SLO fraction and is second on p95. GoodServe
has the best p99 but by far the worst mean and SLO fraction.

## Protocol: day-3 physical RO-S runs (recorded 2026-11-29, about 03:50 UTC, before any request)

**Why.** RO-S has not been run on the CPU fleet, and the mixed-fleet result
rests on one trace with wide block intervals (±15–30 s).

**Run 1: CPU fixed fleet (C1, C2, C3).**
- Same frozen secondary-chat plan, CPU EP bundle (T4G embeddings), RO pool and
  β = 0.25 as the completed CPU ECT, GoodServe, prior, EP, EPI and RO-G runs.
- Policies, in order, in `cpu-fixed-ros/` (`dispatch_fleet_seq.py`):
  1. RO-S (q = 4, m = 1)
  2. ECT, as a same-day control
- **Primary comparison:** RO-S against the stored CPU runs on the same plan
  (ECT, GoodServe, RO-G, prior, EP, EPI). This uses the same reference rows as
  the main table.
- **Secondary comparison:** RO-S against the same-day ECT. If the two verdicts
  disagree, both are reported, and the claim is limited to the weaker one.

**Run 2: mixed fleet (C2, C3, T4), second arrival trace.**
- `fengfei-mixed-fleet-20261127/trace2/plan.json` (sha `ad92967e…`): the same
  1,000 GPU-holdout prompts at the same rate (0.5493 rps, bursty), with a new
  arrival seed 2611291. The arrival order and times are new; zero ids share a
  position with trace 1.
- `trace2/ep-bundle-mixed.json` is the mixed bundle rebound to this plan's sha.
  The predictor, class lengths and endpoints are unchanged.
- Policies, in order, in `trace2-fixed/`:
  1. ECT
  2. RO-S
  3. GoodServe

**Decision rule (fixed now, as for GPU trace 2).**
- Per trace: RO-S is better only if its p95 is lower and the paired 50-request
  block interval excludes zero.
- Mixed fleet, pooled over the two traces: concatenate each policy's 2,000 rows
  (trace 1, then trace 2) and apply the same rule (`pooled_compare.py`).
- No method or parameter changes are allowed after these requests start.

**Deployment.**
- C3's model server must be relaunched with the exact v2 command (context 16384).
- The runner (`run_day3_ros.sh`) waits for C1, C2, C3 and the T4G embedding
  server before Run 1, and for the T4 before Run 2.
- Each run's recorded deployment is checked: every worker must report context
  16384 and build b1-44c20b1.

**Budget change (2026-11-29, about 03:55 UTC, before RO-S finished).** The CPU
plan is 92.5 minutes long, so each CPU policy takes about 95 minutes, not the
35 assumed. Running both today would bring the calendar-day spend to about
$19.8, against the $20 auto-stop. The user chose to stop the chain as soon as
CPU RO-S finishes. A watcher (`stop_after_ros.sh` on the router) ends the
runner once `ro-seq` completes. The same-day ECT control, and mixed trace 2,
move to the next budget day. Any partial ECT attempt is archived and not
analysed. The primary CPU comparison (against the stored runs) is unaffected.

## Physical RO-S result: CPU fleet, fixed (2026-11-29, about 05:14 UTC, 1,000/1,000)

Fleet: C1, C2, C3; frozen secondary-chat plan. The chain stopped after RO-S as
decided; the one-request ECT attempt that had started is archived, not analysed.

| policy | p50 s | p95 s | p99 s | mean s | SLO | RO-S vs this (p95, block-50) |
|---|---|---|---|---|---|---|
| **RO-S** | 13.1 | 70.6 | 108.7 | **21.3** | **68.8%** | |
| Frozen prior | **13.0** | **69.5** | 103.3 | 22.0 | 66.7% | +1.6% [−8.5, +11.5] n.s. |
| EP | 14.2 | 74.5 | **101.4** | 23.0 | 66.5% | −5.2% [−9.0, +1.4] n.s. |
| RO-G | 14.1 | 74.7 | 128.0 | 22.8 | 66.2% | −5.5% [−11.3, +1.4] n.s. |
| ECT | 14.6 | 77.8 | 114.1 | 24.7 | 64.4% | −9.3% [−23.2, +3.0] n.s. |
| EPI | 17.6 | 84.5 | 109.1 | 26.5 | 58.3% | −16.5% [−22.4, −0.5] **RO-S better** |
| GoodServe | 17.9 | 88.0 | 118.1 | 27.3 | 59.7% | −19.7% [−27.9, −1.6] **RO-S better** |

- RO-S is separably better than GoodServe and EPI on p95. Against ECT
  (−9.3%), RO-G and EP it is lower but not separable. The frozen CPU prior
  (fitted on this fleet's own measurements) is 1.6% lower on p95, not separable.
- RO-S has the best mean and SLO fraction of all CPU policies.
- The references were run on earlier days (same frozen plan and conditions);
  the same-day ECT control moves to the next budget day.
