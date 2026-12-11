# RO-S ablation, oracle upper bound and load sensitivity (simulation)

> Historical log, kept as written. File paths, scripts and policy ids are those of the time (e.g. `dispatch_fleet_seq.py`, `ro-seq` = RO-S, `ro-ect` = RO-G, `models/phase2/...`); see "Older run records" in README.md.

Recorded 2026-11-29, about 00:05 UTC, before any result. There is no gate
and nothing is selected here. These runs only describe what each component
of the frozen RO-S contributes.

- **Seeds:** fresh 1171/1181, never used before.
- **Combinations:** the same 13 as the RO-S gate (`results/simulation/gate/`): CPU, GPU and mixed
  fleets, each fixed, fastest device joins, fastest device leaves, plus the
  slow-device churn of the physical protocol.
- **Cells:** 48 per combination.
- **Simulator:** `replay_order` (`rox2_dev.py`).

| variant | what is added |
|---|---|
| ECT (ridge) | baseline: one-step earliest finish with the ridge service estimates |
| ECT (embedding) | the same rule, with the embedding length predictor |
| ECT + queue | ECT's device, plus RO-S's queue placement (q = 4, m = 1), no rollout |
| RO-E | rollout with every device as a candidate (no guard), FIFO queues |
| RO-G | rollout + β = 0.25 guard, FIFO queues |
| RO-S, unlimited | RO-G + queue placement with no overtake limit (q = 4) |
| **RO-S** | RO-G + queue placement, overtaking at most one (q = 4, m = 1) |
| RO-S, oracle lengths | RO-S given true service times (upper bound for better length prediction) |

GoodServe is reported as an external baseline. Results are reported per
combination and per load level (rate scale 0.14 / 0.18 / 0.23).

## Decision overhead (2026-11-29, about 00:10 UTC)

- **Planning cost (no embedding).** `SequenceRolloutRouter.choose_seq` takes
  1.98 ms at p50 and 2.97 ms at p95. Setup: three candidates, K = 16, H = 20,
  a running head plus three waiting jobs per queue, the frozen RO pool,
  measured locally over 300 decisions.
- **Physical decision time, including the embedding call.** RO-S, GPU trace 1:
  - p50 78 ms, p90 316 ms, p95 768 ms, p99 1,173 ms.
  - Almost all of it is the HTTP embedding call to the T4G; planning is about
    2 ms.
  - The decision is a median 0.66% of a request's end-to-end latency.
- **Implication.** The overhead is dominated by computing the embedding, not
  by look-ahead. A co-located or batched embedder would cut the tail of the
  decision time, and RO-S's planning logic would be unchanged.

## Results (seeds 1171/1181; 13 combinations x 48 cells; simulator consistency 3.6e-12 s)

Each value is the median change against ECT (ridge) over all 624 cells unless
noted. The simulator consistency figure is the largest difference between the
event simulator and `simulate.replay` with end-of-list insertion.

| variant | p95 (median of 13 combos) | p95, load 0.14 / 0.18 / 0.23 | mean | p99 |
|---|---|---|---|---|
| GoodServe | +6.7% | +12.0 / +3.6 / +0.8 | +6.6% | +1.9% |
| ECT (embedding lengths) | −0.9% | −2.0 / −1.2 / −0.2 | −0.7% | −1.5% |
| ECT + queue placement | −6.4% | −6.2 / −6.4 / −6.0 | −8.0% | −4.0% |
| RO-E (rollout, no guard) | −9.1% | −9.7 / −11.4 / −13.3 | −19.0% | +0.2% |
| RO-G (rollout + guard) | −7.4% | −7.6 / −7.2 / −8.7 | −8.1% | −5.3% |
| RO-S, unlimited overtaking | −13.6% | −14.8 / −15.6 / −18.8 | −27.0% | −4.2% |
| **RO-S (q = 4, m = 1)** | **−11.2%** | **−11.0 / −12.6 / −13.1** | **−15.0%** | **−7.0%** |
| RO-S with true lengths (oracle) | −16.4% | −16.3 / −16.4 / −16.2 | −19.0% | −9.7% |

Per combination (median p95 change against ECT):

| combination | GoodServe | ECT-emb | ECT+queue | RO-E | RO-G | RO-S unl. | **RO-S** | oracle |
|---|---|---|---|---|---|---|---|---|
| CPU fixed | +6.7 | −1.7 | −4.2 | −5.0 | −8.9 | −11.2 | **−11.2** | −19.0 |
| CPU join | 0.0 | −0.7 | −7.7 | −15.1 | −15.2 | −20.3 | **−19.9** | −25.0 |
| CPU leave | +0.1 | −4.4 | −9.4 | −10.3 | −7.7 | −15.2 | **−13.7** | −19.3 |
| GPU fixed | +33.4 | −4.0 | −8.4 | −4.3 | −6.5 | −10.7 | **−8.6** | −16.4 |
| GPU join | 0.0 | −0.9 | −5.3 | −22.6 | −7.3 | −28.9 | **−12.3** | −12.0 |
| GPU leave | +0.8 | 0.0 | −6.4 | −22.9 | −7.7 | −23.1 | **−12.2** | −13.0 |
| mixed fixed | +24.8 | −1.3 | −3.8 | −7.8 | −4.3 | −7.6 | **−7.3** | −12.3 |
| mixed join | +0.2 | +1.2 | −5.8 | −16.3 | −12.4 | −24.4 | **−16.7** | −19.0 |
| mixed leave | +2.1 | +0.4 | −8.0 | −19.1 | −14.2 | −22.4 | **−16.1** | −22.0 |
| GPU, L4B joins | +19.4 | −0.8 | −7.1 | −5.8 | −3.6 | −9.1 | **−9.5** | −15.3 |
| GPU, L4B leaves | +20.4 | −5.0 | −9.3 | −9.1 | −7.4 | −13.6 | **−11.1** | −18.6 |
| mixed, C3 joins | +7.3 | −0.9 | −4.7 | −4.7 | −5.7 | −8.0 | **−7.8** | −14.6 |
| mixed, C3 leaves | +8.9 | −2.2 | −5.9 | −8.0 | −4.5 | −10.8 | **−8.5** | −11.4 |

**Reading.**
1. **Information alone does little.** Swapping in the embedding length
   predictor without changing the rule gives −0.9%. Its value appears only
   when a planner uses it.
2. **Both levers matter, and they add.** Queue placement alone gives −6.4%;
   rollout with the guard alone gives −7.4%; together (RO-S) they give
   −11.2%, with the best p99 of any online variant (−7.0%).
3. **The guard and the overtake limit buy the tail.**
   - The unguarded rollout (RO-E) and unlimited overtaking have larger
     p95/mean gains under heavy churn.
   - Their p99 is no better (+0.2%) or weaker (−4.2%) than RO-S's −7.0%.
   - This is the trade-off the prespecified tail item enforced.
4. **Gains grow with load:** RO-S gives −11.0%, −12.6% and −13.1% p95 at the
   three load levels. GoodServe's handicap shrinks as load rises.
5. **Headroom from better length prediction:** about 5 more points of p95
   (−11.2% to −16.4%) with oracle service times. Beyond that, the remaining
   golden gap needs knowledge of future arrivals.
