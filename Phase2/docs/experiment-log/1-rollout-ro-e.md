# Rollout planning with sampled futures (RO-E), prespecified gate

> Historical log, kept as written. File paths, scripts and policy ids are those of the time (e.g. `dispatch_fleet_seq.py`, `ro-seq` = RO-S, `ro-ect` = RO-G, `models/phase2/...`); README.md maps them to the current layout.

**Recorded:** 2026-11-27, about 15:20 PST, before any RO-E result.

## Motivation

One-step rules saturate about 5–7% below ECT (`SITA_GATE.md`), while the
guarded hindsight golden is about 21% below ECT. That leaves a planning gap.
Rollout (Bertsekas) improves on a base policy by simulating, for each
candidate action, the base policy's future. It needs no true future. It
samples plausible futures.

## Method

At each arrival, for each device d:

1. Place the new request on d. Its service is the embedding estimate.
2. Sample K = 16 futures of H = 20 requests:
   - interarrival times are exponential at the trace's offered rate
   - sizes are drawn from the training IDs outside the held fold, weighted to
     the trace class mix, using their embedding service estimates per device
3. Dispatch the future requests with ECT.
4. The cost is the sum of squared completion times of the new request and
   the H future requests.
5. All candidate devices use common random numbers.

Choose the device with the lowest mean cost. The starting backlogs are the
embedding-estimated remaining work of each device.

K, H and the squared cost are fixed here and not tuned. A sanity run on the
development seeds 811/823 checks the implementation only; no choice is made
from it.

## Evaluation and gate

- Fresh seeds **1039/1049**, 48 cells, on the CPU, GPU and mixed slot-mapped
  fleets (load matched).
- The gate is the same as `SITA_GATE.md`: per fleet, a median p95 change of
  ≤ −3% against early ECT, GoodServe and the fleet's best existing candidate,
  each worse in ≤ 12/48 cells. The best existing candidates are the frozen
  prior for CPU, EPI for GPU and the frozen prior for mixed. On the
  0.18-equivalent bursty cells, p99 and mean must be within +3% of ECT and
  SLO within −2 points.
- Decision compute time per request is recorded. It must be ≤ 50 ms median
  in this Python simulator for a physical test to be considered.

## Implementation sanity check (development seeds 811/823, CPU fleet, no choice made)

| RO-E against | median p95 change | cells worse (/48) |
|---|---|---|
| ECT | −5.59% | 15 |
| ECT with embedding estimates | −3.25% | 18 |

Median decision time was 1.7 ms.

## Outcome (fresh seeds 1039/1049), about 15:45 PST

| fleet | vs ECT | vs ECT (emb) | vs GoodServe | vs best existing | target p95 / p99 (RO vs ECT) | verdict |
|---|---|---|---|---|---|---|
| CPU | −11.25% (9) | −6.18% (10) | −17.94% (4) | prior −7.49% (11) | 105.1/197.5 vs 143.3/176.0 s | **fail** (item 2: p99 +12%) |
| GPU | −6.92% (12) | −1.90% (21) | −25.54% (5) | EPI +1.45% (28) | 55.6/71.0 vs 58.6/77.8 s | **fail** (item 1) |
| mixed | −12.89% (3) | −10.34% (5) | −33.26% (0) | prior −12.88% (5) | 53.9/67.2 vs 57.4/76.4 s | **pass** |

Median decision time was 1.8 ms on every fleet.

On the mixed fleet, RO-E's mean (18.0 s vs 21.3 s) and SLO (77.1% vs 70.8%) on
the target cells are also better than ECT. Every one-step rule there stayed
within 1–2% of ECT (EP, EPI, SITA-E, the frozen prior). The guarded golden on
seeds 1009/1013 was −11.6%. Planning over sampled futures recovers roughly
the whole hindsight gap on this fleet.

On the CPU fleet the squared cost trades a few extreme requests for the bulk
of the tail. p95 improves 11%, but p99 worsens 12% on the target cells, so the
fleet fails the prespecified no-major-loss item.

## Physical mixed-fleet RO-E test: frozen inputs (recorded before any physical RO-E request)

- **Fleet:** C2 172.31.41.144, C3 172.31.55.63, T4 172.31.11.54.
  - Device rates come from anchor grids. The CPUs use the frozen
    `shared-and-sota.json` hardware grid; the T4 uses its 2026-11-27 grid.
- **Embedding and template:** T4G `:8080` / `:8081`, which does no generation.
- **Plan:** the 1,000 primary GPU-holdout rows, seed 2611272, bursty, rate
  0.18 × 3.0514 = 0.5493 requests/s (train-only load matching).
- **Policies:** run sequentially:
  1. `ect`
  2. `ro-ect` (RO-E)
  3. `tail-capability-prior`
  4. `goodserve-dispatch`
  5. `ep-ect` (EPI)
- **RO-E as tested in simulation:**
  - K = 16, H = 20, squared cost, ECT base policy.
  - Plain elapsed-time running remainder (no streamed progress).
  - Sampled future sizes come from the 1,000 training IDs. Each ID's
    out-of-fold embedding length prediction is weighted to the declared class
    mix. The future rate is the plan's offered rate.
  - Common random numbers are seeded by request index.
- **Start:** after the GPU-fleet series no longer needs the T4. The C2/C3 repeat
  measurement is paused, and it can be resumed.
- **Decision rule:** RO-E is better only if its p95 is lower and the paired
  50-request block interval excludes zero.
