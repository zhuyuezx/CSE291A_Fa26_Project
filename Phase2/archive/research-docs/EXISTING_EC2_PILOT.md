# First request-routing pilot on the team’s EC2 fleet

The team’s current Phase 2 deployment includes standalone endpoint measurements for C1 and C2. This pilot sends matched traffic from a third EC2 host to those two existing services over private addresses. [Team deployment and endpoint measurements](https://github.com/zhuyuezx/CSE291A_Fa26_Project/commit/3561b2b4b6b875553135b0ff980f4ff5a870688d)

| Role | EC2 instance | CPU architecture | Availability Zone | Inference threads |
|---|---|---|---|---:|
| Arm worker | `c7g.xlarge` | `aarch64` | `us-west-2d` | 4 |
| x86 worker | `c7i.xlarge` | `x86_64` | `us-west-2b` | 2 |
| Router and load generator | `g6f.large` | `x86_64` | `us-west-2d` | — |

Both workers ran llama.cpp at commit `44c20b1` with the same checksum-verified `Qwen3.5-2B-Q4_K_M.gguf`, CPU-only inference, a configured context of 16,384, and four server slots. The experimental router admitted one active request per worker. This measures the deployed configurations. A controlled architecture comparison needs matched serving settings and a common availability zone.

The team's standalone `llama-bench` results show the same stage tradeoff at equal thread counts. At two threads, the 512-token prefill results averaged 52.06 tokens/s on Arm and 154.51 tokens/s on x86, while 128-token decode averaged 12.48 and 10.25 tokens/s, respectively. These stage measurements provide a hardware-side check alongside the live paths through the router. [Arm bench](https://github.com/zhuyuezx/CSE291A_Fa26_Project/blob/3561b2b4b6b875553135b0ff980f4ff5a870688d/results/C1/report.md) · [x86 bench](https://github.com/zhuyuezx/CSE291A_Fa26_Project/blob/3561b2b4b6b875553135b0ff980f4ff5a870688d/results/C2/report.md)

## Isolated request profiles

These medians use three observations per workload at each worker. Time is measured over each private HTTP path from the router host, with one request in service at a time.

| Request class | Arm end-to-end | x86 end-to-end | Faster deployment in this profile |
|---|---:|---:|---|
| Short prompt and short output | 1.18 s | 2.51 s | Arm |
| Long prompt and short output | 14.76 s | 9.32 s | x86 |
| Short prompt and long output | 5.91 s | 12.59 s | Arm |

The idle preference changes with the request class. With the measured profile, a long-prompt request costs 5.44 s less on x86 at idle. The ECT rule chooses Arm for that class if its estimated remaining work is more than 5.44 s lower than x86's. The threshold follows from the profile and the dispatch rule.

The matched grid fixes prompt and output budgets across workers. All 12 pairs produced matching observed input and output token counts. Each cell below reports the median of two repetitions. The input labels are target prompt lengths.

| Target input / output tokens | Arm end-to-end | x86 end-to-end |
|---|---:|---:|
| 128 / 24 | 2.87 s | 3.49 s |
| 128 / 128 | 7.59 s | 13.71 s |
| 512 / 24 | 7.08 s | 5.67 s |
| 512 / 128 | 11.89 s | 15.91 s |
| 1024 / 24 | 14.16 s | 9.00 s |
| 1024 / 128 | 19.13 s | 19.47 s |

The median `/health` HTTP round trip from the router was 2.34 ms to Arm and 2.53 ms to x86. These timings include HTTP client and endpoint processing, so they provide a path sanity check.

## Routing test

For each incoming whole request, the router adds the estimated remaining work at each endpoint to the estimated service time of that request class. It includes the active job's estimated residual and all waiting jobs. It chooses the lowest estimated completion time (ECT). The prototype uses a table of isolated timings and FIFO queues. The queue log can rescore the same observed state with either calibration table.

The calibration comparison shares an open-loop arrival schedule and request bodies across sparse ECT, dense ECT, and a second run with the same dense calibration. The repeated dense run measures replay variability. The sparse profile uses one observation per cell and dense uses each cell's median of three. The run compares sensitivity to calibration. An equal-device-time comparison of measurement-selection methods is a separate experiment.

The two workers' isolated rates under the same ten-request mixture were 0.1465 and 0.1309 requests/s. The replay used 0.2219 requests/s, 80% of their sum, and a deadline of 18.64 s. The same finite trace mean rate was used for both arrival patterns. The timed window yielded eight complete replays with 12 successful requests each. Two blocks included all controls. At 12 requests, the nearest-rank p95 is the slowest sample.

The profile costs summed to 46.38 and 138.88 device-seconds, respectively, using isolated request wall time as the measurement cost. Across the eight audited runs, the highest per-run p95 for the routing decision itself was 0.043 ms.

| Trace | Sparse ECT p95 | Dense ECT p95 | Same dense profile replay p95 |
|---|---:|---:|---:|
| Poisson, seed 13 | 10.94 s | 10.96 s | 10.99 s |
| Bursty, seed 13 | 20.78 s | 18.56 s | 20.78 s |
| Poisson, seed 14 | 11.77 s | 11.91 s | Incomplete at the time limit |

The bursty block had four changed assignments for sparse versus dense ECT, and four changed assignments between the two dense runs. The reservation order differed in both comparisons. At each of the 96 observed queue states, evaluating both profiles on the same state gave the same choice. The pilot supports workload-aware device assignment and gives no evidence that increasing from one to three observations per cell improved routing on these states.

## Held-out baseline comparison

A separate eight-request burst trace used seed 41, four short requests, three long-prompt requests, and one long-output request. All five policies received the same scheduled arrivals and request bodies. Every request produced its requested output length, and all router queues drained. The endpoint service estimates came from the earlier profile. The deadline was 18.64 s from scheduled arrival.

| Policy | Slowest end-to-end response | Deadline attainment |
|---|---:|---:|
| Fixed Arm | 24.56 s | 4/8 |
| Fixed x86 | 23.87 s | 4/8 |
| Round robin | 14.86 s | 8/8 |
| Least outstanding | 20.65 s | 7/8 |
| Dense-profile ECT | 9.56 s | 8/8 |

ECT had a 5.30 s lower maximum response time than round robin on this trace. This is one held-out trace with eight requests per policy. Repeated traces, additional mixtures, and a matched serving configuration are needed to estimate the deployment effect and test generalization.
## Two-CPU batch-learning comparison

### Setup

The November 21, 2026 runs used the existing `c7g.xlarge` and `c7i.xlarge` endpoints at four and two inference threads, respectively. Both reported four configured server slots, with the harness admitting one active request per device. The two workers had identical SHA-256 digests for `Qwen3.5-2B-Q4_K_M.gguf`. The router and generator ran on the local PC through a dedicated SSH tunnel to each worker. End-to-end measurements include those tunnels and reflect these two deployed configurations.

Both runs targeted 128, 512, and 1024 input tokens and generated exactly 24 or 64 output tokens. The common log-linear prior used one matched calibration observation at each 128- and 1024-token anchor, per device and output length. Set `--prior-model log-linear` for this prior in the current runner. The active policies each reserved one 25-device-second probe slot to measure the withheld 512-token band between two bursts of six requests. The finite offered rate was 0.38 requests/s and the deadline was 25 seconds. Each policy replayed identical scheduled arrivals and request bodies within a run. [Runner](online_experiment.py) · [Commands](README.md#batch-learning-on-existing-instances)

The first run's isolated 128-input/24-output observations were 2.76 s on Arm and 3.51 s on Intel. At 1024 input tokens and 24 output tokens the order reversed, with 13.63 s on Arm and 8.87 s on Intel. These are individual calibration observations.

### Initial policy comparison

All 84 routed requests completed, as did both probes. The table reports the second batch. Its six requests make the nearest-rank p95 equal to the sample maximum.

| Policy | Mean scheduled-arrival-to-completion time | Slowest request | Within 25 s |
| --- | ---: | ---: | ---: |
| Round robin | 8.92 s | 15.36 s | 6/6 |
| Least outstanding | 9.12 s | 19.17 s | 6/6 |
| ECT with fixed prior | 8.82 s | 15.15 s | 6/6 |
| Fixed prior repeat | 8.85 s | 15.23 s | 6/6 |
| ECT with passive batch update | 8.82 s | 15.17 s | 6/6 |
| ECT with fixed-state probe selection | 8.83 s | 15.23 s | 6/6 |
| ECT with queue replay probe selection | 9.03 s | 15.48 s | 6/6 |

Fixed-state selected Arm at `512×24` and spent 6.81 device-seconds. Queue replay selected Intel at `512×24` and spent 5.56 device-seconds. The second batch happened to contain zero requests in the 512-token band. The acquired observations update only the measured input/output cell, so they provide no direct routing benefit on that batch. The fixed-state and queue replay runs reserved the second-batch requests in different orders. This motivates using `--balanced-mix` to cover each shape and comparing the two updated tables on the exact same observed queue states.

### Balanced measurement-selection comparison

Seed 29 used `--balanced-mix` and included all six request shapes in each batch. All 24 routed requests and both probes completed. Both selectors measured the Intel `512×64` cell. Their second-batch reservation order and all six dispatches were identical.

| Policy | Probe device-seconds | Mean scheduled-arrival-to-completion time | Slowest request | Within 25 s |
| --- | ---: | ---: | ---: | ---: |
| ECT with fixed-state probe selection | 10.20 | 11.17 s | 16.47 s | 6/6 |
| ECT with queue replay probe selection | 10.15 | 11.27 s | 16.44 s | 6/6 |

Reconstructing each model after passive learning and then adding its probe reproduces the saved snapshots and dispatch scores. Within each policy, comparing its passive-only table and probe-updated table changes zero choices on its six post-update states. Comparing the two post-update tables on the combined recorded states also changes zero of 12 choices. The observed latency differences therefore offer no evidence of a routing gain from queue replay in this run. The first batch, with an identical prior, already had a 0.09 s absolute difference in the slowest request. Each block contains a single instance of each evaluation shape, which limits tail-latency interpretation.

## Held-out request-pool baselines

The router replayed six original messages from the team's [held-out pool](data/workloads/stats.md), one each for `chat`, `code`, `math`, `knowledge`, `rag_short`, and `rag_multihop`. The seed was 21 and the bursty trace realized 0.35 arrivals/s. All policies used the same planned arrivals. The experiment held the team fleet lock on the router and sent inference to C1 and C2 only, with one active request per worker. Fixed ECT used the team's fitted single-request service profiles and the fixed generation-budget prior. [Protocol and runner](README.md#baselines-on-the-teams-request-pool)

The 48-token-capped protocol check completed 18/18 requests, with three length-limited outputs under each policy. The main replay restored each request's original generation budget and completed another 18/18 requests. All responses in the main replay ended naturally. The figures measure time from scheduled arrival through completion.

| Policy | Mean latency | Slowest of six | Within 25 s |
| --- | ---: | ---: | ---: |
| Round Robin | 22.16 s | 57.83 s | 5/6 |
| Global FIFO | 18.04 s | 33.10 s | 5/6 |
| Fixed ECT | 14.82 s | 38.59 s | 4/6 |

Fixed ECT had the lowest mean on this trace. Global FIFO had the fastest slowest request. The code response used 231 output tokens under all three policies. Fixed ECT sent it to C1, where it finished in 11.87 s, while FIFO and Round Robin sent it to C2 and took about 23.4 s. The longest chat request generated 497 tokens on C1 and 477 on C2. These observations come from one six-request trace, where nearest-rank p95 equals the maximum. The reference fields were held out of the request body. These runs measured routing latency and completion reliability.

### Round Robin and FIFO on an expanded-pool sample

The matched replay sampled 30 held-out requests across all ten single-turn classes, using seed 43, a bursty offered rate of 0.35 requests/s, and the original output budgets. Inference used C1 and C2 with one active request per worker and the load generator on the team router. The first attempt applied a 180-second client read timeout. Three Round Robin requests timed out while queued and the runner stopped before FIFO. The paired retry used a common 600-second read timeout and retained the 25-second reporting deadline. Both queues drained and all 60 requests completed.

| Policy | Mean end-to-end | p95 end-to-end | p95 router wait | p95 first token | Within 25 s | Throughput (req/s) | Goodput (req/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Round Robin | 59.67 s | 108.93 s | 91.58 s | 108.71 s | 4/30 | 0.147 | 0.020 |
| Global FIFO | 68.36 s | 133.01 s | 118.59 s | 120.72 s | 4/30 | 0.135 | 0.018 |

Round Robin's lower tail latency on this trace coincided with less time in router queues. It assigned 15 requests to each device. FIFO assigned 14 to C1 and 16 to C2. Three Round Robin replies and two FIFO replies finished at their original output limits. The trace tests an overloaded burst condition and provides one paired comparison. The 5,451-request single-turn plan is ready for a separate shared-fleet window. [Metric definitions and runner](README.md#baselines-on-the-teams-request-pool)
