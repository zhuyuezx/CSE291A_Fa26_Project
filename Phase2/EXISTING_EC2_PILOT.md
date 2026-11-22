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
