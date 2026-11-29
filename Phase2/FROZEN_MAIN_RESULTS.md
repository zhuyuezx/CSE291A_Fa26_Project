# Frozen three-CPU physical comparison

Full plan SHA-256: `295d7fda887c44a9a706bbd89b1f731a51ad589f593adc4bd711fa3c39c8ca4d`. Prefix plan SHA-256: `c032f886dccb2db37b7a1f8823682fe32870cef73301c8ef996c8a60fc27298a`.

All methods receive the same Qwen3.5-2B model, three CPUs, request IDs and arrivals within each table. Successful-request latency excludes failed responses; the success column and SLO percentage retain failures in the denominator.

## Full 1,000 requests

| Method | Success | E2E p95 s | p99 s | mean s | TTFT p95 s | Inter-token p95 ms | Worker wait p95 s | Dispatch p95 ms | Decision p95 ms | SLO <=25s % | Throughput req/s | Goodput req/s | Mean output tokens | Total output tokens | Output tokens/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ect | 1000/1000 | 66.95 | 112.44 | 21.01 | 51.73 | 101.29 | 48.70 | 0.041 | 0.041 | 68.7 | 0.179 | 0.123 | 157.23 | 157232 | 28.11 |
| fifo | 1000/1000 | 97.35 | 130.54 | 29.66 | 77.84 | 99.82 | 73.64 | 73638.798 | 0.064 | 55.3 | 0.177 | 0.098 | 157.19 | 157185 | 27.78 |
| round-robin | 1000/1000 | 459.58 | 561.09 | 104.37 | 446.41 | 99.80 | 442.51 | 0.050 | 0.050 | 43.1 | 0.166 | 0.072 | 155.36 | 155356 | 25.86 |
| goodserve-dispatch | 1000/1000 | 91.33 | 110.52 | 28.69 | 83.79 | 101.31 | 82.04 | 0.049 | 0.049 | 57.7 | 0.179 | 0.103 | 156.25 | 156247 | 27.91 |
| goodserve-request-weakest | 1000/1000 | 87.34 | 110.16 | 28.47 | 74.76 | 99.72 | 72.36 | 0.048 | 0.048 | 55.2 | 0.179 | 0.099 | 156.77 | 156771 | 28.00 |
| tail-capability-prior | 1000/1000 | 65.00 | 103.40 | 19.10 | 48.17 | 102.04 | 46.41 | 0.070 | 0.070 | 72.6 | 0.179 | 0.130 | 157.70 | 157700 | 28.17 |
| tail-capability-online | 1000/1000 | 69.93 | 111.24 | 21.63 | 61.40 | 101.16 | 59.50 | 0.073 | 0.073 | 68.4 | 0.179 | 0.122 | 156.19 | 156193 | 27.94 |
| tail-direct-prior | 1000/1000 | 65.70 | 96.06 | 19.96 | 51.51 | 100.91 | 49.37 | 0.065 | 0.065 | 69.9 | 0.179 | 0.125 | 154.29 | 154294 | 27.56 |
| tail-direct-online | 1000/1000 | 64.90 | 108.43 | 20.80 | 54.00 | 100.52 | 50.71 | 0.062 | 0.062 | 69.6 | 0.179 | 0.124 | 154.77 | 154769 | 27.66 |

### Fixed-fleet interpretation

The preselected 14-coefficient fixed capability prior is the provisional practical choice on this stationary fleet: its p95 is 65.00 s versus 66.95 s for ECT, and its p99, mean latency and 25-second SLO attainment also improve relative to ECT. The direct-score online ablation has a 64.90 s p95, only about 0.10 s below the fixed capability prior, while its p99 and mean are higher and its SLO attainment is lower. The 12-coefficient fixed direct-score ablation has the lowest p99 among the learned policies but worse mean and SLO attainment than the 14-coefficient prior. These are descriptive tradeoffs from one physical trace, not an independent validation of post-test policy selection. The p95 block-sensitivity intervals below cross zero for the learned policies versus ECT; a material repeatable tail advantage is unproven. The CPU routing adaptations below are not complete reproductions of their source serving systems.

### Scored-window compute estimate

| Method | Scored wall time h | Estimated EC2 compute USD |
|---|---:|---:|
| ect | 1.55 | 0.877 |
| fifo | 1.57 | 0.888 |
| round-robin | 1.67 | 0.942 |
| goodserve-dispatch | 1.56 | 0.878 |
| goodserve-request-weakest | 1.56 | 0.878 |
| tail-capability-prior | 1.56 | 0.878 |
| tail-capability-online | 1.55 | 0.877 |
| tail-direct-prior | 1.56 | 0.878 |
| tail-direct-online | 1.55 | 0.877 |

Four running Linux EC2 instances total approximately $0.5646/h at the public us-west-2 rates recorded in [the runbook](FROZEN_EVAL_RUNBOOK.md). This multiplies each policy's scored wall time by that rate. It excludes boot, warm-up, calibration, idle gaps, EBS, public IPv4, data transfer, taxes, and any other account usage, so it is not the AWS bill or a budget-cap check.

Dispatch time measures the router reservation path; for FIFO it includes waiting for an idle worker. Decision time excludes that admission wait and isolates routing computation plus lock contention. Worker wait is arrival to upstream execution start; these timing distributions must not be subtracted from one another as if their p95 values referred to the same requests.

## Same first 400 requests, including recent routing adaptations

| Method | Success | E2E p95 s | p99 s | mean s | TTFT p95 s | Inter-token p95 ms | Worker wait p95 s | Dispatch p95 ms | Decision p95 ms | SLO <=25s % | Throughput req/s | Goodput req/s | Mean output tokens | Total output tokens | Output tokens/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ect | 400/400 | 77.21 | 127.41 | 25.77 | 61.45 | 101.46 | 60.28 | 0.044 | 0.044 | 62.0 | 0.183 | 0.114 | 173.89 | 69556 | 31.84 |
| fifo | 400/400 | 111.63 | 136.46 | 35.32 | 101.33 | 100.05 | 98.55 | 98548.823 | 0.066 | 45.8 | 0.179 | 0.082 | 168.48 | 67391 | 30.16 |
| round-robin | 400/400 | 478.97 | 511.81 | 98.82 | 470.11 | 100.25 | 463.41 | 0.048 | 0.048 | 42.8 | 0.155 | 0.066 | 169.81 | 67925 | 26.39 |
| goodserve-dispatch | 400/400 | 103.27 | 135.79 | 33.67 | 95.45 | 101.23 | 92.85 | 0.049 | 0.049 | 53.0 | 0.184 | 0.098 | 167.46 | 66983 | 30.84 |
| goodserve-request-weakest | 400/400 | 98.21 | 130.67 | 34.31 | 92.14 | 100.08 | 87.52 | 0.048 | 0.048 | 48.8 | 0.183 | 0.089 | 168.47 | 67387 | 30.84 |
| tail-capability-prior | 400/400 | 77.40 | 125.42 | 24.25 | 61.26 | 101.95 | 59.67 | 0.070 | 0.070 | 64.2 | 0.181 | 0.116 | 172.34 | 68934 | 31.12 |
| tail-capability-online | 400/400 | 85.34 | 127.53 | 27.98 | 72.31 | 101.63 | 70.43 | 0.074 | 0.074 | 59.2 | 0.178 | 0.105 | 171.12 | 68447 | 30.41 |
| tail-direct-prior | 400/400 | 77.87 | 107.58 | 25.31 | 62.34 | 100.64 | 59.33 | 0.065 | 0.065 | 60.8 | 0.183 | 0.111 | 168.66 | 67463 | 30.94 |
| tail-direct-online | 400/400 | 78.40 | 118.76 | 26.62 | 62.52 | 100.34 | 58.12 | 0.062 | 0.062 | 58.2 | 0.183 | 0.107 | 168.90 | 67560 | 30.97 |
| lodestar-ttft | 400/400 | 149.37 | 170.38 | 49.36 | 135.71 | 99.65 | 130.36 | 0.231 | 0.231 | 39.8 | 0.179 | 0.071 | 166.49 | 66597 | 29.86 |
| freshness-risk | 400/400 | 83.12 | 128.51 | 26.67 | 68.46 | 100.81 | 67.59 | 0.330 | 0.330 | 62.7 | 0.183 | 0.115 | 169.94 | 67977 | 31.13 |
| quartz-ttft | 400/400 | 90.30 | 124.03 | 30.50 | 75.08 | 100.20 | 73.12 | 0.075 | 0.075 | 54.8 | 0.183 | 0.100 | 166.21 | 66483 | 30.50 |

## Paired p95 sensitivity

The observed differences use nearest-rank p95, matching the main metric. Intervals resample contiguous request-index blocks of 50 from the completed traces. They describe sensitivity to the observed request sequence; they do not replay queue interactions, measure EC2 run-to-run variation, or establish a causal confidence interval. Block sizes 25 and 100 are in the JSON report.

### Full 1,000 requests

| Method vs ECT | Observed p95 difference s | 50-request block interval s | Fraction lower |
|---|---:|---:|---:|
| fifo | +30.40 | [+2.97, +42.99] | 0.012 |
| round-robin | +392.63 | [+295.06, +441.59] | 0.000 |
| goodserve-dispatch | +24.38 | [+4.43, +33.12] | 0.003 |
| goodserve-request-weakest | +20.39 | [+0.59, +28.40] | 0.021 |
| tail-capability-prior | -1.95 | [-12.24, +1.66] | 0.883 |
| tail-capability-online | +2.98 | [-4.33, +8.30] | 0.167 |
| tail-direct-prior | -1.25 | [-7.04, +4.35] | 0.708 |
| tail-direct-online | -2.05 | [-7.64, +2.06] | 0.844 |

### First 400 requests

| Method vs ECT | Observed p95 difference s | 50-request block interval s | Fraction lower |
|---|---:|---:|---:|
| fifo | +34.42 | [-8.06, +44.87] | 0.104 |
| round-robin | +401.77 | [+142.09, +440.98] | 0.000 |
| goodserve-dispatch | +26.06 | [-3.79, +36.03] | 0.087 |
| goodserve-request-weakest | +21.00 | [-4.15, +31.94] | 0.117 |
| tail-capability-prior | +0.19 | [-32.32, +12.10] | 0.673 |
| tail-capability-online | +8.13 | [-22.53, +20.60] | 0.326 |
| tail-direct-prior | +0.66 | [-20.10, +8.27] | 0.656 |
| tail-direct-online | +1.19 | [-25.29, +16.44] | 0.610 |
| lodestar-ttft | +72.17 | [+38.04, +81.74] | 0.000 |
| freshness-risk | +5.91 | [-7.73, +22.69] | 0.236 |
| quartz-ttft | +13.10 | [-10.49, +25.84] | 0.236 |

## Consecutive 100-request windows

End-to-end p95 in seconds; windows retain the queues created by earlier requests in the same replay. Online snapshots are published after each complete factual window, so the first 100 requests use the prior. Later decisions may still use the previous snapshot while background fitting finishes.

| Request IDs | ect | fifo | round-robin | goodserve-dispatch | tail-capability-prior | tail-capability-online | tail-direct-prior | tail-direct-online |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–99 | 114.31 | 130.54 | 229.87 | 123.86 | 84.79 | 84.94 | 107.14 | 85.48 |
| 100–199 | 41.95 | 55.50 | 133.98 | 46.78 | 43.65 | 39.99 | 38.89 | 39.13 |
| 200–299 | 70.15 | 76.08 | 478.97 | 105.69 | 65.58 | 91.58 | 65.52 | 90.01 |
| 300–399 | 70.62 | 60.58 | 508.12 | 72.14 | 88.93 | 88.68 | 71.50 | 70.70 |
| 400–499 | 64.71 | 102.76 | 612.75 | 75.46 | 55.21 | 53.97 | 60.51 | 57.88 |
| 500–599 | 64.43 | 66.59 | 409.05 | 98.89 | 46.51 | 66.11 | 41.84 | 64.59 |
| 600–699 | 73.47 | 54.72 | 149.45 | 91.32 | 58.84 | 72.47 | 68.22 | 68.05 |
| 700–799 | 58.55 | 72.29 | 329.10 | 57.92 | 47.94 | 52.32 | 50.89 | 49.44 |
| 800–899 | 50.42 | 52.14 | 185.50 | 57.24 | 42.24 | 37.16 | 37.31 | 37.29 |
| 900–999 | 44.45 | 58.61 | 446.72 | 52.96 | 45.01 | 48.57 | 46.47 | 44.79 |

## Task-class diagnostic

Per-class p95 uses the same complete replay and is descriptive. Classes with 30-40 requests have noisy tail estimates; route counts and all-policy class outcomes are in the JSON report.

### Capability score

| Task class | N | ECT p95 s | Prior p95 s | Online p95 s | Prior vs ECT % | Prior SLO % | Online SLO % |
|---|---:|---:|---:|---:|---:|---:|---:|
| chat | 100 | 113.10 | 118.73 | 94.54 | 4.97 | 23.0 | 21.0 |
| code | 100 | 46.06 | 45.01 | 53.48 | -2.28 | 73.0 | 72.0 |
| instruct | 80 | 88.95 | 78.22 | 72.47 | -12.06 | 48.8 | 51.2 |
| knowledge | 180 | 44.00 | 43.65 | 67.01 | -0.79 | 86.1 | 81.7 |
| math | 150 | 67.41 | 69.41 | 68.05 | 2.98 | 65.3 | 61.3 |
| rag_long | 40 | 65.56 | 61.24 | 77.76 | -6.59 | 55.0 | 37.5 |
| rag_multihop | 40 | 43.23 | 36.52 | 73.58 | -15.52 | 85.0 | 80.0 |
| rag_short | 250 | 40.08 | 28.08 | 53.47 | -29.93 | 92.0 | 86.0 |
| summ | 30 | 35.19 | 55.29 | 55.41 | 57.15 | 76.7 | 76.7 |
| tool | 30 | 69.46 | 22.58 | 73.71 | -67.49 | 96.7 | 86.7 |

### Direct-score ablation

| Task class | N | ECT p95 s | Prior p95 s | Online p95 s | Prior vs ECT % | Prior SLO % | Online SLO % |
|---|---:|---:|---:|---:|---:|---:|---:|
| chat | 100 | 113.10 | 85.90 | 104.10 | -24.05 | 22.0 | 24.0 |
| code | 100 | 46.06 | 55.22 | 47.85 | 19.87 | 72.0 | 75.0 |
| instruct | 80 | 88.95 | 74.07 | 71.87 | -16.73 | 48.8 | 50.0 |
| knowledge | 180 | 44.00 | 48.53 | 51.33 | 10.29 | 84.4 | 78.9 |
| math | 150 | 67.41 | 67.20 | 68.05 | -0.31 | 58.7 | 61.3 |
| rag_long | 40 | 65.56 | 52.00 | 79.60 | -20.68 | 60.0 | 47.5 |
| rag_multihop | 40 | 43.23 | 51.02 | 45.10 | 18.03 | 85.0 | 82.5 |
| rag_short | 250 | 40.08 | 38.41 | 50.31 | -4.17 | 87.6 | 89.2 |
| summ | 30 | 35.19 | 57.71 | 55.83 | 64.01 | 73.3 | 70.0 |
| tool | 30 | 69.46 | 65.26 | 71.19 | -6.04 | 90.0 | 90.0 |

### Identical generated text diagnostic

For these request IDs, the response text matches ECT exactly. This subset is selected after generation and retains queue interactions with other requests; it does not identify a causal routing effect.

| Method vs ECT | Same generated text IDs | Matched-subset p95 change % |
|---|---:|---:|
| fifo | 707 | +38.56 |
| round-robin | 746 | +678.45 |
| goodserve-dispatch | 769 | +39.51 |
| goodserve-request-weakest | 769 | +33.13 |
| tail-capability-prior | 848 | -11.49 |
| tail-capability-online | 834 | +7.65 |
| tail-direct-prior | 863 | +4.05 |
| tail-direct-online | 870 | -0.16 |

GoodServe, Lodestar, Freshness-Aware, and QUARTZ rows are CPU single-slot routing adaptations, not reproductions of their full serving systems. GoodServe-dispatch follows the paper's decode-capability ordering; GoodServe-request-weakest instead orders feasible CPUs by this request's predicted service, because CPU prefill and decode capability rankings cross. That second GoodServe adaptation was added after inspecting the literal adaptation's physical result and is exploratory. The prefix comparison begins from an empty queue for every method; the nine 1,000-request runs are cropped to the first 400 requests.

## Quality and limitations

### Full 1,000-request scored subsets

| Method | QA EM % (n=330) | QA F1 % (n=330) | GSM8K % (n=139) | Boxed math % (n=11) | Multiple choice % (n=180) | Summary ROUGE-L F1 % (n=30) | Same text as ECT % |
|---|---|---|---|---|---|---|---|
| ect | 58.2 | 64.8 | 5.0 | 27.3 | 81.1 | 19.8 | 100.0 |
| fifo | 58.8 | 65.4 | 5.8 | 27.3 | 79.4 | 19.7 | 70.7 |
| round-robin | 59.1 | 65.1 | 5.8 | 27.3 | 80.6 | 19.9 | 74.6 |
| goodserve-dispatch | 57.6 | 63.6 | 5.8 | 27.3 | 80.6 | 19.9 | 76.9 |
| goodserve-request-weakest | 58.2 | 64.3 | 5.8 | 27.3 | 81.1 | 19.4 | 76.9 |
| tail-capability-prior | 58.2 | 64.3 | 5.8 | 27.3 | 80.6 | 19.2 | 84.8 |
| tail-capability-online | 58.2 | 64.3 | 5.8 | 27.3 | 80.6 | 19.6 | 83.4 |
| tail-direct-prior | 58.5 | 64.6 | 5.8 | 27.3 | 81.1 | 19.3 | 86.3 |
| tail-direct-online | 58.5 | 64.8 | 5.8 | 27.3 | 81.1 | 19.2 | 87.0 |

### First 400-request scored subsets

| Method | QA EM % (n=114) | QA F1 % (n=114) | GSM8K % (n=65) | Boxed math % (n=2) | Multiple choice % (n=83) | Summary ROUGE-L F1 % (n=17) | Same text as ECT % |
|---|---|---|---|---|---|---|---|
| ect | 57.0 | 64.5 | 4.6 | 100.0 | 79.5 | 18.3 | 100.0 |
| fifo | 57.9 | 65.0 | 4.6 | 100.0 | 79.5 | 19.1 | 69.5 |
| round-robin | 58.8 | 64.5 | 4.6 | 100.0 | 79.5 | 18.4 | 72.8 |
| goodserve-dispatch | 57.0 | 62.8 | 4.6 | 100.0 | 79.5 | 18.9 | 74.8 |
| goodserve-request-weakest | 58.8 | 64.5 | 4.6 | 100.0 | 79.5 | 18.2 | 74.5 |
| tail-capability-prior | 57.9 | 64.8 | 4.6 | 100.0 | 78.3 | 17.8 | 82.5 |
| tail-capability-online | 57.9 | 64.8 | 4.6 | 100.0 | 78.3 | 18.6 | 82.0 |
| tail-direct-prior | 57.9 | 64.7 | 4.6 | 100.0 | 79.5 | 18.2 | 81.2 |
| tail-direct-online | 57.9 | 65.3 | 4.6 | 100.0 | 79.5 | 18.0 | 84.2 |
| lodestar-ttft | 57.0 | 63.4 | 4.6 | 100.0 | 80.7 | 18.9 | 73.0 |
| freshness-risk | 57.0 | 63.8 | 4.6 | 100.0 | 80.7 | 18.1 | 79.8 |
| quartz-ttft | 57.0 | 62.8 | 4.6 | 100.0 | 78.3 | 18.2 | 72.8 |

### Background update overhead

Each online method waits for factual completions of a full 100-request index window before publishing a new snapshot. The router keeps serving requests during fitting. Maximum single-update wall time and total update-thread CPU time measure fitting before JSON checkpoint I/O and are separate from the decision and dispatch latency above.

| Method | Max update wall ms | Total update CPU ms | Versions used |
|---|---:|---:|---|
| tail-capability-online | 0.47 | 3.88 | {'0': 106, '1': 100, '2': 107, '3': 100, '4': 89, '5': 102, '6': 106, '7': 93, '8': 101, '9': 96} |
| tail-direct-online | 0.45 | 3.88 | {'0': 106, '1': 98, '2': 100, '3': 98, '4': 100, '5': 102, '6': 107, '7': 92, '8': 101, '9': 96} |

The quality audit scores supported QA, number, multiple-choice, boxed-math, and summary references, and counts failed responses as incorrect. Other tasks remain unscored. Full-trace coverage: `{'gsm8k_number': 139, 'mc_letter': 180, 'humaneval_tests': 44, 'qa_em_f1': 330, 'mbpp_tests': 56, 'none': 100, 'ifeval': 80, 'math_boxed': 11, 'bfcl_ast': 30, 'rouge_l': 30}`. Prefix coverage: `{'mc_letter': 83, 'humaneval_tests': 12, 'none': 45, 'gsm8k_number': 65, 'qa_em_f1': 114, 'ifeval': 35, 'math_boxed': 2, 'mbpp_tests': 20, 'bfcl_ast': 7, 'rouge_l': 17}`.

One frozen arrival trace yields a descriptive comparison for this fleet. Policies ran sequentially in a fixed order, so EC2 drift and differences in generated output length can affect measured latency. It is not an independent-trace confidence interval or a proof of general SOTA superiority. Identical-text subsets are reported in the JSON as a generation-variance diagnostic; queue interference from other requests remains, so those subsets are not an isolated routing effect. The router serializes its own upstream requests per worker and sends cache_prompt=false, but the worker setup permits additional server slots; any direct traffic outside the router could still contend with a replay.
