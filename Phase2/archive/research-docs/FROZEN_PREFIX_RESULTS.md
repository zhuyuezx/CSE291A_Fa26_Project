# Frozen three-CPU prefix comparison (400 requests)

The plan SHA-256 is
`c032f886dccb2db37b7a1f8823682fe32870cef73301c8ef996c8a60fc27298a`.
All rows use the same Qwen3.5-2B model on C1/C2/C3 and the same first 400
request IDs, arrivals, generation settings and 25-second SLO. The first nine
rows are the initial 400 records of complete 1,000-request physical replays;
the final three are separate 400-request physical replays that start from an
empty router. Every response succeeded. The source paper methods are
[CPU routing adaptations](SOTA_ADAPTATION_AUDIT.md), not reproductions of
their complete GPU serving systems.

| Method | Success | E2E p95 s | p99 s | TTFT p95 s | SLO <=25s % | Dispatch p95 ms | Decision p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ECT | 400/400 | 77.21 | 127.41 | 61.45 | 62.0 | 0.044 | 0.044 |
| FIFO | 400/400 | 111.63 | 136.46 | 101.33 | 45.8 | 98548.823 | 0.066 |
| Round Robin | 400/400 | 478.97 | 511.81 | 470.11 | 42.8 | 0.048 | 0.048 |
| GoodServe decode ordering | 400/400 | 103.27 | 135.79 | 95.45 | 53.0 | 0.049 | 0.049 |
| GoodServe request-relative ordering (exploratory) | 400/400 | 98.21 | 130.67 | 92.14 | 48.8 | 0.048 | 0.048 |
| 14-coefficient prior | 400/400 | 77.40 | 125.42 | 61.26 | 64.2 | 0.070 | 0.070 |
| Prior + 100-request batch online | 400/400 | 85.34 | 127.53 | 72.31 | 59.2 | 0.074 | 0.074 |
| 12-coefficient direct-score prior (ablation) | 400/400 | 77.87 | 107.58 | 62.34 | 60.8 | 0.065 | 0.065 |
| 12-coefficient direct-score online (ablation) | 400/400 | 78.40 | 118.76 | 62.52 | 58.2 | 0.062 | 0.062 |
| Lodestar TTFT MLP adaptation | 400/400 | 149.37 | 170.38 | 135.71 | 39.8 | 0.231 | 0.231 |
| Freshness-Aware risk adaptation | 400/400 | 83.12 | 128.51 | 68.46 | 62.7 | 0.330 | 0.330 |
| QUARTZ TTFT quantile adaptation | 400/400 | 90.30 | 124.03 | 75.08 | 54.8 | 0.075 | 0.075 |

The prior and ECT have nearly identical p95 on this prefix. The prior has a
2.2 percentage-point higher SLO attainment. This differs from the full
1,000-request comparison, where the fixed prior had a small p95 advantage.
FIFO's dispatch field includes waiting in its central admission queue;
its 0.066 ms decision field separates routing computation from that wait.
The TTFT and E2E tails of the Lodestar-style adaptation are dominated by
worker waiting on this fleet; its worker-wait p95 is 130.36 s versus 60.28 s
for ECT. The MLP's own decision p95 is 0.231 ms. This is an observation about
the adaptation, not an attribution to the complete Lodestar system.

Paired 50-request block resampling of the recorded latencies gives the
following **descriptive** p95-difference intervals versus ECT:

| Method | Observed difference s | 50-request block interval s |
| --- | ---: | ---: |
| Prior | +0.19 | [-32.32, +12.10] |
| 12-coefficient direct-score prior | +0.66 | [-20.82, +8.08] |
| 12-coefficient direct-score online | +1.19 | [-25.29, +16.44] |
| Lodestar adaptation | +72.17 | [+38.04, +81.74] |
| Freshness-Aware adaptation | +5.91 | [-7.73, +22.69] |
| QUARTZ adaptation | +13.09 | [-10.49, +25.84] |

These intervals do not replay queues or quantify independent EC2 run-to-run
variation. They cannot establish a causal confidence interval. Policies ran
sequentially, so hardware drift and differing generated output lengths remain
possible confounders. The scorer supports automatic reference checking for
281 of the 400 requests (114 QA, 83 multiple choice, 65 GSM8K, 17 summary,
and 2 boxed math); 119 are unscored. The following scores are means over the
same scored request IDs for each policy. Strict GSM8K scoring requires a final
`#### <number>` line; this model obtains only 3/65 on every policy. The
two boxed-math prompts are both correct and are too few for a meaningful
comparison. ROUGE-L F1 on 17 summaries also has limited precision.

| Method | QA exact /114 | QA F1 /114 | MC accuracy /83 | GSM8K /65 | Summary ROUGE-L /17 | Exact text agreement vs ECT /400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ECT | 57.0% | 64.5% | 79.5% | 4.6% | 0.183 | 100.0% |
| FIFO | 57.9% | 65.0% | 79.5% | 4.6% | 0.191 | 69.5% |
| Round Robin | 58.8% | 64.5% | 79.5% | 4.6% | 0.184 | 72.8% |
| GoodServe decode ordering | 57.0% | 62.8% | 79.5% | 4.6% | 0.189 | 74.8% |
| GoodServe request-relative ordering | 58.8% | 64.5% | 79.5% | 4.6% | 0.182 | 74.5% |
| 14-coefficient prior | 57.9% | 64.8% | 78.3% | 4.6% | 0.178 | 82.5% |
| Prior + batch online | 57.9% | 64.8% | 78.3% | 4.6% | 0.186 | 82.0% |
| 12-coefficient direct-score prior | 57.9% | 64.7% | 79.5% | 4.6% | 0.182 | 81.2% |
| 12-coefficient direct-score online | 57.9% | 65.3% | 79.5% | 4.6% | 0.180 | 84.2% |
| Lodestar TTFT MLP adaptation | 57.0% | 63.4% | 80.7% | 4.6% | 0.189 | 73.0% |
| Freshness-Aware risk adaptation | 57.0% | 63.8% | 80.7% | 4.6% | 0.181 | 79.8% |
| QUARTZ TTFT quantile adaptation | 57.0% | 62.8% | 78.3% | 4.6% | 0.182 | 72.8% |

The remaining 119 requests (including code and tool use) have no trusted
automatic scorer in this audit. Text differences are expected across devices
even with the same model and decoding settings; equal text is not required
for matched routing comparisons.

Raw results and paired sensitivity files are in
[`models/phase2/fengfei-final-eval-20261125/`](../models/phase2/fengfei-final-eval-20261125/).
The [frozen plan](../models/phase2/fengfei-final-frozen-20261125/prefix400-plan.json)
and [runbook](FROZEN_EVAL_RUNBOOK.md) describe the protocol.
