# Why the frozen online update regressed

The frozen three-CPU online policy completed all 1,000 held-out requests but its end-to-end p95 was **69.93 s**, versus **65.00 s** for its unchanged prior and **66.95 s** for ECT. Its nine background updates took at most **0.47 ms** each. Thus update computation was not the latency bottleneck. These observations are from the finished test and cannot be used to revise the original confirmatory comparison.

The online learner divides every observed decode duration by the output count and compares it with a hardware rate calibrated on long probes. It treats the resulting ratio as a worker-wide speed multiplier. C2's published decode multiplier fell to **0.691** at version 9, which makes C2 appear roughly 31% faster than its prior. However, the disjoint 1,000-ID matched training pool already shows that this ratio depends strongly on response length:

| C2 output length | Training count | Training median ratio | Online chosen count | Online median ratio |
| --- | ---: | ---: | ---: | ---: |
| 1–4 tokens | 148 | 0.512 | 330 | 0.515 |
| 5–19 tokens | 65 | 0.889 | 27 | 0.884 |
| 20+ tokens | 787 | 1.013 | 108 | 1.009 |

The observed conditional ratios agree closely between training and test. What changed was the mix of outputs assigned to C2: **330/465** of its test assignments were 1–4 tokens, versus **148/1,000** in the matched training pool. The updater confounded response length with device speed. This is evidence against interpreting the 0.691 multiplier as real C2 acceleration; it does not prove which individual assignments caused the p95 regression. The ratio uses the benchmark's `decode_ms` timing definition and the long-probe hardware rate; it should not be interpreted as a standalone physical token throughput measurement for one-token replies.

Among the 50 slowest requests in each policy run, **26** were on C2 under online routing, versus **12** for the frozen prior and **12** for ECT. Their mean recorded queue times were **65.89 s**, **56.55 s**, and **63.30 s**, respectively. These are different sets of requests selected after observing outcomes, so the figures suggest a queue-placement mechanism but do not isolate a causal effect or form a p95 decomposition.

The training-only repeated-prompt simulator was subsequently given a minimum of 5 or 20 output tokens before updating decode speed. Both thresholds produced the same **+0.05% median online p95 change** and **25/48 regression cells** across its stationary development traces; the target-rate bursty mean was **104.68 s online versus 105.45 s frozen**. This simple eligibility rule did not establish a reliable improvement. It is exploratory because the idea arose after examining the physical test.

The next candidate should estimate a worker's **conditional** timing residual relative to a training-only model of output length and prompt shape, then publish a batch update only when the residual changes across enough factual observations. A device joining with only a short lifetime should keep its hardware prior rather than wait for a large calibration set. This remains an unverified design direction; any claimed gain needs training-only selection followed by a new untouched physical test within the approved budget.

An initial cross-fitted implementation used three training-derived output-length bins to normalize decode residuals, froze prefill and output-size updates, and required a 20% change before publication. In 48 stationary, repeated-prompt training cells, it made **no routing change and no p95 regression**. Under an injected 2× C3 slowdown from request 500, it regressed in **24/48 cells**; at the target 0.18-rps bursty rate, mean p95 was **192.07 s versus 190.82 s** for the frozen prior. It is a useful false-drift guard but **not** a successful adaptive method. More complex conditional estimation is unjustified until its change-detection and delay cost can beat this negative result on held-out development traces.

Reproduce the bin comparison with [online_decode_diagnostic.py](online_decode_diagnostic.py). Numeric output is in `models/phase2/fengfei-prior-1000-20261125/online-decode-posthoc-diagnostic.json`; frozen primary traces and checkpoints are under `models/phase2/fengfei-final-eval-20261125/main-capability/`.
