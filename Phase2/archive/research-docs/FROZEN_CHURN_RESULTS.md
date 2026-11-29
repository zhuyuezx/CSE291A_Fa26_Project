# Frozen physical worker churn comparison

The join and leave rows are separate load regimes. Each table compares the same 1,000 IDs and arrivals across policies. The first 501 requests (zero-based indices 0–500) run on C1/C2/C3. C4 is eligible starting at index 501 in the join trial; C3 stops receiving new assignments starting at index 501 in the graceful leave trial. Already admitted jobs may drain on C3. The first 100 after-event requests show cold-start behavior; the last 100 show behavior after several online update opportunities. Scored compute is each policy's measured wall time times the public EC2 rates recorded in the frozen runbook. It excludes boot, warm-up, idle gaps, EBS, public IPv4, data transfer, and other account usage; it is not the AWS bill. The graceful C3 withdrawal excludes C3 from new routing decisions, but C3 stays a running EC2 instance and remains in the cost estimate.

## C4 joins at 0.18 requests/s (plan `295d7fda887c44a9a706bbd89b1f731a51ad589f593adc4bd711fa3c39c8ca4d`)

| Method | Success | All p95 s | Before event p95 s | After event p95 s | First 100 after p95 s | Last 100 p95 s | After p99 s | After mean s | After SLO % | After throughput req/s | After dispatch p95 ms | Scored EC2 compute USD | C4 assignments | C4 first 100 assignments |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ect | 1000/1000 | 66.27 | 76.90 | 48.53 | 42.33 | 39.36 | 68.64 | 12.73 | 82.8 | 0.169 | 0.047 | 1.043 | 85 | 23 |
| fifo | 1000/1000 | 102.34 | 113.54 | 48.58 | 47.40 | 50.56 | 117.93 | 15.77 | 77.8 | 0.169 | 23424.551 | 1.042 | 81 | 16 |
| round-robin | 1000/1000 | 334.76 | 402.82 | 237.42 | 267.31 | 259.92 | 292.40 | 52.00 | 56.1 | 0.153 | 0.050 | 1.100 | 125 | 25 |
| goodserve-dispatch | 1000/1000 | 84.49 | 94.67 | 71.42 | 80.07 | 52.58 | 103.19 | 22.43 | 68.1 | 0.168 | 0.055 | 1.045 | 258 | 53 |
| tail-capability-prior | 1000/1000 | 62.63 | 70.57 | 48.95 | 43.26 | 45.57 | 74.63 | 12.69 | 81.4 | 0.169 | 0.078 | 1.043 | 131 | 25 |
| tail-capability-online | 1000/1000 | 66.00 | 82.72 | 47.50 | 41.03 | 47.03 | 71.89 | 12.39 | 83.2 | 0.169 | 0.075 | 1.043 | 149 | 32 |

### Reference-supported quality

| Method | QA EM % (n=330) | QA F1 % (n=330) | GSM8K % (n=139) | Boxed math % (n=11) | Multiple choice % (n=180) | Summary ROUGE-L F1 % (n=30) | Same text as ECT % |
|---|---|---|---|---|---|---|---|
| ect | 58.8 | 65.3 | 5.0 | 27.3 | 81.1 | 19.7 | 100.0 |
| fifo | 59.1 | 65.4 | 4.3 | 27.3 | 80.6 | 18.7 | 69.8 |
| round-robin | 59.4 | 66.0 | 4.3 | 27.3 | 80.0 | 19.6 | 73.0 |
| goodserve-dispatch | 59.4 | 65.5 | 5.8 | 27.3 | 80.6 | 19.9 | 76.4 |
| tail-capability-prior | 58.8 | 65.1 | 5.0 | 27.3 | 80.6 | 19.2 | 84.2 |
| tail-capability-online | 57.9 | 64.1 | 5.8 | 27.3 | 80.6 | 19.1 | 82.8 |

### Consecutive 100-request windows after admission

End-to-end p95 in seconds. The last window has 99 requests. Each replay retains queues created before the event, so a window difference cannot by itself be attributed to one online update.

| Request IDs after event | ect | fifo | round-robin | goodserve-dispatch | tail-capability-prior | tail-capability-online |
|---|---:|---:|---:|---:|---:|---:|
| 501–600 | 42.33 | 47.40 | 267.31 | 80.07 | 43.26 | 41.03 |
| 601–700 | 53.36 | 49.88 | 160.86 | 76.31 | 61.48 | 61.77 |
| 701–800 | 47.62 | 47.72 | 172.98 | 73.39 | 53.51 | 45.57 |
| 801–900 | 43.60 | 37.52 | 67.81 | 59.77 | 37.77 | 37.97 |
| 901–999 | 40.38 | 52.96 | 285.87 | 53.97 | 46.60 | 47.14 |

#### Online decision versions in those windows

| Request IDs after event | Published versions used by decisions |
|---|---|
| 501–600 | 4: 1, 5: 99 |
| 601–700 | 5: 3, 6: 97 |
| 701–800 | 6: 9, 7: 91 |
| 801–900 | 7: 2, 8: 98 |
| 901–999 | 8: 3, 9: 96 |

### Device assignments after admission

| Method | C1 after | C2 after | C3 after | C4 after |
|---|---:|---:|---:|---:|
| ect | 135 | 118 | 161 | 85 |
| fifo | 178 | 112 | 128 | 81 |
| round-robin | 125 | 124 | 125 | 125 |
| goodserve-dispatch | 80 | 92 | 69 | 258 |
| tail-capability-prior | 98 | 151 | 119 | 131 |
| tail-capability-online | 97 | 143 | 110 | 149 |

### Before-admission p95 sensitivity versus ECT

| Method vs ECT | Observed p95 difference s | 50-request block interval s | Fraction lower |
|---|---:|---:|---:|
| fifo | +36.64 | [+9.09, +46.36] | 0.005 |
| round-robin | +325.92 | [+228.73, +391.86] | 0.000 |
| goodserve-dispatch | +17.77 | [-2.32, +26.97] | 0.043 |
| tail-capability-prior | -6.33 | [-17.49, +0.18] | 0.966 |
| tail-capability-online | +5.82 | [-13.77, +20.87] | 0.351 |

### After-join p95 sensitivity versus ECT

| Method vs ECT | Observed p95 difference s | 50-request block interval s | Fraction lower |
|---|---:|---:|---:|
| fifo | +0.05 | [-5.24, +6.19] | 0.402 |
| round-robin | +188.89 | [+124.34, +216.43] | 0.000 |
| goodserve-dispatch | +22.89 | [+10.86, +31.69] | 0.000 |
| tail-capability-prior | +0.42 | [-4.41, +9.12] | 0.361 |
| tail-capability-online | -1.03 | [-5.18, +5.89] | 0.601 |

### Background online update overhead

| Online method | Completed 100-request updates | Max fit wall ms | Total fit CPU ms | Versions used |
|---|---:|---:|---:|---|
| tail-capability-online | 9 | 0.451 | 3.838 | {'0': 107, '1': 99, '2': 107, '3': 89, '4': 100, '5': 102, '6': 106, '7': 93, '8': 101, '9': 96} |

Fit wall and CPU times exclude checkpoint JSON I/O. The router continues serving requests while the new immutable snapshot is fitted and published; dispatch and decision latency remain in the main table.

### Effect of adding C4 versus the same policy on fixed C1/C2/C3

| Method | Fixed 3 after-501 p95 s | C4 join after-501 p95 s | Change % | SLO change pp |
|---|---:|---:|---:|---:|
| ect | 58.60 | 48.53 | -17.19 | +7.8 |
| fifo | 64.10 | 48.58 | -24.20 | +12.2 |
| round-robin | 369.43 | 237.42 | -35.73 | +10.0 |
| goodserve-dispatch | 72.06 | 71.42 | -0.89 | +3.0 |
| tail-capability-prior | 48.71 | 48.95 | +0.48 | +2.2 |
| tail-capability-online | 63.71 | 47.50 | -25.44 | +7.2 |

The same IDs and arrivals are compared after request 501, but these are separate physical replays and response lengths or background conditions can differ.

C4 quick-anchor acquisition took **9.43 s** including warm-up and health checks. The same acquired rates and anchor hash were used by all join policies. This exploratory amendment was made after the three-device physical results but before C4 scoring. An earlier C4 grid informed training-only join simulations, so this is low-probe admission of a newly available machine rather than a test of a wholly unseen hardware type. EC2 boot and model-service startup before the first health check are outside this acquisition timer.

## C3 leaves at 0.10 requests/s (plan `ee81de9d6235d8415939363e8d0a24b6690917fa9fa4a47c47a0df7e224aad78`)

| Method | Success | All p95 s | Before event p95 s | After event p95 s | First 100 after p95 s | Last 100 p95 s | After p99 s | After mean s | After SLO % | After throughput req/s | After dispatch p95 ms | Scored EC2 compute USD | C4 assignments | C4 first 100 assignments |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ect | 1000/1000 | 81.73 | 52.93 | 96.89 | 109.45 | 90.29 | 129.46 | 29.27 | 61.1 | 0.094 | 0.041 | 1.577 | NA | NA |
| fifo | 1000/1000 | 95.01 | 61.97 | 108.38 | 108.38 | 103.45 | 148.75 | 34.85 | 50.7 | 0.094 | 89784.379 | 1.575 | NA | NA |
| round-robin | 1000/1000 | 153.14 | 147.51 | 156.18 | 183.89 | 177.74 | 229.10 | 51.92 | 43.3 | 0.091 | 0.040 | 1.603 | NA | NA |
| goodserve-dispatch | 1000/1000 | 90.60 | 86.67 | 98.57 | 102.38 | 90.42 | 129.63 | 30.04 | 56.7 | 0.094 | 0.044 | 1.577 | NA | NA |
| tail-capability-prior | 1000/1000 | 68.51 | 47.94 | 86.32 | 83.41 | 76.88 | 120.57 | 25.05 | 64.1 | 0.094 | 0.067 | 1.575 | NA | NA |
| tail-capability-online | 1000/1000 | 80.43 | 51.52 | 101.00 | 74.15 | 62.18 | 126.21 | 28.17 | 60.3 | 0.094 | 0.066 | 1.574 | NA | NA |

### Reference-supported quality

| Method | QA EM % (n=330) | QA F1 % (n=330) | GSM8K % (n=139) | Boxed math % (n=11) | Multiple choice % (n=180) | Summary ROUGE-L F1 % (n=30) | Same text as ECT % |
|---|---|---|---|---|---|---|---|
| ect | 58.2 | 64.3 | 5.0 | 27.3 | 81.1 | 19.2 | 100.0 |
| fifo | 58.5 | 64.9 | 4.3 | 27.3 | 80.0 | 19.4 | 74.8 |
| round-robin | 58.8 | 64.6 | 4.3 | 27.3 | 81.1 | 19.3 | 77.3 |
| goodserve-dispatch | 57.6 | 64.0 | 5.0 | 27.3 | 80.6 | 19.7 | 81.6 |
| tail-capability-prior | 57.9 | 64.1 | 5.0 | 27.3 | 80.6 | 19.0 | 90.1 |
| tail-capability-online | 57.9 | 64.2 | 5.0 | 27.3 | 80.6 | 19.3 | 89.7 |

### Consecutive 100-request windows after withdrawal

End-to-end p95 in seconds. The last window has 99 requests; queues still reflect earlier assignments.

| Request IDs after event | ect | fifo | round-robin | goodserve-dispatch | tail-capability-prior | tail-capability-online |
|---|---:|---:|---:|---:|---:|---:|
| 501–600 | 109.45 | 108.38 | 183.89 | 102.38 | 83.41 | 74.15 |
| 601–700 | 89.65 | 90.79 | 114.36 | 103.82 | 108.09 | 112.23 |
| 701–800 | 100.97 | 133.75 | 136.23 | 95.17 | 74.24 | 104.77 |
| 801–900 | 59.48 | 56.44 | 94.13 | 64.53 | 65.12 | 64.52 |
| 901–999 | 90.36 | 104.23 | 183.85 | 90.43 | 92.76 | 68.05 |

#### Online decision versions in those windows

| Request IDs after event | Published versions used by decisions |
|---|---|
| 501–600 | 4: 1, 5: 99 |
| 601–700 | 5: 3, 6: 97 |
| 701–800 | 6: 9, 7: 91 |
| 801–900 | 7: 2, 8: 98 |
| 901–999 | 8: 3, 9: 96 |

### Device assignments after withdrawal

| Method | C1 after | C2 after | C3 after | C4 after |
|---|---:|---:|---:|---:|
| ect | 259 | 240 | 0 | 0 |
| fifo | 300 | 199 | 0 | 0 |
| round-robin | 250 | 249 | 0 | 0 |
| goodserve-dispatch | 168 | 331 | 0 | 0 |
| tail-capability-prior | 188 | 311 | 0 | 0 |
| tail-capability-online | 182 | 317 | 0 | 0 |

### Before-withdrawal p95 sensitivity versus ECT

| Method vs ECT | Observed p95 difference s | 50-request block interval s | Fraction lower |
|---|---:|---:|---:|
| fifo | +9.04 | [-3.23, +17.50] | 0.098 |
| round-robin | +94.57 | [+50.59, +133.33] | 0.000 |
| goodserve-dispatch | +33.74 | [+10.98, +42.87] | 0.000 |
| tail-capability-prior | -4.99 | [-12.73, -0.15] | 0.989 |
| tail-capability-online | -1.42 | [-11.72, +8.52] | 0.601 |

### After-withdrawal p95 sensitivity versus ECT

| Method vs ECT | Observed p95 difference s | 50-request block interval s | Fraction lower |
|---|---:|---:|---:|
| fifo | +11.48 | [-5.63, +35.94] | 0.075 |
| round-robin | +59.29 | [+36.71, +84.54] | 0.000 |
| goodserve-dispatch | +1.68 | [-9.40, +11.45] | 0.423 |
| tail-capability-prior | -10.57 | [-25.23, +11.95] | 0.755 |
| tail-capability-online | +4.11 | [-25.43, +21.25] | 0.385 |

### Background online update overhead

| Online method | Completed 100-request updates | Max fit wall ms | Total fit CPU ms | Versions used |
|---|---:|---:|---:|---|
| tail-capability-online | 9 | 0.450 | 3.883 | {'0': 102, '1': 101, '2': 99, '3': 98, '4': 102, '5': 102, '6': 106, '7': 93, '8': 101, '9': 96} |

Fit wall and CPU times exclude checkpoint JSON I/O; the router continues serving during the background update.

Anchor acquisition is separate from scored request latency. This trial does not model abrupt instance failure. The paired 50-request block intervals above describe variation within the recorded after-event trace. They do not replay queues or measure independent EC2 run-to-run variation, and are not causal confidence intervals. Successful-request latency excludes failed responses; success and SLO percentages count failures.
