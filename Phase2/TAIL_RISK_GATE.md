# Risk-aware direct score: prespecified training-only gate

**Recorded:** 2026-11-26, about 15:00 PST, before any code for this candidate
was run. The user's rule is that no new physical replication runs until a
candidate passes this gate. If no candidate passes, there is no new physical
run.

## Hypothesis

The frozen 14-coefficient score uses **point** service estimates. Long chat
generations dominate the tail, and their output length is highly uncertain.
A queued job predicted at 60 s that may take 5–120 s carries more tail risk
than a predictable 60-s job. The candidate adds two device-neutral risk
features to the early-binding capability score:

- `sigma_ij`: the request's own service-time uncertainty on worker `j`,
  defined as the training-fold standard deviation of its class's output length
  divided by worker `j`'s decode rate;
- `r_j`: worker `j`'s backlog uncertainty,
  `sqrt(sum of sigma^2 over its unfinished committed jobs)`.

The `r_j` coefficient is constrained to be **nonnegative**. Since `r_j` can only
grow when a job is added, the queue monotonicity proposition still holds. The
`sigma_ij` coefficient is constrained to be nonnegative as well. The class
standard deviations come from training-fold IDs only.

The original fit used a 120-candidate random search, and one coefficient sat
at its lower bound (`w1 = 0.05`). The candidate therefore also uses a simple
bounded evolution strategy (population 16, 40 generations, about 640
evaluations) and four training seeds instead of two.

## Configurations (both refitted in every outer fold)

- **Primary candidate R:** 16 coefficients (14 capability + 2 risk), evolution
  strategy, four training seeds.
- **Ablation O:** the 14 capability coefficients with the same optimizer and
  seeds. This separates the effect of better optimization from the effect of
  the risk features.
- **Reference `cap_tauinf`:** the frozen protocol's 120-candidate random
  search on two training seeds. This is the "existing frozen prior" in the
  gate.

The gate is applied **only to R**, which is fixed in advance, so no
post-result choice among configurations is involved. O is reported as an
ablation either way.

## Protocol

Same as `LATE_BINDING_GATE.md`: four request-ID folds of the 1,000 matched
training IDs; inner fitting on 300-request traces from the other three folds,
with the service prior and class standard deviations excluding the held
fold; evaluation on the held fold's 12 traces of 400 requests (seeds 811/823 ×
rates 0.14/0.18/0.23 × steady/bursty), 48 cells. The evaluation traces are
identical to those of the late-binding screen. No frozen final-test ID or
outcome is read.

## Gate (R must meet every item)

1. Median paired p95 change **≤ −3%** against each of: early ECT, the GoodServe
   adaptation, and `cap_tauinf`.
2. **At most 12 of 48** cells with a p95 regression against each of those three.
3. At the 0.18 requests/s bursty target, the eight-cell mean p99 and mean
   latency are each **no more than 3% above** `cap_tauinf`, and the SLO
   attainment is **no more than 2 percentage points below** it.

Passing qualifies R for a churn simulation, then freezing and a fresh
physical replication on the never-run secondary chat plan, next to ECT and
the frozen prior. It is not physical evidence and cannot change the frozen
main comparison.

## Outcome (recorded 2026-11-26, about 15:20 PST): **gate not passed**

Result file: `models/phase2/fengfei-prior-1000-20261125/tail-risk-crossfold-train-only.json`.

| Held-out, 48 cells | vs early ECT | vs GoodServe | vs `cap_tauinf` |
| --- | ---: | ---: | ---: |
| **R** (16 coefficients, ES, 4 seeds) | −6.84% (10 worse) | −16.07% (5) | **−0.00% (23 worse)** |
| O (14 coefficients, ES, 4 seeds) | −5.16% (12) | −15.31% (3) | +0.31% (27) |
| `cap_tauinf` (frozen protocol) | −5.32% (13) | −14.01% (4) | 0 |

R fails items 1 and 2 against `cap_tauinf`. At the 0.18 bursty target, R's p99
was ×0.984, mean ×0.974 and SLO +1.8 points against `cap_tauinf` (item 3 passes),
but the primary p95 is unchanged. Inner training loss fell from 0.94–1.03
(`cap_tauinf`) to 0.91–0.93 (R), and all four folds learned clearly nonzero risk
weights (sigma 0.51–0.95, backlog risk 0.86–1.21). Those in-sample reductions did
**not** transfer to held-out traces, and the stronger optimizer alone (O) also
gave nothing. Together with the late-binding result, this indicates that
held-out p95 for one-step, device-neutral linear scores is near saturation at
roughly −5% to −7% against early ECT in this simulator. Further reweighting of
the same information is unlikely to clear a 3% margin.
