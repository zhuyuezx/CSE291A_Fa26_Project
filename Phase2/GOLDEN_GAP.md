# How far is routing from optimal? Golden-gap analysis

*November 26, 2026. Train-only simulation unless marked "physical". Golden
schedules are best-found hindsight assignments, so they are upper bounds on
the true optimum, not attainable online results.*

## Question

Is the estimated-completion-time (ECT) baseline already near-optimal for
whole-request routing on our three heterogeneous CPUs? If so, a new routing
algorithm has little to gain. If not, how large is the gap, what causes it,
and what information or decisions would close it?

## Method

For every trace we compute a ladder of results under the same action space
as the routers: assign each whole request to one worker, FIFO per worker, no
migration.

| Rung | Meaning |
| --- | --- |
| No-queue lower bound | Each request on its fastest worker with no contention. Not attainable. |
| Golden, unconstrained | Best assignment found by simulated annealing, knowing all future arrivals and true service times; minimizes p95. |
| **Golden, guarded** | As above, but SLO misses, mean, p99 and slowest-20 mean may not be worse than ECT's, so p95 cannot be bought by hurting other requests. **This is the reference optimum.** |
| Online with oracle information | The frozen 14-coefficient capability score given true service and/or true backlog. |
| Online, deployable | ECT, GoodServe adaptation, frozen capability prior. |

Simulation uses the 1,000 matched training IDs, four request-ID folds and
400-request traces at 0.14/0.18/0.23 requests/s, steady and bursty, giving
48 cells per seed pair. Scripts: [golden_gap.py](golden_gap.py),
[info_decomposition.py](info_decomposition.py),
[prediction_value.py](prediction_value.py),
[golden_analysis.py](golden_analysis.py); physical:
[golden_physical.py](golden_physical.py).

## 1. ECT is far from optimal

**Simulation, 48 fresh cells (seeds 907/919), median p95 change versus ECT:**

| Rung | vs ECT | Mean p95 | Share of the ECT→golden gap closed |
| --- | ---: | ---: | ---: |
| No-queue lower bound | −60.3% | 36.6 s | — |
| Golden, unconstrained | −23.7% | 95.1 s | — |
| **Golden, guarded** | **−21.3%** | 99.1 s | 100% |
| Capability score + perfect service and backlog | −13.3% | 107.5 s | 74% |
| **Capability prior (frozen protocol)** | **−1.4%** | 120.0 s | **13%** |
| ECT | 0 | 128.2 s | 0% |
| GoodServe adaptation | +2.7% | 130.8 s | −13% |

Doubling the search budget changed the guarded golden by only −0.3%, so it is
close to converged; the unconstrained search is less converged (−3.2%). On
the development seeds 811/823 the guarded golden is −22.2% and the prior
closes 31%.

**Physical frozen 1,000-request trace (post hoc, modeled service from ECT-run
output lengths):**

| Rung | p95 | vs modeled ECT |
| --- | ---: | ---: |
| No-queue lower bound | 35.75 s | −44% |
| **Golden, guarded** (40,000 iterations × 5 starts) | **47.10 s** | **−26.8%** |
| Golden, unconstrained | 47.52 s | −26.1% |
| ECT (modeled) | 64.31 s | 0 |
| Capability prior (modeled) | 65.38 s | +1.7% |
| GoodServe / FIFO (modeled) | 91.45 / 92.11 s | +42% / +43% |

The guarded schedule also keeps SLO misses (308 vs 310), mean (20.55 vs 20.70 s)
and p99 (96.67 s) no worse than ECT. An earlier search had reported 61.53 s
(−4.3%); its best schedule was the warm start itself, so that result came
from an unconverged search ([correction](TAIL_HEADROOM.md)). The longer search
was still improving at its last iterations, so the true optimum may be lower
still.

**Conclusion 1.** With the same information that hindsight has, there is
**at least 21–27%** p95 headroom below ECT without harming other metrics.
Routing research is therefore not pointless. The online methods we tried,
however, close little of this gap.

## 2. What the gap is made of

**Information decomposition** (seeds 907/919): the capability score is given
one oracle input at a time.

| Extra information | vs ECT | Gap closed |
| --- | ---: | ---: |
| None (frozen predictor) | −1.4% | 13% |
| True service of the *new* request | −2.9% | 14% |
| True remainder of each worker's *running* job | −5.8% | 36% |
| True service of *queued* jobs | −3.3% | 20% |
| True backlog (running + queued) | −9.5% | 52% |
| True service and backlog | −13.3% | 74% |

The remaining roughly 26% of the gap needs knowledge of **future arrivals**.
An online router cannot have that knowledge. Even a 20-request lookahead that
knew the future reached only −4.6% against the prior
([rollout_headroom.py](rollout_headroom.py)), because golden schedules are a
joint optimization over the whole trace.

**Accuracy needed.** Blending every service estimate toward the truth
(`actual^a · predicted^(1−a)`) maps prediction error to routing benefit:

| Mean absolute log-service error | p95 vs current prior (cells worse) | vs ECT |
| --- | ---: | ---: |
| 0.329 (current) | 0 | −1.4% |
| 0.247 (−25%) | −4.1% (10/48) | −5.1% |
| 0.165 (−50%) | −9.6% (4/48) | −12.1% |
| 0 | −11.4% (0/48) | −13.3% |

Decoding is greedy (temperature 0). On 470 of 1,000 training IDs all three
CPUs produced identical output lengths, and the median cross-device log
spread is 0.02. Output length is therefore almost a deterministic function
of the prompt, and in principle predictable.

**How golden decides differently** (development seeds): golden departs from
ECT's choice in **42%** of decisions, rising from 17.5% at light steady load to
51.5% at heavy bursty load. The most common moves send short requests from
fast workers to the slow-decoding C2 (C3→C2 and C1→C2, about 1,300 each), keeping
fast decoders free for long generations. Golden accepts a median of 11 s
(p90 45 s) of ECT-estimated extra completion time on the moved requests.
Many of these moves are probably irrelevant to the tail, so raw golden routes
are noisy imitation targets.

**Conclusion 2.** About 13 points of the gap are **information** about output
length (running, queued and new jobs). About 8 points are **planning** with
future knowledge. Reweighting the same features cannot recover either.

## 3. What we tried, against prespecified gates

Each candidate had a gate written before its result: at least 3% median p95
improvement against early ECT, GoodServe and the frozen prior; at most 12/48
regression cells; no major p99/mean/SLO loss.

| Candidate | Lever | vs frozen prior (cells worse) | Gate |
| --- | --- | ---: | --- |
| Bounded-commitment late binding ([gate](LATE_BINDING_GATE.md)) | decision timing | −2.0% (17) | fail |
| Risk features + stronger optimizer ([gate](TAIL_RISK_GATE.md)) | reweighting | 0.0% (23) | fail |
| Per-worker aging order ([gate](QUEUE_ORDER_GATE.md)) | queue order | 0.0% (17) | fail |
| Multi-objective aging, fresh seeds ([gate](MULTI_OBJECTIVE_GATE.md)) | mean/SLO at fixed tail | p95 −0.7%, mean −4.6%, SLO +4.6 pts | fail (narrowly) |
| Progress-aware backlog ([gate](PROGRESS_BACKLOG_GATE.md)) | observed token progress | −1.8% refit, −2.8% frozen weights | fail |

Two side findings matter for the evaluation design. Pure late binding (commit
only to idle workers) is 12–28% *worse* than early ECT on these CPUs: long
jobs land on whichever worker is idle, typically the slow decoder. And on
fresh seeds the frozen prior's simulated edge over ECT shrank to −1.4%
(17/48 worse), consistent with the physical −2.9% whose descriptive interval
crosses zero.

**Better length prediction.** Cheap text predictors improve log-service error
far less than the 25% needed (four-fold, 1,000 IDs):

| Predictor | log-output MAE | chat | log-service MAE |
| --- | ---: | ---: | ---: |
| Frozen ridge (class, prompt length, cap) | 0.500 | 0.675 | 0.380 |
| + TF-IDF words (earlier screen) | 0.484 | 0.663 | — |
| MiniLM embedding + base features, ridge | 0.502 | 0.665 | 0.367 (−3.4%) |
| MiniLM embedding + base features, LightGBM | 0.529 | 0.732 | 0.384 |
| Fine-tuned MiniLM, 1,000 EC2 labels | 0.532 | 0.655 | 0.374 (−1.6%) |
| **Fine-tuned MiniLM, + 452 local labels (1,452)** | **0.478** | **0.573** | **0.336 (−11.6%)** |

The 452 extra labels came from greedy generation with the identical model
file on a local llama.cpp build, for the remaining train-split prompts
([label_output_lengths.py](label_output_lengths.py)). On 40 EC2-measured IDs,
local and EC2-median lengths had a median log difference of 0 and a mean of
0.082. That is smaller than the EC2 workers' own spread (mean 0.155); 28/40
matched a worker exactly. Adding 45% more labels cut log-service error about
ten times as much as fine-tuning alone ([length_finetune_screen.py](length_finetune_screen.py)),
so data quantity is the binding factor.

Routing with these **out-of-fold** predictions in place of the ridge lengths
(seeds 907/919, trace-weighted service error) gave:

| Length predictor | log-service error | p95 vs current prior (cells worse) |
| --- | ---: | ---: |
| Frozen ridge | 0.329 | 0 |
| Fine-tuned, 1,000 labels | 0.336 | +0.3% (25) |
| Fine-tuned, 1,452 labels | 0.302 | −1.4% (23) |
| Synthetic −25% error | 0.247 | −4.1% (10) |

The real predictor falls on the synthetic accuracy-to-benefit curve. Clearing
the routing gate needs log-service error near 0.25. A rough extrapolation of
the data trend suggests 3,000–4,000 labels. However, the never-planned test-pool
prompts that could be re-designated for training (2,906 eligible) are mostly
knowledge, short RAG and math. Only 41 chat, 29 instruction and 49 code prompts
remain, yet those three classes carry about half of the prediction error.
Reaching the target would require new external prompts for those classes
(for example WildChat, IFEval, MBPP), deduplicated against every test plan.

## 4. Implications

1. **The baseline is not optimal**, but most of the gap is information the
   router does not have at dispatch: how long each generation will run.
   One-step scores that reweight existing estimates hit a ceiling a few
   points below ECT.
2. **The productive research direction is output-length prediction** strong
   enough to cut service-time error by at least a quarter. Streamed token
   progress of running jobs is a partial, already-available signal worth
   about 2–3%.
3. **Planning with future arrivals** accounts for about 8 points that no
   online router can fully reach. Arrival-forecasting or reservation ideas can
   target only its predictable part.
4. Any claim must be checked against ECT *and* a golden reference, on fresh
   traces. Small simulated gains have repeatedly shrunk on new draws.

## Limitations

Simulated traces reuse 1,000 measured training prompts and normalize output
length across workers. Golden schedules are best-found, not proven optimal,
and they assume the routers' action space (no migration, no reordering, no
concurrency). The physical golden is a post hoc reconstruction from one
trace's output lengths and train-measured rates. It was not used to select
any method, and it does not model how different routing could change
generated text or worker speed.
