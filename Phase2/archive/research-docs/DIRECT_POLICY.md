# Direct learned routing: current research direction

> This direct, per-request ML scorer failed the development p95 gate. The earlier empirical scorer also showed why request-path overhead matters, although the direct ML scorer's **full live overhead was not measured**. The subsequent [compiled-threshold prototype](COMPILED_ROUTING.md) keeps learning offline and evaluates a much cheaper admission decision. Neither is a verified final method yet.

The empirical mean and worst-quarter policies in the November 24 comparison are **historical baselines**, not the proposed final algorithm. Both compute a hand-written score from sampled completion times. A learned service-time predictor followed by minimum ECT is also a separate comparator. The new question is whether a small model can learn the *consequence of a placement* for the current and subsequent requests on a fixed fleet running the same LLM.

## Proposed decision

For request $x_t$, observable fleet state $s_t$, and candidate device $i$, define a training-only counterfactual label

$$Q_i(s_t,x_t)=\mathbb{E}\left[\frac{1}{H}\sum_{k=t}^{t+H-1}\left(R_k+4(R_k-25)_+\right)\mid A_t=i,\;\pi_0\text{ routes later requests}\right],\quad H=8.$$

$R_k$ is arrival-to-completion time in seconds. The 25-second hinge matches the pre-existing SLO; the coefficient and horizon are development choices, not theoretical optima. Generate all action labels from *matched measured training requests* in a discrete-event replay. Give the continuation policy the same information for every initial action. Center labels across actions within each state so the model learns *relative placement value*. At deployment, a shared, device-ID-free model scores each device using prompt length, output cap, hardware throughput, queue work and queue age; choose the lowest score. It does not run a future rollout or calculate an empirical mean/worst-quarter score on the request path. [Prototype](dispatch_policy_learning.py)

The proposed online stage would use the frozen prior while a background learner aggregates **chosen-device** observations in batches. When the following $H-1$ requests finish, their realized latency provides a delayed factual target for that chosen action. The unchosen actions are unobserved. A bandit update therefore needs logged assignment probabilities and limited exploration around uncertain decisions, or it must restrict updates to a separately identifiable service component. The current prototype implements **offline development only**; claiming a valid online policy without handling this partial feedback would be incorrect. Snapshot publication can be atomic so inference waits for no training, but learning still consumes CPU and its cost must be reported.

## Why this is a research hypothesis, not an established novelty claim

| Related work | Already established | Candidate difference to verify |
| --- | --- | --- |
| [Lodestar](https://arxiv.org/html/2606.00946#S4.SS1) | A shared model scores request-instance reward using negative observed TTFT; it updates asynchronously, including after 1,000 new samples. Shared weights, online batches and device addition alone are **not novel** here. | Train on action-dependent *future end-to-end/SLO consequences* of whole-request placement, then handle delayed factual feedback. |
| [GoodServe](https://arxiv.org/html/2605.16867#S3) | Coordinates heterogeneous GPU placements for goodput with SLO-aware demand and resource estimates, runtime rectification, and a cheap routing rule. | Evaluate a learned action value on one-slot heterogeneous CPUs with the same model and no in-flight migration. |
| [Calibrate, Then Route](https://arxiv.org/html/2609.16206#S3) | Uses a calibrated marginal-cost score, including backlog and SLO tightness, for disaggregated GPU routing; reports that gain can vanish in narrow pools. | Learn downstream queue effects rather than set the marginal-cost formula. This distinction must yield an ablation and a measured benefit to count as a contribution. |
| [ACHQ, AISTATS 2024](https://proceedings.mlr.press/v238/jali24a/jali24a.pdf) | Learns structured queue routing for heterogeneous servers using a low-dimensional soft-threshold policy. | Make request shape and CPU prefill/decode differences part of the action value, and evaluate full LLM response latency. |

These papers prevent a claim that “ML routing,” “batch online learning,” or “heterogeneous devices” is by itself new. A defensible contribution would require a controlled comparison showing that the learned downstream action value helps beyond a learned immediate-latency reward, ECT, and the paper adaptations, with acceptable dispatch overhead.

## Evidence and current gate

The previous physical 400-request result had ECT end-to-end p95 36.84 s and service-only p95 36.15 s *on its selected assignments*. GoodServe was 36.29 s and the empirical mean 36.48 s. The small gap between ECT's total and selected-device service p95 suggests that queue reduction alone has limited room on that trace; a larger gain would require matching slow-tail requests to faster devices. It is not a global lower bound because assignments can change. ECT's router decision p95 was 36.1 microseconds, compared with 132.9 microseconds for empirical mean. [Measured comparison](../models/phase2/fengfei-dispatch-400-20261124-matched/comparison.md)

On four held-out folds of the 334 **original-pool training IDs**, the direct-action linear model regressed p95 relative to ECT by a median 74.77%. A shallow boosted-tree regressor with two rounds of its own-state data aggregation regressed by 8.17%; a classification ranker regressed by 7.34%. A deliberately non-deployable oracle that read future service outcomes improved by 9.63%. The oracle only diagnoses available headroom; it is **not** a baseline for live routing. These replays reused each measured training request on three workers, did not run new AWS requests, and are not a physical result. [Development rows](../models/phase2/fengfei-action-learning-20261124/development.json)

The development distribution is materially different from the frozen 400-request evaluation: the 334 measured training IDs contain **no BoolQ**, while 286 of 400 evaluation IDs are BoolQ. The expanded workload file added BoolQ only to its test split. This matters for overall quality/SLO generalization. It does **not** by itself explain the p95 failure: the 20 slowest ECT requests on the physical trace were all long-output `chat` requests, a class represented in the measured training data. The present direct model still fails its development gate and is **not qualified for deployment or a novelty/performance claim**. Training on the old 400 evaluation outcomes and reporting on that same trace would leak test information.

## Next experiment gate

1. Freeze a new disjoint evaluation trace and mark the previous 400 as historical. Sample additional *development* requests from the expanded workload, especially QA/BoolQ-like prompts, and measure them on each CPU under identical generation settings. Account for AWS device-hours before collection.
2. Refit the direct model using cross-fitted service estimates and policy-induced queue states. Compare linear, compact tree, and a small exported MLP **only on development folds**. If none beats ECT in development p95 without regressing SLO or failures, retain ECT/GoodServe as the supported deployment choices.
3. If a candidate passes, freeze its parameters, measure end-to-end and decision p95 on the new physical trace, and compare to FIFO, Round Robin, fixed ECT, GoodServe, Lodestar, Freshness-Aware, and a learned immediate-reward ablation. Then test batched online updates with factual-only feedback. Track exploration cost, update CPU time, snapshot versions and delivery of delayed labels.

The old empirical methods remain in the archived comparison for reproducibility. They are no longer presented as the intended main learned method.
