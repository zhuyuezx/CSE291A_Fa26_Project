# Frozen CPU routing evaluation runbook

The active branch is `fengfei`. The full three-device plan, 400-request
prefix, 1,000-ID training model, and candidate weights live under
`models/phase2/fengfei-final-frozen-20261125/`. That directory is ignored by
Git but stays in the local project. Preserve it with the raw request records.

## Running stages

The router VM runs one stage at a time under `fleet.lock`. The current
`wait_then_remaining_main.sh` completed FIFO, Round Robin, exploratory
request-relative GoodServe, three recent-method adaptations on the first 400
requests, and the 12-parameter prior/online ablation after the 14-parameter
online run. `wait_then_leave_churn.sh` now runs six C3 graceful-withdrawal
policies. `wait_then_join_churn.sh` waits for those six results and for the
user-started C4 model service. It acquires one fresh C4 hardware probe before
six matched C4 join policies. Do not launch duplicate stages while a watcher
or replay is active.

The main source runner is `run_frozen_tail_eval_v2.sh` (byte-identical to
`run_frozen_tail_eval.sh` at the start of this evaluation). The join/leave
runner is `run_frozen_churn_eval.sh`. The C4 probe is collected once by
`collect_quick_cpu_anchor.py`, then its SHA-256 is checked across policies.
The frozen 0.18-request/s main and join plans place their last request at
about **92.5 minutes**; the 0.10-request/s leave plan places its last request
at about **2.77 hours**. A scored run cannot finish before its last arrival,
even if workers are idle. Policies run sequentially to preserve independent
queue states and avoid cross-policy contention.
The C4 admission change is explicitly exploratory because it was made after
the initial three-device physical results. C4 remains stopped until the
leave comparison finishes to avoid idle spend. The quick-anchor timer includes
warm-up and health checks after the service responds; record EC2 boot and
model-service startup separately if claiming a full short-lived-device
onboarding cost.

After all six C3-withdrawal runs complete, start only C4 from CloudShell:

```bash
aws ec2 start-instances --region us-west-2 --instance-ids i-0ba1f8ee9dcd074e1
```

The join watcher polls C4's private `172.31.51.214:8080/health`, collects one
quick hardware anchor when ready, then starts six matched join policies. C4
should stay stopped before that point to avoid idle instance cost. The router
session has no AWS account credentials, so starting or stopping EC2 requires
the school CloudShell role.

`monitor_frozen_progress.py --root models/phase2/fengfei-final-eval-20261125`
prints completed policies, the active request count, failures, and time since
the last append without exposing request text. It is read-only and can run on
the router while a replay holds the fleet lock.

## Local verification after copying completed remote results

Run `Phase2/sync_frozen_results.ps1 -Stage main-baselines` from the project
root, then repeat with `main-capability`, `main-learned`, `prefix-sota`,
`leave-c3-at501-rate10/baselines`, `leave-c3-at501-rate10/capability`,
`join-c4-at501/baselines`, and `join-c4-at501/capability` as those stages
finish. The script copies only completed policy directories plus available
manifests into local `models/phase2/fengfei-final-eval-20261125/`. It uses
the pinned host key and existing temporary SSH key copy without printing
private key material. Preserve the
`result.json`, `attempt-01/requests.json`, routing audit, and online
checkpoints. The report scripts reject mismatched request IDs, arrivals,
models, deployment settings, incomplete records, missing checkpoints, and
churn timing errors.

From the project root in the `exp` Python environment, run:

```powershell
python Phase2/frozen_eval_report.py `
  --full-plan models/phase2/fengfei-final-frozen-20261125/plan.json `
  --prefix-plan models/phase2/fengfei-final-frozen-20261125/prefix400-plan.json `
  --pool models/phase2/workloads-expanded/pool.jsonl `
  --main-baselines models/phase2/fengfei-final-eval-20261125/main-baselines `
  --main-capability models/phase2/fengfei-final-eval-20261125/main-capability `
  --main-learned models/phase2/fengfei-final-eval-20261125/main-learned `
  --prefix-sota models/phase2/fengfei-final-eval-20261125/prefix-sota `
  --out-json models/phase2/fengfei-final-eval-20261125/main-report.json `
  --out-markdown Phase2/FROZEN_MAIN_RESULTS.md

python Phase2/frozen_churn_report.py `
  --join-plan models/phase2/fengfei-final-frozen-20261125/plan.json `
  --leave-plan models/phase2/fengfei-final-frozen-20261125/leave1000-rate10-plan.json `
  --pool models/phase2/workloads-expanded/pool.jsonl `
  --join-baselines models/phase2/fengfei-final-eval-20261125/join-c4-at501/baselines `
  --join-capability models/phase2/fengfei-final-eval-20261125/join-c4-at501/capability `
  --leave-baselines models/phase2/fengfei-final-eval-20261125/leave-c3-at501-rate10/baselines `
  --leave-capability models/phase2/fengfei-final-eval-20261125/leave-c3-at501-rate10/capability `
  --fixed-baselines models/phase2/fengfei-final-eval-20261125/main-baselines `
  --fixed-capability models/phase2/fengfei-final-eval-20261125/main-capability `
  --out-json models/phase2/fengfei-final-eval-20261125/churn-report.json `
  --out-markdown Phase2/FROZEN_CHURN_RESULTS.md
```

The user-approved experiment cap is **$35**, not the full $200 account
allowance. The current role cannot read the AWS bill, so cost projections are
estimates; verify and stop idle instances through the school account.
After each local stage sync, update the scored-compute ledger with
`python Phase2/scored_compute_ledger.py --root models/phase2/fengfei-final-eval-20261125 --out models/phase2/fengfei-final-eval-20261125/scored-compute-ledger.json`.
This counts completed scored replay time only; it omits the prior collection,
warm-up, idle instance hours and other charges, so it cannot independently
enforce the $35 cap.
For context, the new 666-ID prior collection has 666 successful measurements
per CPU. Their recorded service-time sums are 2.81 h on C1, 4.77 h on C2,
and 2.25 h on C3; C2's first-to-last measurement span is 4.76 h. If all four
fixed-fleet instances were running throughout that span, their compute would
be about $2.69 at the rate below. This is an assumption-based estimate,
**not** an extra bill entry or a complete prior-learning cost: the earlier
334 training IDs, setup, gaps, and actual EC2 start/stop times are not
reconstructed from these request timestamps.

At the public `us-west-2` Linux on-demand rates checked on November 26,
the four running experiment machines C1 (`c7g.xlarge`, $0.145/h), C2
(`c7i.xlarge`, $0.1785/h), C3 (`c8g.xlarge`, $0.1595/h), and router
(`m7g.large`, $0.0816/h) total about **$0.565/h** in instance compute.
The stopped C4 (`m8i.large`) adds about **$0.106/h** while running.
[C7g](https://instances.usage.ai/aws/ec2/region/us-west-2) ·
[C7i](https://www.doit.com/compute/compute/aws/us-west-2/c7i.xlarge) ·
[C8g](https://instances.usage.ai/aws/ec2/c8g.xlarge/) ·
[M7g](https://cloudparity.io/pricing/aws/m7g.large?os=linux&price_model=ondemand&region=us-west-2) ·
[M8i](https://instancefinder.com/aws/i/m8i.large.html).
Both GoodServe CPU adaptations, all three 400-request recent-paper
adaptations, and all nine fixed-fleet full runs have completed. Three
0.10-rps C3-withdrawal runs have also completed. Three leave and six join runs
remain, requiring at least about **18 more scored wall-clock hours** at the
frozen arrival rates: roughly **$11 to $13** more instance compute, with C4 started
only for join. This estimate
excludes EBS, public IPv4, other instances, taxes, failed reruns, and the
optional secondary trial. It is not a billing guarantee; an unexpected
running instance or slower replay requires recalculating the remaining cap.

## Separate post hoc candidate, currently prepared but not running

The 80th-percentile service-prior candidate arose after partial first-test
results were visible. Its [secondary plan](../models/phase2/fengfei-secondary-holdout-20261125/plan.json)
and [candidate artifact](../models/phase2/fengfei-secondary-holdout-20261125/quantile-candidate.json)
are frozen and staged on the router; [the split audit](../models/phase2/fengfei-secondary-holdout-20261125/disjoint-verification.json)
confirms zero ID or exact-prompt overlap with the first test or measured
training pool. Only five unused chat prompts remain, so this is a different
math/QA/RAG-heavy mix. [The optional runner](run_secondary_quantile_eval.sh)
was **not launched** and must wait until the original main, leave and join
tables are complete and the remaining $35 budget is checked. It compares
original ECT/prior and quantile-adjusted ECT/prior on the same 1,000 new IDs.
Because only five unseen chat prompts remain in the existing pool, this
secondary trace has little power to validate the chat-tail mechanism suggested
by the first physical test. A result on this different mix cannot establish
the expected gain for the original chat-heavy tail; obtaining more independent
chat prompts would be necessary for that claim.
The [separate verifier](secondary_quantile_report.py) reports its metrics
without folding them into the preregistered primary claim.

An alternative secondary plan has now been prepared with **100 unseen chat
prompts** (98 from newly downloaded rows 6000 onward and 2 previously unused
prompts) of the public, non-toxic
[WildChat-1M dataset](https://huggingface.co/datasets/allenai/WildChat-1M).
Its dataset card lists an ODC-BY license and describes de-identification.
The [source builder](data/expand_chat_secondary.py) cached the API pages and
their SHA-256 hashes, recorded dataset repository revision
`7d6490e462285cf85d91eabea0f9a954fbddcd1f`, excluded toxic or redacted rows and normalized duplicates,
and left the primary pool unchanged. The
[chat-tail plan](../models/phase2/fengfei-secondary-chat-20261125/plan.json)
uses 1,000 requests with 100 chat, and its
[split audit](../models/phase2/fengfei-secondary-chat-20261125/disjoint-verification.json)
confirms no ID or exact-prompt overlap with the measured training IDs or
primary test. Chat input length has median 38.5 tokens in this secondary plan
versus 39.5 in the first plan, but the upper quartile differs (248.75 versus
120), so this is not an exactly distribution-matched repeat. Its q80 candidate has the same train-derived floors as the old
secondary candidate and was frozen before this new plan was run. **Neither
secondary plan has been physically run.** If the $35 cap permits one follow-up,
prefer the chat-tail plan: `run_secondary_quantile_eval.sh chat`. Its four
policies share this new trace, and
`secondary_quantile_report.py` verifies their completed records. This remains
a post hoc experiment and cannot change the original frozen comparison.
