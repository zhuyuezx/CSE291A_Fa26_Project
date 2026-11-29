# Fengfei CPU routing project: agent handoff

**Snapshot:** 2026-11-26 10:33 PST (`America/Los_Angeles`). This is an internal operational handoff. Recheck live AWS state before acting. The user's long-running research goal is currently **paused for this agent**, while already launched remote experiments and EC2 billing **continue**. The user explicitly said not to stop them for this handoff.

## 1. Purpose and research boundary

The professor's feedback is that **heterogeneity means different edge devices**, not merely different LLMs. This project runs the **same Qwen3.5-2B Q4_K_M GGUF** on heterogeneous AWS CPU instances, and routes each entire request to one device. It studies request shape, device prefill/decode capability, queueing, and changes in fleet membership. The router admits at most one of its own inferences per worker at a time. The primary metric is p95 from the **scheduled request arrival through the last output token**. Report p99, mean, TTFT, worker wait, dispatch and decision p95, 25-second SLO attainment, throughput, generated tokens, reference-supported quality, completion, and compute cost alongside it.

The user's standing research objective is to estimate p95 headroom with honest uncertainty, design a low-overhead ML decision rule different from prior systems, select it only on training/development data, freeze a disjoint test, then compare FIFO, Round Robin, ECT, GoodServe and three recent-paper CPU routing adaptations, plus prior and prior+online. Evaluate three fixed CPUs, C3 leaving, and C4 joining. Give an evidence-based best method, ablations, novelty boundary, and limitations. Do **not** treat a small observed win on one physical trace as a universal SOTA claim.

Start with [objective](OBJECTIVE.md), [method and proof](TAIL_DIRECT_METHOD.md), [novelty](NOVELTY.md), [literature review](../reference/device-routing-literature.md), [paper adaptation audit](SOTA_ADAPTATION_AUDIT.md), and [evaluation runbook](FROZEN_EVAL_RUNBOOK.md). The course [Option 3 description](https://docs.google.com/document/d/1WrtrdqP54ATGRPtq9TN3vkBFc1F8ESvkqWu9AAuvIkU/edit?tab=t.dn7vckxqh38n#heading=h.3osornfjdox) is the project anchor.

## 2. Current method and data

- **Offline prior:** 1,000 matched training IDs (334 earlier plus 666 new) measured on C1/C2/C3; none overlaps the frozen test. Verification is in `models/phase2/fengfei-prior-1000-20261125/verification.json`.
- **Primary learned router:** a 14-coefficient, device-ID-free score fitted against whole-trajectory p95 with p99, mean, and SLO guards. It uses request demand, estimated service, queue backlog, and two relative prefill/decode opportunity prices. It has a proved **queue monotonicity** property, not a p95 optimality guarantee. Its shared output-length prior and worker throughput measurements are separate from the 14 dispatch coefficients. ECT is a **baseline**, not a call inside this decision rule.
- **Online ablation:** after each completed 100-index window, a background thread updates only factual chosen-device timing and per-class output scales, then atomically publishes a snapshot. The score coefficients remain fixed, and dispatch does not wait for training. Nine updates occur over 1,000 requests. A 12-coefficient direct-score prior and online variant are frozen ablations.
- **Frozen main trace:** 1,000 unique requests, ten classes (short RAG 250, knowledge QA 180, math 150, chat 100, code 100, instruction 80, long RAG 40, multi-hop RAG 40, summary 30, tool 30), scheduled at 0.18 requests/s with bursts. The same IDs and arrivals are used within each comparison. Source workloads are under `Phase2/data/workloads/`; the frozen expanded pool is `models/phase2/workloads-expanded/pool.jsonl`.
- **Device changes:** C3 stops receiving **new** assignments from index 501 on a separate 0.10 requests/s plan; already admitted work drains. C4 becomes eligible from index 501 on the original 0.18 requests/s plan. The lower leave rate is necessary because C1+C2 overload at 0.18 in training-only capacity checks. Compare methods **within** a scenario; do not compare absolute leave and join latencies across different rates.
- **C4 admission:** a fresh single 128-input/32-output probe plus warm-up and health checks, shared by all join policies. The quick-probe protocol was chosen after initial three-device outcomes, so join is exploratory. Historical C4 measurements informed development simulations: do not call C4 a wholly unseen hardware type. The scored router does not receive the old C4 grid.

Frozen SHA-256: main plan `295d7fda887c44a9a706bbd89b1f731a51ad589f593adc4bd711fa3c39c8ca4d`; 400-prefix `c032f886dccb2db37b7a1f8823682fe32870cef73301c8ef996c8a60fc27298a`; leave plan `ee81de9d6235d8415939363e8d0a24b6690917fa9fa4a47c47a0df7e224aad78`. The immutable artifacts live in `models/phase2/fengfei-final-frozen-20261125/`. Do not refit them on the test outcomes.

## 3. Verified results so far

All nine fixed-fleet policies completed **1,000/1,000** physical requests with no failures. [Full metrics, quality and 100-request windows](FROZEN_MAIN_RESULTS.md) and `models/phase2/fengfei-final-eval-20261125/main-report.json` are authoritative.

| Three-CPU method | E2E p95 s | p99 s | Mean s | SLO <=25 s % | Dispatch p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| ECT | 66.95 | 112.44 | 21.01 | 68.7 | 0.041 |
| FIFO | 97.35 | 130.54 | 29.66 | 55.3 | 73,638.798 |
| Round Robin | 459.58 | 561.09 | 104.37 | 43.1 | 0.050 |
| GoodServe decode-order CPU adaptation | 91.33 | 110.52 | 28.69 | 57.7 | 0.049 |
| GoodServe request-relative adaptation, exploratory | 87.34 | 110.16 | 28.47 | 55.2 | 0.048 |
| **14-coefficient fixed prior** | **65.00** | **103.40** | **19.10** | **72.6** | **0.070** |
| 14-coefficient prior + online | 69.93 | 111.24 | 21.63 | 68.4 | 0.073 |
| 12-coefficient fixed prior, ablation | 65.70 | 96.06 | 19.96 | 69.9 | 0.065 |
| 12-coefficient prior + online, ablation | 64.90 | 108.43 | 20.80 | 69.6 | 0.062 |

FIFO dispatch includes its central **admission wait**; its router computation p95 is about 0.064 ms. The preselected fixed 14-coefficient prior is the provisional multi-metric choice: its p95 improves ECT by 2.9%, p99 and mean also improve, and SLO rises 3.9 percentage points. But descriptive paired 50-request block resampling of prior-minus-ECT p95 spans **[-12.24, +1.66] s**. This is not an independent-run confidence interval; superiority is not robustly established. Its online calibration regressed on the stationary main trace. The 12-coefficient online ablation has only a 0.10 s p95 edge over the fixed 14-coefficient prior and worse p99, mean and SLO. [Online failure diagnosis](ONLINE_POSTHOC_DIAGNOSTIC.md) traces one confound to output-length-dependent decode rates.

The three recent-paper **CPU routing adaptations**, not full-system reproductions, ran on the identical first 400 requests: ECT 77.21 s p95, fixed prior 77.40 s, Freshness-Aware 83.12 s, QUARTZ 90.30 s, Lodestar TTFT MLP 149.37 s. [Prefix table](FROZEN_PREFIX_RESULTS.md) and [scope audit](SOTA_ADAPTATION_AUDIT.md) state what each adaptation omits. GoodServe and Lodestar have substantially different original GPU serving assumptions; do not claim superiority over their published full systems.

The modeled full-trace **no-queue** p95 is 35.75 s under ECT-run output lengths; it ignores contention and is not attainable as a schedule. Modeled ECT is 64.31 s versus physical ECT 66.95 s. A future-aware, **best-found** assignment preserving modeled ECT's SLO misses, mean, p99 and slowest-20 mean reaches 61.53 s. This is neither a proven optimum nor an online achievable bound. [Assumptions and sensitivity](TAIL_HEADROOM.md).

For C3 withdrawal, ECT, FIFO and Round Robin are locally synced, each verified against 1,000 raw records and with no new C3 assignment after index 500. The **after-withdrawal** 499 requests give:

| Policy | Before p95 s | After p95 s | After p99 s | After SLO <=25 s % |
| --- | ---: | ---: | ---: | ---: |
| ECT | 52.93 | 96.89 | 129.46 | 61.1 |
| FIFO | 61.97 | 108.38 | 148.75 | 50.7 |
| Round Robin | 147.51 | 156.18 | 229.10 | 43.3 |

The before/after slices contain different requests and inherited queues, so the difference is not an isolated causal effect of C3 leaving. [Progress and quality notes](EVALUATION_STATUS.md). GoodServe and both learned policies remain pending. The final churn report will add matched after-event p95, 100-request windows, online decision versions, quality, routing overhead, and paired descriptive sensitivity.

## 4. Live AWS deployment and **do-not-stop** notice

At the snapshot time, the router's remote progress monitor reported:

```text
leave-c3-at501-rate10/baselines: ect, fifo, round-robin complete
leave-c3-at501-rate10/baselines/goodserve-dispatch: 651/1000, 0 failures
leave-c3-at501-rate10/capability: both pending
join-c4-at501: all six pending
```

The leave watcher, join watcher and current leave runner were live as PIDs `384204`, `385147` and `436693`; the benchmark child was `436698`. **PIDs are diagnostic snapshots and may change.** The remote watchers automatically run policies **sequentially** under `fleet.lock`: finish GoodServe, then fixed capability prior, then capability prior+online; the join watcher waits for all six successful leave results **and** C4's `/health`. Do not launch duplicate runners, kill these jobs, stop C1/C2/C3/router, or terminate EC2 merely because this handoff was requested. EC2 charges continue while instances run. The user's research goal was paused for this agent, but that did not pause the cloud jobs.

Known endpoints from the deployed runner and earlier EC2 snapshots (reverify instance state and any public IP in CloudShell):

| Role | EC2 ID | Type | Private IP | Note |
| --- | --- | --- | --- | --- |
| Router/load generator | `i-0728c8a21718030ae` | `m7g.large` | reverify | public IP currently `32.191.208.76` |
| C1 | `i-067f22e42d8005c0d` | `c7g.xlarge` | `172.31.61.18` | Arm CPU |
| C2 | `i-04327c26f6e3cac0e` | `c7i.xlarge` | `172.31.41.144` | Intel CPU, `us-west-2b` |
| C3 | `i-0f3382edfe0b5b9de` | `c8g.xlarge` | `172.31.55.63` | Arm CPU; gracefully withdrawn only in leave replays |
| C4 | `i-0ba1f8ee9dcd074e1` | `m8i.large` | `172.31.51.214` | joining CPU; `/health` was not reachable at this snapshot |

The router, C1 and C3 are in `us-west-2d`; C2 is in `us-west-2b`. The C4 state should be checked with AWS CLI rather than inferred solely from `/health`. The school CloudShell role has EC2 access but not a readable AWS bill and previously denied `ssm:GetParameter`; no new instance launch is needed.

**Budget:** the user authorized **$35 for this round** within an account allowance of $200. The local [scored-compute ledger](../models/phase2/fengfei-final-eval-20261125/scored-compute-ledger.json) contains 15 completed locally synced policies, **24.377 scored fleet-hours and approximately $13.76 of instance compute**. Roughly three leave and six join replays remain; the runbook projects another **$11–13 scored compute**, placing the scored series near **$25–27**. This is **not the AWS bill**: prior collection, boot, warm-up, idle periods, EBS, public IPv4 and other account activity are excluded. The role cannot verify the bill. Recheck the estimate before optional follow-up experiments. C4 should remain off until near the end of leave runs to limit idle charges, unless avoiding a longer unattended gap justifies starting it shortly before leave completes.

## 5. Commands for the next agent

Run these **locally in PowerShell** from the existing Windows project workspace. The `exp` Conda environment already exists; use its interpreter directly. The private key is **only referenced by path**. Do not open, print, copy into reports, or commit its contents.

```powershell
$project = 'C:\Users\28185\VSCodeProjects\CSE291A_Fa26_Project'
Set-Location -LiteralPath $project
$py = 'C:\Users\28185\anaconda3\envs\exp\python.exe'
$bundle = Join-Path $project 'models\phase2\fengfei-prior-1000-20261125'
$key = Join-Path $bundle '.private\router_key.pem'
$known = Join-Path $bundle 'known_hosts'
$sshOptions = @('-o','BatchMode=yes','-o','ConnectTimeout=8',
                '-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes',
                '-o',"UserKnownHostsFile=$known",'-i',$key)
$remoteRoot = '/home/ubuntu/fengfei-prior-1000-7b06b518'
& ssh @sshOptions 'ubuntu@32.191.208.76' "/opt/fleet/venv/bin/python $remoteRoot/Phase2/monitor_frozen_progress.py --root $remoteRoot/models/phase2/fengfei-final-eval-20261125"
```

The monitor outputs JSON with completed stages, live request counts, failures and errors without request text. Confirm live process handles as well; a timeout in observation is **not** evidence that a run ended:

```powershell
& ssh @sshOptions 'ubuntu@32.191.208.76' 'ps -p 384204,385147,436693 -o pid,etime,stat,comm; pgrep -af dispatch_benchmark.py; pgrep -af dispatch_tail_shape.py'
```

For a shell on the **router** (do not start another replay):

```powershell
& ssh @sshOptions 'ubuntu@32.191.208.76'
```

On the router, the Python environment is `/opt/fleet/venv/bin/python`, the bundle is `/home/ubuntu/fengfei-prior-1000-7b06b518`, the active replay output is under `models/phase2/fengfei-final-eval-20261125/`, and the C4 model health URL is `http://172.31.51.214:8080/health`. The active journal is `attempt-01/requests.progress.jsonl`; it contains responses and request text, so report only counts, policy, routes and errors when monitoring.

From the local project root, copy **only completed** policies (the script skips unfinished ones), then recalculate the cost ledger:

```powershell
& .\Phase2\sync_frozen_results.ps1 -Stage 'leave-c3-at501-rate10/baselines'
& .\Phase2\sync_frozen_results.ps1 -Stage 'leave-c3-at501-rate10/capability'
& .\Phase2\sync_frozen_results.ps1 -Stage 'join-c4-at501/baselines'
& .\Phase2\sync_frozen_results.ps1 -Stage 'join-c4-at501/capability'
& $py Phase2/scored_compute_ledger.py --root models/phase2/fengfei-final-eval-20261125 --out models/phase2/fengfei-final-eval-20261125/scored-compute-ledger.json
```

Use the user's **school AWS CloudShell** in `us-west-2` to confirm states. These commands are Bash for CloudShell, **not PowerShell**:

```bash
aws ec2 describe-instances --region us-west-2 \
  --instance-ids i-0728c8a21718030ae i-067f22e42d8005c0d \
    i-04327c26f6e3cac0e i-0f3382edfe0b5b9de i-0ba1f8ee9dcd074e1 \
  --query 'Reservations[].Instances[].[InstanceId,InstanceType,State.Name,Placement.AvailabilityZone,PrivateIpAddress,PublicIpAddress]' \
  --output table
```

After **all six leave policies** show 1,000/1,000 successful completions and the local results are checked, start **only C4** from CloudShell:

```bash
aws ec2 start-instances --region us-west-2 --instance-ids i-0ba1f8ee9dcd074e1
```

The join watcher then waits for `http://172.31.51.214:8080/health`, collects one new C4 anchor and automatically runs ECT, FIFO, Round Robin, GoodServe, fixed capability prior and capability online sequentially. **Starting the EC2 instance may not start its model server:** the worker setup script uses a transient `systemd-run` unit. If health remains unavailable after C4 is running, connect to C4 using its **fresh** public IP from `describe-instances`, inspect `sudo systemctl status cse291-fengfei-prior-llama.service` and the existing `~/cse291-prior-worker` installation, and use [worker setup](setup_prior_cpu_worker.sh) only after confirming the expected private IP and thread count. Do not bypass health checks or fabricate the fresh anchor.

Once all six leave and all six join policies are locally synced, generate the final churn report:

```powershell
& $py Phase2/frozen_churn_report.py --join-plan models/phase2/fengfei-final-frozen-20261125/plan.json --leave-plan models/phase2/fengfei-final-frozen-20261125/leave1000-rate10-plan.json --pool models/phase2/workloads-expanded/pool.jsonl --join-baselines models/phase2/fengfei-final-eval-20261125/join-c4-at501/baselines --join-capability models/phase2/fengfei-final-eval-20261125/join-c4-at501/capability --leave-baselines models/phase2/fengfei-final-eval-20261125/leave-c3-at501-rate10/baselines --leave-capability models/phase2/fengfei-final-eval-20261125/leave-c3-at501-rate10/capability --fixed-baselines models/phase2/fengfei-final-eval-20261125/main-baselines --fixed-capability models/phase2/fengfei-final-eval-20261125/main-capability --out-json models/phase2/fengfei-final-eval-20261125/churn-report.json --out-markdown Phase2/FROZEN_CHURN_RESULTS.md
```

The report verifier checks plan equality, model/deployment settings, raw record completeness, event boundary routes, C4 anchor hash, online checkpoints, quality and fixed-three comparison. Its source was extended locally to include **before-event p95**, after-event 100-request windows and actual online decision versions. Check the generated Markdown and JSON before drawing conclusions. The full three-device report is already complete; the exact regeneration command is in [the runbook](FROZEN_EVAL_RUNBOOK.md).

## 6. Remaining decisions and cautions

1. Finish six leave policies; sync and verify each completed raw run. Do not replace an observation timeout with a new benchmark. The current remote job is already scheduled and running.
2. Arrange C4 start and model health near the leave completion boundary. The user's AWS session, not the router VM, currently has EC2 control. If the user is unavailable and C4 remains stopped, the join watcher will wait while C1/C2/C3/router may still incur idle charges.
3. Finish six join policies, generate `FROZEN_CHURN_RESULTS.md`, update the ledger and [status](EVALUATION_STATUS.md), then interpret fixed three versus join only at the shared 0.18 requests/s plan. Inspect first 100 after change, later windows, C4 assignments, online version timing and quality.
4. Decide whether one **separate post hoc** 1,000-request q80 service-prior trial is affordable after the required tables. It is prepared in `models/phase2/fengfei-secondary-chat-20261125/` and [optional runner](run_secondary_quantile_eval.sh), but is **not running** and cannot be folded into the preregistered main claim. Check the $35 cap first.
5. State the final conclusion honestly. The fixed three-CPU prior beats ECT on several observed metrics but has no robust p95 superiority proof; online regressed there. A stronger novelty claim needs the full churn evidence and, if pursued, an independent follow-up. Quality scoring covers only 690/1,000 main requests and strict GSM8K final-answer accuracy is about 5%.

The working branch is **`fengfei`**, with many modified/untracked research files. `models/phase2/...` contains **Git-ignored raw results and frozen artifacts**; `.private/router_key.pem` is also ignored. A fresh Git clone will not contain them. Do not switch to `main`, run `git clean`/`reset`, or remove unrelated untracked `Microsoft/`, `pip/`, or `sites/` material. Preserve the current workspace and raw files. No experiment was stopped or AWS instance state changed to create this handoff.
