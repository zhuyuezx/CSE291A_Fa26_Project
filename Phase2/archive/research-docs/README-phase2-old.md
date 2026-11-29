# Same-model device-routing pilot

Profile one model on each CPU endpoint, then replay the same requests against five routing policies. Inference uses the native llama.cpp streaming completion API. The router keeps a FIFO queue per single-slot endpoint and accounts for each queued request in its estimated completion time.

[Research objective and resource envelope](OBJECTIVE.md) · [Literature review](../reference/device-routing-literature.md)

[First paired tests on the team's existing EC2 fleet](EXISTING_EC2_PILOT.md)

## Local smoke test

Use the `exp` Python environment with the dependencies in [Phase 1](../Phase1/requirements.txt). The Windows smoke test used llama.cpp [b12611](https://github.com/ggml-org/llama.cpp/releases/tag/b12611) and the [Qwen3.5-0.8B Q4_K_M GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q4_K_M.gguf), SHA-256 `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`. Keep the binaries, model, and local traces under the ignored `models/` directory.

Start the servers from the repo root in two PowerShell terminals. The thread settings simulate endpoints with different speeds on the same host.

```powershell
.\models\phase2\llama-b12611\llama-server.exe -m models/phase2/Qwen3.5-0.8B-Q4_K_M.gguf -t 4 -tb 4 -ngl 0 -c 2048 -np 1 --host 127.0.0.1 --port 18081
```

```powershell
.\models\phase2\llama-b12611\llama-server.exe -m models/phase2/Qwen3.5-0.8B-Q4_K_M.gguf -t 1 -tb 1 -ngl 0 -c 2048 -np 1 --host 127.0.0.1 --port 18082
```

In another terminal, collect isolated request timings and then start the router.

```powershell
conda activate exp
python Phase2/pilot.py profile --endpoint cpu4=http://127.0.0.1:18081 --endpoint cpu1=http://127.0.0.1:18082 --out models/phase2/pilot-results/profiles.json
python Phase2/router.py --profile models/phase2/pilot-results/profiles.json --policy ect --port 18090
```

Run the replay from a separate terminal using the same Python environment.

```powershell
python Phase2/pilot.py load --url http://127.0.0.1:18090 --pattern bursty --rate 3 --n 12 --seed 3 --out models/phase2/pilot-results/ect-bursty.json
```

Repeat with `--pattern poisson` and a separate output file. Restart the router with `--policy cpu4`, `cpu1`, `round-robin`, `fifo`, or `least-outstanding` for the baselines. Keep the replay arguments and seed matched across policies. The profile contains prefill and decode timings by request type. Replay JSON contains per-request endpoint, queue wait, first-token and end-to-end latency, error status, and aggregate throughput and p95 latency.

## First AWS session

The Ubuntu 24.04 permission preflight passed in `us-west-2a`. [CloudShell result](data/aws-pilot-preflight.txt)

Upload the current `pilot-kit.tar.gz` to the standard CloudShell environment. To launch the paid pilot, run:

```bash
cd ~
tar -xzf pilot-kit.tar.gz Phase2/aws_pilot.sh
bash Phase2/aws_pilot.sh "$PWD/pilot-kit.tar.gz"
```

The launcher needs a default subnet in `us-west-2a` and permission to create and remove its EC2 key pair and security groups. It checks the final launch options with dry runs before starting the three instances. The CloudShell IPv4 address can reach the router over SSH. The router reaches workers and their inference and telemetry ports over private addresses. The pilot downloads a pinned model and runtime, measures matched hardware behavior, then runs the audited sparse, dense, and dense-repeat comparisons. It collects logs and JSON traces into `results.tar.gz` in the run directory printed by the launcher.

The launcher terminates instances tagged for its own run after collection. Each instance has a second shutdown path scheduled by cloud-init for 90 minutes after boot. Check the termination log and the pilot's tagged resources if cleanup reports an error. Once the launcher finishes, use CloudShell **Actions → Download file** with the exact archive path it prints. A 60–90 minute session is estimated at about $0.38–$0.57. [EC2 launch options](https://docs.aws.amazon.com/cli/latest/reference/ec2/run-instances.html) · [CloudShell file transfer](https://docs.aws.amazon.com/cloudshell/latest/userguide/getting-started.html#download-file)

### Manual setup and measurements

Use the two CPU endpoints (`c7g.xlarge` and `c7i.xlarge`) and the router host (`c7g.medium`) in one availability zone. Install the same Linux release and llama.cpp revision on both endpoints, verify that the model checksum matches, and use the same context, slot count, and CPU thread settings. Use private endpoint IPs in the profile and run the router and replay client on the router host. Set the endpoints' inference port to accept connections from the router host's security group.

Profile the endpoints separately before routing. Compare the best idle endpoint with the other endpoint under contention using the same trace for all policies. Use the Windows smoke test to verify the measurement pipeline. Use the EC2 results to compare hardware, and repeat the AWS runs before making claims about tail latency. Export the profiles and raw replay JSON before stopping the instances.

For the first session, budget 60–90 minutes across all three instances. Start with the text workloads and one model. Check that both endpoints pass warm-up and that the router can reach them before starting the load comparisons.

In AWS CloudShell, run [the read-only preflight](aws_preflight.sh) with `bash aws_preflight.sh us-west-2 us-west-2a pilot`. The fleet argument can also be `three` or `four`. The preflight reports the applied quota, running instance shapes, availability, and dry-run launch status. Each successful dry run checks permissions for that individual request. The quota is shared across the Region, and actual capacity is confirmed at launch.

From a committed `fengfei` checkout, build a small file to upload and extract on the experiment hosts. It includes the Phase 1 workload code and checked-in text fixture used by the pilot. The endpoint launcher fetches and verifies the model and Linux archive on each worker.

```bash
git archive --format=tar.gz --output=models/phase2/pilot-kit.tar.gz HEAD Phase2 Phase1/harness Phase1/requirements.txt Phase1/data/gsm8k_test_n100_seed0.jsonl reference/device-routing-literature.md
```

After copying the archive to the selected host, extract it with `tar -xzf pilot-kit.tar.gz`. On the Ubuntu router, create and activate the measurement environment before running commands in the following sections:

```bash
sudo apt-get update
sudo apt-get install -y python3-venv
python3 -m venv .measure
source .measure/bin/activate
python -m pip install -r Phase1/requirements.txt
```

The preflight defaults to Canonical Ubuntu 24.04 Server. Inspection of the pinned Linux release archives found a glibc 2.38 marker in the Arm bundle. Amazon Linux 2023 ships glibc 2.34. To use Amazon Linux 2023, pass `al2023` as the fourth preflight argument and build the same llama.cpp source revision on both endpoints. For either image, check `llama-server --version` and the model checksum before profiling. [Canonical AMI parameters](https://documentation.ubuntu.com/aws/aws-how-to/instances/build-cloudformation-templates/) · [AL2023 toolchain](https://docs.aws.amazon.com/linux/al2023/ug/glibc-gcc-and-binutils.html)

On each Ubuntu worker, use [the endpoint launcher](start_endpoint.sh) to fetch the pinned archive for its architecture, verify the archive and model hashes, and serve the model in one CPU-only slot. The release archives need the host's OpenMP and OpenSSL libraries. With outbound internet access and the Phase 2 files copied to the instance, run the following in a worker shell. Replace `WORKER_PRIVATE_IP` with that worker's private IP. Use the same flags on both instances.

```bash
sudo apt-get update
sudo apt-get install -y curl libgomp1 libssl3t64 python3-venv
python3 -m venv .measure
.measure/bin/python -m pip install requests psutil
mkdir -p results
bash Phase2/start_endpoint.sh WORKER_PRIVATE_IP 8081 4 >results/llama.log 2>&1 &
worker_pid=$!
.measure/bin/python Phase2/probe.py serve --host WORKER_PRIVATE_IP --port 8082 --pid "$worker_pid"
```

Allow probe port `8082` from the router security group for the measurement window. From the router host, use the `transfer` and `memory` modes to sample payload overhead and worker RSS. A transfer measurement includes client setup, HTTP round-trip time, body reception, and a fixed-size acknowledgment. RSS is sampled from the inference process. Run the memory sampler once with the model loaded and idle and again while replaying requests.

```bash
python Phase2/probe.py transfer --url http://WORKER_PRIVATE_IP:8082 --out results/arm-transfer.json
python Phase2/probe.py memory --url http://WORKER_PRIVATE_IP:8082 --reps 20 --interval 0.5 --out results/arm-memory.json
```

From the router host, capture a matched warm matrix in addition to the three-class router profile:

```bash
python Phase2/pilot.py grid --endpoint arm=http://ARM_PRIVATE_IP:8081 \
  --endpoint x86=http://X86_PRIVATE_IP:8081 --input-grid 128 512 1024 \
  --output-grid 24 128 --reps 3 --seed 13 --out results/arm-x86-grid.json
```

The grid repeats the same randomized order at each endpoint and records the actual token counts. Set the context limit high enough for the longest prompt plus its output budget. Use the three-class `profile` command to create a router configuration, then run synchronized idle and loaded pairs against the two workers directly:

```bash
python Phase2/pilot.py profile --endpoint arm=http://ARM_PRIVATE_IP:8081 --endpoint x86=http://X86_PRIVATE_IP:8081 --out results/profile.json
python Phase2/crossover.py --profile results/profile.json --background arm --workload short decode --fractions 0 0.7 --reps 2 --out results/crossover.json
```

Select the background worker after inspecting the idle profile. The harness waits for the background request's first token, then releases the matched foreground requests at scheduled offsets. The logs include start skew, the observed winner, the realized token lengths, and the background completion time. The remaining-time proxy uses a completion observed afterward and serves as a retrospective diagnostic. Compare the workloads both at idle and in the achieved range of backlog. A result near a tie needs repeated pairs.

## Paired live baseline replays

Start with a profile that contains repeated successful measurements of each workload on each endpoint. Before selecting replay rates, use a separate development seed to measure how quickly each idle endpoint serves the intended mix with one request outstanding at a time. The same requests run on every endpoint, and the output records each observation and checks that the realized token lengths match.

```bash
python Phase2/capacity.py --profile results/profile.json --mix 4 3 3 \
  --reps 2 --seed 31 --out results/dev-capacity.json
```

Use `sum_isolated_serial_rps` to set the initial scale for low and high offered loads, for example at 50% and 85% of that sum. This reference measures direct service under the selected mix. Verify that the replay actually exercises both lightly loaded and queued states using the realized arrival rate and measured queue delays. Depending on which endpoint receives which workload, the fleet can reach a different rate when it runs together. Run the capacity check separately for a held-out mix if the goal is to match relative load across mixes. Use the same absolute offered rate if the goal is to isolate the effect of changing the mix.

Run a comparison on the router host:

```bash
python Phase2/live_pilot.py --profile results/profile.json \
  --out-dir results/dev-live --patterns poisson bursty --rate MEASURED_RPS --match-trace-rate \
  --n 16 --reps 2 --seed 13 --deadline DEADLINE_SECONDS --mix 4 3 3
```

Choose `MEASURED_RPS` after measuring capacity. With `--match-trace-rate`, the driver rescales the sampled interarrival gaps to give both finite traces the same mean rate. The scale preserves relative gaps within each trace. Short draws from the bursty distribution can otherwise have a realized mean far from the nominal rate. Select the deadline before comparing policies, then keep it fixed across the pair. The driver starts a fresh router for every replay and runs the same schedule and request bodies for each policy in randomized order. The policies are ECT with one profiling observation per cell, ECT with all observations per cell, round robin, global FIFO, least outstanding, and each fixed endpoint. The calibration comparison deliberately varies the amount of information. It tests whether there is a gap for a future equal-budget method to close.

Run another comparison with a new output directory and seed and a held-out mixture such as `--mix 2 5 3`. The three weights are short, prefill-heavy, and decode-heavy. For the calibration check, pass `--policies ect-sparse ect-dense ect-dense-control` to include a repeated run of dense ECT with the same trace and profile in the randomized order. `paired_dense_control` records variation in p95, deadline attainment, and route assignments when the profile stays fixed. Compare that variation with `paired_calibration` across repeated blocks. If the control also changes assignments, quantify that variability before attributing route changes to the profile. Increase the number of requests and repeats for tail estimates used in the final analysis. With 16 requests, the nearest-rank p95 is the sample maximum.

Each `summary.json` gives the run order, calibration device-seconds, tail latencies, throughput, deadline attainment, failures, realized interarrival rate and coefficient of variation, workload counts, and the names of per-request trace files. The driver verifies paired request identities and reports their differences. Requests that fail remain in the results. If a router cannot drain its queues, the driver preserves the trace and stops the suite to avoid overlapping the next run.

Deadline attainment is measured from scheduled arrival and counts every failed or late request against the denominator. The traces include local release lag and the time spent making the route decision, including the queue-state lock. The byte counters cover HTTP request bodies and SSE line payloads through the terminal event. The transfer probe measures separate application-layer round trips.

Use `--audit-routing` for diagnostic runs. Each replay saves the actual reservation order, queued workload classes, and elapsed service of each active head at the time of the decision. The driver recomputes the actual scores from that state, checks them against the live router, and evaluates both profiles on that same state. `profile_disagreements_at_observed_states` counts choices sensitive to the calibration table. The paired summary reports whether the same requests were reserved in the same order. These are diagnostic comparisons under estimated service. Use unaudited runs for router-overhead measurements because capturing the queue adds work inside the decision lock.

## Offline calibration checks

The research claim and closest-work comparison are in [NOVELTY.md](NOVELTY.md).

Use the same captured arrival trace and independent queue trajectories for each replay. The simulator uses a held-out measured service sample for every request. Its one-step oracle can see the realized times in its own queue and serves as a diagnostic reference. The checked-in inputs contain the 18 single-request measurements and the 12-request bursty schedule from the Windows pilot. These commands can reproduce the replay without running llama.cpp or provisioning AWS.

```powershell
python -m unittest discover -s Phase2 -p test_simulate.py
python Phase2/simulate.py --profile Phase2/data/laptop-profile-snapshot.json --trace Phase2/data/pilot-bursty-trace.json --out models/phase2/pilot-results/sim-two.json
python Phase2/simulate.py --profile Phase2/data/laptop-profile-snapshot.json --trace Phase2/data/pilot-bursty-trace.json --replica cpu4-replica=cpu4 --replica cpu1-replica=cpu1 --out models/phase2/pilot-results/sim-four.json
python Phase2/calibration_sweep.py --profile Phase2/data/laptop-profile-snapshot.json --out models/phase2/pilot-results/sim-calibration-sensitivity.json
```

The four-endpoint case duplicates measured service distributions and labels the synthetic replicas in its output. Use the simulator to test mechanisms and then compare it with independent AWS replays before drawing hardware or deployment conclusions.

### Probe acquisition replay

The archived EC2 timing grid is reduced to matched token counts and elapsed times. To reproduce the one-update comparison without running EC2 or llama.cpp, run this from the repository root:

```powershell
python Phase2/acquisition.py --grid Phase2/data/ec2-pilot-grid-snapshot.json --out models/phase2/pilot-results/acquisition-ec2.json
```

The output records each paired trace, its selected probes and costs, scores, metrics, and assignments. The two prompt repetitions rotate through the calibration and evaluation folds. The evaluation traces use a separate random stream from the traces used to score probes. See the setup and results in [NOVELTY.md](NOVELTY.md#first-replay-using-the-ec2-measurements).

## Batch learning on existing instances

This runner reproduces the service-time calibration and probe-selection prototype. The [direct continual-learning experiment](#direct-continual-learning) learns the dispatch decision from end-to-end outcomes.

Use the dedicated router to run [online_experiment.py](online_experiment.py) against the workers' existing private llama.cpp HTTP endpoints. The runner uses Python 3.10 or newer and `numpy`, `requests`, `psutil`, and `matplotlib`. It needs the Phase 1 prompt fixture as well as the Python modules. Pack the committed files from the repository root and copy the archive to the router when it is idle.

```powershell
git archive --format=tar.gz --output=models/phase2/online-experiment.tar.gz fengfei Phase2 Phase1/harness Phase1/data/gsm8k_test_n100_seed0.jsonl
```

Extract into a fresh experiment directory on the router. Reuse its measurement environment if the imports are already available. Otherwise create a local virtual environment and install `numpy requests psutil matplotlib` in it. Verify the workers serve the same GGUF by comparing the SHA-256 digests recorded for their deployments. Record the llama.cpp build, serving settings, and instance type for each worker. Shape labels refer to target input lengths and exact output budgets. The runner records the tokenizer's actual counts.

From the router, set the four private HTTP origins to the worker endpoints that actually serve llama.cpp. Every `--endpoint` is explicit. `check` sends only `GET /health` and reports any missing backend before the inference run.

```bash
endpoints=(
  --endpoint "arm=$ARM_WORKER_URL"
  --endpoint "x86=$X86_WORKER_URL"
  --endpoint "g4dn=$G4DN_WORKER_URL"
  --endpoint "g6f=$G6F_WORKER_URL"
)
python Phase2/online_experiment.py check "${endpoints[@]}"
```

For a short protocol check after the workers are free, use four requests per epoch and compare the lead baselines with the learning method and its ablations. These short traces check the pipeline. Use the measured capacity and longer, repeated traces for performance comparisons.

```bash
python Phase2/online_experiment.py run "${endpoints[@]}" \
  --out-dir results/batch-smoke --inputs 128 256 512 --outputs 24 \
  --rate 0.2 --deadline 20 --n 4 --epochs 2 --probe-slot 25 --balanced-mix \
  --policies round-robin fifo ect passive fixed-state queue-rollout
```

The run warms each endpoint and measures both anchor input lengths at each output length. The default prior fits a separate linear regression of service time on input and output token lengths per device. It saves measured anchor medians and predicts the remaining cells. An invalid regression prediction falls back to log-linear interpolation for that cell. Use `--prior-model log-linear` to reproduce the prior used by the first two-CPU runs. Policy order is shuffled per repeat and each policy starts from the same table.

The primary baselines are `round-robin`, `fifo`, and `ect`. Round Robin assigns incoming requests cyclically. Global FIFO has a single queue and dispatches the oldest request to the first available worker. Fixed ECT uses the original prior and the live remaining work at each worker throughout the experiment. `prior` is the legacy label for fixed ECT.

The full method is `queue-rollout`, which combines the linear prior with online batch learning. The router uses a fixed table during each open-loop epoch. Once the queues drain, the learner updates service-time estimates with the median of the prior and recent completions per device and shape. Probe selection uses the completed epoch's observed arrival times and a sampled service model. All active policies can run one probe at that boundary under the same allowance. The next epoch gets the updated snapshot. `passive` measures the effect of batch learning with passive completion data. `fixed-state` applies the same prior, learner, cadence, and probe budget as `queue-rollout`, scoring only the current dispatches on frozen queue states. Use `uniform` and `uncertainty` for additional acquisition baselines.

An experiment owns its router process and uses quiescent intervals for probes. Treat this as a controlled experiment on idle workers. Probe admission uses the estimated duration plus a margin. A valid probe records its actual wall time. If the backend returns a failure or the completed probe exceeds its allowance, the driver keeps the logs, marks the run aborted, and sends no later epochs. A client-side timeout alone cannot guarantee the worker stopped computing.

Use a fresh `--out-dir` for each run. `summary.json` contains the progress, expenses in device-seconds, paired scores, and abort reason. Other files record the common calibration, snapshots, reservation order, and per-request timings. The first epoch shares the exact same snapshot across policies and serves as a repeatability check. Use the later epochs for the post-update comparison. `prior-control` adds an unchanged-policy repeat to measure live replay variability. The driver uses fresh request bodies per epoch and checks matched planned workloads and token counts across policies.

Use `--balanced-mix` with at least as many requests per epoch as shapes to cover each input/output combination in every batch. This ensures the post-update comparison includes the input-length band eligible for probing.

## Direct continual learning

Use [continual_routing.py](continual_routing.py) to compare Round Robin, global FIFO, fixed ECT, a frozen Bayesian model, and the same Bayesian model with continual updates. The prior is trained on a separate Round Robin trace with the same workers. Choose a prior offered rate that produces queueing and check `backlogged_samples` in `bayes-prior.json` for both devices. The features capture target input/output lengths, outstanding requests, queued token lengths, and the elapsed time of an active job. The label is the measured time from router admission through the successful terminal response. The model predicts this time directly for each candidate. The router selects the smallest model score.

The evaluation stream is continuous. Each decision uses the most recent published snapshot. A successful completion contributes its dispatch-time features, selected worker, and actual elapsed time. After every 1,000 eligible completions, the background learner updates the Gaussian linear posterior and publishes a new version. The update retains the previous observations through their sufficient statistics. The old snapshot remains available while training runs. The final incomplete batch stays pending for the run report. Reusing the same offline prior for `bayes-frozen` and `bayes-online` isolates the effect of learning from live completions.

```bash
python Phase2/continual_routing.py "${endpoints[@]}" \
  --out-dir results/direct-continual --prior-n 96 --prior-rate "$PRIOR_RPS" \
  --n 3000 --rate "$TEST_RPS" --deadline 25 --batch-size 1000 \
  --policies round-robin fifo ect bayes-frozen bayes-online
```

The report records how many requests saw each version, the number consumed by completed updates, and the pending count. Compare the full traces and later segments using each request's recorded version or its planned arrival. The HTTP replay runner keeps request data for paired analysis and is sized for laboratory runs. The learner maintains small sufficient statistics per worker across updates.

## Baselines on the team's request pool

[The workload pool](data/workloads/stats.md) and [mix definitions](data/workloads/mixes.json) come from team `main` at `d974d5db3bff06febf37fe71878beab2f68d7e9b`. The pool has 3,105 rows and 11 classes. It includes the chat messages, token budgets, precomputed prompt lengths, and, for scored classes, references. [workload_baselines.py](workload_baselines.py) draws distinct held-out `test` rows. It forwards their original messages through `/v1/chat/completions`, keeps EOS enabled, and reports unavailable classes. Multiturn rows contain separate user turns and require session replay. The current runner covers the ten classes with complete single-request chat messages. RAG rows already include context text.

Run under the existing fleet lock on the router. Round Robin, global FIFO, and fixed ECT share the exact same scheduled arrivals and payloads, with one active request per CPU. Fixed ECT uses the team's per-device fitted cost profiles. It uses the pool's known prompt length, a 15-token chat template allowance, and half the requested output budget as the expected output length. These estimates stay fixed across the run. The runner logs each request's queue time, first token and completion time, output length, and finish reason. The reference fields stay out of the payload and the baseline measures latency and reliability.

```bash
fleet-run fengfei-workloads /opt/fleet/venv/bin/python Phase2/workload_baselines.py \
  --endpoint "C1=$CPU_ARM_URL" --endpoint "C2=$CPU_X86_URL" \
  --out-dir results/workload-baselines --mix dev-balanced \
  --classes chat code math knowledge rag_short rag_multihop --cover-classes \
  --n 6 --rate 0.35 --deadline 25 --generation-cap 48 --seed 21
```

Use `--generation-cap` for short protocol checks. Omitting that option preserves each pool row's output budget. The run saves the selected IDs and effective budgets in `trace-plan.json`, per-policy request records, and paired metrics in `summary.json`.

Use `--policies round-robin fifo` to compare those two policies. The runner reports the mean, median, p95, and p99 of successful end-to-end latencies, measured from scheduled arrival. It also records time to first token, router queue wait, request release lag, and average time per output token after the first token. Throughput counts successful requests per elapsed second, including the final drain. Goodput counts only requests completed within the configured deadline. The deadline fraction uses all planned requests as its denominator. Breakdowns by task class and assigned worker include failures, token lengths, and finish reasons.

Configure `--client-read-timeout` separately from `--deadline`. A request may finish after the deadline and contribute its latency while contributing zero deadline goodput. The read timeout limits how long the client waits for response data and can censor heavily queued requests.

Use `--plan-only` to save the exact sample and schedule without contacting the workers. The expanded single-turn benchmark has 5,451 requests per policy. At 0.35 requests/s, the planned arrival spans for two sequential policies total about 8 hours and 39 minutes, plus queue drain. The runner also writes a progress journal in request order during long runs. The 102 multiturn sessions require a separate session replay.

### Resume from a fixed prefix

Save the full trace once. Replay its first 1,000 IDs using `--trace-plan`, then increase `--n` with the same plan and output directory. The runner admits progress in paired blocks, which begin with empty queues under both policies. The 100-request default makes the first 1,000 requests ten blocks. A stopped block's raw progress stays on disk and the next attempt replays that block under both policies. Completed blocks are recovered from their summaries and counted once. This protocol measures repeated matched blocks with queue resets between blocks.

```bash
fleet-run fengfei-baselines /opt/fleet/venv/bin/python Phase2/workload_baselines.py \
  --endpoint "C1=$CPU_ARM_URL" --endpoint "C2=$CPU_X86_URL" \
  --data models/phase2/workloads-expanded --trace-plan models/phase2/full-rr-fifo-plan/trace-plan.json \
  --out-dir results/rr-fifo-prefix --n 1000 --block-size 100 --rate 0.35 \
  --deadline 25 --client-read-timeout 600 --seed 43 --policies round-robin fifo
```

The example uses the previous burst stress-test arrival rate. To use a different offered rate, generate the full plan for that rate before starting a new experiment. Use the same policy order seed, deadline, client timeout, and endpoint configuration when extending a run. The consolidated `summary.json` computes quantiles from all accepted per-request latencies and computes throughput and goodput using the sum of the replay durations for each policy. Each block stores the trace, request records, and routing audit. Request records include task class, worker, planned and observed timings, token counts, status, and finish reason. Optional prefill and decode timings are stored when llama.cpp supplies them.

## Expanded evaluation and update cadence

The expanded pool keeps all 1,552 original `train` rows and all 1,553 original `test` rows. The supplement adds 4,000 held-out single-turn items: 1,000 from SVAMP, 1,500 from BoolQ validation, and 750 each from ARC-Easy and ARC-Challenge test. The original multiturn rows remain in the pool. The runner can replay 5,451 of the 5,553 test rows as single requests. The manifest records source URLs, file hashes, and each source's contribution. [SVAMP](https://github.com/arkilpatel/SVAMP) · [BoolQ](https://huggingface.co/datasets/google/boolq) · [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc)

Rebuild the local pool from the saved source files with `tokenizers` and `pyarrow` installed. Add `--download` to fetch missing source files with verified hashes.

```powershell
python Phase2/data/expand_workloads.py --sources models/phase2/workload-expansion-sources --out-dir models/phase2/workloads-expanded
```

`continual_routing.py --data` learns the Bayesian prior from `train` prompts and times the disjoint `test` prompts before incorporating their observed completions. `--batch-sizes` compares multiple online learners, each initialized from an independent copy of the same offline posterior. All policies receive the same planned arrivals and original messages. To run both cadences on the entire eligible test stream, use:

```bash
fleet-run fengfei-update-cadence /opt/fleet/venv/bin/python Phase2/continual_routing.py \
  --endpoint "C1=$CPU_ARM_URL" --endpoint "C2=$CPU_X86_URL" \
  --data models/phase2/workloads-expanded --out-dir results/update-cadence \
  --prior-n 96 --n 5451 --prior-rate "$PRIOR_RPS" --rate "$TEST_RPS" --deadline 25 \
  --batch-sizes 100 1000 --policies round-robin fifo ect bayes-frozen bayes-online
```

At 5,451 eligible completions, a batch of 100 yields 54 updates and leaves 51 completions pending. A batch of 1,000 yields five updates and leaves 451 pending. The run logs the actual published versions, training counts, and paired outcomes. The supplement adds coverage in three classes. To isolate the effect of cadence from the change in class mix, compare the two batch sizes within the same test trace.
