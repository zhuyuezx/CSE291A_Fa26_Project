# RO-S: rollout routing with queue insertion for heterogeneous LLM fleets

RO-S routes whole requests across a fleet of devices that all serve the same model (Qwen3.5-2B
Q4_K_M on llama.cpp) but at different speeds: CPUs, GPUs, or a mix, with devices joining and
leaving. The router keeps one queue per device and makes two decisions per request.

1. **Predict.** It estimates the request's output length from the serving model's own prompt
   embedding (ridge model), then its service time on each device from that device's measured
   prefill and decode speed.
2. **Choose a device (RO-G).** Devices whose estimated completion time is within 25% of the best
   are candidates. For each candidate it simulates 16 sampled futures of the next 20 requests
   (routed by ECT) and picks the device with the lowest mean sum of squared completion times.
3. **Choose a queue position.** The request may be placed ahead of at most one waiting request,
   never ahead of the running one. The position minimizes a 4th-power cost of completion and of the
   delay it adds to the request it overtakes, so requests that have already waited long are not
   overtaken.

Planning takes about 2 ms per request. On real hardware, decision time (mostly the embedding call)
is under 1% of end-to-end latency.

## Results

p95 end-to-end latency on real EC2 fleets (1,000 requests each; `results/main-table.json`).
Change is RO-S relative to the method; * = better by the paired 50-request block bootstrap.

| Setting | RO-S p95 (s) | vs ECT | vs RO-G | vs GoodServe |
|---|---|---|---|---|
| CPU fleet (C1, C2, C3), fixed | 70.6 | −9.3% | −5.5% | −19.7% * |
| GPU fleet (T4, L4A, L4B), fixed, 2 traces pooled | 72.4 | −17.8% * | −12.7% | −20.2% * |
| GPU fleet, L4B joins at request 500 | 79.5 | −0.8% | −6.4% * | −10.5% * |
| GPU fleet, L4B leaves at request 500 | 96.3 | −8.8% * | −22.2% * | −22.2% * |
| Mixed fleet (T4, C2, C3), fixed | 56.0 | +1.1% | −8.0% | −7.7% |

No method is separably better than RO-S on p95 in any setting. The full table, with p50, p99,
mean, SLO fraction and decision time for all nine methods, is printed by
`python -m ros.analysis.main_table`. Simulation results (13 fleet x scenario settings, fresh seeds)
are in `results/simulation/gate/`; the component ablation is in `results/simulation/ablation/` and
`docs/ablation.md`.

A second hardware run of the CPU fleet (trace 1) and the mixed fleet (trace 2), made on 2026-12-09,
is in `results/replication/` (`python -m ros.analysis.replication`). RO-S reproduces on the CPU
fleet; ECT's p95 varies by about 10% between runs there; on the mixed fleet RO-S did not reproduce
in a run with one setup deviation. Details in `results/replication/README.md`.

## Layout

```
ros/                  the method and everything needed to run and evaluate it
  routers/            base.py (queues, HTTP proxy, ECT/FIFO/round robin), baselines.py (GoodServe, prior, EP), rog.py, ros.py
  live/               dispatch.py (physical run), replay.py, client.py, anchor.py (device speed probe)
  sim/                engine.py (event replay), fleet.py (measured fleets, traces), policies.py, run.py
  analysis/           runs.py (load run logs), stats.py (paired block bootstrap), main_table.py
  prep/               make_plan.py, make_bundle.py, embed_prompts.py, length_oof.py, length_fit.py
  common.py, workload.py, lengths.py, devices.py
scripts/
  setup/              cpu_worker.sh, gpu_worker.sh (pinned llama.cpp build and model; GPU script adds the embedding server)
  physical/           fixed.sh, join.sh, leave.sh (+ fleets.sh: fleet definitions)
  simulation/         run_study.sh
data/                 frozen inputs; see data/README.md
results/
  physical/<fleet>/<scenario>/<method>/   experiment.json, result.json, attempt-NN/ (raw request log)
  simulation/{gate,ablation,stress,load-stress}/   one JSON per fleet setting (stress: 6-10 devices; load-stress: heavier load)
  replication/          second hardware run of two settings (2026-12-09), with its checks
  main-table.json
docs/ablation.md      what each RO-S component contributes (simulation)
tests/
```

Method ids: `ro-s` (RO-S), `ro-g` (RO-G), `ect`, `goodserve`, `fifo`, `round-robin`,
`tail-capability-prior` ("Frozen prior"), `ep-capability` (EP), `ep-ect` (EPI: ECT on embedding lengths).

## Running

Run everything from `Phase2/` (Python 3.10+, numpy, scikit-learn, requests). `ros/` imports two
helpers from `../Phase1/harness`.

```bash
python -m pytest tests                       # unit tests
python -m ros.analysis.main_table            # rebuild results/main-table.json from the raw logs

# simulation: RO-S gate and the ablation (about 3 minutes in total)
scripts/simulation/run_study.sh results/simulation/gate "1129 1151" "ro-g ro-s"
scripts/simulation/run_study.sh results/simulation/ablation "1171 1181" \
    "ect-embed ect-queue ro-e ro-g ro-s-unlimited ro-s ro-s-oracle"
# larger fleets: 6, 8 and 10 devices built from the measured ones (about 1 minute)
scripts/simulation/run_stress.sh results/simulation/stress "1201 1213" "ect-embed ro-g ro-s"
# heavier load: 1.3-2.2x the main study's target load, 3- and 10-device fixed fleets
scripts/simulation/run_load_stress.sh results/simulation/load-stress "1223 1231" "ect-embed ro-g ro-s"
```

A physical run needs one llama-server per device (`scripts/setup/`), an embedding server on one
GPU (the GPU setup script writes `~/fengfei-gpu-setup/embed-server.sh`; start it with nohup), an anchor file per device (`python -m ros.live.anchor`),
and a plan and bundle (`ros.prep.make_plan`, `ros.prep.make_bundle`). Then, for example:

```bash
scripts/physical/fixed.sh gpu trace1 ect goodserve ro-g ro-s
scripts/physical/join.sh  gpu "L4B@500" ect goodserve ro-g ro-s
scripts/physical/leave.sh gpu "L4B@500" ect goodserve ro-g ro-s
scripts/physical/leave.sh six "L4B@300 C3@600" ect ro-s      # staged: two devices leave in turn
```

Each policy writes `results/physical/gpu-fleet/<scenario>/<policy>/`; a policy that already has a
`result.json` is skipped. The bundles pin the embedding server (`template_url`, `embed_url`, the
T4G host 172.31.12.153); a different host needs new bundles (`ros.prep.make_bundle`).
`ro-g`, `ro-s`, `ep-capability` and `ep-ect` call it for every request.

## Older run records

Physical runs recorded before the method ids were renamed keep the old id inside `result.json`
(`ro-seq` = `ro-s`, `ro-ect` = `ro-g`, `goodserve-dispatch` = `goodserve`);
`ros.analysis.runs.load_run` accepts both. The CPU-fleet baseline runs (ECT, GoodServe, prior, EP,
EPI) were made by an earlier version of the dispatcher with the same routing rules and device
profiles, so their `experiment.json` has a different schema. `docs/ablation.md` also uses the
earlier script and policy names (`rox2_dev.py` = `ros.sim.run`).
