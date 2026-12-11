# RO-S: Rollout with Sequencing for Routing Requests on Heterogeneous LLM Serving Fleets

Code, frozen inputs and raw request logs for the Phase 2 report,
[`report/final_report.pdf`](report/final_report.pdf) (source: [`report/final_report.tex`](report/final_report.tex)).
CSE 291A, Fall 2026, Option 3: adaptive routing across heterogeneous machines.
Project page: [RO-S Device Routing](https://claude.ai/artifact/3QJeGdPcaEaC45PpxNYQGn).

A small LLM is often served by unequal devices (CPUs, fractional GPUs, full GPUs) that run the same
weights at very different speeds. RO-S is the router in front of such a fleet. It keeps one queue per
device and makes two decisions for every request:

1. **Which device (rollout).** It estimates the request's service time on each device from the
   serving model's own prompt embedding (a ridge length predictor) and each device's measured prefill
   and decode rates. Every device within 25% of the earliest completion time is a candidate. For each
   candidate it simulates 16 sampled futures of the next 20 arrivals, routed by earliest completion
   time (ECT), and keeps the device with the lowest summed squared latency.
2. **Which queue position (sequencing).** The request may move ahead of at most one waiting request,
   never the running one. The position minimizes a 4th-power cost of waiting, so a request that has
   already waited long is not overtaken.

The router decides in 79 ms at the median, almost all of it the embedding call; the plan itself takes
about 2 ms.

## Main results

Real AWS fleets, 1,000 requests per trace (two traces pooled on the GPU and mixed fleets). p95
end-to-end latency in seconds; † = RO-S's p95 is separably lower (95% paired block bootstrap).
Goodput is requests per second that finish within the 25 s SLO.

| Fleet | GoodServe | ECT | RO-S w/o insertion | **RO-S** | RO-S vs ECT | Goodput vs ECT |
|---|---|---|---|---|---|---|
| CPU (C1, C2, C3) | 88.0† | 77.8 | 74.7 | **70.6** | −9.3% | +7% |
| GPU (T4, L4A, L4B) | 90.7† | 88.1† | 82.9 | **72.4** | −17.8% | +22% |
| Mixed (T4, C2, C3) | 87.3† | 76.0 | 70.5 | **68.1** | −10.4% | +17% |

- Throughput, network traffic and answer quality do not change across policies.
- Against the simple baselines (one device alone, round robin, least outstanding), routing matters
  once the fast device is busy. While it is idle, sending every request to it is as good as any policy.
- When a device leaves mid-run (GPU fleet), RO-S has the lowest p95 of all methods (96.3 s against
  105.5 s for ECT, separable).
- Weak cases: RO-S does not lower p95 on six real devices, and is 4% worse than ECT when a CPU leaves
  the mixed fleet (the report traces this to length prediction on the slow CPU).

The full tables, including p50, p99, mean, SLO share and every run, are in the report.

## Setup

Python 3.10. Run everything from `Phase2/`.

```bash
pip install -r requirements.txt
python -m pytest tests            # 19 unit tests, under 1 s
```

`ros/live/client.py` and `ros/prep/make_plan.py` import two helpers from `../Phase1/harness`
(the prompt builder and the arrival generator), so keep the repository layout as is.

## Reproducing the report

Every number in the report is computed from files in this folder. The analysis commands read the raw
request logs in `results/physical/` and take seconds to minutes; the simulation scripts take a few
minutes each on a 16-core machine.

| Report | Command | Output |
|---|---|---|
| Table 3 (fixed fleets), Table 4 (churn), Tables 16–18 (all hardware runs) | `python -m ros.analysis.main_table` | `results/main-table.json` |
| Figures 2 and 3 | `python -m ros.analysis.figures` | `results/figures.json` |
| Section 5.1, fast device idle vs busy | `python -m ros.analysis.fast_device` | `results/fast-device.json` |
| Table 22 (answer quality) | `python -m ros.analysis.quality` | `results/quality.json` |
| Table 2, Table 6, Tables 14–15 (simple baselines, held-out mixes) | `scripts/simulation/run_baselines.sh results/simulation/course-baselines` | `results/simulation/course-baselines/` |
| Table 5 (ablation) | `scripts/simulation/run_study.sh results/simulation/ablation "1171 1181" "ect-embed ect-queue ro-e ro-g ro-s-unlimited ro-s ro-s-oracle"` | `results/simulation/ablation/` |
| Table 13 (simulation gate) | `scripts/simulation/run_study.sh results/simulation/gate "1129 1151" "ro-g ro-s"` | `results/simulation/gate/` |
| Table 20 (6, 8, 10 devices) | `scripts/simulation/run_stress.sh results/simulation/stress "1201 1213" "ect-embed ro-g ro-s"` | `results/simulation/stress/` |
| Table 21 (heavier load) | `scripts/simulation/run_load_stress.sh results/simulation/load-stress "1223 1231" "ect-embed ro-g ro-s"` | `results/simulation/load-stress/` |
| Appendix G (staged churn, six devices) | `scripts/simulation/run_staged_churn.sh results/simulation/staged-churn "1237 1249" "ect-embed ro-g ro-s"` | `results/simulation/staged-churn/` |

The report itself builds with the NeurIPS 2025 style file (`neurips_2025.sty`, not included):
`cd report && tectonic final_report.tex` or `latexmk -pdf final_report.tex`.

Simulation tables report the median over cells (4 folds × 2 seeds × loads × steady/bursty arrivals);
each JSON keeps every cell in `rows`.

### Physical runs

A physical run needs, on AWS:

- one `llama-server` per device (`scripts/setup/cpu_worker.sh`, `scripts/setup/gpu_worker.sh`: pinned
  llama.cpp build and model file);
- an embedding server on one GPU (the GPU setup script writes `~/fengfei-gpu-setup/embed-server.sh`);
- a speed probe per device (`python -m ros.live.anchor`);
- a plan and a bundle (`ros.prep.make_plan`, `ros.prep.make_bundle`). The ones used in the report are
  in `data/plans/` and `data/bundles/`.

Then, for example:

```bash
scripts/physical/fixed.sh gpu trace1 ect goodserve ro-g ro-s
scripts/physical/join.sh  gpu "L4B@500" ect goodserve ro-g ro-s
scripts/physical/leave.sh gpu "L4B@500" ect goodserve ro-g ro-s
scripts/physical/leave.sh six "L4B@300 C3@600" ect ro-s      # staged: two devices leave in turn
```

Each policy writes `results/physical/<fleet>/<scenario>/<policy>/`. A policy that already has a
`result.json` is skipped. The bundles pin the embedding server's address; a different host needs new
bundles. Fleet definitions are in `scripts/physical/fleets.sh`.

## Method ids

| Id | Report name |
|---|---|
| `ro-s` | RO-S |
| `ro-g` | RO-S w/o insertion (rollout only) |
| `ect` | ECT (earliest completion time) |
| `goodserve` | GoodServe adaptation |
| `round-robin`, `least-outstanding`, `always-<device>` | simple baselines |
| `ect-embed`, `ect-queue`, `ro-e`, `ro-s-unlimited`, `ro-s-oracle` | ablation variants (Table 5) |
| `fifo`, `tail-capability-prior`, `ep-capability`, `ep-ect` | earlier baselines in `results/main-table.json` |

## Layout

```
ros/                 the method and everything needed to run and evaluate it
  routers/           base.py (queues, HTTP proxy, ECT, round robin), baselines.py, rog.py, ros.py
  live/              dispatch.py (physical run), replay.py, client.py, anchor.py (device speed probe)
  sim/               engine.py (event replay), fleet.py (measured fleets), policies.py, run.py
  analysis/          runs.py (load logs), stats.py (paired block bootstrap), main_table.py, figures.py,
                     fast_device.py, quality.py
  prep/              make_plan.py, make_bundle.py, embed_prompts.py, length_fit.py, length_oof.py, true_lengths.py
scripts/             setup/ (devices), physical/ (fixed, join, leave), simulation/ (studies)
data/                frozen inputs and the request pool; see data/README.md
results/             physical/<fleet>/<scenario>/<method>/ (raw logs), simulation/, and the analysis JSON files
report/              final report (.tex and .pdf)
docs/                objective, ablation notes, novelty, experiment log
tests/               unit tests
deploy/, harness/, router/
                     fleet setup, single-node tests and the first router prototype from the start of
                     Phase 2 (see deploy/README.md, deploy/OPERATIONS.md, router/README.md)
archive/             superseded research code and notes, kept for the record
```

## Older run records

Physical runs recorded before the method ids were renamed keep the old id inside `result.json`
(`ro-seq` = `ro-s`, `ro-ect` = `ro-g`, `goodserve-dispatch` = `goodserve`); `ros.analysis.runs.load_run`
accepts both. The CPU-fleet baseline runs were made by an earlier version of the dispatcher with the same
routing rules, so their `experiment.json` has a different schema. `results/physical/cpu-fleet/fixed-trace2/`
holds runs we declared invalid (see its `INVALID.md`); no table uses them.

## License

MIT, see [`../LICENSE`](../LICENSE). The request pool is built from public datasets under their own
licenses (listed in `data/README.md`).
