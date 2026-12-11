# CSE 291A Fall 2026 Project: Adaptive Routing Across Heterogeneous Machines

Option 3. We route LLM requests across a fleet of unequal AWS machines (CPUs, fractional GPUs and
full GPUs) that all serve the same model, Qwen3.5-2B (Q4_K_M) on [llama.cpp](https://github.com/ggml-org/llama.cpp).

**Phase 2 (final): RO-S, Rollout with Sequencing.** A router that picks the device by simulating
sampled future arrivals and picks the queue position with a cost that protects requests that have
already waited. On real AWS fleets it lowers p95 latency by 9–18% against earliest-completion-time
routing and by 20–22% against a GoodServe adaptation.

- **Project page:** [RO-S Device Routing](https://claude.ai/artifact/3QJeGdPcaEaC45PpxNYQGn)
- **Final report:** [`Phase2/report/final_report.pdf`](Phase2/report/final_report.pdf)
- **Code, data, raw logs and how to reproduce every table:** [`Phase2/README.md`](Phase2/README.md)
- **Phase 1 report:** [`Phase1/report/phase1_report.pdf`](Phase1/report/phase1_report.pdf);
  results in [`Phase1/results/findings.md`](Phase1/results/findings.md) and [`Phase1/results/results.md`](Phase1/results/results.md)
- **Single-node measurements of the first fleet:** [`results/README.md`](results/README.md)
- **Related work:** [`reference/README.md`](reference/README.md)

## Repository

```
Phase1/      measurement study on one machine: report, harness, results (layout below)
Phase2/      RO-S: router, simulator, frozen data, raw logs of every run, final report
results/     per-node endpoint measurements and first router baselines (start of Phase 2)
reference/   related work and usable benchmarks
```

## Team

| Name | Email |
|---|---|
| Jason Zhu | jaz019@ucsd.edu |
| Fengfei Yu | fey006@ucsd.edu |
| Hanyu Li | hal209@ucsd.edu |
| Mengyao Ma | mem032@ucsd.edu |
| Zavier Zhao | zhz214@ucsd.edu |

## Phase 1 layout

```
reference/                 # related work and usable benchmarks
Phase1/
  req.txt                  # course requirements
  report/                  # Phase 1 report (.tex and .pdf)
  configs/                 # model architecture configs and device specs for cost estimation
  harness/                 # measurement code (see below)
  data/                    # GSM8K sample and generated chart images
  results/
    raw/                   # per-request JSONL logs and run metadata
    summary/               # CSV summaries
    figures/               # plots
    results.md             # summary tables and figures
  run_all.sh               # runs every experiment, then the analysis
```

## Running the Phase 1 experiments

Needs Python 3.10+ and a local [Ollama](https://ollama.com) server.

```bash
pip install -r Phase1/requirements.txt
ollama pull qwen3.5:0.8b    # and the other models listed in run_all.sh; missing ones are skipped
Phase1/run_all.sh
```

| Script (`Phase1/harness/`) | Experiment |
|---|---|
| `run_profile.py` | E1 prefill/decode/TTFT vs. prompt and output length, image requests; E4 cold-start load time |
| `run_load.py` | E2 open-loop load test (Poisson and bursty arrivals) |
| `run_quality.py` | E5 GSM8K accuracy per model, giving each problem's smallest correct model |
| `route_sim.py` | Offline evaluation of routing policies on the E5 data |
| `analyze.py` | Writes `results/summary/`, `results/figures/`, and `results/results.md` |
| `theory.py` | Config-only roofline estimates of prefill, decode, memory, and load time |
| `compare_theory.py` | Compares those estimates with the measurements; writes `results/theory.md` |
| `report_tables.py` | Writes the report's Appendix B tables (`report/tables/`) from `results/summary/` |

## Building the Phase 1 report

```bash
cd Phase1/report
latexmk -pdf phase1_report.tex
```

## Timeline

| Dates | Stage |
|---|---|
| Nov 3–8 | Environment setup |
| Nov 6–18 | Configuration testing and expectation setup |
| Nov 16–28 | Router development |
| Nov 25–Dec 10 | Experiments and analysis |

## License

[MIT](LICENSE)
