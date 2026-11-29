# Data

Frozen inputs. Nothing here is edited after a run uses it: plans and bundles pin each other's
SHA-256, and the dispatcher refuses to run if a hash differs.

| Path | What it is | Made by |
|---|---|---|
| `workloads/train-pool/` | Training request pool (prompts, class, prompt tokens, output cap). Source of every simulated request and of the RO pool. | `archive/old-data/expand_workloads.py` |
| `workloads/cpu-test-chat/` | Held-out pool for the CPU-fleet physical runs. | `archive/old-data/expand_chat_secondary.py` |
| `workloads/gpu-test-holdout/` | Held-out pool for the GPU and mixed physical runs; no prompt overlaps any training prompt. | `archive/old-data/build_gpu_holdout.py` |
| `measurements/cpu-400/` | First batch of training requests (334 matched) run on C1, C2, C3: true per-device service times. | `archive/research-code/dispatch_benchmark.py` |
| `measurements/cpu-666/` | 666 more training requests on C1–C3 (`plan.json` + per-worker journals); with cpu-400, 1,000 requests. | `archive/research-code/collect_prior_1000.py` |
| `measurements/gpu/{T4,L4A,L4B}.jsonl` | The same 1,000 training requests run on each GPU. | `archive/research-code/collect_device_prior.py` |
| `length-predictor/predictor.json` | Ridge length predictor used by the live router. | `ros.prep.length_fit` |
| `length-predictor/oof-predictions.json` | Out-of-fold predictions (log1p tokens) for the training requests; used by the simulator. | `ros.prep.length_oof` |
| `length-predictor/dataset.json` | Training labels (measured output lengths) for the predictor; also gives the class length lists in each bundle. | `archive/research-code/length_dataset_export.py` |
| `length-predictor/prompts.jsonl` | Prompts embedded for training (input of `ros.prep.embed_prompts`). | — |
| `baseline-models/` | Frozen weights of the "Frozen prior" and EP baselines (fitted on the CPU fleet). | `archive/research-code/fit_sota_1000.py`, `fit_tail_capability_1000.py` |
| `anchors/*.json` | Per-device speed grid (prefill/decode tokens/s, health RTT). `cpu-C1-C2.json` holds C1 and C2, `cpu-C3-C4.json` holds C3 (and C4, unused). | `ros.live.anchor` (seed 43 for the CPU files, 0 for the GPUs) |
| `plans/*.json` | 1,000-request evaluation traces: request ids, arrival times, pool hash. | see below |
| `bundles/*.json` | Per-plan routing bundle: predictor, class length lists, embedding endpoints, pinned hashes. | `ros.prep.make_bundle` |
| `ro-pool.json` | RO pool: 1,000 training requests with out-of-fold predicted lengths and class-mix weights; RO-G/RO-S sample futures from it. | one-off script (no file): the training ids of `measurements/gpu/T4.jsonl`, lengths from `oof-predictions.json`, weights = class quota / class frequency |

## Plans

| Plan | Fleet | Rate (req/s) | Arrival seed | Made by |
|---|---|---|---|---|
| `cpu-chat.json` | CPU (C1, C2, C3) | 0.18 | 2601126 | `archive/research-code/freeze_secondary_holdout.py` |
| `gpu-trace1.json` | GPU (T4, L4A, L4B); also join/leave | 0.5557 | 2611271 | `ros.prep.make_plan` |
| `gpu-trace2.json` | GPU, second trace (same prompts, new arrivals) | 0.5557 | 2611281 | `ros.prep.make_plan` |
| `mixed-trace1.json` | Mixed (T4, C2, C3) | 0.5493 | 2611272 | `ros.prep.make_plan` |
| `mixed-trace2.json` | Mixed, second trace | 0.5493 | 2611291 | `ros.prep.make_plan` |

The four GPU and mixed plans regenerate byte-identically with `ros.prep.make_plan` and the rate and
seed above (on Windows: the files were written with CRLF line endings, and the pinned hashes are of
those exact bytes, so git must not convert them; see `.gitattributes`). The `*-trace2` bundles are
the trace-1 bundle with `plan_sha256` (and `purpose`) changed to the trace-2 plan.

`workloads/` and `measurements/` and the two large `length-predictor/` files are not in git.
