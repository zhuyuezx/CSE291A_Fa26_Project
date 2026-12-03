# Data

Frozen inputs. Nothing here is edited after a run uses it: plans and bundles pin each other's
SHA-256, and the dispatcher refuses to run if a hash differs.

| Path | What it is | Made by |
|---|---|---|
| `workloads/train-pool/` | Training request pool (prompts, class, prompt tokens, output cap). Source of every simulated request and of the RO pool. | earlier research script (not included) |
| `workloads/cpu-test-chat/` | Held-out pool for the CPU-fleet physical runs. | earlier research script (not included) |
| `workloads/gpu-test-holdout/` | Held-out pool for the GPU and mixed physical runs; no prompt overlaps any training prompt. | earlier research script (not included) |
| `measurements/cpu-400/` | First batch of training requests (334 matched) run on C1, C2, C3: true per-device service times. | earlier research script (not included) |
| `measurements/cpu-666/` | 666 more training requests on C1–C3 (`plan.json` + per-worker journals); with cpu-400, 1,000 requests. | earlier research script (not included) |
| `measurements/gpu/{T4,L4A,L4B}.jsonl` | The same 1,000 training requests run on each GPU. | earlier research script (not included) |
| `length-predictor/predictor.json` | Ridge length predictor used by the live router. | `ros.prep.length_fit` |
| `length-predictor/oof-predictions.json` | Out-of-fold predictions (log1p tokens) for the training requests; used by the simulator. | `ros.prep.length_oof` |
| `length-predictor/dataset.json` | Training labels (measured output lengths) for the predictor; also gives the class length lists in each bundle. | earlier research script (not included) |
| `length-predictor/prompts.jsonl` | Prompts embedded for training (input of `ros.prep.embed_prompts`). | — |
| `baseline-models/` | Frozen weights of the "Frozen prior" and EP baselines (fitted on the CPU fleet). | earlier research script (not included) |
| `anchors/*.json` | Per-device speed grid (prefill/decode tokens/s, health RTT). `cpu-C1-C2.json` holds C1 and C2, `cpu-C3-C4.json` holds C3 (and C4, unused). | `ros.live.anchor` (seed 43 for the CPU files, 0 for the GPUs) |
| `plans/*.json` | 1,000-request evaluation traces: request ids, arrival times, pool hash. | see below |
| `bundles/*.json` | Per-plan routing bundle: predictor, class length lists, embedding endpoints, pinned hashes. | `ros.prep.make_bundle` |
| `measurements/holdout-lengths/{T4,C2,C3}.jsonl` | Held-out requests sent one at a time to fill lengths that no physical run had logged (for the ro-s-oracle diagnostic). | `ros.prep.true_lengths` |
| `true-lengths/mixed-fleet.json` | Measured output length of every mixed-trace request on T4, C2 and C3, read by `ro-s-oracle` only. | `ros.prep.true_lengths` |
| `ro-pool.json` | RO pool: 1,000 training requests with out-of-fold predicted lengths and class-mix weights; RO-G/RO-S sample futures from it. | one-off script (no file): the training ids of `measurements/gpu/T4.jsonl`, lengths from `oof-predictions.json`, weights = class quota / class frequency |

## Plans

| Plan | Fleet | Rate (req/s) | Arrival seed | Made by |
|---|---|---|---|---|
| `cpu-chat.json` | CPU (C1, C2, C3) | 0.18 | 2601126 | earlier research script (not included) |
| `gpu-trace1.json` | GPU (T4, L4A, L4B); also join/leave | 0.5557 | 2611271 | `ros.prep.make_plan` |
| `gpu-trace2.json` | GPU, second trace (same prompts, new arrivals) | 0.5557 | 2611281 | `ros.prep.make_plan` |
| `mixed-trace1.json` | Mixed (T4, C2, C3) | 0.5493 | 2611272 | `ros.prep.make_plan` |
| `mixed-trace2.json` | Mixed, second trace | 0.5493 | 2611291 | `ros.prep.make_plan` |
| `mixed-heavy.json` | Mixed, 1.5× the trace-1 rate | 0.824 | 2611272 | `ros.prep.make_plan` |
| `six-trace1.json` | Six devices (C1, C2, C3, T4, L4A, L4B); also staged join/leave | 0.7354 | 2611301 | `ros.prep.make_plan` |
| `six-trace2.json` | Six devices, second trace | 0.7354 | 2611311 | `ros.prep.make_plan` |

The four GPU and mixed plans regenerate byte-identically with `ros.prep.make_plan` and the rate and
seed above (on Windows: the files were written with CRLF line endings, and the pinned hashes are of
those exact bytes, so git must not convert them; see `.gitattributes`). The `*-trace2` bundles are
the trace-1 bundle with `plan_sha256` (and `purpose`) changed to the trace-2 plan; `six-trace2` was
made directly with `ros.prep.make_bundle` (same predictor, class lengths and hashes as `six-trace1`).


