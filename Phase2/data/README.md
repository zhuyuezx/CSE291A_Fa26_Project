# Data

Two parts: the request pool every workload is drawn from, and the frozen inputs of the RO-S study
(traces, measurements, predictor, bundles).

## Frozen inputs of the RO-S study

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

### Plans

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

## Request pool

3,105 real prompts in 11 request classes, drawn from public datasets. Where a cleaned version exists it is used, and every class except chat and multi-turn has an automatic scorer. The pool replaces the GSM8K-only workload. Its classes differ in the two things that decide where a request should run: prompt length (prefill) and output length (decode).

| File | Contents |
|---|---|
| `workloads/pool.jsonl` | One request per line (schema below) |
| `workloads/stats.md` | Quality report: items, train/test split, prompt-token percentiles per class, and what each filter removed |
| `workloads/mixes.json` | Class weights for the five mixes |
| `pool.py` | `load_pool()`, `load_mixes()`, `sample_mix(pool, mix, n, seed, split)` |
| `build_workloads.py` | Rebuilds everything from the sources |

### Classes and sources

Prompt tokens are counted with Qwen3.5's tokenizer (median shown; see `stats.md` for p10/p90/max).

| class | items | source (license) | prompt tokens, median | shape | scorer |
|---|---|---|---|---|---|
| chat | 400 | [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) (ODC-BY), English first turns | 34 (p90 552) | real traffic, long tail | none |
| multiturn | 200 | WildChat sessions of 2–4 turns + [MT-Bench](https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts) (Apache-2.0) | 34 first turn | context grows each turn | none |
| math | 400 | [GSM8K-Platinum](https://huggingface.co/datasets/madrylab/gsm8k-platinum) (MIT) + [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | 76 | short in, long reasoning out | final number / `\boxed{}` |
| rag_short | 161 | [Platinum-bench SQuAD2.0](https://huggingface.co/datasets/madrylab/platinum-bench) (CC BY-SA 4.0), includes unanswerable | 239 | paragraph in, short answer | EM / F1 |
| rag_multihop | 181 | Platinum-bench HotpotQA (gold paragraphs only) | 278 | two paragraphs, short answer | EM / F1 |
| rag_long | 200 | [MuSiQue](https://huggingface.co/datasets/dgslibisey/MuSiQue) answerable, all 20 paragraphs | 2,526 | long in, short out | EM / F1 with aliases |
| summ | 200 | [CNN/DailyMail 3.0.0](https://huggingface.co/datasets/abisee/cnn_dailymail) (Apache-2.0), articles ≤ 2K tokens | 789 | long in, ~100 out | ROUGE-L |
| code | 421 | [MBPP sanitized](https://huggingface.co/datasets/google-research-datasets/mbpp) (CC BY 4.0) + [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) (MIT) | 122 | short in, code out | unit tests |
| instruct | 300 | [IFEval](https://huggingface.co/datasets/google/IFEval) (Apache-2.0) | 41 | output length set by the instruction | IFEval checks |
| knowledge | 342 | [MMLU-Redux 2.0](https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0) (CC BY 4.0), 6 per subject | 79 | almost prefill only | letter |
| tool | 300 | [BFCL v3 simple](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) (Apache-2.0) | 256 | function specs in, JSON call out | AST match |

### Quality choices

- **Cleaned labels where they exist.** The original GSM8K test set has label errors in about 5% of items, so math uses GSM8K-Platinum, which drops or fixes them. SQuAD2.0 and HotpotQA come from Platinum-bench with the items its cleaners rejected removed (89 and 69). About 6.5% of MMLU questions are wrong, so knowledge uses MMLU-Redux 2.0 and keeps only questions its annotators marked `ok` (5,330 of 5,700). MBPP uses the hand-verified *sanitized* subset.
- **WildChat filtering.**
  - Kept: English conversations not flagged toxic or redacted.
  - Dropped: turns that are mostly non-ASCII, because the language label covers the whole conversation; near-duplicates (same first 100 characters); and any prompt beyond the second that shares its first 5 words with earlier ones. Without that last cap, one user's template took 16% of the sample.
  - Kept fields: conversation text, model, turn count, and conversation hash. IPs, locations, and request headers are not.
- **Length cap.** Prompts above 3,500 tokens are dropped. The endpoints share a 16K context across 4 slots, and a 4K prompt already takes 30–70 s to prefill on the CPU nodes. This removed 187 MuSiQue items and 14 CNN articles.
- **Train/test split.** Each item is assigned to `train` or `test` by a hash of its id, about 50/50 per class. A learned router trains on `train`, and evaluation uses `test`.

### Mixes

`dev-balanced` is for building and tuning routers. The other four shift the class balance and are held out:

| mix | main classes | prompt tokens p50 / p90 (500 test samples) |
|---|---|---|
| dev-balanced | chat 25%, math 12%, code 10%, instruct 10%, RAG 20% | 104 / 934 |
| real-chat | chat 55%, multiturn 15% | 57 / 655 |
| rag-enterprise | RAG 55%, summ 20% | 313 / 2,485 |
| reasoning | math 35%, code 30%, instruct 15% | 77 / 184 |
| agent-tools | tool 45%, RAG 35% | 248 / 348 |

### Item schema

```json
{"id": "madrylab/gsm8k-platinum:3f2a...", "cls": "math", "source": "madrylab/gsm8k-platinum",
 "split": "train", "messages": [{"role": "user", "content": "..."}], "max_tokens": 512,
 "scorer": "gsm8k_number", "reference": "18", "prompt_tokens": 76, "meta": {}}
```

Multi-turn items have `messages: null` and `meta.user_turns`. They are meant to be replayed turn by turn, with the model's own replies in between. For those items `prompt_tokens` is a list with one entry per turn.

### Status

- **Output lengths for our model** were measured on every device for the requests the study uses
  (`measurements/`, `true-lengths/`); the length predictor is in `length-predictor/`.
- **Scorers** for every class except code and instruction following are in
  `../ros/analysis/quality.py` (Appendix H of the report).

### Rebuilding

```bash
pip install tokenizers
curl -L -o qwen_tokenizer.json https://huggingface.co/Qwen/Qwen3.5-2B/resolve/main/tokenizer.json
python3 Phase2/data/build_workloads.py --tokenizer qwen_tokenizer.json --cache /tmp/hf-cache
```

The dataset viewer API rate-limits large pulls (WildChat especially). The script backs off and retries, and `--cache` keeps fetched pages so a re-run does not refetch them. The same `--seed` gives the same pool.
