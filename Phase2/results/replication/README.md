# Hardware replication (2026-12-08 to 12-09)

We replayed two of the report's physical settings a second time on the same EC2 instances, with
the same frozen plans, router code, models and llama.cpp build, to check that the recorded runs
reproduce. Regenerate every table below from the raw logs with:

```bash
python -m ros.analysis.replication          # from Phase2/
```

## Summary

| Setting | ECT p95, recorded → replicated | RO-S p95, recorded → replicated | Verdict |
|---|---|---|---|
| CPU fleet, trace 1 | 77.8 / 79.4 s → 72.4 s | 70.6 s → 70.6 s | RO-S reproduces exactly; ECT within its run-to-run spread |
| Mixed fleet, trace 2 | 82.4 s → 83.7 s | 74.8 s → 105.6 s | ECT reproduces; RO-S does not, in a run with one deviation (below) |

- **CPU fleet.** RO-S reproduces on all five metrics (p95 70.6 s in both runs, p99 108.7 and
  108.4 s, SLO share 68.8% and 69.3%) and routes almost the same requests to each device. ECT now
  has three clean runs with p95 77.8, 79.4 and 72.4 s. Against them, RO-S's p95 is 9.3%, 11.1% and
  2.5% lower; only the second difference is separable by the paired block bootstrap. RO-S has a
  lower median, p99 and mean and a higher SLO share than all three ECT runs. The report's single
  p95 gain on this fleet (−9.3%) should therefore be read as a range of about 2–11%.
- **Mixed fleet, trace 2.** ECT reproduces (p95 83.7 against 82.4 s). RO-S's p95 is 105.6 s against
  74.8 s recorded, and 26% above ECT's in the same session (separable). The run differs from the
  original in one way that affects RO-S only: the embedding server ran on the T4 that also serves
  requests (see Deviations). In this run the T4 needed 9.4 ms per output token against 9.0 ms in
  the three other runs, RO-S sent more work to the slow CPUs, and total work was 5% higher (4,771
  against about 4,530 device-seconds) on a fleet whose T4 runs at over 90% utilization. Up to
  request 400 the run tracks the recorded one; from request 500 it falls behind and does not
  recover. One run cannot separate the deviation from run-to-run sensitivity on this fleet, so
  this result is open.
- **Not replicated.** The GPU fleet (T4, L4A, L4B): AWS had no capacity to restart the g6f.xlarge
  (L4B) and the g5g.xlarge (embedding server) in their availability zones.

## What was held fixed

- Router: the report's code (branch `jason_verify`, identical `ros/` to the router's original copy),
  run from a fresh copy on the same router VM (m7g.large, us-west-2d) through `fleet-run`.
- Plans, predictor, RO pool, baseline models and anchors: the frozen files in `data/`, unchanged.
  The dispatcher checked every hash, and every worker's model file, build (`b1-44c20b1`), context
  and prompt template, before each run.
- Workers: the same instances (C1 c7g.xlarge, C2 c7i.xlarge, C3 c8g.xlarge, T4 g4dn.xlarge) with
  the same server flags as in the original runs (C3's command was read back from its Dec 3 journal).
- Generation: greedy decoding is deterministic on one device, and the replicated runs confirm it:
  every request served by the same device in a recorded and a replicated run produced the same
  number of output tokens (854/854 and 853/853 on the CPU fleet, 753/753 and 697/697 on the mixed
  fleet).

## Deviations

- **Embedding server on the T4 instead of the g5g (T4G).** The g5g could not be restarted
  (insufficient capacity). The T4G carries the same T4 GPU chip; the server ran the same build and
  model with the same flags as the original `embed-server.sh`. On the 37 CPU-trace requests that
  arrived to an idle fleet, RO-S's service estimates with the T4 embeddings equal those logged in
  the original run to six decimal places (`checks/lhat-t4.json`). Only the two URL fields of the
  bundles `cpu-chat.json` and `mixed-trace2.json` changed, in the router's copy; the bundles in
  `data/bundles/` are unchanged. On the CPU fleet the T4 serves no requests, so this matches the
  original layout. On the mixed fleet the T4 is also a serving device, so RO-S's embedding calls
  share its GPU with generation; ECT makes no embedding calls and is unaffected.
- **Device speeds** (anchor grid re-measured before the runs, `checks/cpu-anchors.json`,
  `checks/t4-anchor.json`): C1, C2 and C3 decode within 2% of the frozen anchors and C2's prefill
  is 5% faster; the T4 decodes at the same rate and prefills 9% slower (under 0.1 s per request). The router used the
  frozen anchors, as in the original runs.

## Checks that each kept run had the workers to itself

Each llama-server counts the prompt and output tokens it processes. Over the mixed-fleet runs and
the CPU-fleet ECT run, the increase of these counters equals the tokens the replay itself sent,
exactly. For the CPU-fleet RO-S run the snapshot was taken during the following ECT run; the
counters match the replay's tokens up to the one request then in flight on each device
(`checks/*counters*`). No other client used the workers. The CPU-fleet ECT replication also kept
C3 at 28.3–29.0 tokens/s throughout.

## Excluded runs

Both are kept here with the evidence for excluding them.

- **`excluded/cpu-trace1-collision/`** (2026-12-09, 05:07–08:36 UTC). Thirteen minutes after this
  replay started, another session started its own replay of a new CPU trace 2 on the same three
  workers from the router's original copy (`~/ros-deploy`; its runner calls the dispatcher without
  the `fleet-run` lock). Both replays ran at once: each worker processed 1.6–1.8 times the tokens
  this replay sent, averaged 1.6 busy slots per decode step (1.0 when the router has the device to
  itself), and decoded at about half its normal rate (`server-slot-logs/`). This replay's own
  requests never overlapped on a device. Result: ECT p95 1,340 s, RO-S 616 s; meaningless.
- **`excluded/cpu-trace1-slow-C3/ect`** (2026-12-09, 20:00–21:33 UTC). From 19:42 UTC, C3 decoded at
  21 tokens/s instead of 29, also when idle and serving a single request, with 0% CPU steal and no
  other process on the instance: a degraded host, most likely contention for memory bandwidth from
  another tenant. C1 and C2 were unaffected. ECT p95 106.8 s. C3 was stopped and started (which
  moves it to a new host), measured at 28.2–28.8 tokens/s, and ECT was replayed again: that is the
  kept CPU-fleet ECT run. The kept CPU-fleet RO-S run finished before 19:42 except for its last
  ~40 requests on C3.

## Layout

```
cpu-fleet/trace1/{ect,ro-s}/              kept runs (plan data/plans/cpu-chat.json)
mixed-fleet/trace2-embed-on-T4/{ect,ro-s}/ kept runs (plan data/plans/mixed-trace2.json)
excluded/                                  the two runs above, with evidence
checks/                                    anchor re-measurements, embedding check, worker counters, run logs
```

Each run folder has the same files as `results/physical/`: `experiment.json` (conditions and
hashes), `result.json` and `attempt-01/` (every request, the routing audit and the progress log).
