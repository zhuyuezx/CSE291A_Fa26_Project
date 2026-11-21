# Same-model device-routing pilot

Profile one model on each CPU endpoint, then replay the same requests against five routing policies. Inference uses the native llama.cpp streaming completion API. The router keeps a FIFO queue per single-slot endpoint and accounts for each queued request in its estimated completion time.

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

Repeat with `--pattern poisson` and a separate output file. Restart the router with `--policy cpu4`, `cpu1`, `round-robin`, or `least-outstanding` for the baselines. Keep the replay arguments and seed matched across policies. The profile contains prefill and decode timings by request type. Replay JSON contains per-request endpoint, queue wait, first-token and end-to-end latency, error status, and aggregate throughput and p95 latency.

## First AWS session

Use the two CPU endpoints (`c7g.xlarge` and `c7i.xlarge`) and the router host (`c7g.medium`) in one availability zone. Install the same Linux release and llama.cpp revision on both endpoints, verify that the model checksum matches, and use the same context, slot count, and CPU thread settings. Use private endpoint IPs in the profile and run the router and replay client on the router host. Set the endpoints' inference port to accept connections from the router host's security group.

Profile the endpoints separately before routing. Compare the best idle endpoint with the other endpoint under contention using the same trace for all policies. Use the Windows smoke test to verify the measurement pipeline. Use the EC2 results to compare hardware, and repeat the AWS runs before making claims about tail latency. Export the profiles and raw replay JSON before stopping the instances.

For the first session, budget 60–90 minutes across all three instances. Start with the text workloads and one model. Check that both endpoints pass warm-up and that the router can reach them before starting the load comparisons.
