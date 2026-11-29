#!/usr/bin/env bash
# Prepare g5g.xlarge (Graviton aarch64 + T4G, sm_75) as a pinned llama-server
# GPU worker: same GGUF, same llama.cpp commit, same server flags as the other GPUs.
set -euo pipefail

root="$HOME/fengfei-gpu-setup"
model="Qwen3.5-2B-Q4_K_M.gguf"
sha="aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223"
llama_revision="44c20b1c0a1c77fd629fc5d032a5d7fa5843ebca"
model_revision="1c466474d208da1a7c4b8cb87ebcdac78f160e34"
mkdir -p "$root" && cd "$root"

if [[ ! -x /usr/local/cuda-12.8/bin/nvcc || ! -f /usr/local/cuda-12.8/include/nvml.h ]]; then
  sudo -n apt-get -qq update
  sudo -n env DEBIAN_FRONTEND=noninteractive apt-get -qy install \
    cuda-nvcc-12-8 cuda-cudart-dev-12-8 libcublas-dev-12-8 cuda-driver-dev-12-8 \
    cuda-nvrtc-dev-12-8 cuda-nvml-dev-12-8 build-essential cmake git
fi
export PATH=/usr/local/cuda-12.8/bin:$PATH

if ! printf '%s  %s\n' "$sha" "$model" | sha256sum --check --status; then
  curl --fail --location --retry 3 --connect-timeout 10 --max-time 900 \
    --output "$model.part" "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/$model_revision/$model"
  printf '%s  %s\n' "$sha" "$model.part" | sha256sum --check
  mv -- "$model.part" "$model"
fi

if [[ ! -d llama.cpp/.git ]]; then
  git init -q llama.cpp
  git -C llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git
fi
if ! git -C llama.cpp cat-file -e "$llama_revision^{commit}" 2>/dev/null; then
  git -C llama.cpp fetch --depth 1 origin "$llama_revision"
fi
git -C llama.cpp checkout -q --detach "$llama_revision"
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build llama.cpp/build --target llama-server --parallel 4
server="$root/llama.cpp/build/bin/llama-server"
"$server" --version

cat > "$root/run-server.sh" <<EOF
#!/usr/bin/env bash
exec "$server" -m "$root/$model" --host 0.0.0.0 --port 8080 \\
  -t 2 -ngl all -np 4 -c 16384 --kv-unified --cache-ram 0 --metrics \\
  --chat-template-kwargs '{"enable_thinking": false}'
EOF
cat > "$root/embed-server.sh" <<EOF
#!/usr/bin/env bash
exec "$server" -m "$root/$model" --host 0.0.0.0 --port 8081 \\
  -t 2 -ngl all -np 2 -c 8192 --embeddings --pooling last --cache-ram 0
EOF
chmod +x "$root/run-server.sh" "$root/embed-server.sh"
sudo -n tee /etc/systemd/system/fengfei-llama.service >/dev/null <<EOF
[Unit]
Description=fengfei pinned llama-server (generation, :8080)
After=network-online.target
[Service]
User=ubuntu
ExecStart=$root/run-server.sh
Restart=on-failure
RestartSec=5
LimitNOFILE=65536
[Install]
WantedBy=multi-user.target
EOF
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now fengfei-llama
for i in $(seq 60); do curl -sf localhost:8080/health && break; sleep 2; done
echo; curl -s localhost:8080/props | python3 -c "import json,sys; p=json.load(sys.stdin); print(p.get('build_info'), p.get('model_path'), p['default_generation_settings'].get('n_ctx'))"
echo SETUP_DONE
