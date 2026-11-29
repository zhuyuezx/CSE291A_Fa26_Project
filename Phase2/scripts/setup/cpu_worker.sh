#!/usr/bin/env bash
# Prepare a new, dedicated CPU worker for the four-device prior experiment.
set -euo pipefail

root="$HOME/cse291-prior-worker"
model="Qwen3.5-2B-Q4_K_M.gguf"
sha="aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223"
llama_revision="44c20b1c0a1c77fd629fc5d032a5d7fa5843ebca"
model_revision="1c466474d208da1a7c4b8cb87ebcdac78f160e34"
unit="cse291-fengfei-prior-llama"
ip=${1:?Provide the worker private IPv4 address.}
threads=${2:?Provide the CPU thread count.}
cd "$root"

if ! printf '%s  %s\n' "$sha" "$model" | sha256sum --check --status; then
  curl --fail --location --retry 3 --connect-timeout 10 --max-time 900 \
    --output "$model.part" "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/$model_revision/$model"
  printf '%s  %s\n' "$sha" "$model.part" | sha256sum --check
  mv -- "$model.part" "$model"
fi

if ! command -v cmake >/dev/null || ! command -v g++ >/dev/null; then
  sudo -n apt-get -qq update
  sudo -n env DEBIAN_FRONTEND=noninteractive apt-get -qy install build-essential cmake git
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
  -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build llama.cpp/build --target llama-server --parallel "$threads"
server="$root/llama.cpp/build/bin/llama-server"
"$server" --version
sha256sum "$model"

if ! sudo -n systemctl is-active --quiet "$unit.service"; then
  sudo -n systemd-run --unit="$unit" --uid="$(id -u)" --gid="$(id -g)" \
    --property=Restart=on-failure --property=RestartSec=3s \
    "$server" --model "$root/$model" --host "$ip" --port 8080 \
    --threads "$threads" --n-gpu-layers 0 --parallel 4 --ctx-size 16384 \
    --kv-unified --cache-ram 0 --metrics
fi
for ((attempt=0; attempt<60; attempt++)); do
  if curl -fsS --max-time 2 "http://$ip:8080/health"; then
    printf '\nready\n'
    exit 0
  fi
  sleep 2
done
sudo -n journalctl --unit "$unit" --no-pager -n 30
exit 1
