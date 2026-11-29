#!/usr/bin/env bash
# Run on an Ubuntu 24.04 CPU worker. Bind to its private IP when using EC2.
set -euo pipefail

host=${1:-127.0.0.1}
port=${2:-8081}
threads=${3:-4}
work_dir=${4:-models/phase2/ubuntu}
release=b12611

case "$(uname -m)" in
  aarch64)
    arch=arm64
    archive_sha=a1a7dc7de0f4440c398497f86caafa89aed7f5d2875de886b894faab4f30e475
    ;;
  x86_64)
    arch=x64
    archive_sha=d2a270c7043ddfbc4f243aab0fcb34b8f647b2eb71ac80813b43d4e367db7035
    ;;
  *)
    echo "Only Linux x86_64 and aarch64 release archives are configured." >&2
    exit 2
    ;;
esac

mkdir -p -- "$work_dir"
cd -- "$work_dir"
archive="llama-$release-bin-ubuntu-$arch.tar.gz"
model=Qwen3.5-0.8B-Q4_K_M.gguf
model_commit=6ab461498e2023f6e3c1baea90a8f0fe38ab64d0
model_sha=bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517

fetch() {
  local url=$1 name=$2 digest=$3
  if [[ ! -f "$name" ]]; then
    curl --fail --location --retry 2 --connect-timeout 10 --max-time 300 \
      --output "$name.partial" "$url"
    printf '%s  %s\n' "$digest" "$name.partial" | sha256sum --check
    mv -- "$name.partial" "$name"
  else
    printf '%s  %s\n' "$digest" "$name" | sha256sum --check
  fi
}

fetch "https://github.com/ggml-org/llama.cpp/releases/download/$release/$archive" "$archive" "$archive_sha"
fetch "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/$model_commit/$model" "$model" "$model_sha"
runtime="$PWD/llama-$release"
if [[ ! -x "$runtime/llama-server" ]]; then tar -xzf "$archive"; fi
export LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$runtime/llama-server" --version
exec "$runtime/llama-server" -m "$PWD/$model" -t "$threads" -tb "$threads" \
  -ngl 0 -c 2048 -np 1 --host "$host" --port "$port"
