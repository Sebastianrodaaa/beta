#!/usr/bin/env bash
# Serves OpenJev on :8088 with llama.cpp (/v1/systemone). Set LLAMA_SERVER to the llama-server binary.
set -euo pipefail
LLAMA_SERVER=${LLAMA_SERVER:-llama-server}
GPU_ARGS=()
command -v nvidia-smi >/dev/null && GPU_ARGS=(-ngl 99 -fa on)
exec "$LLAMA_SERVER" -m models/OpenJev-Q4_K_M.gguf --mmproj models/mmproj-OpenJev-Q8_0.gguf \
  --port "${PORT:-8088}" -c 8192 --parallel 1 -b 2048 -ub 512 --alias openjev "${GPU_ARGS[@]}"
