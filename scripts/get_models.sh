#!/usr/bin/env bash
# Downloads the perception and JEV weights into models/.
set -euo pipefail
mkdir -p models && cd models
dl() { [ -s "$2" ] || { curl -fL --retry 3 -C - -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
dl https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task hand_landmarker.task
dl https://storage.googleapis.com/dm-tapnet/bootstap/causal_bootstapir_checkpoint.pt causal_bootstapir_checkpoint.pt
if [ "${WITH_JEV:-1}" = 1 ]; then
  dl https://huggingface.co/ggml-org/OpenJev-GGUF/resolve/main/OpenJev-Q4_K_M.gguf OpenJev-Q4_K_M.gguf
  dl https://huggingface.co/ggml-org/OpenJev-GGUF/resolve/main/mmproj-OpenJev-Q8_0.gguf mmproj-OpenJev-Q8_0.gguf
fi
