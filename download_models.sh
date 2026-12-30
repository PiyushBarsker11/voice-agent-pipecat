#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$(dirname "$0")/models" && cd "$(dirname "$0")/models"
B=https://github.com/k2-fsa/sherpa-onnx/releases/download
curl -fL $B/tts-models/vits-piper-en_US-amy-low.tar.bz2 | tar xj
curl -fL $B/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2 | tar xj
