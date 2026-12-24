#!/usr/bin/env bash
# Start local llama-server with Qwen3-VL-8B (Q6_K + BF16 mmproj) on the RX 9070 XT (Vulkan0).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SERVER_BIN="$(find "$ROOT/.llama" -name "llama-server" -type f 2>/dev/null | head -n1 || true)"
if [[ -z "$SERVER_BIN" ]]; then
  echo "error: llama-server not found under $ROOT/.llama" >&2
  exit 1
fi

MODEL_PATH="${VLM_MODEL:-$ROOT/.models/qwen3-vl-8b/Qwen3-VL-8B-Instruct-Q6_K.gguf}"
MMPROJ_PATH="${VLM_MMPROJ:-$ROOT/.models/qwen3-vl-8b/mmproj-BF16.gguf}"
HOST="${VLM_HOST:-127.0.0.1}"
PORT="${VLM_PORT:-8081}"
DEVICE="${VLM_DEVICE:-Vulkan0}"
CTX="${VLM_CTX:-4096}"

if [[ ! -f "$MODEL_PATH" ]]; then
  echo "error: model file not found: $MODEL_PATH" >&2
  exit 1
fi
if [[ ! -f "$MMPROJ_PATH" ]]; then
  echo "error: mmproj file not found: $MMPROJ_PATH" >&2
  exit 1
fi

if command -v curl >/dev/null 2>&1 &&
   curl -fsS --max-time 1 "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
  echo "VLM server is already running: http://${HOST}:${PORT}"
  exit 0
fi

LIB_DIR="$(dirname "$SERVER_BIN")"
export LD_LIBRARY_PATH="${LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "Starting local VLM server (device=$DEVICE, ctx=$CTX): http://${HOST}:${PORT}"
exec "$SERVER_BIN" \
  --device "$DEVICE" \
  -ngl 99 \
  -c "$CTX" \
  --host "$HOST" \
  --port "$PORT" \
  -m "$MODEL_PATH" \
  --mmproj "$MMPROJ_PATH" \
  --alias qwen3-vl-8b \
  "$@"
