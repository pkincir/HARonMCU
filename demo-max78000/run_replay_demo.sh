#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PORT="${PORT:-/dev/cu.usbmodem102}"
MODEL="${MODEL:-tiny}"
PYTHON="${PYTHON:-python}"

exec "$PYTHON" send_har_tiny_uart_sample.py \
  --port "$PORT" \
  --label-set adl \
  --replay-live \
  --plot-live \
  --fold-buttons \
  --fold-model "$MODEL" \
  --fold-count 7
