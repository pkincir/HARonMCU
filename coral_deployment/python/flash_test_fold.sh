#!/usr/bin/env bash
# Flash one tiny-fold firmware variant, wait for the board to re-enumerate,
# then run the host-side serial test against it for that fold.
#
# Usage: ./flash_test_fold.sh <fold>
#   fold = 0..6
#
# After flashing, the board's USB CDC node renumbers; we wait for any
# /dev/cu.usbmodem* to appear, sleep briefly, then run the test.

set -euo pipefail

FOLD="${1:?usage: $0 FOLD (0..6)}"
if ! [[ "$FOLD" =~ ^[0-6]$ ]]; then
  echo "fold must be in 0..6, got $FOLD" >&2; exit 1
fi

ITERS="${ITERS:-100}"
PY_FLASH=/opt/anaconda3/bin/python
PY_HOST=/opt/anaconda3/envs/ssl_env/bin/python
CORAL=/Users/pelinkincir/MLonMCU/project/ssl-wearables/student/coral
CORALM="$CORAL/coralmicro"

if [[ "$FOLD" == "0" ]]; then
  TARGET=har_uart_tiny
else
  TARGET=har_uart_tiny_fold${FOLD}
fi
MODEL_TFLITE="$CORAL/models_7fold/tiny_scratch_fold${FOLD}_int8.tflite"

echo "===> Flashing $TARGET ..."
( cd "$CORALM" && "$PY_FLASH" scripts/flashtool.py -e "$TARGET" )

echo "===> Waiting for board to re-enumerate..."
for i in $(seq 1 20); do
  PORT=$(ls /dev/cu.usbmodem* 2>/dev/null | head -1 || true)
  if [[ -n "$PORT" ]]; then
    break
  fi
  sleep 0.5
done
if [[ -z "${PORT:-}" ]]; then
  echo "ERROR: no /dev/cu.usbmodem* appeared after flash" >&2; exit 2
fi
echo "===> Using port: $PORT"
sleep 1   # give READY a moment

echo "===> Running serial test (fold=$FOLD, iters=$ITERS)..."
"$PY_HOST" "$CORAL/serial_har_uart.py" \
  --port "$PORT" \
  --model-path "$MODEL_TFLITE" \
  --fold "$FOLD" \
  --iters "$ITERS" \
  --timeout-s 60
