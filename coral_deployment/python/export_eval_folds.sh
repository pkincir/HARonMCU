#!/usr/bin/env bash
# Export, edgetpu-compile, and eval a multi-fold from-scratch run.
# Usage:
#   ./export_eval_folds.sh tiny scratch_tiny_tiny_7fold_noaug
# The second arg is the checkpoint cfg_str produced by train_scratch.py
# (i.e. the prefix before "_fold{N}.pt").

set -euo pipefail

MODEL="${1:?usage: $0 MODEL CFG_STR}"
CFG_STR="${2:?usage: $0 MODEL CFG_STR}"

PY=/opt/anaconda3/envs/ssl_env/bin/python
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CKPT_DIR="${REPO_ROOT}/student/checkpoints"
OUT_DIR="${REPO_ROOT}/student/coral/models_7fold"
mkdir -p "$OUT_DIR"

RESULTS_CSV="${REPO_ROOT}/reports/${CFG_STR}_tflite_eval.csv"
echo "fold,test_subject,n,top1,balanced_acc,macro_f1,edgetpu_kb,edgetpu_ops" > "$RESULTS_CSV"

for fold in 0 1 2 3 4 5 6; do
  echo
  echo "================ FOLD $fold ================"
  ckpt="${CKPT_DIR}/${CFG_STR}_fold${fold}.pt"
  if [[ ! -f "$ckpt" ]]; then
    echo "MISSING ckpt: $ckpt" >&2; exit 2
  fi

  # 1. Export PyTorch -> Keras -> float -> int8 tflite
  "$PY" "${REPO_ROOT}/student/coral/export_tflite.py" \
        --model "$MODEL" --fold "$fold" \
        --checkpoint "$ckpt" --out-dir "$OUT_DIR"

  int8="${OUT_DIR}/${MODEL}_scratch_fold${fold}_int8.tflite"

  # 2. EdgeTPU compile (docker)
  docker run --rm -v "$OUT_DIR:/work" coral-edgetpu-compiler \
         edgetpu_compiler -s -o /work "/work/$(basename "$int8")" >/dev/null

  edgetpu="${OUT_DIR}/${MODEL}_scratch_fold${fold}_int8_edgetpu.tflite"

  # 3. Verify single edgetpu-custom-op
  ops=$("$PY" - <<PYEOF
import sys, os
sys.path.insert(0, '/opt/anaconda3/envs/ssl_env/lib/python3.10/site-packages/tensorflow/lite/python')
from schema_py_generated import Model
with open("$edgetpu", "rb") as f: buf = f.read()
mdl = Model.GetRootAsModel(buf, 0); sg = mdl.Subgraphs(0)
codes = [(mdl.OperatorCodes(i).BuiltinCode(),
          mdl.OperatorCodes(i).CustomCode().decode() if mdl.OperatorCodes(i).CustomCode() else None)
         for i in range(mdl.OperatorCodesLength())]
ops = []
for j in range(sg.OperatorsLength()):
    c = codes[sg.Operators(j).OpcodeIndex()]
    ops.append(f"custom:{c[1]}" if c[1] else f"builtin:{c[0]}")
print(",".join(ops))
PYEOF
)
  echo "fold $fold edgetpu ops: $ops"
  if [[ "$ops" != "custom:edgetpu-custom-op" ]]; then
    echo "WARN: fold $fold is not single edgetpu-custom-op ($ops)" >&2
  fi

  # 4. Desktop eval on test subject for this fold (int8 tflite)
  eval_out=$("$PY" "${REPO_ROOT}/student/coral/eval_tflite.py" \
        --model-path "$int8" --fold "$fold" 2>&1 \
        | grep -v UserWarning | grep -v 'warnings.warn' | grep -v INFO)
  echo "$eval_out"
  subject=$(printf '%s\n' "$eval_out" | awk -F': ' '/^fold:/ {print $2}' | awk '{print $4}')
  n=$(printf '%s\n' "$eval_out" | awk -F': ' '/^fold:/ {print $2}' | awk -F'n=' '{print $2}')
  top1=$(printf '%s\n' "$eval_out" | awk -F': ' '/^top1:/ {print $2}')
  bacc=$(printf '%s\n' "$eval_out" | awk -F': ' '/^balanced_acc:/ {print $2}')
  mf1=$(printf '%s\n' "$eval_out" | awk -F': ' '/^macro_f1:/ {print $2}')
  kb=$(stat -f %z "$edgetpu" 2>/dev/null || stat -c %s "$edgetpu")
  kb=$(awk "BEGIN {printf \"%.1f\", $kb/1024}")

  echo "${fold},${subject},${n},${top1},${bacc},${mf1},${kb},\"${ops}\"" >> "$RESULTS_CSV"
done

echo
echo "=== Summary saved to: $RESULTS_CSV ==="
column -s, -t "$RESULTS_CSV"
echo
"$PY" - <<PYEOF
import pandas as pd
df = pd.read_csv("$RESULTS_CSV")
print()
print(f"top1         mean={df['top1'].mean():.3f}  std={df['top1'].std(ddof=0):.3f}  (n={len(df)})")
print(f"balanced_acc mean={df['balanced_acc'].mean():.3f}  std={df['balanced_acc'].std(ddof=0):.3f}")
print(f"macro_f1     mean={df['macro_f1'].mean():.3f}  std={df['macro_f1'].std(ddof=0):.3f}")
PYEOF
