#!/usr/bin/env bash
set -euo pipefail

# Stage 1: port the ssl-wearables checkpoints, run warm-start QAT, and emit a
# candidate YAML template. Defaults to MODEL=tiny.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

select_model
setup_dirs
init_conda
activate_train_env

cd "${TRAIN_ROOT}"

echo "Stage 1 for MODEL=${MODEL}"
echo "  source checkpoints: ${SRC_CKPT_ROOT}"
echo "  final root:         ${FINAL_ROOT}"
echo "  ai8x arch:          ${AI8X_ARCH}"
echo "  epochs:             ${EPOCHS}"
echo "  select best by:     ${SELECT_BEST_BY}"

for fold in "${FOLDS[@]}"; do
  src_ckpt="$(src_checkpoint_for_fold "${fold}")"
  ported_ckpt="$(ported_checkpoint_path "${fold}")"
  name="$(run_name "${fold}")"

  echo
  echo "==> Fold ${fold}: $(subject_for_fold "${fold}")"
  echo "Source: ${src_ckpt}"

  if [[ -f "${ported_ckpt}" && "${FORCE_PORT:-0}" != "1" ]]; then
    echo "Ported checkpoint exists, skipping: ${ported_ckpt}"
  else
    python port_har_checkpoint.py \
      --src-arch "${PORT_ARCH}" \
      --src-ckpt "${src_ckpt}" \
      --dst "${ported_ckpt}" \
      --first-conv-scale "${FIRST_CONV_SCALE}"
  fi

  if latest_qat_best_checkpoint "${fold}" >/dev/null && [[ "${FORCE_TRAINING:-0}" != "1" ]]; then
    echo "QAT checkpoint exists, skipping training: $(latest_qat_best_checkpoint "${fold}")"
  else
    python train.py \
      --arch "${AI8X_ARCH}" --dataset "adl_fold${fold}" \
      --device MAX78000 --use-bias \
      --qat-policy policies/qat_policy_har_warmstart.yaml \
      --optimizer Adam --lr "${LR}" --epochs "${EPOCHS}" -b "${BATCH_SIZE}" \
      --select-best-by "${SELECT_BEST_BY}" \
      --exp-load-weights-from "${ported_ckpt}" \
      --confusion --param-hist \
      --workers "${WORKERS}" \
      --deterministic --seed "${SEED}" \
      --out-dir "${LOG_DIR}" \
      --name "${name}"
  fi
done

yaml_fold="${YAML_FOLD:-0}"
yaml_ckpt="$(latest_qat_best_checkpoint "${yaml_fold}")"
generated_yaml="$(generated_yaml_path "${yaml_fold}")"

if [[ -f "${generated_yaml}" && "${FORCE_YAML:-0}" != "1" ]]; then
  echo
  echo "Generated YAML already exists, skipping: ${generated_yaml}"
else
  echo
  echo "==> Generating candidate YAML from fold ${yaml_fold}"
  python train.py \
    --arch "${AI8X_ARCH}" --dataset "adl_fold${yaml_fold}" \
    --device MAX78000 --use-bias \
    --qat-policy policies/qat_policy_har_warmstart.yaml \
    --exp-load-weights-from "${yaml_ckpt}" \
    --yaml-template "${generated_yaml}" \
    --workers "${WORKERS}" \
    --out-dir "${LOG_DIR}" \
    --name "yamlcheck_${RUN_TAG}_fold${yaml_fold}"
fi

if [[ "${SEED_FIXED_YAML:-1}" == "1" ]]; then
  seed_fixed_yaml_from_known
fi

echo
echo "Stage 1 complete for MODEL=${MODEL}."
echo "Candidate YAML: ${generated_yaml}"
echo "Fixed YAML:     $(fixed_yaml_path)"
echo
echo "Next:"
echo "  Inspect/fix the YAML if needed, then run:"
echo "  MODEL=${MODEL} bash pipeline/adl_models_final/02_after_yaml_fix_quantize_eval_synthesize.sh"
