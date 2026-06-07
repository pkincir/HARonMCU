#!/usr/bin/env bash
set -euo pipefail

# Stage 2: after the canonical YAML is fixed, create per-fold YAMLs, quantize,
# evaluate q8 checkpoints, save KAT samples, and synthesize MAX78000 projects.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

select_model
setup_dirs
init_conda

if [[ ! -f "$(fixed_yaml_path)" && "${SEED_FIXED_YAML:-1}" == "1" ]]; then
  seed_fixed_yaml_from_generated "${YAML_FOLD:-0}"
fi

fixed_yaml="$(fixed_yaml_path)"
validate_fixed_yaml "${fixed_yaml}"

echo "Stage 2 for MODEL=${MODEL}, RECIPE=${RECIPE}"
echo "  fixed YAML: ${fixed_yaml}"
echo "  final root: ${FINAL_ROOT}"

for fold in "${FOLDS[@]}"; do
  qat_src="$(latest_qat_best_checkpoint "${fold}")" || \
    die "No QAT best checkpoint found for fold ${fold}. Run stage 1 first."
  qat_dst="$(qat_checkpoint_path "${fold}")"
  deploy_yaml="$(deploy_yaml_path "${fold}")"

  echo
  echo "==> Staging fold ${fold}: $(group_for_fold "${fold}")"
  cp "${qat_src}" "${qat_dst}"
  sed -E "s/^dataset: wisdm_fold[0-4]/dataset: wisdm_fold${fold}/" \
    "${fixed_yaml}" > "${deploy_yaml}"

  echo "QAT:  ${qat_dst}"
  echo "YAML: ${deploy_yaml}"
done

activate_synth_env
cd "${SYNTH_ROOT}"

for fold in "${FOLDS[@]}"; do
  echo
  echo "==> Quantizing fold ${fold}"
  python quantize.py \
    "$(qat_checkpoint_path "${fold}")" \
    "$(q8_checkpoint_path "${fold}")" \
    --device MAX78000 -v
done

activate_train_env
cd "${TRAIN_ROOT}"

for fold in "${FOLDS[@]}"; do
  echo
  echo "==> Evaluating q8 fold ${fold} and saving KAT sample"
  root_sample="${TRAIN_ROOT}/sample_wisdm_fold${fold}.npy"
  backup_sample="${SAMPLE_DIR}/.sample_wisdm_fold${fold}.pre_wisdm_final_backup.npy"
  had_root_sample=0

  if [[ -f "${root_sample}" ]]; then
    cp "${root_sample}" "${backup_sample}"
    had_root_sample=1
  fi

  python train.py \
    --arch "${AI8X_ARCH}" --dataset "wisdm_fold${fold}" \
    --device MAX78000 --use-bias \
    --qat-policy "${QAT_POLICY}" \
    --evaluate --confusion \
    --save-sample "${SAVE_SAMPLE_INDEX}" \
    --exp-load-weights-from "$(q8_checkpoint_path "${fold}")" \
    -8 \
    --workers "${WORKERS}" \
    --out-dir "${LOG_DIR}" \
    --name "eval_${RUN_TAG}_fold${fold}_q8"

  cp "${root_sample}" "$(sample_path "${fold}")"

  if [[ "${had_root_sample}" == "1" ]]; then
    cp "${backup_sample}" "${root_sample}"
    rm -f "${backup_sample}"
  else
    rm -f "${root_sample}"
  fi
done

if [[ "${MODEL}" == "resnet" ]]; then
  for fold in "${FOLDS[@]}"; do
    echo
    echo "==> Adding ResNet synthesis-only identity ReLU layers for fold ${fold}"
    python add_har_resnet_relu_identity_layers.py \
      "$(q8_checkpoint_path "${fold}")" \
      "$(q8_resnet_reluids_checkpoint_path "${fold}")"
  done
fi

activate_synth_env
cd "${SYNTH_ROOT}"

for fold in "${FOLDS[@]}"; do
  prefix="$(synth_prefix "${fold}")"
  synth_ckpt="$(q8_checkpoint_path "${fold}")"
  if [[ "${MODEL}" == "resnet" ]]; then
    synth_ckpt="$(q8_resnet_reluids_checkpoint_path "${fold}")"
  fi

  echo
  echo "==> Synthesizing fold ${fold}: ${prefix}"
  python ai8xize.py \
    --test-dir "${SYNTHED_DIR}/${prefix}" \
    --prefix "${prefix}" \
    --checkpoint-file "${synth_ckpt}" \
    --config-file "$(deploy_yaml_path "${fold}")" \
    --sample-input "$(sample_path "${fold}")" \
    --softmax \
    --device MAX78000 \
    --board-name FTHR_RevA \
    --compact-data \
    --mexpress \
    --timer 0 \
    --display-checkpoint \
    --verbose \
    --overwrite

  if [[ "${PREPARE_UART:-1}" == "1" ]]; then
    prepare_uart_project "${prefix}"
  fi
done

echo
echo "Stage 2 complete for MODEL=${MODEL}, RECIPE=${RECIPE}."
echo "Synthesized projects are under: ${SYNTHED_DIR}"
