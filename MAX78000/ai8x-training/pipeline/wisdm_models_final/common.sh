#!/usr/bin/env bash

# Shared configuration for the final WISDM MAX78000 deployment pipeline.
# This file is sourced by the stage scripts; it is not meant to be run directly.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_TRAIN_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEFAULT_SUBMISSION_ROOT="$(cd "${DEFAULT_TRAIN_ROOT}/.." && pwd)"

TRAIN_ROOT="${TRAIN_ROOT:-${DEFAULT_TRAIN_ROOT}}"
SYNTH_ROOT="${SYNTH_ROOT:-${DEFAULT_SUBMISSION_ROOT}/ai8x-synthesis-work}"
FINAL_ROOT="${FINAL_ROOT:-${TRAIN_ROOT}/pipeline/wisdm_models_final}"
SRC_CKPT_ROOT="${SRC_CKPT_ROOT:-${DEFAULT_SUBMISSION_ROOT}/Training/student/checkpoints}"

TRAIN_ENV="${TRAIN_ENV:-ai8x-training}"
SYNTH_ENV="${SYNTH_ENV:-ai8x-synthesis}"

MODEL="${MODEL:-tiny}"
RECIPE="${RECIPE:-qat60}"
INIT_LABEL="${INIT_LABEL:-kd}"
NUM_CLASSES="${NUM_CLASSES:-18}"
RUN_ID="${RUN_ID:-wisdm_final_${RECIPE}}"
RUN_TAG="${RUN_ID}_${MODEL}_${INIT_LABEL}"
YAML_BASE="har-wisdm-final-${MODEL}"
SYNTH_PREFIX_BASE="har-wisdm-final-${MODEL}-${RECIPE}"

case "${RECIPE}" in
  qat60)
    DEFAULT_EPOCHS=60
    DEFAULT_LR=1e-4
    ;;
  minqat)
    DEFAULT_EPOCHS=3
    DEFAULT_LR=1e-5
    ;;
  *)
    DEFAULT_EPOCHS=60
    DEFAULT_LR=1e-4
    ;;
esac

FIRST_CONV_SCALE="${FIRST_CONV_SCALE:-1.5}"
LR="${LR:-${DEFAULT_LR}}"
EPOCHS="${EPOCHS:-${DEFAULT_EPOCHS}}"
BATCH_SIZE="${BATCH_SIZE:-50}"
WORKERS="${WORKERS:-0}"
SEED="${SEED:-1}"
SELECT_BEST_BY="${SELECT_BEST_BY:-val_loss}"
QAT_POLICY="${QAT_POLICY:-policies/qat_policy_har_warmstart.yaml}"
SAVE_SAMPLE_INDEX="${SAVE_SAMPLE_INDEX:-10}"

FOLDS_LIST="${FOLDS_LIST:-0 1 2 3 4}"
read -r -a FOLDS <<< "${FOLDS_LIST}"
FOLD_GROUPS=(group0 group1 group2 group3 group4)

PRETRAINED_DIR="${FINAL_ROOT}/pretrained"
LOG_DIR="${FINAL_ROOT}/logs"
YAML_GENERATED_DIR="${FINAL_ROOT}/yaml_generated"
YAML_FIXED_DIR="${FINAL_ROOT}/yaml_fixed"
YAML_DEPLOY_DIR="${FINAL_ROOT}/yaml_deploy"
TRAINED_DIR="${FINAL_ROOT}/trained"
QAT_DIR="${TRAINED_DIR}/qat"
Q8_DIR="${TRAINED_DIR}/q8"
SAMPLE_DIR="${FINAL_ROOT}/samples"
SYNTHED_DIR="${FINAL_ROOT}/synthed_net"

die() {
  echo "ERROR: $*" >&2
  exit 1
}

select_model() {
  case "${MODEL}" in
    tiny)
      AI8X_ARCH="ai85hartiny"
      PORT_ARCH="tiny"
      KNOWN_FIXED_YAML="${TRAIN_ROOT}/har_tiny_scratch_fold0.yaml"
      SRC_CKPT_STEM="distill_tiny_sraw_trraw_aug_cv-groupshuffle5x-test0.2_val-groupshuffle0.125_T2.0_a0.3_seed42_18-05-2026_23-02-17_wisdm_5fold_kd_T2.0_a0.3_w5_p15"
      ;;
    small)
      AI8X_ARCH="ai85harsmall"
      PORT_ARCH="small"
      KNOWN_FIXED_YAML="${TRAIN_ROOT}/har_small_scratch_fold0.yaml"
      SRC_CKPT_STEM="distill_small_sraw_trraw_aug_cv-groupshuffle5x-test0.2_val-groupshuffle0.125_T4.0_a0.3_seed42_19-05-2026_00-07-02_wisdm_5fold_kd_T4.0_a0.3_w0_p15"
      ;;
    resnet)
      AI8X_ARCH="ai85harresnet"
      PORT_ARCH="resnet"
      KNOWN_FIXED_YAML="${TRAIN_ROOT}/har_resnet_scratch_fold0.yaml"
      SRC_CKPT_STEM="distill_resnet_sraw_trraw_aug_cv-groupshuffle5x-test0.2_val-groupshuffle0.125_T4.0_a0.3_seed42_18-05-2026_21-18-07_wisdm_5fold_kd_T4_a0p3_warmup5_pat15"
      ;;
    *)
      die "Unsupported MODEL=${MODEL}. Use tiny, small, or resnet."
      ;;
  esac
}

setup_dirs() {
  mkdir -p \
    "${PRETRAINED_DIR}" \
    "${LOG_DIR}" \
    "${YAML_GENERATED_DIR}" \
    "${YAML_FIXED_DIR}" \
    "${YAML_DEPLOY_DIR}" \
    "${QAT_DIR}" \
    "${Q8_DIR}" \
    "${SAMPLE_DIR}" \
    "${SYNTHED_DIR}"
}

init_conda() {
  if ! command -v conda >/dev/null 2>&1; then
    for conda_sh in \
      "${HOME}/miniconda3/etc/profile.d/conda.sh" \
      "${HOME}/anaconda3/etc/profile.d/conda.sh" \
      "/opt/homebrew/Caskroom/miniforge/base/etc/profile.d/conda.sh" \
      "/opt/homebrew/Caskroom/miniconda/base/etc/profile.d/conda.sh" \
      "/opt/anaconda3/etc/profile.d/conda.sh"
    do
      if [[ -f "${conda_sh}" ]]; then
        # shellcheck disable=SC1090
        source "${conda_sh}"
        break
      fi
    done
  fi

  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
  else
    die "conda command not found. Run from a shell with conda initialized."
  fi
}

activate_train_env() {
  conda activate "${TRAIN_ENV}"
}

activate_synth_env() {
  conda activate "${SYNTH_ENV}"
}

group_for_fold() {
  local fold="$1"
  if [[ "${fold}" -lt 0 || "${fold}" -gt 4 ]]; then
    die "Unsupported fold=${fold}. Use folds 0..4."
  fi
  printf '%s\n' "${FOLD_GROUPS[${fold}]}"
}

src_checkpoint_for_fold() {
  local fold="$1"
  local group
  group="$(group_for_fold "${fold}")"
  local ckpt="${SRC_CKPT_ROOT}/${SRC_CKPT_STEM}_fold${fold}_${group}.pt"
  [[ -f "${ckpt}" ]] || die "Source checkpoint not found: ${ckpt}"
  printf '%s\n' "${ckpt}"
}

run_name() {
  local fold="$1"
  printf '%s_fold%s\n' "${RUN_TAG}" "${fold}"
}

synth_prefix() {
  local fold="$1"
  printf '%s-fold%s\n' "${SYNTH_PREFIX_BASE}" "${fold}"
}

ported_checkpoint_path() {
  local fold="$1"
  printf '%s/har_wisdm_final_%s_%s_fold%s.pth.tar\n' \
    "${PRETRAINED_DIR}" "${MODEL}" "${INIT_LABEL}" "${fold}"
}

qat_checkpoint_path() {
  local fold="$1"
  printf '%s/%s-qat-best.pth.tar\n' "${QAT_DIR}" "$(synth_prefix "${fold}")"
}

q8_checkpoint_path() {
  local fold="$1"
  printf '%s/%s-q8.pth.tar\n' "${Q8_DIR}" "$(synth_prefix "${fold}")"
}

q8_resnet_reluids_checkpoint_path() {
  local fold="$1"
  printf '%s/%s-q8-reluids.pth.tar\n' "${Q8_DIR}" "$(synth_prefix "${fold}")"
}

generated_yaml_path() {
  local fold="${1:-0}"
  printf '%s/%s-fold%s.generated.yaml\n' "${YAML_GENERATED_DIR}" "${YAML_BASE}" "${fold}"
}

fixed_yaml_path() {
  printf '%s/%s.yaml\n' "${YAML_FIXED_DIR}" "${YAML_BASE}"
}

deploy_yaml_path() {
  local fold="$1"
  printf '%s/%s.yaml\n' "${YAML_DEPLOY_DIR}" "$(synth_prefix "${fold}")"
}

sample_path() {
  local fold="$1"
  printf '%s/sample_wisdm_fold%s.npy\n' "${SAMPLE_DIR}" "${fold}"
}

latest_run_dir() {
  local name="$1"
  local latest
  latest="$(ls -td "${LOG_DIR}/${name}___"* 2>/dev/null | head -1 || true)"
  printf '%s\n' "${latest}"
}

latest_qat_best_checkpoint() {
  local fold="$1"
  local name dir ckpt
  name="$(run_name "${fold}")"
  dir="$(latest_run_dir "${name}")"
  if [[ -z "${dir}" ]]; then
    return 1
  fi
  ckpt="${dir}/${name}_qat_best.pth.tar"
  [[ -f "${ckpt}" ]] || return 1
  printf '%s\n' "${ckpt}"
}

normalize_1d_pool_dilation() {
  local yaml="$1"

  [[ -f "${yaml}" ]] || return 0
  python - "${yaml}" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
fixed = text.replace("pool_dilation: [1]", "pool_dilation: [1, 1]")
if fixed != text:
    path.write_text(fixed, encoding="utf-8")
PY
}

set_yaml_dataset() {
  local yaml="$1"
  local fold="${2:-0}"

  [[ -f "${yaml}" ]] || return 0
  python - "${yaml}" "${fold}" <<'PY'
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
fold = sys.argv[2]
text = path.read_text(encoding="utf-8")
text = re.sub(r"^dataset: .*$", f"dataset: wisdm_fold{fold}", text, flags=re.MULTILINE)
text = re.sub(r"# output shape: \(\d+,\)", "# output shape: (18,)", text)
path.write_text(text, encoding="utf-8")
PY
}

seed_fixed_yaml_from_generated() {
  local fold="${1:-0}"
  local src dst
  src="$(generated_yaml_path "${fold}")"
  dst="$(fixed_yaml_path)"

  if [[ -f "${dst}" && "${FORCE_SEED_FIXED_YAML:-0}" != "1" ]]; then
    return 0
  fi

  if [[ -n "${KNOWN_FIXED_YAML:-}" && -f "${KNOWN_FIXED_YAML}" ]]; then
    cp "${KNOWN_FIXED_YAML}" "${dst}"
    set_yaml_dataset "${dst}" "${fold}"
    echo "Seeded fixed YAML from known HAR manual fix: ${dst}"
  else
    [[ -f "${src}" ]] || die "Generated YAML not found: ${src}"
    cp "${src}" "${dst}"
    set_yaml_dataset "${dst}" "${fold}"
    echo "Seeded fixed YAML from generated candidate: ${dst}"
  fi
  normalize_1d_pool_dilation "${dst}"
}

validate_fixed_yaml() {
  local yaml="$1"

  [[ -f "${yaml}" ]] || die "Fixed YAML missing: ${yaml}"
  normalize_1d_pool_dilation "${yaml}"
  grep -qx "arch: ${AI8X_ARCH}" "${yaml}" || \
    die "Fixed YAML ${yaml} does not declare arch: ${AI8X_ARCH}"
  grep -Eq '^dataset: wisdm_fold[0-4]$' "${yaml}" || \
    die "Fixed YAML ${yaml} must contain a dataset: wisdm_foldN line"
}

prepare_uart_project() {
  local prefix="$1"
  local app_dir="${SYNTHED_DIR}/${prefix}/${prefix}"

  [[ -d "${app_dir}" ]] || die "Synthesized app directory not found: ${app_dir}"
  [[ -f "${app_dir}/cnn.c" ]] || die "Missing ${app_dir}/cnn.c"
  [[ -f "${app_dir}/cnn.h" ]] || die "Missing ${app_dir}/cnn.h"
  [[ -f "${app_dir}/weights.h" ]] || die "Missing ${app_dir}/weights.h"

  cp "${TRAIN_ROOT}/pipeline/har_tiny_uart_main.c" "${app_dir}/main.c"
  cp "${TRAIN_ROOT}/pipeline/send_har_tiny_uart_sample.py" "${app_dir}/send_har_tiny_uart_sample.py"

  cat > "${app_dir}/project.mk" <<EOF
# Build name for the UART-driven HAR demo.
PROJECT = ${prefix}-uart
EOF

  echo "Prepared UART project: ${app_dir}"
}
