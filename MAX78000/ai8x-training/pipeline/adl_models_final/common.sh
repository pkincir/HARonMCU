#!/usr/bin/env bash

# Shared configuration for the final ADL MAX78000 deployment pipeline.
# This file is sourced by the stage scripts; it is not meant to be run directly.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_TRAIN_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEFAULT_SUBMISSION_ROOT="$(cd "${DEFAULT_TRAIN_ROOT}/.." && pwd)"

TRAIN_ROOT="${TRAIN_ROOT:-${DEFAULT_TRAIN_ROOT}}"
SYNTH_ROOT="${SYNTH_ROOT:-${DEFAULT_SUBMISSION_ROOT}/ai8x-synthesis-work}"
FINAL_ROOT="${FINAL_ROOT:-${TRAIN_ROOT}/pipeline/adl_models_final}"
SRC_CKPT_ROOT="${SRC_CKPT_ROOT:-${DEFAULT_SUBMISSION_ROOT}/Training/student/checkpoints/distill_pelin_adl}"

TRAIN_ENV="${TRAIN_ENV:-ai8x-training}"
SYNTH_ENV="${SYNTH_ENV:-ai8x-synthesis}"

MODEL="${MODEL:-tiny}"
RUN_ID="${RUN_ID:-adl_final}"
INIT_LABEL="${INIT_LABEL:-kd}"
RUN_TAG="${RUN_ID}_${MODEL}_${INIT_LABEL}"
SYNTH_PREFIX_BASE="har-adl-final-${MODEL}"

FIRST_CONV_SCALE="${FIRST_CONV_SCALE:-1.0}"
LR="${LR:-1e-4}"
EPOCHS="${EPOCHS:-60}"
BATCH_SIZE="${BATCH_SIZE:-50}"
WORKERS="${WORKERS:-0}"
SEED="${SEED:-1}"
SELECT_BEST_BY="${SELECT_BEST_BY:-top1}"
SAVE_SAMPLE_INDEX="${SAVE_SAMPLE_INDEX:-10}"

FOLDS_LIST="${FOLDS_LIST:-0 1 2 3 4 5 6}"
read -r -a FOLDS <<< "${FOLDS_LIST}"
FOLD_SUBJECTS=(f1 f2 f3 m1 m2 m3 m4)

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
      ;;
    small)
      AI8X_ARCH="ai85harsmall"
      PORT_ARCH="small"
      KNOWN_FIXED_YAML="${TRAIN_ROOT}/har_small_scratch_fold0.yaml"
      ;;
    resnet)
      AI8X_ARCH="ai85harresnet"
      PORT_ARCH="resnet"
      KNOWN_FIXED_YAML="${TRAIN_ROOT}/har_resnet_scratch_fold0.yaml"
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

subject_for_fold() {
  local fold="$1"
  if [[ "${fold}" -lt 0 || "${fold}" -gt 6 ]]; then
    die "Unsupported fold=${fold}. Use folds 0..6."
  fi
  printf '%s\n' "${FOLD_SUBJECTS[${fold}]}"
}

src_checkpoint_for_fold() {
  local fold="$1"
  local subject
  subject="$(subject_for_fold "${fold}")"

  shopt -s nullglob
  local matches=("${SRC_CKPT_ROOT}/distill_${MODEL}_"*"_fold${fold}_${subject}.pt")
  shopt -u nullglob

  if [[ "${#matches[@]}" -ne 1 ]]; then
    printf 'Expected exactly one source checkpoint for MODEL=%s fold=%s subject=%s, found %s:\n' \
      "${MODEL}" "${fold}" "${subject}" "${#matches[@]}" >&2
    printf '  %s\n' "${matches[@]:-}" >&2
    exit 1
  fi

  printf '%s\n' "${matches[0]}"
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
  printf '%s/har_adl_final_%s_%s_fold%s.pth.tar\n' \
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
  printf '%s/%s-fold%s.generated.yaml\n' "${YAML_GENERATED_DIR}" "${SYNTH_PREFIX_BASE}" "${fold}"
}

fixed_yaml_path() {
  printf '%s/%s.yaml\n' "${YAML_FIXED_DIR}" "${SYNTH_PREFIX_BASE}"
}

deploy_yaml_path() {
  local fold="$1"
  printf '%s/%s.yaml\n' "${YAML_DEPLOY_DIR}" "$(synth_prefix "${fold}")"
}

sample_path() {
  local fold="$1"
  printf '%s/sample_adl_fold%s.npy\n' "${SAMPLE_DIR}" "${fold}"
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

seed_fixed_yaml_from_known() {
  local dst
  dst="$(fixed_yaml_path)"

  if [[ -f "${dst}" && "${FORCE_SEED_FIXED_YAML:-0}" != "1" ]]; then
    return 0
  fi

  [[ -f "${KNOWN_FIXED_YAML}" ]] || die "Known fixed YAML not found: ${KNOWN_FIXED_YAML}"
  cp "${KNOWN_FIXED_YAML}" "${dst}"
  echo "Seeded fixed YAML from previous manual fix: ${dst}"
}

validate_fixed_yaml() {
  local yaml="$1"

  [[ -f "${yaml}" ]] || die "Fixed YAML missing: ${yaml}"
  grep -qx "arch: ${AI8X_ARCH}" "${yaml}" || \
    die "Fixed YAML ${yaml} does not declare arch: ${AI8X_ARCH}"
  grep -Eq '^dataset: adl_fold[0-6]$' "${yaml}" || \
    die "Fixed YAML ${yaml} must contain a dataset: adl_foldN line"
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
