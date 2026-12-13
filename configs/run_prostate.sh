#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASE_ROOT="${BASE_ROOT:?Set BASE_ROOT to an APSA-compatible PASS checkout}"
PYTHON="${PYTHON:-python}"
RUNNER="${REPO_ROOT}/apsa/prostate/apsa_prostate.py"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/prostate}"
CLIP_PRIOR_ROOT="${CLIP_PRIOR_ROOT:-${BASE_ROOT}/data/MRI_prostate/clip_priors}"
GPU="${GPU:-0}"
DOMAINS="${DOMAINS:-BMC I2CVB UCL BIDMC HK}"
EXP_NAME="${EXP_NAME:-apsa_paper}"

for path in "${BASE_ROOT}" "${CLIP_PRIOR_ROOT}"; do
  [[ -d "${path}" ]] || { echo "Missing required directory: ${path}" >&2; exit 2; }
done
[[ -f "${RUNNER}" ]] || { echo "Missing runner: ${RUNNER}" >&2; exit 2; }

# Resolve paths relative to the caller before switching to the PASS checkout.
BASE_ROOT="$(cd "${BASE_ROOT}" && pwd)"
CLIP_PRIOR_ROOT="$(cd "${CLIP_PRIOR_ROOT}" && pwd)"
mkdir -p "${OUTPUT_ROOT}"
OUTPUT_ROOT="$(cd "${OUTPUT_ROOT}" && pwd)"
if [[ "${PYTHON}" == */* && "${PYTHON}" != /* ]]; then
  PYTHON="${PWD}/${PYTHON}"
fi
PYTHON_PREFIX="$("${PYTHON}" -c 'import sys; print(sys.prefix)')"
RUNTIME_LIBRARY_PATH="${PYTHON_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

BASE_ARGS=(
  --model Tent_EMA
  --arch unet_2d_sptta
  --override_batch_size 16
  --override_optim_steps 3
  --reset_mode from_target
  --use_vida --vida_rank 64 --vida_hka_hidden 128
  --train_prompt --train_data_adaptor --train_vida
  --lr_prompt 1e-3 --lr_data 1e-3 --lr_vida 1e-4 --lr_bn 1e-2
  --clip_guided --require_clip_prior
  --clip_prior_root "${CLIP_PRIOR_ROOT}"
  --clip_prior_kind ellip --clip_ellip_sym
  --clip_loc_lambda 0.02
  --clip_bce_lambda 0.01
  --clip_bce_gamma 1.2
  --clip_entropy_weighted --clip_weight_min 0.05
  --case_rollback
  --case_rollback_metric clip_align
  --case_rollback_margin 0.00
  --case_guard_area_min 0.002 --case_guard_area_max 0.10
  --safe_branch_selector
  --safe_branch_selector_adaptive
  --safe_branch_selector_final_min_gain 0.02
  --manualseed 100
  --save_pre True
  --override_model_episodic 1
  --no-clip_auto_blend --no-clip_auto_weight
  --clip_slice_sigma 3.0 --clip_slice_radius 7
  --post_lcc
)

# Each site starts a fresh process. The student persists across cases within a site.
read -r -a sites <<< "${DOMAINS}"
for domain in "${sites[@]}"; do
  case "${domain}" in
    BMC|I2CVB|UCL|BIDMC|HK) ;;
    *) echo "Unknown prostate site: ${domain}" >&2; exit 2 ;;
  esac
  outdir="${OUTPUT_ROOT}/Tent_EMA_Prostate_RUNMC2${domain}_${EXP_NAME}_sptta"
  log="${OUTPUT_ROOT}/${domain}.log"
  if find "${outdir}/metrics" -name '*_results.csv' -print -quit 2>/dev/null | grep -q .; then
    echo "[skip] ${domain}"
    continue
  fi
  echo "[run] ${domain} on visible GPU ${GPU}"
  (
    cd "${BASE_ROOT}" || exit 1
    env CUDA_VISIBLE_DEVICES="${GPU}" \
      LD_LIBRARY_PATH="${RUNTIME_LIBRARY_PATH}" \
      PYTHONPATH="${BASE_ROOT}:${PYTHONPATH:-}" \
      "${PYTHON}" -u "${RUNNER}" \
      --gpu 0 \
      --domain "${domain}" \
      --log_folder "${OUTPUT_ROOT}" \
      --exp_name "${EXP_NAME}" \
      "${BASE_ARGS[@]}"
  ) >"${log}" 2>&1 || {
    echo "Prostate run failed for ${domain}. Check ${log}" >&2
    exit 1
  }
done

echo "[done] ${OUTPUT_ROOT}"
