#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASE_ROOT="${BASE_ROOT:?Set BASE_ROOT to the VPTTA OPTIC directory}"
DATASET_ROOT="${DATASET_ROOT:?Set DATASET_ROOT to the fundus dataset root}"
MODEL_ROOT="${MODEL_ROOT:?Set MODEL_ROOT to the source checkpoints}"
PYTHON="${PYTHON:-python}"
RUNNER="${REPO_ROOT}/apsa/fundus/apsa_optic.py"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/fundus}"
GPU="${GPU:-0}"
SOURCES="${SOURCES:-RIM_ONE_r3 REFUGE ORIGA REFUGE_Valid Drishti_GS}"

for path in "${BASE_ROOT}" "${DATASET_ROOT}" "${MODEL_ROOT}" "${RUNNER}"; do
  [[ -e "${path}" ]] || { echo "Missing required path: ${path}" >&2; exit 2; }
done

# Resolve caller-relative paths before switching to the OPTIC checkout.
BASE_ROOT="$(cd "${BASE_ROOT}" && pwd)"
DATASET_ROOT="$(cd "${DATASET_ROOT}" && pwd)"
MODEL_ROOT="$(cd "${MODEL_ROOT}" && pwd)"
mkdir -p "${OUTPUT_ROOT}"
OUTPUT_ROOT="$(cd "${OUTPUT_ROOT}" && pwd)"
if [[ "${PYTHON}" == */* && "${PYTHON}" != /* ]]; then
  PYTHON="${PWD}/${PYTHON}"
fi

# Table 4 uses one short stream per source and the same RPR rule for every source.
COMMON=(
  --dataset_root "${DATASET_ROOT}"
  --model_root "${MODEL_ROOT}"
  --device cuda:0
  --eval_split test
  --image_size 512
  --batch_size 1
  --iters 1
  --rounds 1
  --num_workers 0
  --enable_gate
  --gate_margin 0.02
  --gate_min_improve 0.00
  --use_prompt_ema
  --ema_m 0.90
  --postprocess_cc
  --use_adaptive_od_prior
  --w_prior 0.0
  --w_cup_prior 0.0
  --w_inside 0.25
  --w_clip 0.0
  --prior_sigma 0.22
  --prior_use_roi_weight 1
  --roi_w_min 0.05
  --roi_w_gamma 1.0
  --pp_disc_thr 0.45
  --pp_cup_thr 0.0
  --pp_cup_target_ratio 0.18
  --pp_disc_cc_mode largest
  --pp_cup_cc_mode largest
)

run_source() {
  local source="$1"
  local outdir="${OUTPUT_ROOT}/${source}"
  [[ ! -e "${outdir}" ]] || { echo "Refusing to overwrite ${outdir}" >&2; return 2; }
  mkdir -p "${outdir}"
  echo "[run] ${source} on visible GPU ${GPU}"
  (
    cd "${BASE_ROOT}"
    env CUDA_VISIBLE_DEVICES="${GPU}" \
      PYTHONPATH="${BASE_ROOT}:${PYTHONPATH:-}" \
      "${PYTHON}" -u "${RUNNER}" \
      --Source_Dataset "${source}" \
      --path_save_log "${outdir}" \
      "${COMMON[@]}"
  )
}

read -r -a source_list <<< "${SOURCES}"
for source in "${source_list[@]}"; do
  case "${source}" in
    RIM_ONE_r3|REFUGE|ORIGA|REFUGE_Valid|Drishti_GS) run_source "${source}" ;;
    *) echo "Unknown source domain: ${source}" >&2; exit 2 ;;
  esac
done

echo "[done] ${OUTPUT_ROOT}"
