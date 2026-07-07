#!/usr/bin/env bash
# Run test inference (update.py) and write Kaggle submission files.
#
# Each job is a pipe-separated string with 26 fields — same format as
# scripts/validation/compare_checkpoints.sh:
#
#   "ckpt | label | n_layers | reranking | infer_shape | load_shape | k1_intra | k1_inter | k2 | lambda | sr_scale | aqe | aqe_k | aqe_alpha | transformer_type | pre_cf | diffusion | clip_sf | cam_norm_mode | cam_norm_iters | clip_soft_alpha | class_dist_norm | ocr_speed | per_class_rrk | c004_flip | use_part_tokens"
#
# Usage:
#   bash scripts/infer.sh
#   bash scripts/infer.sh "ckpt | label | 2 | caj | 320,192 | 320,192 | 3 | 30 | 5 | 0.10 | | | | | | | | | off | | | | | | | "

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CONFIG="${CONFIG:-config/UrbanElementsReID_test.yml}"
OUT_DIR="${OUT_DIR:-models/submissions}"

usage() {
  cat <<'EOF'
Usage: bash scripts/infer.sh [job_string]

Run update.py with a pipe-separated inference job (26 fields, same as
scripts/validation/compare_checkpoints.sh):

  ckpt | label | n_layers | reranking | infer_shape | load_shape |
  k1_intra | k1_inter | k2 | lambda | sr_scale | aqe | aqe_k | aqe_alpha |
  transformer_type | pre_cf | diffusion | clip_sf | cam_norm_mode |
  cam_norm_iters | clip_soft_alpha | class_dist_norm | ocr_speed |
  per_class_rrk | c004_flip | use_part_tokens

Examples:
  bash scripts/infer.sh
  bash scripts/infer.sh "models/model/part_attention_vit_36.pth | ep36_base | 2 | caj | 320,192 | 320,192 | 3 | 30 | 5 | 0.10 | | | | | | | | | off | | | | | | | "

Environment:
  CONFIG   config file (default: config/UrbanElementsReID_test.yml)
  OUT_DIR  submission output directory (default: models/submissions)
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

# ── default jobs (edit or pass a job string on the command line) ─────────────
DEFAULT_CKPT="${DEFAULT_CKPT:-models/model/best_phase10new_ep25_uam_merged.pth}"

JOBS=(
  # fields: ckpt | label | n_layers | rrk | infer | load | k1i | k1I | k2 | lam | sr | aqe | aqe_k | aqe_a | ttype | pre_cf | diff | clip_sf | cam_norm_mode | cam_norm_iters | clip_soft_alpha | class_dist_norm | ocr_speed | per_class_rrk | c004_flip | use_part_tokens
  "$DEFAULT_CKPT | best_phase10new_ep25_uam_merged | 2 | caj | 320,192 | 320,192 | 3 | 30 | 5 | 0.10 | | | | | | | | | off | | | | | | | "
)

if [[ $# -gt 0 ]]; then
  JOBS=("$1")
fi

mkdir -p "$OUT_DIR"

run_job() {
  local JOB="$1"

  IFS='|' read -r CKPT LABEL N_LAYERS RERANKING INFER_SHAPE LOAD_SHAPE \
                     CAJ_K1_INTRA CAJ_K1_INTER CAJ_K2 CAJ_LAMBDA SR_SCALE \
                     AQE AQE_K AQE_ALPHA TRANSFORMER_TYPE PRE_CF DIFFUSION CLIP_SF_VAL \
                     CAM_NORM_MODE CAM_NORM_ITERS \
                     CLIP_SOFT_ALPHA CLASS_DIST_NORM OCR_SPEED \
                     PER_CLASS_RRK C004_FLIP USE_PART_TOKENS <<< "$JOB"

  CKPT=$(echo "$CKPT" | xargs)
  LABEL=$(echo "$LABEL" | xargs)
  N_LAYERS=$(echo "$N_LAYERS" | xargs)
  RERANKING=$(echo "$RERANKING" | xargs)
  INFER_SHAPE=$(echo "$INFER_SHAPE" | xargs)
  LOAD_SHAPE=$(echo "$LOAD_SHAPE" | xargs)
  CAJ_K1_INTRA=$(echo "${CAJ_K1_INTRA:-3}" | xargs)
  CAJ_K1_INTER=$(echo "${CAJ_K1_INTER:-30}" | xargs)
  CAJ_K2=$(echo "${CAJ_K2:-5}" | xargs)
  CAJ_LAMBDA=$(echo "${CAJ_LAMBDA:-0.1}" | xargs)
  SR_SCALE=$(echo "${SR_SCALE:-}" | xargs)
  AQE=$(echo "${AQE:-}" | xargs)
  AQE_K=$(echo "${AQE_K:-5}" | xargs)
  AQE_ALPHA=$(echo "${AQE_ALPHA:-3.0}" | xargs)
  TRANSFORMER_TYPE=$(echo "${TRANSFORMER_TYPE:-}" | xargs)
  PRE_CF=$(echo "${PRE_CF:-}" | xargs)
  DIFFUSION=$(echo "${DIFFUSION:-}" | xargs)
  CLIP_SF_VAL=$(echo "${CLIP_SF_VAL:-}" | xargs)
  CAM_NORM_MODE=$(echo "$CAM_NORM_MODE" | xargs); CAM_NORM_MODE=${CAM_NORM_MODE:-off}
  CAM_NORM_ITERS=$(echo "$CAM_NORM_ITERS" | xargs); CAM_NORM_ITERS=${CAM_NORM_ITERS:-2}
  CLIP_SOFT_ALPHA=$(echo "$CLIP_SOFT_ALPHA" | xargs); CLIP_SOFT_ALPHA=${CLIP_SOFT_ALPHA:-0}
  CLASS_DIST_NORM=$(echo "$CLASS_DIST_NORM" | xargs); CLASS_DIST_NORM=${CLASS_DIST_NORM:-0}
  OCR_SPEED=$(echo "$OCR_SPEED" | xargs)
  PER_CLASS_RRK=$(echo "${PER_CLASS_RRK:-}" | xargs)
  C004_FLIP=$(echo "${C004_FLIP:-}" | xargs)
  USE_PART_TOKENS=$(echo "${USE_PART_TOKENS:-}" | xargs)

  if [[ -z "$LABEL" ]]; then
    echo "ERROR: job label is required (field 2)" >&2
    exit 1
  fi

  if [[ ! -f "$CKPT" ]]; then
    echo "SKIP — checkpoint not found: $CKPT ($LABEL)" >&2
    return 0
  fi

  if [[ -n "$SR_SCALE" && "$SR_SCALE" != "0" ]]; then
    echo "WARN — sr_scale=$SR_SCALE ignored (update.py has no --sr support)" >&2
  fi

  local IH IW LH LW
  IFS=',' read -r IH IW <<< "$INFER_SHAPE"
  IFS=',' read -r LH LW <<< "$LOAD_SHAPE"

  local TRACK="${OUT_DIR}/${LABEL}.txt"

  local ARGS=(
    --config_file "$CONFIG"
    --track "$TRACK"
    --n_layers "$N_LAYERS"
    --reranking "$RERANKING"
    --caj_k1_intra "$CAJ_K1_INTRA"
    --caj_k1_inter "$CAJ_K1_INTER"
    --caj_k2 "$CAJ_K2"
    --caj_lambda "$CAJ_LAMBDA"
    --cam_norm_mode "$CAM_NORM_MODE"
    --cam_norm_iters "$CAM_NORM_ITERS"
  )

  if [[ -n "$AQE" && "$AQE" != "0" ]]; then
    ARGS+=(--aqe 1 --aqe_k "$AQE_K" --aqe_alpha "$AQE_ALPHA")
  fi
  if [[ -n "$PRE_CF" && "$PRE_CF" != "0" ]]; then
    ARGS+=(--pre_class_filter 1)
  fi
  if [[ -n "$DIFFUSION" && "$DIFFUSION" != "0" ]]; then
    ARGS+=(--diffusion 1)
  fi
  if [[ -n "$CLIP_SF_VAL" ]]; then
    ARGS+=(--clip_subtype_filter "$CLIP_SF_VAL")
  fi
  if [[ -n "$CLIP_SOFT_ALPHA" && "$CLIP_SOFT_ALPHA" != "0" ]]; then
    ARGS+=(--clip_soft_alpha "$CLIP_SOFT_ALPHA")
  fi
  if [[ -n "$CLASS_DIST_NORM" && "$CLASS_DIST_NORM" != "0" ]]; then
    ARGS+=(--class_dist_norm 1)
  fi
  if [[ -n "$OCR_SPEED" ]]; then
    if [[ "$OCR_SPEED" == "1" ]]; then
      ARGS+=(--ocr_speed_filter "Urban2026/speed_ocr.json")
    else
      ARGS+=(--ocr_speed_filter "$OCR_SPEED")
    fi
  fi
  if [[ -n "$PER_CLASS_RRK" && "$PER_CLASS_RRK" != "0" ]]; then
    ARGS+=(--per_class_reranking 1)
  fi
  if [[ -n "$C004_FLIP" && "$C004_FLIP" != "0" ]]; then
    ARGS+=(--c004_flip 1)
  fi
  if [[ -n "$USE_PART_TOKENS" && "$USE_PART_TOKENS" != "0" ]]; then
    ARGS+=(--use_part_tokens 1)
  fi

  local CFG_OPTS=(
    "INPUT.SIZE_TRAIN" "[${IH}, ${IW}]"
    "INPUT.SIZE_TEST" "[${IH}, ${IW}]"
    "MODEL.LOAD_SIZE_TRAIN" "[${LH}, ${LW}]"
    "TEST.WEIGHT" "$CKPT"
  )
  if [[ -n "$TRANSFORMER_TYPE" ]]; then
    CFG_OPTS+=("MODEL.TRANSFORMER_TYPE" "$TRANSFORMER_TYPE")
  fi

  echo "==> Inference: $LABEL"
  echo "    checkpoint       : $CKPT"
  echo "    n_layers         : $N_LAYERS"
  echo "    reranking        : $RERANKING"
  echo "    infer_shape      : $INFER_SHAPE"
  echo "    load_shape       : $LOAD_SHAPE"
  echo "    caj              : k1_intra=$CAJ_K1_INTRA  k1_inter=$CAJ_K1_INTER  k2=$CAJ_K2  lambda=$CAJ_LAMBDA"
  echo "    aqe              : ${AQE:-off}  k=${AQE_K}  alpha=${AQE_ALPHA}"
  echo "    transformer_type : ${TRANSFORMER_TYPE:-default (ViT-L)}"
  echo "    pre_class_filter : ${PRE_CF:-off}"
  echo "    diffusion        : ${DIFFUSION:-off}"
  echo "    clip_subtype_sf  : ${CLIP_SF_VAL:-off}"
  echo "    cam_norm_mode    : ${CAM_NORM_MODE:-off}  iters=${CAM_NORM_ITERS}"
  echo "    clip_soft_alpha  : ${CLIP_SOFT_ALPHA:-0}"
  echo "    class_dist_norm  : ${CLASS_DIST_NORM:-0}"
  echo "    ocr_speed        : ${OCR_SPEED:-off}"
  echo "    per_class_rrk    : ${PER_CLASS_RRK:-off}"
  echo "    c004_flip        : ${C004_FLIP:-off}"
  echo "    use_part_tokens  : ${USE_PART_TOKENS:-off}"
  echo "    output           : $TRACK"

  python update.py "${ARGS[@]}" "${CFG_OPTS[@]}"

  echo "==> Done: $LABEL"
  echo "    submission : $TRACK"
  echo "    csv        : ${TRACK%.txt}_submission.csv"
  echo ""
}

for JOB in "${JOBS[@]}"; do
  run_job "$JOB"
done
