#!/usr/bin/env bash
# scripts/compare_checkpoints.sh
#
# Run local_val.py for a configurable list of (checkpoint × inference-config)
# jobs and print a comparison table.
#
# Each entry in JOBS is a pipe-separated string with 26 fields:
#
#   "ckpt | label | n_layers | reranking | infer_shape | load_shape | k1_intra | k1_inter | k2 | lambda | sr_scale | aqe | aqe_k | aqe_alpha | transformer_type | pre_cf | diffusion | clip_sf | cam_norm_mode | cam_norm_iters | clip_soft_alpha | class_dist_norm | ocr_speed | per_class_rrk | c004_flip | use_part_tokens"
#
#   ckpt             — path to the .pth file
#   label            — short name shown in the table (no spaces, ≤38 chars)
#   n_layers         — CLS fusion depth (2 = best-submission default)
#   reranking        — 'caj' or 'standard'
#   infer_shape      — H,W at inference  (e.g. 256,192 or 320,192)
#   load_shape       — H,W the checkpoint was trained at (for pos_embed interpolation)
#                      Use same as infer_shape when no interpolation needed.
#   k1_intra         — CAJ: k1 for same-camera pairs  (ignored for 'standard')
#   k1_inter         — CAJ: k1 for cross-camera pairs (ignored for 'standard')
#   k2               — CAJ: second-pass neighbourhood size
#   lambda           — CAJ: blend weight (0=pure Jaccard, 1=pure cosine)
#   sr_scale         — Super-resolution scale: 2 or 4 (Real-ESRGAN / LANCZOS fallback)
#                      Leave empty or 0 to disable SR.
#   aqe              — Alpha Query Expansion: 1=enabled, empty/0=disabled
#   aqe_k            — AQE: number of top gallery neighbors (default 5)
#   aqe_alpha        — AQE: similarity weighting exponent   (default 3.0)
#   transformer_type — backbone type override (empty = ViT-L from config_file default)
#                      e.g. vit_huge_patch14_224_TransReID
#   pre_cf           — pre-class-filter before reranking: 1=on, empty/0=off
#   diffusion        — gallery-manifold diffusion before reranking: 1=on, empty/0=off
#   clip_sf          — CLIP sign sub-type filter: path to sign_subtypes.json, or empty=off
#                      Build the cache first: python scripts/build_clip_subtypes.py
#   cam_norm_mode    — camera normalisation mode: empty/off=disabled,
#                      joint=q+g combined (Kaggle-validated),
#                      split=q-centroid from queries only,
#                      iter=apply joint n_iter times,
#                      class=per-(camera×class) centroid
#   cam_norm_iters   — passes for mode=iter (default 2, ignored otherwise)
#   clip_soft_alpha  — soft CLIP penalty alpha (empty/0=off, e.g. 0.5)
#                      requires clip_sf field to provide the subtype cache
#   class_dist_norm  — per-class distance z-score normalisation (empty/0=off, 1=on)
#   ocr_speed        — OCR speed-limit filter: empty=off, 1=auto path, or full path
#   per_class_rrk    — per-class CAJ: empty/0=off, 1=run CAJ independently per class
#                      (class-pure k-NN; only effective when reranking=caj)
#   c004_flip        — c004 query mirror trick: empty/0=off, 1=horizontally flip
#                      every camid==4 image at test time (1st-place direction trick)
#   use_part_tokens  — append 3 PAT part tokens to CLS-fusion descriptor:
#                      empty/0=off, 1=on. Only effective when n_layers > 0.
#
# ── How to add a new experiment ─────────────────────────────────────────────
#
#   1. Append a line to JOBS (all 10 fields required).
#   2. Give it a unique label.
#   3. Missing .pth files are skipped cleanly.
#
# Examples of what you can vary per row:
#   - Different checkpoints at the same config  → compare epochs
#   - Same checkpoint, vary k1_inter            → CAJ sensitivity sweep
#   - Same checkpoint at different infer_shapes → shape sweep
#   - Same checkpoint with caj vs standard      → reranking sweep
#
# Usage:
#   bash scripts/compare_checkpoints.sh
#
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── logging ──────────────────────────────────────────────────────────────────
# All output is tee'd to:
#   models/local_val_logs/summary_<timestamp>.txt   — the comparison table
#   models/local_val_logs/<label>_<timestamp>.txt   — full local_val.py output
#                                                     for each individual run
LOG_DIR="models/local_val_logs"
mkdir -p "$LOG_DIR"
TS=$(date +"%Y%m%d_%H%M%S")
SUMMARY_LOG="${LOG_DIR}/summary_${TS}.txt"
# Redirect all script output to both the terminal and the summary log file.
exec > >(tee -a "$SUMMARY_LOG") 2>&1
echo "Run started: $(date)"
echo "Summary log: $SUMMARY_LOG"
echo ""
# ─────────────────────────────────────────────────────────────────────────────

# ── Kaggle calibration ───────────────────────────────────────────────────────
#
# Only include points from the SAME model family (same training run).
# Mixing different models into one calibration produces misleading predictions.
#
# Currently only one reliable point exists for the original best model:
#   orig_ep25  raw=73.01%  → Kaggle 0.17190
#
# A linear fit requires ≥2 points.  Once a second submission is made using the
# same original checkpoint (e.g. a CAJ sweep variant), add it here:
#   CALIBRATION="73.01:0.17190,<new_rawmAP>:<new_kaggle>"
#
CALIBRATION=""   # disabled until a second calibration point is available
# ─────────────────────────────────────────────────────────────────────────────

# ── jobs: "ckpt | label | n_layers | reranking | infer_shape | load_shape | k1_intra | k1_inter | k2 | lambda | sr_scale | aqe | aqe_k | aqe_alpha | transformer_type | pre_cf | diffusion | clip_sf | cam_norm_mode | cam_norm_iters | clip_soft_alpha | class_dist_norm | ocr_speed | per_class_rrk | c004_flip | use_part_tokens" ──
#
# Shorthand used in labels:
#   i{N}  = k1_intra=N    I{N}  = k1_inter=N
#   k{N}  = k2=N          l{N}  = lambda×100  (e.g. l10 = 0.10)
#   aqe{K}a{A} = AQE with k=K, alpha=A  (e.g. aqe5a3 = k=5, alpha=3.0)
#   pcf   = pre_class_filter    diff = diffusion
#   pcr   = per_class_reranking flip = c004_flip   pt = use_part_tokens
#
BEST="models/model/best_phase10new_ep25_uam_merged.pth"

# ── Phase 2 checkpoint — update this path once the retrain completes ─────────
# Set to the best epoch from: models/model_phase2/part_attention_vit_<ep>.pth
# Pick the epoch with highest local val mAP (EVAL_PERIOD=5, so ep60/65/70…)
PHASE2=""   # e.g. "models/model_phase2/part_attention_vit_ep100.pth"

CLIP_SF="Urban2026/sign_subtypes.json"   # built by: python scripts/build_clip_subtypes.py

JOBS=(
  # fields: ckpt | label | n_layers | rrk | infer | load | k1i | k1I | k2 | lam | sr | aqe | aqe_k | aqe_a | ttype | pre_cf | diff | clip_sf | cam_norm_mode | cam_norm_iters | clip_soft_alpha | class_dist_norm | ocr_speed | per_class_rrk | c004_flip | use_part_tokens

  "$BEST | ep25_baseline              | 2 | caj | 256,192 | 320,192 |  3 | 30 |  5 | 0.10 |   |   |   |     |   |   |   |   | off |   |   |   |   |   |   |  "

  "$BEST | ep25_cam_j_ocr             | 2 | caj | 256,192 | 320,192 |  3 | 30 |  5 | 0.10 |   |   |   |     |   |   |   |   | joint |   |   |   | 1 |   |   |  "
)
# ─────────────────────────────────────────────────────────────────────────────

# Columns:
#  [A] mAP@100 (reranked)  — Kaggle pipeline, but inflated due to seen data
#  [B] rawmAP (cosine)     — less memorisation-sensitive; more honest signal
#  [D] gap                 — intra-inter cosine similarity; geometry quality
#  [E] cam_probe           — camera centroid-NN accuracy (↓ = more cam-invariant)
#  [F] pred_K              — linear Kaggle score prediction (from CALIBRATION)
printf "\n%-38s %10s %10s %8s %8s %8s %8s %10s %8s\n" \
  "label" "mAP(rrk)" "mAP(raw)" "R@1" "R@5" "R@10" "gap" "cam_probe" "pred_K"
printf "%0.s─" {1..120}
printf "\n"

for JOB in "${JOBS[@]}"; do
  # parse the 26 pipe-separated fields; xargs strips surrounding whitespace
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
  CAJ_K1_INTRA=$(echo "${CAJ_K1_INTRA:-3}"   | xargs)
  CAJ_K1_INTER=$(echo "${CAJ_K1_INTER:-30}"  | xargs)
  CAJ_K2=$(echo       "${CAJ_K2:-5}"         | xargs)
  CAJ_LAMBDA=$(echo   "${CAJ_LAMBDA:-0.1}"   | xargs)
  SR_SCALE=$(echo     "${SR_SCALE:-}"        | xargs)   # empty = no SR
  AQE=$(echo          "${AQE:-}"             | xargs)   # empty/0 = no AQE
  AQE_K=$(echo        "${AQE_K:-5}"          | xargs)
  AQE_ALPHA=$(echo    "${AQE_ALPHA:-3.0}"    | xargs)
  TRANSFORMER_TYPE=$(echo "${TRANSFORMER_TYPE:-}" | xargs)  # empty = ViT-L default
  PRE_CF=$(echo       "${PRE_CF:-}"          | xargs)   # empty/0 = no pre-class-filter
  DIFFUSION=$(echo    "${DIFFUSION:-}"       | xargs)   # empty/0 = no diffusion
  CLIP_SF_VAL=$(echo  "${CLIP_SF_VAL:-}"     | xargs)   # empty = no CLIP sub-type filter
  CAM_NORM_MODE=$(echo    "$CAM_NORM_MODE"    | xargs); CAM_NORM_MODE=${CAM_NORM_MODE:-off}
  CAM_NORM_ITERS=$(echo  "$CAM_NORM_ITERS"   | xargs); CAM_NORM_ITERS=${CAM_NORM_ITERS:-2}
  CLIP_SOFT_ALPHA=$(echo "$CLIP_SOFT_ALPHA"  | xargs); CLIP_SOFT_ALPHA=${CLIP_SOFT_ALPHA:-0}
  CLASS_DIST_NORM=$(echo "$CLASS_DIST_NORM"  | xargs); CLASS_DIST_NORM=${CLASS_DIST_NORM:-0}
  OCR_SPEED=$(echo       "$OCR_SPEED"        | xargs)  # empty = off
  PER_CLASS_RRK=$(echo   "${PER_CLASS_RRK:-}"   | xargs)  # empty/0 = off
  C004_FLIP=$(echo       "${C004_FLIP:-}"       | xargs)  # empty/0 = off
  USE_PART_TOKENS=$(echo "${USE_PART_TOKENS:-}" | xargs)  # empty/0 = off

  # Build optional SR args
  SR_ARGS=()
  if [[ -n "$SR_SCALE" && "$SR_SCALE" != "0" ]]; then
    SR_ARGS=(--sr --sr_scale "$SR_SCALE")
  fi

  # Build optional AQE args
  AQE_ARGS=()
  if [[ -n "$AQE" && "$AQE" != "0" ]]; then
    AQE_ARGS=(--aqe --aqe_k "$AQE_K" --aqe_alpha "$AQE_ALPHA")
  fi

  # Build optional transformer_type args
  TTYPE_ARGS=()
  if [[ -n "$TRANSFORMER_TYPE" ]]; then
    TTYPE_ARGS=(--transformer_type "$TRANSFORMER_TYPE")
  fi

  # Build optional pre_class_filter / diffusion flags
  PCF_ARGS=()
  if [[ -n "$PRE_CF" && "$PRE_CF" != "0" ]]; then
    PCF_ARGS=(--pre_class_filter)
  fi

  DIFF_ARGS=()
  if [[ -n "$DIFFUSION" && "$DIFFUSION" != "0" ]]; then
    DIFF_ARGS=(--diffusion)
  fi

  # Build optional CLIP sub-type filter args
  CLIP_SF_ARGS=()
  if [[ -n "$CLIP_SF_VAL" ]]; then
    CLIP_SF_ARGS=(--clip_subtype_filter "$CLIP_SF_VAL")
  fi

  # Build optional camera-norm args
  CAM_NORM_ARGS=()
  if [[ -n "$CAM_NORM_MODE" && "$CAM_NORM_MODE" != "off" ]]; then
    CAM_NORM_ARGS=(--cam_norm_mode "$CAM_NORM_MODE" --cam_norm_iters "$CAM_NORM_ITERS")
  fi

  # Build soft CLIP args (requires clip_sf to be set too)
  CLIP_SOFT_ARGS=()
  if [[ -n "$CLIP_SOFT_ALPHA" && "$CLIP_SOFT_ALPHA" != "0" ]]; then
    CLIP_SOFT_ARGS=(--clip_soft_alpha "$CLIP_SOFT_ALPHA")
  fi

  # Build per-class dist normalisation arg
  CDN_ARGS=()
  if [[ -n "$CLASS_DIST_NORM" && "$CLASS_DIST_NORM" != "0" ]]; then
    CDN_ARGS=(--class_dist_norm)
  fi

  # Build OCR speed-limit filter args
  OCR_ARGS=()
  if [[ -n "$OCR_SPEED" ]]; then
    if [[ "$OCR_SPEED" == "1" ]]; then
      OCR_ARGS=(--ocr_speed_filter "Urban2026/speed_ocr.json")
    else
      OCR_ARGS=(--ocr_speed_filter "$OCR_SPEED")
    fi
  fi

  # Build per-class CAJ flag (only meaningful when reranking=caj)
  PCR_ARGS=()
  if [[ -n "$PER_CLASS_RRK" && "$PER_CLASS_RRK" != "0" ]]; then
    PCR_ARGS=(--per_class_reranking)
  fi

  # Build c004-flip flag (1st-place direction-alignment trick)
  FLIP_ARGS=()
  if [[ -n "$C004_FLIP" && "$C004_FLIP" != "0" ]]; then
    FLIP_ARGS=(--c004_flip)
  fi

  # Build use-part-tokens flag (only meaningful when n_layers > 0)
  PT_ARGS=()
  if [[ -n "$USE_PART_TOKENS" && "$USE_PART_TOKENS" != "0" ]]; then
    PT_ARGS=(--use_part_tokens)
  fi

  if [[ ! -f "$CKPT" ]]; then
    printf "%-38s  SKIP — not found\n" "$LABEL"
    continue
  fi

  RUN_LOG="${LOG_DIR}/${LABEL}_${TS}.txt"

  # Temporarily disable exit-on-error so a failing python run is caught
  # by EXIT_CODE rather than killing the whole script.
  EXIT_CODE=0
  OUT=$(python local_val.py \
    --checkpoint    "$CKPT" \
    --n_layers      "$N_LAYERS" \
    --reranking     "$RERANKING" \
    --infer_shape   "$INFER_SHAPE" \
    --load_shape    "$LOAD_SHAPE" \
    --caj_k1_intra  "$CAJ_K1_INTRA" \
    --caj_k1_inter  "$CAJ_K1_INTER" \
    --caj_k2        "$CAJ_K2" \
    --caj_lambda    "$CAJ_LAMBDA" \
    --calibration   "$CALIBRATION" \
    "${SR_ARGS[@]}" \
    "${AQE_ARGS[@]}" \
    "${TTYPE_ARGS[@]}" \
    "${PCF_ARGS[@]}" \
    "${DIFF_ARGS[@]}" \
    "${CLIP_SF_ARGS[@]}" \
    "${CAM_NORM_ARGS[@]}" \
    "${CLIP_SOFT_ARGS[@]}" \
    "${CDN_ARGS[@]}" \
    "${OCR_ARGS[@]}" \
    "${PCR_ARGS[@]}" \
    "${FLIP_ARGS[@]}" \
    "${PT_ARGS[@]}" 2>&1) || EXIT_CODE=$?

  # always save the full run output regardless of success/failure
  {
    echo "=== $LABEL  $(date) ==="
    echo "  checkpoint       : $CKPT"
    echo "  n_layers         : $N_LAYERS"
    echo "  reranking        : $RERANKING"
    echo "  infer_shape      : $INFER_SHAPE"
    echo "  load_shape       : $LOAD_SHAPE"
    echo "  caj              : k1_intra=$CAJ_K1_INTRA  k1_inter=$CAJ_K1_INTER  k2=$CAJ_K2  lambda=$CAJ_LAMBDA"
    echo "  sr_scale         : ${SR_SCALE:-none}"
    echo "  aqe              : ${AQE:-off}  k=${AQE_K}  alpha=${AQE_ALPHA}"
    echo "  transformer_type : ${TRANSFORMER_TYPE:-default (ViT-L)}"
    echo "  pre_class_filter : ${PRE_CF:-off}"
    echo "  diffusion        : ${DIFFUSION:-off}"
    echo "  clip_subtype_sf  : ${CLIP_SF_VAL:-off}"
    echo "  cam_norm_mode    : ${CAM_NORM_MODE:-off}  iters=${CAM_NORM_ITERS}"
    echo "  clip_soft_alpha  : ${CLIP_SOFT_ALPHA:-0}"
    echo "  class_dist_norm  : ${CLASS_DIST_NORM:-0}"
    echo "  ocr_speed        : ${OCR_SPEED:-off}"
    echo "  per_class_rrk    : ${PER_CLASS_RRK:-off}"
    echo "  c004_flip        : ${C004_FLIP:-off}"
    echo "  use_part_tokens  : ${USE_PART_TOKENS:-off}"
    echo ""
    echo "$OUT"
    echo ""
  } > "$RUN_LOG"

  if [[ $EXIT_CODE -ne 0 ]]; then
    printf "%-38s  ERROR (see %s)\n" "$LABEL" "$RUN_LOG"
    continue
  fi

  # [A] reranked mAP@100  (|| true: grep returns 1 on no-match; pipefail would kill script)
  MAP=$(echo "$OUT"  | grep "mAP@100"            | head -1 | awk '{print $3}' || true)
  R1=$( echo "$OUT"  | grep "Rank-1"             | head -1 | awk '{print $3}' || true)
  R5=$( echo "$OUT"  | grep "Rank-5"             | head -1 | awk '{print $3}' || true)
  R10=$(echo "$OUT"  | grep "Rank-10"            | head -1 | awk '{print $3}' || true)
  # [B] raw cosine mAP@100
  RMAP=$(echo "$OUT" | grep "\[B\]" -A3          | grep "mAP@100" | awk '{print $3}' || true)
  # [D] separation gap
  GAP=$( echo "$OUT" | grep "Separation gap"     | awk '{print $4}' || true)
  # [E] camera probe accuracy (↓ = more camera-invariant; GRL pushes this down)
  CAM_PROBE=$(echo "$OUT" | grep ">> Cam probe:" | awk '{print $4}' || true)
  [[ -z "$CAM_PROBE" ]] && CAM_PROBE="n/a"
  # [F] predicted Kaggle score — empty when CALIBRATION="" (disabled)
  PRED_K=$(echo "$OUT" | grep ">> Predicted Kaggle:" | awk '{print $4}' || true)
  [[ -z "$PRED_K" ]] && PRED_K="n/a"

  printf "%-38s %10s %10s %8s %8s %8s %8s %10s %8s\n" \
    "$LABEL" "$MAP" "$RMAP" "$R1" "$R5" "$R10" "$GAP" "$CAM_PROBE" "$PRED_K"
done

printf "\n"
printf "Columns explained:\n"
printf "  mAP(rrk)  — reranked mAP@100 (Kaggle pipeline; inflated due to seen data)\n"
printf "  mAP(raw)  — raw cosine mAP@100 (less memorisation-sensitive)\n"
printf "  gap       — intra-inter cosine sim gap (embedding quality; higher=better)\n"
printf "  cam_probe — centroid-NN camera accuracy (lower=more cam-invariant; GRL↓)\n"
printf "  pred_K    — predicted Kaggle score (n/a until CALIBRATION has ≥2 points)\n"
printf "\nCAJ sweep label key:\n"
printf "  i{N}=k1_intra  I{N}=k1_inter  k{N}=k2  l{N}=lambda×100\n"
printf "  Baseline: i3_I30_k5_l10  (Kaggle 0.17190)\n"
printf "\nTo enable Kaggle score prediction, add a second calibration point:\n"
printf "  CALIBRATION=\"73.01:0.17190,<new_rawmAP>:<new_kaggle_score>\"\n"
printf "  (only use points from the same model family — the original ep25 checkpoint)\n"
printf "\nSummary saved to : %s\n" "$SUMMARY_LOG"
printf "Per-run logs in  : %s/  (full per-class breakdown inside)\n\n" "$LOG_DIR"
