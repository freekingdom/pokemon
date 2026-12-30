#!/usr/bin/env bash
# PTCG AI v2 Cloud Training Pipeline (`tier_b_224`, 5.63M params, 100% pure engine self-play)
#
# Modes:
#   calibrate  (~20-30 min on 1x GPU): verifies real GPU throughput, B1 KL curve, B2 PPO steps/s,
#              and B3 10-aux ValueNet calibration before committing full budget.
#   full       (full B1 -> B2 -> B3 -> B4 + v2 vs v1 paired-seat duel gate).
#
# Usage:
#   bash training/v2/run_v2_cloud_pipeline.sh calibrate /root/autodl-tmp/v2-cal
#   bash training/v2/run_v2_cloud_pipeline.sh full      /root/autodl-tmp/v2-run1
set -euo pipefail

MODE="${1:-calibrate}"
OUT_ROOT="${2:-/root/autodl-tmp/v2-${MODE}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TEACHER_V1="${TEACHER_V1:-models/ppo-stage7-latest.pt}"
VALUE_V1="${VALUE_V1:-models/stage9-value-v3.pt}"
TIER="tier_b_224"
DEVICE="${DEVICE:-cuda}"

# Prevent PyTorch/BLAS CPU thread pools from fighting Node.js env workers on 10-16 vCPU hosts
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

CPU_CORES="$(nproc 2>/dev/null || echo 10)"
mkdir -p "${OUT_ROOT}"
LOG_FILE="${OUT_ROOT}/pipeline.log"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOG_FILE}"
}

# Pre-flight hardware & dependency sanity check
command -v node >/dev/null 2>&1 || { echo "ERROR: node not found in PATH" >&2; exit 1; }
[[ -f "${TEACHER_V1}" ]] || { echo "ERROR: missing v1 teacher ${TEACHER_V1}" >&2; exit 1; }
log "Pre-flight: CPUs=${CPU_CORES} | node=$(node -v) | gpu=$("${PYTHON_BIN}" -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')")"

if [[ "${MODE}" == "calibrate" ]]; then
  B1_GAMES=120; B1_EPOCHS=4; B1_ENVS="${B1_ENVS:-12}"
  B2_STEPS=80000; B2_ENVS="${B2_ENVS:-16}"; B2_ROLLOUT=4096
  B3_GAMES=150; B3_EPOCHS=6; B3_ENVS="${B3_ENVS:-12}"
  B4_GAMES=24; B4_EPOCHS=4; B4_WORKERS="${B4_WORKERS:-4}"; B4_ENVS="${B4_ENVS:-2}"
  B45_EPOCHS=3
  RAW_DUEL_PAIRS=2; SEARCH_DUEL_PAIRS=1; DUEL_WORKERS="${DUEL_WORKERS:-4}"
elif [[ "${MODE}" == "full" ]]; then
  B1_GAMES="${B1_GAMES:-2400}"; B1_EPOCHS="${B1_EPOCHS:-12}"; B1_ENVS="${B1_ENVS:-12}"
  B2_STEPS="${B2_STEPS:-4000000}"; B2_ENVS="${B2_ENVS:-16}"; B2_ROLLOUT=4096
  B3_GAMES="${B3_GAMES:-6000}"; B3_EPOCHS="${B3_EPOCHS:-16}"; B3_ENVS="${B3_ENVS:-12}"
  B4_GAMES="${B4_GAMES:-1000}"; B4_EPOCHS="${B4_EPOCHS:-8}"; B4_WORKERS="${B4_WORKERS:-5}"; B4_ENVS="${B4_ENVS:-2}"
  B45_EPOCHS="${B45_EPOCHS:-6}"
  RAW_DUEL_PAIRS=5; SEARCH_DUEL_PAIRS=3; DUEL_WORKERS="${DUEL_WORKERS:-4}"
else
  echo "Unknown mode: ${MODE} (expected calibrate | full)" >&2
  exit 2
fi

check_gate() {
  local label="$1"
  local json_path="$2"
  local expr="$3"
  "${PYTHON_BIN}" -c "
import json, sys
d = json.load(open(sys.argv[1], encoding='utf-8'))
ok = bool(eval(sys.argv[2], {'d': d}))
print(f'[GATE] {sys.argv[3]}: {\"PASS\" if ok else \"FAIL\"}')
if not ok:
    print(json.dumps(d, ensure_ascii=False, indent=2)[:1200], file=sys.stderr)
    sys.exit(1)
" "${json_path}" "${expr}" "${label}" 2>&1 | tee -a "${LOG_FILE}"
}

log "=== PTCG AI v2 Pipeline (${MODE}) | tier=${TIER} | out=${OUT_ROOT} ==="

log "=== Stage B1: Dual-Encoding Warm-Start Distillation (v8 R2 -> v9 ${TIER}) ==="
if [[ -f "${OUT_ROOT}/b1-distill/best.pt" && -f "${OUT_ROOT}/b1-distill/summary.json" ]]; then
  log "[RESUME] Skipping Stage B1 (found ${OUT_ROOT}/b1-distill/best.pt + summary.json)"
else
  "${PYTHON_BIN}" -m training.v2.distill_v2 \
    --teacher "${TEACHER_V1}" \
    --output "${OUT_ROOT}/b1-distill" \
    --tier "${TIER}" \
    --decks all19 \
    --games "${B1_GAMES}" \
    --envs "${B1_ENVS}" \
    --epochs "${B1_EPOCHS}" \
    --dataset-cache "${OUT_ROOT}/b1-distill/dataset.pt" \
    --device "${DEVICE}" 2>&1 | tee -a "${LOG_FILE}"
fi
check_gate "B1 val_kl reduced & independent val eps" "${OUT_ROOT}/b1-distill/summary.json" \
  "d['bestVal']['kl'] < d['epoch0Val']['kl'] and d['datasetStats'].get('valIndependentEpisodes', 0) >= 1"

log "=== Gate B1: Raw Policy Duel (v2 B1 vs v1 R2 across all19: preset11 + custom8) ==="
if [[ -f "${OUT_ROOT}/gate_b1_duel.json" ]]; then
  log "[RESUME] Skipping Gate B1 (found ${OUT_ROOT}/gate_b1_duel.json)"
else
  "${PYTHON_BIN}" -m training.v2.eval_v2 \
    --cand-policy "${OUT_ROOT}/b1-distill/best.pt" \
    --cand-version v2 \
    --opp-policy "${TEACHER_V1}" \
    --opp-version v1 \
    --decks all19 \
    --pairs-per-deck "${RAW_DUEL_PAIRS}" \
    --workers "${DUEL_WORKERS}" \
    --out "${OUT_ROOT}/gate_b1_duel.json" \
    --device "${DEVICE}" 2>&1 | tee -a "${LOG_FILE}"
fi
if [[ "${MODE}" == "full" ]]; then
  check_gate "B1 Duel stop-loss (truncRate <= 0.25 & winRate >= 0.35)" "${OUT_ROOT}/gate_b1_duel.json" \
    "d['truncationRate'] <= 0.25 and (d['decisiveWinRate'] or 0.0) >= 0.35"
fi

log "=== Stage B2: Pure Self-Play PPO v2 (Dual-Seat Self-Play + League + Frozen B1 Anchor KL) ==="
if [[ -f "${OUT_ROOT}/b2-ppo/best.pt" && -f "${OUT_ROOT}/b2-ppo/summary.json" ]]; then
  log "[RESUME] Skipping Stage B2 (found ${OUT_ROOT}/b2-ppo/best.pt + summary.json)"
else
  "${PYTHON_BIN}" -m training.v2.ppo_v2 \
    --init-checkpoint "${OUT_ROOT}/b1-distill/best.pt" \
    --output "${OUT_ROOT}/b2-ppo" \
    --tier "${TIER}" \
    --v1-anchor "${TEACHER_V1}" \
    --decks all19 \
    --envs "${B2_ENVS}" \
    --total-steps "${B2_STEPS}" \
    --rollout-steps "${B2_ROLLOUT}" \
    --device "${DEVICE}" 2>&1 | tee -a "${LOG_FILE}"
fi

log "=== Gate B2: Independent Raw Policy Duel (v2 B2 vs v1 R2 across all19) ==="
if [[ -f "${OUT_ROOT}/gate_b2_duel.json" ]]; then
  log "[RESUME] Skipping Gate B2 (found ${OUT_ROOT}/gate_b2_duel.json)"
else
  "${PYTHON_BIN}" -m training.v2.eval_v2 \
    --cand-policy "${OUT_ROOT}/b2-ppo/best.pt" \
    --cand-version v2 \
    --opp-policy "${TEACHER_V1}" \
    --opp-version v1 \
    --decks all19 \
    --pairs-per-deck "${RAW_DUEL_PAIRS}" \
    --workers "${DUEL_WORKERS}" \
    --out "${OUT_ROOT}/gate_b2_duel.json" \
    --device "${DEVICE}" 2>&1 | tee -a "${LOG_FILE}"
fi
if [[ "${MODE}" == "full" ]]; then
  check_gate "B2 Duel stop-loss (truncRate <= 0.20 & winRate >= 0.45)" "${OUT_ROOT}/gate_b2_duel.json" \
    "d['truncationRate'] <= 0.20 and (d['decisiveWinRate'] or 0.0) >= 0.45"
fi

log "=== Stage B3: 100% From-Scratch Standalone ValueNet v2 (10-dim Prize-Map Aux) ==="
if [[ -f "${OUT_ROOT}/b3-value/best.pt" && -f "${OUT_ROOT}/b3-value/summary.json" ]]; then
  log "[RESUME] Skipping Stage B3 (found ${OUT_ROOT}/b3-value/best.pt + summary.json)"
else
  "${PYTHON_BIN}" -m training.v2.value_v2 \
    --policy "${OUT_ROOT}/b2-ppo/best.pt" \
    --output "${OUT_ROOT}/b3-value" \
    --tier "${TIER}" \
    --v1-opponent "${TEACHER_V1}" \
    --decks all19 \
    --games "${B3_GAMES}" \
    --envs "${B3_ENVS}" \
    --epochs "${B3_EPOCHS}" \
    --dataset-cache "${OUT_ROOT}/b3-value/dataset.pt" \
    --device "${DEVICE}" 2>&1 | tee -a "${LOG_FILE}"
fi
check_gate "B3 ValueNet independent val & finite BCE" "${OUT_ROOT}/b3-value/summary.json" \
  "d['datasetStats'].get('valIndependentEpisodes', 0) >= 1 and d['bestVal']['overall']['bce'] < 0.72"

log "=== Stage B4: Both-Sides Search ExIt v2 (${B4_WORKERS} workers x ${B4_ENVS} envs + Strong-Search Value Export) ==="
if [[ -f "${OUT_ROOT}/b4-exit/best.pt" && -f "${OUT_ROOT}/b4-exit/summary.json" ]]; then
  log "[RESUME] Skipping Stage B4 (found ${OUT_ROOT}/b4-exit/best.pt + summary.json)"
else
  "${PYTHON_BIN}" -m training.v2.exit_v2 \
    --policy "${OUT_ROOT}/b2-ppo/best.pt" \
    --value "${OUT_ROOT}/b3-value/best.pt" \
    --output "${OUT_ROOT}/b4-exit" \
    --decks all11 \
    --games "${B4_GAMES}" \
    --workers "${B4_WORKERS}" \
    --envs "${B4_ENVS}" \
    --epochs "${B4_EPOCHS}" \
    --dataset-cache "${OUT_ROOT}/b4-exit/dataset.pt" \
    --export-value-dataset "${OUT_ROOT}/b4-exit/value_dataset.pt" \
    --device "${DEVICE}" 2>&1 | tee -a "${LOG_FILE}"
fi

log "=== Stage B4.5: Strong-Search ValueNet v2 Refinement (Non-Regression Guarded) ==="
"${PYTHON_BIN}" -m training.v2.value_v2 \
  --dataset-cache "${OUT_ROOT}/b3-value/dataset.pt" \
  --extra-dataset "${OUT_ROOT}/b4-exit/value_dataset.pt" \
  --extra-weight 2.0 \
  --init-checkpoint "${OUT_ROOT}/b3-value/best.pt" \
  --output "${OUT_ROOT}/b4-value-refined" \
  --tier "${TIER}" \
  --epochs "${B45_EPOCHS}" \
  --lr 1e-4 \
  --lr-end 1e-5 \
  --device "${DEVICE}" 2>&1 | tee -a "${LOG_FILE}"
check_gate "B4.5 ValueNet non-regression (bestVal BCE <= epoch0Val BCE)" "${OUT_ROOT}/b4-value-refined/summary.json" \
  "d['bestVal']['overall']['bce'] <= d['epoch0Val']['overall']['bce'] + 1e-6"

log "=== Final Gate: Timed Search Duel (v2 B4+B4.5 vs v1 R2+V3 across all19, ${DUEL_WORKERS} workers) ==="
"${PYTHON_BIN}" -m training.v2.eval_v2 \
  --cand-policy "${OUT_ROOT}/b4-exit/best.pt" \
  --cand-value "${OUT_ROOT}/b4-value-refined/best.pt" \
  --cand-version v2 \
  --opp-policy "${TEACHER_V1}" \
  --opp-value "${VALUE_V1}" \
  --opp-version v1 \
  --decks all19 \
  --pairs-per-deck "${SEARCH_DUEL_PAIRS}" \
  --workers "${DUEL_WORKERS}" \
  --search \
  --out "${OUT_ROOT}/gate_final_duel.json" \
  --device "${DEVICE}" 2>&1 | tee -a "${LOG_FILE}"
check_gate "Final Duel low failedBranches (<=3/game) & low truncation (<=0.25)" "${OUT_ROOT}/gate_final_duel.json" \
  "d['candFailedBranches'] <= max(5, int(d['games'] * 3)) and d['truncationRate'] <= 0.25"
if [[ "${MODE}" == "full" ]]; then
  check_gate "Final Duel strength (overall >= 0.50, preset11 >= 0.50, custom8 >= 0.45)" "${OUT_ROOT}/gate_final_duel.json" \
    "(d['decisiveWinRate'] or 0.0) >= 0.50 and (d['presetWinRate'] or 0.0) >= 0.50 and (d['customWinRate'] or 0.0) >= 0.45"
fi

log "=== PTCG AI v2 Pipeline (${MODE}) COMPLETE! ==="
