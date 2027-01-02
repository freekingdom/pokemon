#!/usr/bin/env bash
set -euo pipefail

# PTCG AI v2.2 Iterative Continuation Pipeline (Non-Destructive: writes to v2-full-r2/)
#
# Usage:
#   bash training/v2/run_v22_pipeline.sh [smoke|phase_a|phase_b|full] [OUT_ROOT] [R1_ROOT]
#
# Phases:
#   phase_a : 24,000-game multiprocess ValueNet collection + scratch vs finetune A/B + ValueNet Gate
#   phase_b : 2,000-game weighted Iter-2 ExIt (full search) + ValueNet refinement + Final Gates
#   full    : phase_a -> phase_b end-to-end
#   smoke   : tiny CPU/GPU end-to-end sanity check (all scripts + gates in ~2-3 min)
#
# Recommended cloud launch (disconnect-proof!):
#   setsid nohup bash training/v2/run_v22_pipeline.sh phase_a /root/autodl-tmp/v2-full-r2 /root/autodl-tmp/v2-full-r1 \
#     < /dev/null > /root/autodl-tmp/v2-full-r2-nohup.log 2>&1 &

MODE="${1:-phase_a}"
OUT_ROOT="${2:-/root/autodl-tmp/v2-full-r2}"
R1_ROOT="${3:-/root/autodl-tmp/v2-full-r1}"
TIER="${TIER:-tier_b_224}"
DEVICE="${DEVICE:-auto}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

R1_POLICY="${R1_POLICY:-${R1_ROOT}/b4-exit/best.pt}"
R1_B2_POLICY="${R1_B2_POLICY:-${R1_ROOT}/b2-ppo/best.pt}"
R1_VALUE="${R1_VALUE:-${R1_ROOT}/b4-value-refined/best.pt}"

TEACHER_V1="${TEACHER_V1:-/root/autodl-tmp/stage9-exit-r2/best.pt}"
if [[ ! -f "${TEACHER_V1}" ]]; then
  TEACHER_V1="models/ppo-stage7-latest.pt"
fi
VALUE_V1="${VALUE_V1:-/root/autodl-tmp/stage9-value-v3/best.pt}"
if [[ ! -f "${VALUE_V1}" ]]; then
  VALUE_V1="models/stage9-value-v3.pt"
fi

# Prevent accidentally overwriting v2-full-r1!
if [[ "$(realpath -m "${OUT_ROOT}" 2>/dev/null || echo "${OUT_ROOT}")" == "$(realpath -m "${R1_ROOT}" 2>/dev/null || echo "${R1_ROOT}")" ]]; then
  echo "[ERROR] OUT_ROOT (${OUT_ROOT}) must be a separate directory from R1_ROOT (${R1_ROOT})!"
  exit 1
fi

CPUS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)"
if [[ "${MODE}" == "smoke" ]]; then
  VAL_GAMES=12
  VAL_WORKERS=2
  VAL_ENVS=2
  VAL_EPOCHS=2
  VAL_FT_EPOCHS=2
  EXIT_GAMES=2
  EXIT_WORKERS=2
  EXIT_ENVS=1
  EXIT_EPOCHS=2
  EXIT_MAX_STEPS=40
  EXIT_STEP_BUDGET_MS=150
  REFINE_EPOCHS=2
  DUEL_PAIRS=1
  DUEL_DECKS="preset-gholdengo,preset-dragapult"
  DUEL_WORKERS=2
  DUEL_MAX_STEPS=40
  DUEL_STEP_BUDGET_MS=150
else
  VAL_GAMES="${VAL_GAMES:-24000}"
  EXIT_GAMES="${EXIT_GAMES:-2000}"
  VAL_EPOCHS="${VAL_EPOCHS:-12}"
  VAL_FT_EPOCHS="${VAL_FT_EPOCHS:-10}"
  EXIT_EPOCHS="${EXIT_EPOCHS:-8}"
  EXIT_MAX_STEPS="${EXIT_MAX_STEPS:-550}"
  EXIT_STEP_BUDGET_MS="${EXIT_STEP_BUDGET_MS:-0}"
  REFINE_EPOCHS="${REFINE_EPOCHS:-6}"
  DUEL_PAIRS="${DUEL_PAIRS:-3}"
  DUEL_DECKS="${DUEL_DECKS:-all19}"
  DUEL_MAX_STEPS="${DUEL_MAX_STEPS:-550}"
  DUEL_STEP_BUDGET_MS="${DUEL_STEP_BUDGET_MS:-1800}"
  if (( CPUS >= 22 )); then
    VAL_WORKERS="${VAL_WORKERS:-8}"
    VAL_ENVS="${VAL_ENVS:-8}"
    EXIT_WORKERS="${EXIT_WORKERS:-8}"
    EXIT_ENVS="${EXIT_ENVS:-2}"
    DUEL_WORKERS="${DUEL_WORKERS:-10}"
  elif (( CPUS >= 14 )); then
    VAL_WORKERS="${VAL_WORKERS:-6}"
    VAL_ENVS="${VAL_ENVS:-8}"
    EXIT_WORKERS="${EXIT_WORKERS:-6}"
    EXIT_ENVS="${EXIT_ENVS:-2}"
    DUEL_WORKERS="${DUEL_WORKERS:-6}"
  else
    VAL_WORKERS="${VAL_WORKERS:-4}"
    VAL_ENVS="${VAL_ENVS:-6}"
    EXIT_WORKERS="${EXIT_WORKERS:-4}"
    EXIT_ENVS="${EXIT_ENVS:-2}"
    DUEL_WORKERS="${DUEL_WORKERS:-4}"
  fi
fi

# Deck weights calibrated directly from gate_final_duel_v21.json:
# Highest weights on weakest main decks (Gholdengo 33%, Froslass 33%, Fire 33%) + complex combo decks!
VAL_DECK_WEIGHTS="${VAL_DECK_WEIGHTS:-preset-gholdengo=2.2,preset-froslass=2.2,preset-fire=2.0,preset-dragapult=1.8,preset-gardevoir=1.8,preset-eevee-box=1.8,preset-raging-bolt=1.6,preset-n-zoroark=1.6,preset-selfdestruct-dragapult=1.5,preset-festival=1.4,preset-joltik=1.2}"
EXIT_DECK_WEIGHTS="${EXIT_DECK_WEIGHTS:-preset-gholdengo=2.2,preset-froslass=2.2,preset-fire=2.0,preset-dragapult=1.8,preset-gardevoir=1.8,preset-eevee-box=1.8,preset-raging-bolt=1.5,preset-n-zoroark=1.5,preset-selfdestruct-dragapult=1.3,preset-festival=1.2,preset-joltik=1.0}"

mkdir -p "${OUT_ROOT}"
LOG_FILE="${OUT_ROOT}/pipeline_v22.log"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOG_FILE}"
}

check_gate() {
  local label="$1"
  local path="$2"
  local expr="$3"
  "${PYTHON_BIN}" - "$label" "$path" "$expr" <<'PY'
import json, sys
label, path, expr = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(path, 'r', encoding='utf-8'))
ok = bool(eval(expr, {'__builtins__': {'abs': abs, 'min': min, 'max': max, 'len': len, 'int': int, 'float': float}}, {'d': d}))
print(f"[GATE] {label}: {'PASS' if ok else 'FAIL'}", flush=True)
if not ok:
    print(f"  Inspect: {path}", flush=True)
    sys.exit(2)
PY
}

# Pre-flight checks
NODE_VER="$(node -v 2>/dev/null || echo 'MISSING')"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo 'CPU')"
log "Pre-flight: mode=${MODE} | CPUs=${CPUS} | node=${NODE_VER} | gpu=${GPU_NAME} | out=${OUT_ROOT}"
df -h "${OUT_ROOT}" 2>/dev/null | tee -a "${LOG_FILE}" || true

for req_f in "${R1_POLICY}" "${R1_VALUE}" "${TEACHER_V1}" "${VALUE_V1}"; do
  if [[ ! -f "${req_f}" ]]; then
    log "[ERROR] Required checkpoint missing: ${req_f}"
    exit 1
  fi
done

ALT_V2_ARGS=()
if [[ -f "${R1_B2_POLICY}" ]]; then
  ALT_V2_ARGS=(--alt-v2-opponent "${R1_B2_POLICY}" --alt-v2-mix-ratio 0.20)
  log "Using multi-skill opponent mix: B4 (60%) + B2 (20%) + v1 (20%)"
else
  log "B2 checkpoint not found (${R1_B2_POLICY}); using B4 (75%) + v1 (25%)"
fi

run_phase_a() {
  local val_ds="${OUT_ROOT}/value-expanded/dataset.pt"
  local r1_exit_val="${R1_ROOT}/b4-exit/value_dataset.pt"
  local extra_args=()
  if [[ -f "${r1_exit_val}" ]]; then
    extra_args=(--extra-dataset "${r1_exit_val}" --extra-weight 2.0)
    log "Found R1 strong-search value export (${r1_exit_val}); will mix at weight=2.0"
  fi

  log "=== V2.2 Phase A.1: Collect ${VAL_GAMES}-Game Expanded ValueNet Dataset (${VAL_WORKERS}w x ${VAL_ENVS}e) ==="
  if [[ -f "${val_ds}" ]]; then
    log "[RESUME] Found existing ${val_ds} (skipping collection)"
  else
    "${PYTHON_BIN}" -m training.v2.value_v2 \
      --policy "${R1_POLICY}" \
      --v1-opponent "${TEACHER_V1}" \
      --v1-mix-ratio 0.20 \
      ${ALT_V2_ARGS[@]+"${ALT_V2_ARGS[@]}"} \
      --output "${OUT_ROOT}/value-expanded" \
      --decks all19 \
      --deck-weights "${VAL_DECK_WEIGHTS}" \
      --mirror-prob 0.20 \
      --games "${VAL_GAMES}" \
      --workers "${VAL_WORKERS}" \
      --envs "${VAL_ENVS}" \
      --dataset-cache "${val_ds}" \
      --collect-only \
      --device "${DEVICE}" \
      --seed 202620 2>&1 | tee -a "${LOG_FILE}"
  fi
  df -h "${OUT_ROOT}" 2>/dev/null | tee -a "${LOG_FILE}" || true

  log "=== V2.2 Phase A.2a: Train ValueNet A (From-Scratch, strong regularization) ==="
  if [[ -f "${OUT_ROOT}/value-scratch/best.pt" && -f "${OUT_ROOT}/value-scratch/summary.json" ]]; then
    log "[RESUME] Skipping value-scratch"
  else
    "${PYTHON_BIN}" -m training.v2.value_v2 \
      --output "${OUT_ROOT}/value-scratch" \
      --tier "${TIER}" \
      --dataset-cache "${val_ds}" \
      ${extra_args[@]+"${extra_args[@]}"} \
      --epochs "${VAL_EPOCHS}" \
      --lr 3e-4 \
      --lr-end 2e-5 \
      --weight-decay 3e-3 \
      --dropout 0.18 \
      --label-smoothing 0.05 \
      --early-stop-patience 3 \
      --device "${DEVICE}" \
      --seed 202621 2>&1 | tee -a "${LOG_FILE}"
  fi

  log "=== V2.2 Phase A.2b: Train ValueNet B (Finetune from R1 B4.5, strong regularization) ==="
  if [[ -f "${OUT_ROOT}/value-finetune/best.pt" && -f "${OUT_ROOT}/value-finetune/summary.json" ]]; then
    log "[RESUME] Skipping value-finetune"
  else
    "${PYTHON_BIN}" -m training.v2.value_v2 \
      --output "${OUT_ROOT}/value-finetune" \
      --tier "${TIER}" \
      --init-checkpoint "${R1_VALUE}" \
      --dataset-cache "${val_ds}" \
      ${extra_args[@]+"${extra_args[@]}"} \
      --epochs "${VAL_FT_EPOCHS}" \
      --lr 4e-5 \
      --lr-end 5e-6 \
      --weight-decay 3e-3 \
      --dropout 0.18 \
      --label-smoothing 0.05 \
      --early-stop-patience 3 \
      --device "${DEVICE}" \
      --seed 202622 2>&1 | tee -a "${LOG_FILE}"
  fi

  log "=== V2.2 Phase A.3: Select Best ValueNet (Scratch vs Finetune) ==="
  mkdir -p "${OUT_ROOT}/value-selected"
  "${PYTHON_BIN}" - "${OUT_ROOT}" <<'PY' 2>&1 | tee -a "${LOG_FILE}"
import json, shutil, sys
from pathlib import Path

out = Path(sys.argv[1])
s_a = json.loads((out / 'value-scratch' / 'summary.json').read_text(encoding='utf-8'))
s_b = json.loads((out / 'value-finetune' / 'summary.json').read_text(encoding='utf-8'))

def _score(s):
    ov = (s.get('bestVal') or {}).get('overall') or {}
    mid = ((s.get('bestVal') or {}).get('byPhase') or {}).get('mid') or {}
    # Primary: overall BCE; slight tiebreak toward midgame BCE & ECE
    return float(ov.get('bce', 9.9)), float(mid.get('bce', 9.9)), float(mid.get('ece', 9.9))

sc_a, sc_b = _score(s_a), _score(s_b)
winner_name = 'value-scratch' if sc_a <= sc_b else 'value-finetune'
winner_dir = out / winner_name
shutil.copy2(winner_dir / 'best.pt', out / 'value-selected' / 'best.pt')
sel_report = {
    'winner': winner_name,
    'scratch': {'overall': s_a['bestVal']['overall'], 'mid': s_a['bestVal']['byPhase'].get('mid')},
    'finetune': {'overall': s_b['bestVal']['overall'], 'mid': s_b['bestVal']['byPhase'].get('mid')},
    'selectedCheckpoint': str(out / 'value-selected' / 'best.pt'),
}
(out / 'value-selected' / 'selection.json').write_text(json.dumps(sel_report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'mode': 'v22_value_selection', **sel_report}, ensure_ascii=False), flush=True)
PY

  log "=== V2.2 Phase A.4: Intermediate ValueNet Gate (Fixed B4 Policy + New ValueNet vs v1 R2+V3) ==="
  if [[ -f "${OUT_ROOT}/gate_value_v22.json" ]]; then
    log "[RESUME] Skipping gate_value_v22.json"
  else
    "${PYTHON_BIN}" -m training.v2.eval_v2 \
      --cand-policy "${R1_POLICY}" \
      --cand-value "${OUT_ROOT}/value-selected/best.pt" \
      --cand-version v2 \
      --opp-policy "${TEACHER_V1}" \
      --opp-value "${VALUE_V1}" \
      --opp-version v1 \
      --decks "${DUEL_DECKS}" \
      --pairs-per-deck "${DUEL_PAIRS}" \
      --max-steps "${DUEL_MAX_STEPS}" \
      --step-time-budget-ms "${DUEL_STEP_BUDGET_MS}" \
      --workers "${DUEL_WORKERS}" \
      --search \
      --out "${OUT_ROOT}/gate_value_v22.json" \
      --device "${DEVICE}" 2>&1 | tee -a "${LOG_FILE}"
  fi
  if [[ "${MODE}" != "smoke" ]]; then
    check_gate "Phase A ValueNet Gate (low failedBranches & low truncation)" "${OUT_ROOT}/gate_value_v22.json" \
      "d['candFailedBranches'] <= max(5, int(d['games'] * 3)) and d['truncationRate'] <= 0.25"
  fi
}

run_phase_b() {
  local val_sel="${OUT_ROOT}/value-selected/best.pt"
  local val_ds="${OUT_ROOT}/value-expanded/dataset.pt"
  if [[ ! -f "${val_sel}" ]]; then
    log "[ERROR] Missing ${val_sel} — run phase_a first!"
    exit 1
  fi

  log "=== V2.2 Phase B.1: Iter-2 ExIt (${EXIT_GAMES} weighted all11 games, ${EXIT_WORKERS}w x ${EXIT_ENVS}e, FULL search) ==="
  if [[ -f "${OUT_ROOT}/exit-iter2/best.pt" && -f "${OUT_ROOT}/exit-iter2/summary.json" ]]; then
    log "[RESUME] Skipping exit-iter2"
  else
    "${PYTHON_BIN}" -m training.v2.exit_v2 \
      --policy "${R1_POLICY}" \
      --value "${val_sel}" \
      --output "${OUT_ROOT}/exit-iter2" \
      --decks all11 \
      --deck-weights "${EXIT_DECK_WEIGHTS}" \
      --mirror-prob 0.20 \
      --games "${EXIT_GAMES}" \
      --workers "${EXIT_WORKERS}" \
      --envs "${EXIT_ENVS}" \
      --max-steps "${EXIT_MAX_STEPS}" \
      --step-time-budget-ms "${EXIT_STEP_BUDGET_MS}" \
      --epochs "${EXIT_EPOCHS}" \
      --dataset-cache "${OUT_ROOT}/exit-iter2/dataset.pt" \
      --export-value-dataset "${OUT_ROOT}/exit-iter2/value_dataset.pt" \
      --device "${DEVICE}" \
      --seed 202630 2>&1 | tee -a "${LOG_FILE}"
  fi
  if [[ "${MODE}" != "smoke" ]]; then
    check_gate "Iter-2 ExIt searched_kl & flipped_agree improved" "${OUT_ROOT}/exit-iter2/summary.json" \
      "d['bestVal']['searched_kl'] < d['epoch0Val']['searched_kl'] and d['bestVal']['flipped_agree'] > d['epoch0Val']['flipped_agree']"
  fi
  df -h "${OUT_ROOT}" 2>/dev/null | tee -a "${LOG_FILE}" || true

  log "=== V2.2 Phase B.2: ValueNet v2.2 Strong-Search Refinement ==="
  if [[ -f "${OUT_ROOT}/value-refined/best.pt" && -f "${OUT_ROOT}/value-refined/summary.json" ]]; then
    log "[RESUME] Skipping value-refined"
  else
    "${PYTHON_BIN}" -m training.v2.value_v2 \
      --output "${OUT_ROOT}/value-refined" \
      --tier "${TIER}" \
      --init-checkpoint "${val_sel}" \
      --dataset-cache "${val_ds}" \
      --extra-dataset "${OUT_ROOT}/exit-iter2/value_dataset.pt" \
      --extra-weight 2.0 \
      --epochs "${REFINE_EPOCHS}" \
      --lr 5e-5 \
      --lr-end 5e-6 \
      --weight-decay 3e-3 \
      --dropout 0.18 \
      --label-smoothing 0.05 \
      --early-stop-patience 3 \
      --device "${DEVICE}" \
      --seed 202631 2>&1 | tee -a "${LOG_FILE}"
  fi
  check_gate "V2.2 ValueNet refinement non-regression" "${OUT_ROOT}/value-refined/summary.json" \
    "d['bestVal']['overall']['bce'] <= d['epoch0Val']['overall']['bce'] + 1e-6"

  log "=== V2.2 Phase B.3: Final Raw Policy Duel (v2.2 raw vs v1 R2) ==="
  if [[ ! -f "${OUT_ROOT}/gate_raw_duel_v22.json" ]]; then
    "${PYTHON_BIN}" -m training.v2.eval_v2 \
      --cand-policy "${OUT_ROOT}/exit-iter2/best.pt" \
      --cand-version v2 \
      --opp-policy "${TEACHER_V1}" \
      --opp-version v1 \
      --decks "${DUEL_DECKS}" \
      --pairs-per-deck "${DUEL_PAIRS}" \
      --max-steps "${DUEL_MAX_STEPS}" \
      --workers "${DUEL_WORKERS}" \
      --out "${OUT_ROOT}/gate_raw_duel_v22.json" \
      --device "${DEVICE}" 2>&1 | tee -a "${LOG_FILE}"
  fi

  log "=== V2.2 Phase B.4: Final Timed Search Duel (v2.2 vs v1 R2+V3) ==="
  if [[ ! -f "${OUT_ROOT}/gate_final_duel_v22.json" ]]; then
    "${PYTHON_BIN}" -m training.v2.eval_v2 \
      --cand-policy "${OUT_ROOT}/exit-iter2/best.pt" \
      --cand-value "${OUT_ROOT}/value-refined/best.pt" \
      --cand-version v2 \
      --opp-policy "${TEACHER_V1}" \
      --opp-value "${VALUE_V1}" \
      --opp-version v1 \
      --decks "${DUEL_DECKS}" \
      --pairs-per-deck "${DUEL_PAIRS}" \
      --max-steps "${DUEL_MAX_STEPS}" \
      --step-time-budget-ms "${DUEL_STEP_BUDGET_MS}" \
      --workers "${DUEL_WORKERS}" \
      --search \
      --out "${OUT_ROOT}/gate_final_duel_v22.json" \
      --device "${DEVICE}" 2>&1 | tee -a "${LOG_FILE}"
  fi
  if [[ "${MODE}" != "smoke" ]]; then
    check_gate "Final V2.2 Duel low failedBranches & low truncation" "${OUT_ROOT}/gate_final_duel_v22.json" \
      "d['candFailedBranches'] <= max(5, int(d['games'] * 3)) and d['truncationRate'] <= 0.25"
  fi
}

case "${MODE}" in
  smoke)
    run_phase_a
    run_phase_b
    ;;
  phase_a)
    run_phase_a
    ;;
  phase_b)
    run_phase_b
    ;;
  full)
    run_phase_a
    run_phase_b
    ;;
  *)
    echo "Unknown mode: ${MODE} (expected smoke|phase_a|phase_b|full)"
    exit 1
    ;;
esac

log "=== PTCG AI v2.2 Pipeline (${MODE}) COMPLETE! ==="
