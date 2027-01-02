#!/usr/bin/env bash
# V2.4 Stage-1 Standalone Cloud Benchmark (No Training):
#   1) 140-game Seed-C symmetric full-game paired benchmark (reusing yesterday's A_raw/B_cur/C_wide/E_critic cache if present)
#   2) Zero-leak & trajectory continuity sanity check + 200-position stratified mid-game comeback takeover benchmark
set -euo pipefail

REPO_DIR="${REPO_DIR:-/root/autodl-tmp/pokemon-stage7-guard}"
OUT_DIR="${1:-/root/autodl-tmp/v24-stage1-eval}"
POLICY_CKPT="${POLICY_CKPT:-/root/autodl-tmp/v2-full-r3/backup_u127_56pct.pt}"
VALUE_CKPT="${VALUE_CKPT:-/root/autodl-tmp/v2-full-r2/value-selected/best.pt}"
PREV_SEARCH_JSON="${PREV_SEARCH_JSON:-/root/autodl-tmp/v2-u127-search-eval/u127_search_vs_raw_140.json}"
COMEBACK_DATASET="${COMEBACK_DATASET:-training/v2/data/comeback_200.json.gz}"

STEP_BUDGET_MS="${STEP_BUDGET_MS:-4500}"
ENDGAME_BUDGET_MS="${ENDGAME_BUDGET_MS:-7000}"
FULL_WORKERS="${FULL_WORKERS:-14}"
COMEBACK_WORKERS="${COMEBACK_WORKERS:-16}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

cd "$REPO_DIR"
mkdir -p "$OUT_DIR"

log() {
  printf "[%s] %s\n" "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

if [[ ! -f "$POLICY_CKPT" ]]; then
  echo "[ERROR] Missing u127 policy checkpoint: $POLICY_CKPT" >&2
  exit 1
fi
if [[ ! -f "$VALUE_CKPT" ]]; then
  echo "[ERROR] Missing R2 ValueNet checkpoint: $VALUE_CKPT" >&2
  exit 1
fi
if [[ ! -f "$COMEBACK_DATASET" ]]; then
  echo "[ERROR] Missing comeback dataset: $COMEBACK_DATASET (did v24-stage1-patch.tar.gz extract cleanly?)" >&2
  exit 1
fi

GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n 1 || echo 'CPU-only')"
DEV_FLAG="cuda"
if [[ "$GPU_INFO" == "CPU-only" ]]; then
  DEV_FLAG="cpu"
fi

log "=== V2.4 Stage-1 Cloud Search & Comeback Takeover Benchmark ==="
log "GPU=$GPU_INFO | device=$DEV_FLAG | budget=${STEP_BUDGET_MS}ms/${ENDGAME_BUDGET_MS}ms | out=$OUT_DIR"
log "Policy=$POLICY_CKPT | Value=$VALUE_CKPT"

# ---------------------------------------------------------------------------
# Step 0: 10-second cloud runtime sanity gate (continuity + TV==0 zero-leak)
# ---------------------------------------------------------------------------
log "[Step 0/2] Verifying SearchEnv snapshot continuity & hidden-card zero-leak invariance..."
python3 -m training.v2.comeback_takeover verify \
  --policy "$POLICY_CKPT" \
  --dataset "$COMEBACK_DATASET" \
  --device "$DEV_FLAG"

# ---------------------------------------------------------------------------
# Step 1: 140-game Seed-C Full-Game Paired Search Benchmark
#   If $PREV_SEARCH_JSON exists, reuses A_raw,B_cur_search,C_wide_search,E_online_critic
#   and only simulates F_v24_halving,G_v24_halving_dual (~15 min instead of ~50 min)!
# ---------------------------------------------------------------------------
REUSE_ARGS=()
FULL_ARMS="A_raw,B_cur_search,C_wide_search,F_v24_halving,G_v24_halving_dual"
if [[ -f "$PREV_SEARCH_JSON" ]]; then
  log "[Step 1/2] Found cached 140-game baseline JSON: $PREV_SEARCH_JSON (reusing cached arms!)"
  REUSE_ARGS=(--reuse-json "$PREV_SEARCH_JSON")
  FULL_ARMS="A_raw,B_cur_search,C_wide_search,E_online_critic,F_v24_halving,G_v24_halving_dual"
else
  log "[Step 1/2] No cached 140-game JSON at $PREV_SEARCH_JSON; running 5 arms fresh."
fi

python3 -m training.v2.eval_search_vs_raw \
  --policy "$POLICY_CKPT" \
  --value "$VALUE_CKPT" \
  --arms "$FULL_ARMS" \
  --decks all11 \
  --cross-matchups core \
  --pairs-per-seed 1 \
  --step-budget-ms "$STEP_BUDGET_MS" \
  --endgame-budget-ms "$ENDGAME_BUDGET_MS" \
  --workers "$FULL_WORKERS" \
  --chunk-size 2 \
  --device "$DEV_FLAG" \
  "${REUSE_ARGS[@]}" \
  --out "$OUT_DIR/u127_v24_search_140.json"

# ---------------------------------------------------------------------------
# Step 2: 200-position Stratified Mid-Game Comeback Takeover Paired Benchmark
# ---------------------------------------------------------------------------
log "[Step 2/2] Running 200-position stratified mid-game comeback takeover benchmark..."
python3 -m training.v2.comeback_takeover eval \
  --dataset "$COMEBACK_DATASET" \
  --split all \
  --policy "$POLICY_CKPT" \
  --value "$VALUE_CKPT" \
  --arms "A_raw,B_cur_search,C_wide_search,F_v24_halving,G_v24_halving_dual" \
  --step-budget-ms "$STEP_BUDGET_MS" \
  --endgame-budget-ms "$ENDGAME_BUDGET_MS" \
  --workers "$COMEBACK_WORKERS" \
  --chunk-size 2 \
  --device "$DEV_FLAG" \
  --out "$OUT_DIR/u127_v24_comeback_200.json"

log "=== ALL V2.4 STAGE-1 BENCHMARKS COMPLETED SUCCESSFULLY! ==="
log "Reports saved to:"
log "  1) $OUT_DIR/u127_v24_search_140.json"
log "  2) $OUT_DIR/u127_v24_comeback_200.json"
