#!/usr/bin/env bash
set -euo pipefail

# PTCG AI v2.3 Long-Horizon League PPO Pipeline (Non-Destructive: writes to v2-full-r3/)
#
# Usage:
#   bash training/v2/run_v23_ppo.sh [smoke|full] [OUT_ROOT] [R1_ROOT]
#
# Core upgrades over R1 B2 PPO:
#   1. Starts cleanly from R1 B2 PPO (`61.07%` raw / `60.42%` cross vs v1; NEVER uses discarded Iter-2 ExIt!)
#   2. v1-proven Transaction-Level Joint-Path PPO (`--ppo-mode transaction --cancel-credit repeat_joint --cancel-zero-entropy`):
#      - Discounts GAE ONCE per resolved engine action (`gamma=0.995` over ~35 actions = 0.84 retention, zero mid-menu V(s') noise!)
#      - Clips the joint multi-step path ratio `exp(sum_t (new_lp - old_lp))` once per action & normalizes vLoss/entropy/anchorKL by `/ sizes`
#      - Uncentered RMS advantage scaling (`scale_advantages`): unfavored cross-matchups NEVER shift neutral/bad moves positive!
#      - Cancelled rollback credit isolation + zero entropy on cancelled paths
#   3. Strict critic-only warmup (`50k` steps at `critic_warmup_lr=1.5e-4`, trunk + actor frozen bit-for-bit!)
#   4. Gentle fine-tune schedule (`lr=8e-6->2e-6`, `anchor_kl=0.025`, `entropy=0.003->0.001`), dual-anchor league (15% B2 + 15% v1)
#   5. 75% cross-matchup + 25% mirror (`mirror_prob=0.25`) + weighted preset focus, 8M steps
#   6. Automatic 140-game multi-milestone independent-seed symmetric cross+mirror tournament with B2 baseline floor!
#
# Recommended cloud launch (disconnect-proof!):
#   setsid nohup bash training/v2/run_v23_ppo.sh full /root/autodl-tmp/v2-full-r3 /root/autodl-tmp/v2-full-r1 \
#     < /dev/null > /root/autodl-tmp/v2-full-r3-nohup.log 2>&1 &

MODE="${1:-full}"
OUT_ROOT="${2:-/root/autodl-tmp/v2-full-r3}"
R1_ROOT="${3:-/root/autodl-tmp/v2-full-r1}"
TIER="${TIER:-tier_b_224}"
DEVICE="${DEVICE:-auto}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# Detect true container/host allocated core count BEFORE setting OMP_NUM_THREADS=1 (GNU nproc respects OMP_NUM_THREADS!)
CPUS="$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

# Default strictly to clean R1 B2 PPO (`61.07%` vs v1, `55%` vs B4); never point to discarded V2.2 exit-iter2!
INIT_POLICY="${INIT_POLICY:-${R1_ROOT}/b2-ppo/best.pt}"
TEACHER_V1="${TEACHER_V1:-/root/autodl-tmp/stage9-exit-r2/best.pt}"
if [[ ! -f "${TEACHER_V1}" ]]; then
  TEACHER_V1="models/ppo-stage7-latest.pt"
fi

# Prevent accidentally overwriting R1_ROOT!
if [[ "$(realpath -m "${OUT_ROOT}" 2>/dev/null || echo "${OUT_ROOT}")" == "$(realpath -m "${R1_ROOT}" 2>/dev/null || echo "${R1_ROOT}")" ]]; then
  echo "[ERROR] OUT_ROOT (${OUT_ROOT}) must be a separate directory from R1_ROOT (${R1_ROOT})!"
  exit 1
fi

ANCHOR_KL_COEF="${ANCHOR_KL_COEF:-0.025}"

if [[ "${MODE}" == "smoke" ]]; then
  PPO_STEPS=1024
  PPO_ROLLOUT=512
  PPO_ENVS=4
  PPO_CRITIC_WARMUP=512
  PPO_CKPT_EVERY=1
  PPO_STATE_EVERY=1
  PPO_MAX_STEPS=40
  EVAL_DECKS="preset-fire,preset-dragapult"
  EVAL_CROSS="preset-fire:preset-dragapult"
  TOURNEY_PAIRS=1
  TOURNEY_MAX_TRUNC=0.15
  EVAL_PAIRS=1
  EVAL_WORKERS=2
  EVAL_MAX_STEPS=40
else
  PPO_STEPS="${PPO_STEPS:-8000000}"
  PPO_ROLLOUT="${PPO_ROLLOUT:-8192}"
  PPO_CRITIC_WARMUP="${PPO_CRITIC_WARMUP:-50000}"
  PPO_CKPT_EVERY="${PPO_CKPT_EVERY:-50}"
  PPO_STATE_EVERY="${PPO_STATE_EVERY:-10}"
  PPO_MAX_STEPS="${PPO_MAX_STEPS:-550}"
  EVAL_DECKS="${EVAL_DECKS:-all11}"
  EVAL_CROSS="${EVAL_CROSS:-core}"
  TOURNEY_PAIRS="${TOURNEY_PAIRS:-2}"
  TOURNEY_MAX_TRUNC="${TOURNEY_MAX_TRUNC:-0.15}"
  EVAL_PAIRS="${EVAL_PAIRS:-3}"
  EVAL_MAX_STEPS="${EVAL_MAX_STEPS:-550}"
  if (( CPUS >= 22 )); then
    PPO_ENVS="${PPO_ENVS:-24}"
    EVAL_WORKERS="${EVAL_WORKERS:-10}"
  elif (( CPUS >= 14 )); then
    PPO_ENVS="${PPO_ENVS:-16}"
    EVAL_WORKERS="${EVAL_WORKERS:-6}"
  else
    PPO_ENVS="${PPO_ENVS:-12}"
    EVAL_WORKERS="${EVAL_WORKERS:-4}"
  fi
fi

# Weight distribution across all19 (11 presets sum=36.7, 8 custom sum=8.0):
#   ~82.1% games have >=1 preset deck, ~67.8% preset-vs-preset, 90% cross-matchup (mirror_prob=0.10),
#   retaining healthy custom-deck coverage for zero-hardcoding card generalization!
PPO_DECK_WEIGHTS="${PPO_DECK_WEIGHTS:-preset-dragapult=4.0,preset-gardevoir=4.0,preset-raging-bolt=3.5,preset-gholdengo=3.5,preset-fire=3.5,preset-selfdestruct-dragapult=3.5,preset-froslass=3.2,preset-n-zoroark=3.2,preset-eevee-box=3.0,preset-festival=2.8,preset-joltik=2.5}"

mkdir -p "${OUT_ROOT}"
LOG_FILE="${OUT_ROOT}/pipeline_v23.log"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOG_FILE}"
}

NODE_VER="$(node -v 2>/dev/null || echo 'MISSING')"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo 'CPU')"
log "Pre-flight: mode=${MODE} | CPUs=${CPUS} | PPO_ENVS=${PPO_ENVS} | EVAL_WORKERS=${EVAL_WORKERS} | node=${NODE_VER} | gpu=${GPU_NAME} | out=${OUT_ROOT}"
log "Init policy: ${INIT_POLICY} | v1 anchor: ${TEACHER_V1} | anchor_kl_coef=${ANCHOR_KL_COEF}"

if [[ ! -f "${INIT_POLICY}" ]]; then
  log "[ERROR] Missing init policy checkpoint: ${INIT_POLICY}"
  exit 1
fi

log "=== V2.3 Stage 1: Transaction-Level Joint-Path League PPO (${PPO_STEPS} steps, mode=transaction, gamma=0.995, lambda=0.95, lr=8e-6->2e-6, anchor_kl=${ANCHOR_KL_COEF}, mirror=0.25) ==="
if [[ -f "${OUT_ROOT}/ppo-v23/latest.pt" && -f "${OUT_ROOT}/ppo-v23/summary.json" ]]; then
  log "[RESUME] Skipping ppo-v23 (found latest.pt + summary.json)"
else
  "${PYTHON_BIN}" -m training.v2.ppo_v2 \
    --init-checkpoint "${INIT_POLICY}" \
    --ref-v2-opponent "${INIT_POLICY}" \
    --v1-anchor "${TEACHER_V1}" \
    --output "${OUT_ROOT}/ppo-v23" \
    --tier "${TIER}" \
    --ppo-mode transaction \
    --cancel-credit repeat_joint \
    --cancel-zero-entropy \
    --decks all19 \
    --deck-weights "${PPO_DECK_WEIGHTS}" \
    --mirror-prob 0.25 \
    --envs "${PPO_ENVS}" \
    --total-steps "${PPO_STEPS}" \
    --rollout-steps "${PPO_ROLLOUT}" \
    --epochs 3 \
    --minibatch-size 256 \
    --lr 8e-6 \
    --lr-end 2e-6 \
    --critic-warmup-steps "${PPO_CRITIC_WARMUP}" \
    --critic-warmup-lr 1.5e-4 \
    --gamma 0.995 \
    --gae-lambda 0.95 \
    --clip-ratio 0.18 \
    --entropy-coef 0.003 \
    --entropy-coef-end 0.001 \
    --anchor-kl-coef "${ANCHOR_KL_COEF}" \
    --target-kl 0.025 \
    --loop-penalty 0.06 \
    --loop-penalty-cap 0.36 \
    --self-play-ratio 0.45 \
    --snapshot-ratio 0.25 \
    --ref-v2-ratio 0.15 \
    --v1-ratio 0.15 \
    --snapshot-every 20 \
    --snapshot-pool-size 12 \
    --checkpoint-every "${PPO_CKPT_EVERY}" \
    --state-save-every "${PPO_STATE_EVERY}" \
    --resume-if-exists \
    --max-steps "${PPO_MAX_STEPS}" \
    --device "${DEVICE}" \
    --seed 202640 2>&1 | tee -a "${LOG_FILE}"
fi

log "=== V2.3 Stage 2: Independent Multi-Milestone Tournament Selection (pairs=${TOURNEY_PAIRS}, B2 baseline floor!) ==="
if [[ -f "${OUT_ROOT}/ppo-v23/selected_best.pt" && -f "${OUT_ROOT}/tournament_selection.json" ]]; then
  log "[RESUME] Skipping Stage 2 tournament (found selected_best.pt + tournament_selection.json)"
else
  "${PYTHON_BIN}" - "${OUT_ROOT}" "${INIT_POLICY}" "${EVAL_DECKS}" "${EVAL_CROSS}" "${TOURNEY_PAIRS}" "${TOURNEY_MAX_TRUNC}" "${EVAL_MAX_STEPS}" "${EVAL_WORKERS}" "${DEVICE}" <<'PY' 2>&1 | tee -a "${LOG_FILE}"
import json, shutil, sys
from pathlib import Path
from training.v2.eval_v2 import run_paired_duel

out_root = Path(sys.argv[1])
init_pol = Path(sys.argv[2])
eval_decks = sys.argv[3]
eval_cross = sys.argv[4]
t_pairs = int(sys.argv[5])
max_trunc = float(sys.argv[6])
max_steps = int(sys.argv[7])
workers = int(sys.argv[8])
device = sys.argv[9]

ppo_dir = out_root / 'ppo-v23'
t_dir = out_root / 'tournament'
t_dir.mkdir(parents=True, exist_ok=True)

# Pick up to 6 milestones (~1M, 2M, 4M, 8M, 12M, 16M steps) + rolling best.pt + latest.pt (deduplicated)
updates = sorted((ppo_dir / 'updates').glob('u*.pt'))
cands: list[tuple[str, Path]] = []
if updates:
    idxs = sorted({
        max(0, min(len(updates) - 1, int(round(frac * (len(updates) - 1)))))
        for frac in (0.06, 0.125, 0.25, 0.50, 0.75, 1.0)
    })
    for idx in idxs:
        p = updates[idx]
        cands.append((p.stem, p))
for tag in ('best', 'latest'):
    p = ppo_dir / f'{tag}.pt'
    if p.is_file() and all(p.resolve() != ep.resolve() for _, ep in cands):
        cands.append((tag, p))

if not cands:
    raise RuntimeError(f'No candidate checkpoints found under {ppo_dir}')

results = []
for tag, ckpt in cands:
    rep_path = t_dir / f'tourney_{tag}.json'
    rep = None
    if rep_path.is_file():
        try:
            cached = json.loads(rep_path.read_text(encoding='utf-8'))
            if isinstance(cached, dict) and cached.get('mode') == 'v2_paired_duel_done':
                rep = cached
        except Exception:
            rep = None
    if rep is None:
        rep = run_paired_duel(
            cand_policy=ckpt,
            cand_version='v2',
            opp_policy=init_pol,
            opp_version='v2',
            eval_mode='both',
            decks=eval_decks,
            cross_matchups=eval_cross,
            pairs_per_deck=t_pairs,
            workers=workers,
            max_steps=max_steps,
            use_search=False,
            out_path=rep_path,
            device=device,
            seed=202699,
        )
    wr = rep.get('winRate')
    tr = float(rep.get('truncationRate') if rep.get('truncationRate') is not None else 1.0)
    valid = (wr is not None) and (tr <= max_trunc)
    results.append({
        'tag': tag,
        'checkpoint': str(ckpt),
        'valid': valid,
        'winRate': wr,
        'crossWinRate': rep.get('crossWinRate'),
        'mirrorWinRate': rep.get('mirrorWinRate'),
        'truncationRate': tr,
        'paired': rep.get('paired'),
    })

def _rank_key(r):
    wr = -1.0 if r['winRate'] is None else float(r['winRate'])
    cwr = -1.0 if r['crossWinRate'] is None else float(r['crossWinRate'])
    tr = float(r.get('truncationRate') if r.get('truncationRate') is not None else 1.0)
    return (wr, cwr, -tr)

valid_cands = [r for r in results if r['valid']]
beating_cands = [r for r in valid_cands if float(r['winRate']) > 0.50]

fallback_to_baseline = False
fallback_reason = None
if beating_cands:
    winner = max(beating_cands, key=_rank_key)
    src_ckpt = Path(winner['checkpoint'])
else:
    fallback_to_baseline = True
    fallback_reason = 'no_valid_candidate' if not valid_cands else 'no_candidate_beat_baseline_50pct'
    best_seen = max(valid_cands, key=_rank_key) if valid_cands else None
    winner = {
        'tag': 'baseline_init',
        'checkpoint': str(init_pol),
        'valid': True,
        'winRate': 0.50,
        'crossWinRate': 0.50,
        'mirrorWinRate': 0.50,
        'truncationRate': 0.0,
        'fallbackReason': fallback_reason,
        'bestObservedCandidate': best_seen,
    }
    src_ckpt = init_pol

sel_path = ppo_dir / 'selected_best.pt'
shutil.copy2(src_ckpt, sel_path)
summary = {
    'mode': 'v23_tournament_done',
    'baseline': str(init_pol),
    'maxTruncAllowed': max_trunc,
    'fallbackToBaseline': fallback_to_baseline,
    'fallbackReason': fallback_reason,
    'winner': winner,
    'selectedCheckpoint': str(sel_path),
    'candidates': results,
}
(out_root / 'tournament_selection.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False), flush=True)
PY
fi

SEL_POLICY="${OUT_ROOT}/ppo-v23/selected_best.pt"

log "=== V2.3 Stage 3: Holdout Final Symmetric Mirror + Cross-Matchup Raw Eval (selected_best vs Init Baseline) ==="
if [[ ! -f "${OUT_ROOT}/gate_v23_vs_init_both_raw.json" ]]; then
  "${PYTHON_BIN}" -m training.v2.eval_v2 \
    --cand-policy "${SEL_POLICY}" \
    --cand-version v2 \
    --opp-policy "${INIT_POLICY}" \
    --opp-version v2 \
    --eval-mode both \
    --decks "${EVAL_DECKS}" \
    --cross-matchups "${EVAL_CROSS}" \
    --pairs-per-deck "${EVAL_PAIRS}" \
    --max-steps "${EVAL_MAX_STEPS}" \
    --workers "${EVAL_WORKERS}" \
    --out "${OUT_ROOT}/gate_v23_vs_init_both_raw.json" \
    --device "${DEVICE}" \
    --seed 202777 2>&1 | tee -a "${LOG_FILE}"
fi

log "=== V2.3 Stage 4: Holdout Final Symmetric Mirror + Cross-Matchup Raw Eval (selected_best vs v1 R2) ==="
if [[ -f "${TEACHER_V1}" && ! -f "${OUT_ROOT}/gate_v23_vs_v1_both_raw.json" ]]; then
  "${PYTHON_BIN}" -m training.v2.eval_v2 \
    --cand-policy "${SEL_POLICY}" \
    --cand-version v2 \
    --opp-policy "${TEACHER_V1}" \
    --opp-version v1 \
    --eval-mode both \
    --decks "${EVAL_DECKS}" \
    --cross-matchups "${EVAL_CROSS}" \
    --pairs-per-deck "${EVAL_PAIRS}" \
    --max-steps "${EVAL_MAX_STEPS}" \
    --workers "${EVAL_WORKERS}" \
    --out "${OUT_ROOT}/gate_v23_vs_v1_both_raw.json" \
    --device "${DEVICE}" \
    --seed 202777 2>&1 | tee -a "${LOG_FILE}"
fi

log "=== PTCG AI v2.3 Long-Horizon PPO Pipeline (${MODE}) COMPLETE! ==="
