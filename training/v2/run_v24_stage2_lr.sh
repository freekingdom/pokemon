#!/usr/bin/env bash
set -euo pipefail

# V2.4 Stage-2: 3-Way Parallel Learning-Rate Calibration Pipeline across All 19 Decks
#
# Runs 3 strictly matched PPO v2 arms from the exact same `R3 u127` base checkpoint:
#   1. `s2_lr_8e6`  : lr = 8.0e-6 -> 6.0e-6    (conservative fine-tuning band)
#   2. `s2_lr_15e6` : lr = 1.5e-5 -> 1.125e-5  (moderate expansion band)
#   3. `s2_lr_25e6` : lr = 2.5e-5 -> 1.875e-5  (aggressive policy discovery band)
#
# Shared V2.4 Stage-2 Controls:
#   - All 19 decks (`all19` = 11 preset meta decks + 8 custom `s7-*` decks)
#   - Weak & multi-attacker toolbox deck reweighting (`1.6x-1.8x` on Raging Bolt, Eevee Box,
#     Gardevoir, Joltik, N's Zoroark, and custom toolbox archetypes)
#   - 20% rules-validated Decklist Jitter (`--deck-jitter-prob 0.20 --deck-jitter-slots 3`)
#   - Dynamic Self-Play + Diverse Historical League:
#     `50%` live dual-seat self-play + `30%` rolling snapshot ring (`snapshot_every=3, pool=8`)
#     + `10%` frozen `R1 B2` + `10%` frozen `v1`
#   - Low-variance Transaction PPO: `gamma=1.0, gae_lambda=0.95, rollout=16384, minibatch=2048,
#     epochs=2, weight_decay=0.0, anchor_kl_coef=0.0, critic_warmup_steps=0`
#   - Exact `max_updates=20` (~327,680 steps per arm), saving `u0005, u0010, u0015, u0020` +
#     resumable `train_state.pt` so the winning arm can seamlessly continue into Stage-3!
#   - Automatic post-training 3-suite evaluation (`eval_stage2_lr.py`):
#     (a) Optimization & KL/entropy stability audit
#     (b) Isolated Seed-C All-19 paired full-game duel (`vs u127_base` + `vs R1 B2`, 472 games/arm)
#     (c) 200-position mid-game comeback raw takeover (`u127 -> u0010 -> u0020` trajectory!)
#
# Usage:
#   # Local 2-minute end-to-end smoke test:
#   bash training/v2/run_v24_stage2_lr.sh smoke /tmp/v24-s2-smoke
#
#   # AutoDL Cloud 3-Way Calibration (~45-55m training + ~15m eval on 24 vCPU + 32GB vGPU):
#   setsid nohup bash training/v2/run_v24_stage2_lr.sh calibrate /root/autodl-tmp/v24-stage2-lr \
#     < /dev/null > /root/autodl-tmp/v24-stage2-lr-nohup.log 2>&1 &

MODE="${1:-calibrate}"
OUT_ROOT="${2:-/root/autodl-tmp/v24-stage2-lr}"
DEVICE="${DEVICE:-auto}"
TIER="${TIER:-tier_b_224}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if python3 -c "import torch" >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif [[ -x "${REPO_ROOT}/.runtime/ppo-venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.runtime/ppo-venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

# Detect both physical host cores and container cgroup-allocated vCPUs (e.g. AutoDL 24 vCPU on 128-core host)
HOST_CPUS="$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)"
detect_eff_cpus() {
  local q="" p=""
  if [[ -r /sys/fs/cgroup/cpu.max ]]; then
    read -r q p < /sys/fs/cgroup/cpu.max || true
    if [[ "${q}" =~ ^[0-9]+$ && "${p}" =~ ^[0-9]+$ && "${p}" -gt 0 ]]; then
      echo $(( (q + p - 1) / p ))
      return 0
    fi
  fi
  if [[ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us && -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]]; then
    q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null || echo -1)"
    p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null || echo 100000)"
    if [[ "${q}" =~ ^[0-9]+$ && "${p}" =~ ^[0-9]+$ && "${q}" -gt 0 && "${p}" -gt 0 ]]; then
      echo $(( (q + p - 1) / p ))
      return 0
    fi
  fi
  echo "${HOST_CPUS}"
}
CPUS="$(detect_eff_cpus)"
if (( CPUS > HOST_CPUS )); then
  CPUS="${HOST_CPUS}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

# Auto-resolve checkpoints across AutoDL and local workspace layouts
INIT_U127="${INIT_U127:-/root/autodl-tmp/v2-full-r3/backup_u127_56pct.pt}"
if [[ ! -f "${INIT_U127}" ]]; then
  for cand_p in \
    "models/v2-full-r3/backup_u127_56pct.pt" \
    "models/v2-full-r3/ppo-v23/selected_best.pt" \
    "models/v2-u127.pt"; do
    if [[ -f "${cand_p}" ]]; then
      INIT_U127="${cand_p}"
      break
    fi
  done
fi

REF_B2="${REF_B2:-/root/autodl-tmp/v2-full-r1/b2-ppo/best.pt}"
if [[ ! -f "${REF_B2}" ]]; then
  for cand_p in "models/v2-full-r1/b2-ppo/best.pt" "${INIT_U127}"; do
    if [[ -f "${cand_p}" ]]; then
      REF_B2="${cand_p}"
      break
    fi
  done
fi

V1_ANCHOR="${V1_ANCHOR:-/root/autodl-tmp/stage9-exit-r2/best.pt}"
if [[ ! -f "${V1_ANCHOR}" ]]; then
  V1_ANCHOR="models/ppo-stage7-latest.pt"
fi

COMEBACK_DS="${COMEBACK_DS:-training/v2/data/comeback_200.json.gz}"

command -v node >/dev/null 2>&1 || { echo "[ERROR] node not found in PATH" >&2; exit 1; }
[[ -f "dist/engine.js" ]] || { echo "[ERROR] dist/engine.js missing in ${REPO_ROOT}" >&2; exit 1; }
[[ -f "training/configs/stage7-decks-phase3.json" ]] || { echo "[ERROR] Missing custom deck file training/configs/stage7-decks-phase3.json" >&2; exit 1; }
[[ -f "${INIT_U127}" ]] || { echo "[ERROR] Missing R3 u127 base checkpoint: ${INIT_U127}" >&2; exit 1; }
[[ -f "${REF_B2}" ]] || { echo "[ERROR] Missing R1 B2 reference checkpoint: ${REF_B2}" >&2; exit 1; }

# Stage-2 Dynamic League Mix: 50% live self-play + 30% rolling snapshots + 10% R1 B2 + 10% v1
SELF_PLAY_RATIO="${SELF_PLAY_RATIO:-0.50}"
SNAP_RATIO="${SNAP_RATIO:-0.30}"
REF_V2_RATIO="${REF_V2_RATIO:-0.10}"
V1_RATIO="${V1_RATIO:-0.10}"
if [[ ! -f "${V1_ANCHOR}" ]]; then
  V1_RATIO="0.0"
  SNAP_RATIO="0.40"
fi

# 1.6x-1.8x sampling boost for bottom-winrate & multi-attacker toolbox decks across all 19 archetypes
DEFAULT_STAGE2_WEIGHTS="preset-raging-bolt=1.8,preset-eevee-box=1.8,preset-gardevoir=1.8,preset-joltik=1.7,preset-n-zoroark=1.4,s7-prism=1.6,s7-embrace=1.6,s7-ancient=1.6,s7-thorns=1.6,s7-alakazam=1.4,s7-generator=1.2,s7-poison=1.2,s7-blissey=1.2"
S2_DECK_WEIGHTS="${S2_DECK_WEIGHTS:-${DEFAULT_STAGE2_WEIGHTS}}"

mkdir -p "${OUT_ROOT}"
LOG_FILE="${OUT_ROOT}/pipeline_stage2.log"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOG_FILE}"
}

GPU_MEM_MB="$("${PYTHON_BIN}" -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory // (1024*1024)) if torch.cuda.is_available() else 0)" 2>/dev/null || echo 0)"
GPU_INFO="$("${PYTHON_BIN}" -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" 2>/dev/null || echo unknown)"

if [[ "${MODE}" == "smoke" ]]; then
  S2_UPDATES="${S2_UPDATES:-2}"
  S2_ROLLOUT="${S2_ROLLOUT:-256}"
  S2_MINIBATCH="${S2_MINIBATCH:-128}"
  S2_EPOCHS="${S2_EPOCHS:-2}"
  S2_CKPT_EVERY=1
  S2_STATE_EVERY=1
  S2_SNAP_EVERY=1
  S2_MAX_STEPS=90
  EVAL_MAX_STEPS=350
  S2_SEED="${S2_SEED:-202702}"
  PARALLEL_JOBS="${PARALLEL_JOBS:-3}"
  ENVS_PER_JOB="${ENVS_PER_JOB:-2}"
  EVAL_DECKS="preset-dragapult,preset-joltik,s7-prism"
  EVAL_CROSS="s7-prism:preset-dragapult"
  EVAL_PAIRS_PER_SEED=1
  EVAL_COMEBACK_LIMIT=6
  EVAL_WORKERS=2
elif [[ "${MODE}" == "calibrate" ]]; then
  S2_UPDATES="${S2_UPDATES:-20}"
  S2_ROLLOUT="${S2_ROLLOUT:-16384}"
  S2_MINIBATCH="${S2_MINIBATCH:-2048}"
  S2_EPOCHS="${S2_EPOCHS:-2}"
  S2_CKPT_EVERY="${S2_CKPT_EVERY:-5}"
  S2_STATE_EVERY="${S2_STATE_EVERY:-5}"
  S2_SNAP_EVERY="${S2_SNAP_EVERY:-3}"
  S2_MAX_STEPS="${S2_MAX_STEPS:-550}"
  EVAL_MAX_STEPS="${EVAL_MAX_STEPS:-${S2_MAX_STEPS}}"
  S2_SEED="${S2_SEED:-202702}"
  EVAL_DECKS="${EVAL_DECKS:-all19}"
  EVAL_CROSS="${EVAL_CROSS:-stage2_all19}"
  EVAL_PAIRS_PER_SEED="${EVAL_PAIRS_PER_SEED:-1}"
  EVAL_COMEBACK_LIMIT="${EVAL_COMEBACK_LIMIT:-0}"
  if [[ -z "${PARALLEL_JOBS:-}" ]]; then
    if (( GPU_MEM_MB >= 40000 && CPUS >= 20 )); then
      # 40GB+ GPU: run all 3 LR arms simultaneously in 1 single wave
      PARALLEL_JOBS=3
    elif (( GPU_MEM_MB >= 22000 && CPUS >= 14 )); then
      # 32GB vGPU (all19 minibatch=2048 peaks ~10-12GB/job): run 2 jobs in parallel safely (~20-23GB/32GB)
      PARALLEL_JOBS=2
    else
      PARALLEL_JOBS=1
    fi
  fi
  if (( PARALLEL_JOBS >= 3 )); then
    ENVS_PER_JOB="${ENVS_PER_JOB:-14}"
    EVAL_WORKERS="${EVAL_WORKERS:-16}"
  elif (( PARALLEL_JOBS >= 2 )); then
    ENVS_PER_JOB="${ENVS_PER_JOB:-12}"
    EVAL_WORKERS="${EVAL_WORKERS:-12}"
  else
    ENVS_PER_JOB="${ENVS_PER_JOB:-20}"
    EVAL_WORKERS="${EVAL_WORKERS:-8}"
  fi
else
  echo "[ERROR] Unknown mode: ${MODE} (expected smoke | calibrate)" >&2
  exit 2
fi

FINAL_TAG="$(printf 'u%04d.pt' "${S2_UPDATES}")"
MID_UPD=$(( S2_UPDATES / 2 ))
MID_TAG="$(printf 'u%04d.pt' "${MID_UPD}")"
TOTAL_STEPS_CAP=$(( S2_UPDATES * S2_ROLLOUT * 3 ))

log "Pre-flight: mode=${MODE} | eff_vCPUs=${CPUS} (host=${HOST_CPUS}) | gpu=${GPU_INFO} (${GPU_MEM_MB}MB) | parallel_jobs=${PARALLEL_JOBS} | envs_per_job=${ENVS_PER_JOB} | eval_workers=${EVAL_WORKERS} | out=${OUT_ROOT}"
log "Checkpoints: init_u127=${INIT_U127} | ref_b2=${REF_B2} | v1=${V1_ANCHOR} (v1_ratio=${V1_RATIO})"
log "Stage-2 Config: decks=all19 | jitter=20%(3 slots) | league=(self=${SELF_PLAY_RATIO},snap=${SNAP_RATIO}@every${S2_SNAP_EVERY},r1=${REF_V2_RATIO},v1=${V1_RATIO}) | updates=${S2_UPDATES} (${FINAL_TAG}, mid=${MID_TAG}) | rollout=${S2_ROLLOUT} | mb=${S2_MINIBATCH} | epochs=${S2_EPOCHS} | gamma=1.0 | lam=0.95 | wd=0.0 | seed=${S2_SEED}"

run_one_lr_arm() {
  local arm_name="$1"
  local lr_start="$2"
  local lr_end="$3"
  local arm_dir="${OUT_ROOT}/${arm_name}"
  local arm_log="${arm_dir}/train.log"
  local target_ckpt="${arm_dir}/updates/${FINAL_TAG}"
  mkdir -p "${arm_dir}"

  if [[ -f "${target_ckpt}" && -f "${arm_dir}/summary.json" ]]; then
    log "[SKIP] ${arm_name} already completed (${target_ckpt})"
    return 0
  fi

  log "[START] ${arm_name} (lr=${lr_start}->${lr_end}, updates=${S2_UPDATES}, rollout=${S2_ROLLOUT}, envs=${ENVS_PER_JOB}) -> ${arm_log}"
  local v1_flag=""
  if [[ -f "${V1_ANCHOR}" && "${V1_RATIO}" != "0.0" ]]; then
    v1_flag="${V1_ANCHOR}"
  fi

  "${PYTHON_BIN}" -m training.v2.ppo_v2 \
    --init-checkpoint "${INIT_U127}" \
    --ref-v2-opponent "${REF_B2}" \
    --v1-anchor "${v1_flag}" \
    --output "${arm_dir}" \
    --tier "${TIER}" \
    --ppo-mode transaction \
    --cancel-credit repeat_joint \
    --cancel-zero-entropy \
    --decks all19 \
    --deck-weights "${S2_DECK_WEIGHTS}" \
    --mirror-prob 0.25 \
    --deck-jitter-prob 0.20 \
    --deck-jitter-slots 3 \
    --envs "${ENVS_PER_JOB}" \
    --total-steps "${TOTAL_STEPS_CAP}" \
    --max-updates "${S2_UPDATES}" \
    --rollout-steps "${S2_ROLLOUT}" \
    --epochs "${S2_EPOCHS}" \
    --minibatch-size "${S2_MINIBATCH}" \
    --lr "${lr_start}" \
    --lr-end "${lr_end}" \
    --weight-decay 0.0 \
    --critic-warmup-steps 0 \
    --gamma 1.0 \
    --gae-lambda 0.95 \
    --clip-ratio 0.18 \
    --entropy-coef 0.003 \
    --entropy-coef-end 0.002 \
    --anchor-kl-coef 0.0 \
    --target-kl 0.025 \
    --loop-penalty 0.06 \
    --loop-penalty-cap 0.36 \
    --self-play-ratio "${SELF_PLAY_RATIO}" \
    --snapshot-ratio "${SNAP_RATIO}" \
    --ref-v2-ratio "${REF_V2_RATIO}" \
    --v1-ratio "${V1_RATIO}" \
    --snapshot-every "${S2_SNAP_EVERY}" \
    --snapshot-pool-size 8 \
    --checkpoint-every "${S2_CKPT_EVERY}" \
    --state-save-every "${S2_STATE_EVERY}" \
    --resume-if-exists \
    --max-steps "${S2_MAX_STEPS}" \
    --device "${DEVICE}" \
    --seed "${S2_SEED}" \
    >> "${arm_log}" 2>&1

  [[ -f "${target_ckpt}" ]] || { echo "[ERROR] ${arm_name} finished without expected ${target_ckpt}!" >&2; return 1; }
  log "[DONE] ${arm_name} -> ${target_ckpt}"
}

LR_ARMS=(
  "s2_lr_8e6:8e-6:6e-6"
  "s2_lr_15e6:1.5e-5:1.125e-5"
  "s2_lr_25e6:2.5e-5:1.875e-5"
)

STEP_N=$(( PARALLEL_JOBS > 0 ? PARALLEL_JOBS : 1 ))
for (( idx=0; idx<${#LR_ARMS[@]}; idx+=STEP_N )); do
  wave_pids=()
  wave_names=()
  for (( j=0; j<STEP_N && idx+j<${#LR_ARMS[@]}; j++ )); do
    IFS=':' read -r a_nm lr_s lr_e <<< "${LR_ARMS[$((idx + j))]}"
    run_one_lr_arm "${a_nm}" "${lr_s}" "${lr_e}" &
    wave_pids+=("$!")
    wave_names+=("${a_nm}")
  done
  wave_fail=0
  for (( j=0; j<${#wave_pids[@]}; j++ )); do
    rc=0
    wait "${wave_pids[$j]}" || rc=$?
    if (( rc != 0 )); then
      log "[ERROR] Arm ${wave_names[$j]} failed with exit code ${rc}"
      wave_fail=1
    fi
  done
  if (( wave_fail != 0 )); then
    log "[FATAL] Training wave failed. Inspect ${OUT_ROOT}/s2_lr_*/train.log"
    exit 1
  fi
done

EVAL_JSON="${OUT_ROOT}/stage2_lr_calibration_report.json"
EVAL_DEVICE="cuda"
if [[ "${GPU_INFO}" == "cpu" || "${GPU_INFO}" == "unknown" ]]; then
  EVAL_DEVICE="cpu"
fi
if [[ "${DEVICE}" != "auto" ]]; then
  EVAL_DEVICE="${DEVICE}"
fi

MID_ARGS=()
if (( MID_UPD > 0 && MID_UPD < S2_UPDATES )); then
  for entry in "${LR_ARMS[@]}"; do
    IFS=':' read -r a_nm _ _ <<< "${entry}"
    mid_p="${OUT_ROOT}/${a_nm}/updates/${MID_TAG}"
    if [[ -f "${mid_p}" ]]; then
      MID_ARGS+=(--mid-candidate "${a_nm}@u${MID_UPD}=${mid_p}")
    fi
  done
fi

R1_OPP_VAL=""
if [[ "${MODE}" != "smoke" && -f "${REF_B2}" && "${REF_B2}" != "${INIT_U127}" ]]; then
  R1_OPP_VAL="${REF_B2}"
fi

log "=== All 3 Stage-2 LR Arms Completed (${FINAL_TAG})! Launching Comprehensive 3-Suite Calibration Evaluation ==="
"${PYTHON_BIN}" -m training.v2.eval_stage2_lr \
  --base-policy "${INIT_U127}" \
  --r1-opp-policy "${R1_OPP_VAL}" \
  --candidate "s2_lr_8e6=${OUT_ROOT}/s2_lr_8e6/updates/${FINAL_TAG}" \
  --candidate "s2_lr_15e6=${OUT_ROOT}/s2_lr_15e6/updates/${FINAL_TAG}" \
  --candidate "s2_lr_25e6=${OUT_ROOT}/s2_lr_25e6/updates/${FINAL_TAG}" \
  ${MID_ARGS[@]+"${MID_ARGS[@]}"} \
  --decks "${EVAL_DECKS}" \
  --cross-matchups "${EVAL_CROSS}" \
  --pairs-per-seed "${EVAL_PAIRS_PER_SEED}" \
  --comeback-dataset "${COMEBACK_DS}" \
  --comeback-limit "${EVAL_COMEBACK_LIMIT}" \
  --workers "${EVAL_WORKERS}" \
  --max-steps "${EVAL_MAX_STEPS}" \
  --device "${EVAL_DEVICE}" \
  --out "${EVAL_JSON}" \
  2>&1 | tee -a "${LOG_FILE}"

log "=== V2.4 Stage-2 LR Calibration Pipeline Finished! Report: ${EVAL_JSON} ==="
