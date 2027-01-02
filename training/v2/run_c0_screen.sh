#!/usr/bin/env bash
set -euo pipefail

# Route C-0 (Stage-1 Rapid Screening): Single-Deck Fine-Tuning vs 11-Deck Mixed Control Probe
#
# Runs 4 matched experimental groups from the exact same `R3 u127` checkpoint:
#   1. `c0_dragapult` : Single-deck learner (`preset-dragapult`, slow Stage-2 evolution control)
#   2. `c0_froslass`  : Single-deck learner (`preset-froslass`, spread/control)
#   3. `c0_joltik`    : Single-deck learner (`preset-joltik`, 1-turn turbo aggro)
#   4. `c0_mix11`     : 11-deck mixed learner (`all11`, identical step budget & hyperparams control!)
#
# Strict Experimental Controls (per Report Section 7.1):
#   - Low-noise R5 optimization params: `gamma=1.0, gae_lambda=0.95, rollout=16384, minibatch=2048, epochs=2`
#   - `weight_decay=0.0`, `anchor_kl_coef=0.0`, `critic_warmup_steps=0`
#   - Exact `max_updates=20` (~327,680 learner sub-steps / ~3,600 games per group in Stage-1 screening)
#   - Single-seat learner isolation against 100% FROZEN 11-deck opponent pool (`self_play_ratio=0.0`,
#     `snapshot_every=0` -> 70% frozen `R3 u127` + 15% frozen `R1 B2` + 15% frozen `v1`, `mirror_prob=0.25`)
#   - Automatic paired evaluation on isolated `Seed C` (280 core paired games, 0-overlap with Seed A/B)
#
# Usage:
#   # Local / cloud 2-minute sanity check:
#   bash training/v2/run_c0_screen.sh smoke /tmp/c0-smoke
#
#   # AutoDL Stage-1 Rapid Screening (~2.3-2.5h on 1x RTX 4080S with 2-way wave parallelism):
#   setsid nohup bash training/v2/run_c0_screen.sh screen /root/autodl-tmp/v2-c0-s1 \
#     < /dev/null > /root/autodl-tmp/v2-c0-s1-nohup.log 2>&1 &

MODE="${1:-screen}"
OUT_ROOT="${2:-/root/autodl-tmp/v2-c0-s1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${DEVICE:-auto}"
TIER="${TIER:-tier_b_224}"

# Detect both physical host cores and container cgroup-allocated vCPUs (e.g. AutoDL 25 vCPU on 128-core host)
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

command -v node >/dev/null 2>&1 || { echo "[ERROR] node not found in PATH" >&2; exit 1; }
[[ -f "${INIT_U127}" ]] || { echo "[ERROR] Missing R3 u127 base checkpoint: ${INIT_U127}" >&2; exit 1; }
[[ -f "${REF_B2}" ]] || { echo "[ERROR] Missing R1 B2 reference checkpoint: ${REF_B2}" >&2; exit 1; }

V1_RATIO="0.15"
SNAP_RATIO="0.70"
if [[ ! -f "${V1_ANCHOR}" ]]; then
  V1_RATIO="0.0"
  SNAP_RATIO="0.85"
fi

mkdir -p "${OUT_ROOT}"
LOG_FILE="${OUT_ROOT}/pipeline_c0.log"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOG_FILE}"
}

if [[ "${MODE}" == "smoke" ]]; then
  C0_UPDATES="${C0_UPDATES:-2}"
  C0_ROLLOUT="${C0_ROLLOUT:-256}"
  C0_MINIBATCH="${C0_MINIBATCH:-128}"
  C0_EPOCHS="${C0_EPOCHS:-2}"
  C0_CKPT_EVERY=1
  C0_STATE_EVERY=1
  C0_MAX_STEPS=80
  EVAL_MAX_STEPS=400
  C0_SEED="${C0_SEED:-202650}"
  PARALLEL_JOBS="${PARALLEL_JOBS:-2}"
  ENVS_PER_JOB="${ENVS_PER_JOB:-2}"
  EVAL_DECKS="preset-dragapult,preset-froslass,preset-joltik"
  EVAL_CROSS="preset-dragapult:preset-joltik"
  EVAL_PAIRS_PER_SEED=1
  EVAL_EXTRA_FOCUS=0
  EVAL_WORKERS=2
elif [[ "${MODE}" == "screen" ]]; then
  C0_UPDATES="${C0_UPDATES:-20}"
  C0_ROLLOUT="${C0_ROLLOUT:-16384}"
  C0_MINIBATCH="${C0_MINIBATCH:-2048}"
  C0_EPOCHS="${C0_EPOCHS:-2}"
  C0_CKPT_EVERY="${C0_CKPT_EVERY:-10}"
  C0_STATE_EVERY="${C0_STATE_EVERY:-5}"
  C0_MAX_STEPS="${C0_MAX_STEPS:-550}"
  EVAL_MAX_STEPS="${EVAL_MAX_STEPS:-${C0_MAX_STEPS}}"
  C0_SEED="${C0_SEED:-202650}"
  EVAL_DECKS="${EVAL_DECKS:-all11}"
  EVAL_CROSS="${EVAL_CROSS:-core}"
  EVAL_PAIRS_PER_SEED="${EVAL_PAIRS_PER_SEED:-2}"
  EVAL_EXTRA_FOCUS="${EVAL_EXTRA_FOCUS:-0}"
  GPU_MEM_MB="$("${PYTHON_BIN}" -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory // (1024*1024)) if torch.cuda.is_available() else 0)" 2>/dev/null || echo 0)"
  if [[ -z "${PARALLEL_JOBS:-}" ]]; then
    if (( GPU_MEM_MB >= 22000 && CPUS >= 20 )); then
      # 32GB+ GPU & 20+ vCPUs (e.g. vGPU-32GB + 25 vCPU): run all 4 groups simultaneously in 1 single wave!
      PARALLEL_JOBS=4
    elif (( GPU_MEM_MB >= 13500 && CPUS >= 12 )); then
      # 16GB GPU & 12-19 vCPUs (e.g. RTX 4080S 16GB): run 2 waves of 2 groups
      PARALLEL_JOBS=2
    else
      PARALLEL_JOBS=1
    fi
  fi
  if (( PARALLEL_JOBS >= 4 )); then
    ENVS_PER_JOB="${ENVS_PER_JOB:-12}"
    EVAL_WORKERS="${EVAL_WORKERS:-16}"
  elif (( PARALLEL_JOBS >= 2 )); then
    ENVS_PER_JOB="${ENVS_PER_JOB:-12}"
    EVAL_WORKERS="${EVAL_WORKERS:-10}"
  else
    ENVS_PER_JOB="${ENVS_PER_JOB:-24}"
    EVAL_WORKERS="${EVAL_WORKERS:-8}"
  fi
else
  echo "[ERROR] Unknown mode: ${MODE} (expected smoke | screen)" >&2
  exit 2
fi

FINAL_TAG="$(printf 'u%04d.pt' "${C0_UPDATES}")"
TOTAL_STEPS_CAP=$(( C0_UPDATES * C0_ROLLOUT * 3 ))

GPU_INFO="$("${PYTHON_BIN}" -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" 2>/dev/null || echo unknown)"
log "Pre-flight: mode=${MODE} | eff_vCPUs=${CPUS} (host=${HOST_CPUS}) | gpu=${GPU_INFO} (${GPU_MEM_MB:-0}MB) | parallel_jobs=${PARALLEL_JOBS} | envs_per_job=${ENVS_PER_JOB} | eval_workers=${EVAL_WORKERS} | out=${OUT_ROOT}"
log "Checkpoints: init_u127=${INIT_U127} | ref_b2=${REF_B2} | v1=${V1_ANCHOR} (v1_ratio=${V1_RATIO})"
log "C-0 Config: updates=${C0_UPDATES} (target=${FINAL_TAG}) | rollout=${C0_ROLLOUT} | mb=${C0_MINIBATCH} | epochs=${C0_EPOCHS} | gamma=1.0 | lam=0.95 | wd=0.0 | anchor_kl=0.0 | seed=${C0_SEED}"

run_one_c0_group() {
  local g_name="$1"
  local learner_spec="$2"
  local g_dir="${OUT_ROOT}/${g_name}"
  local g_log="${g_dir}/train.log"
  local target_ckpt="${g_dir}/updates/${FINAL_TAG}"
  mkdir -p "${g_dir}"

  if [[ -f "${target_ckpt}" && -f "${g_dir}/summary.json" ]]; then
    log "[SKIP] ${g_name} already completed (${target_ckpt})"
    return 0
  fi

  log "[START] ${g_name} (learner_decks=${learner_spec}, updates=${C0_UPDATES}, rollout=${C0_ROLLOUT}, envs=${ENVS_PER_JOB}) -> ${g_log}"
  local v1_flag=""
  if [[ -f "${V1_ANCHOR}" && "${V1_RATIO}" != "0.0" ]]; then
    v1_flag="${V1_ANCHOR}"
  fi

  "${PYTHON_BIN}" -m training.v2.ppo_v2 \
    --init-checkpoint "${INIT_U127}" \
    --ref-v2-opponent "${REF_B2}" \
    --v1-anchor "${v1_flag}" \
    --output "${g_dir}" \
    --tier "${TIER}" \
    --ppo-mode transaction \
    --cancel-credit repeat_joint \
    --cancel-zero-entropy \
    --decks all11 \
    --learner-decks "${learner_spec}" \
    --deck-weights "${C0_DECK_WEIGHTS:-}" \
    --mirror-prob 0.25 \
    --envs "${ENVS_PER_JOB}" \
    --total-steps "${TOTAL_STEPS_CAP}" \
    --max-updates "${C0_UPDATES}" \
    --rollout-steps "${C0_ROLLOUT}" \
    --epochs "${C0_EPOCHS}" \
    --minibatch-size "${C0_MINIBATCH}" \
    --lr 8e-6 \
    --lr-end 2e-6 \
    --weight-decay 0.0 \
    --critic-warmup-steps 0 \
    --gamma 1.0 \
    --gae-lambda 0.95 \
    --clip-ratio 0.18 \
    --entropy-coef 0.003 \
    --entropy-coef-end 0.001 \
    --anchor-kl-coef 0.0 \
    --target-kl 0.025 \
    --loop-penalty 0.06 \
    --loop-penalty-cap 0.36 \
    --self-play-ratio 0.0 \
    --snapshot-ratio "${SNAP_RATIO}" \
    --ref-v2-ratio 0.15 \
    --v1-ratio "${V1_RATIO}" \
    --snapshot-every 0 \
    --snapshot-pool-size 1 \
    --checkpoint-every "${C0_CKPT_EVERY}" \
    --state-save-every "${C0_STATE_EVERY}" \
    --resume-if-exists \
    --max-steps "${C0_MAX_STEPS}" \
    --device "${DEVICE}" \
    --seed "${C0_SEED}" \
    >> "${g_log}" 2>&1

  [[ -f "${target_ckpt}" ]] || { echo "[ERROR] ${g_name} finished without expected ${target_ckpt}!" >&2; return 1; }
  log "[DONE] ${g_name} -> ${target_ckpt}"
}

C0_GROUPS=(
  "c0_dragapult:preset-dragapult"
  "c0_froslass:preset-froslass"
  "c0_joltik:preset-joltik"
  "c0_mix11:all11"
)

STEP_N=$(( PARALLEL_JOBS > 0 ? PARALLEL_JOBS : 1 ))
for (( idx=0; idx<${#C0_GROUPS[@]}; idx+=STEP_N )); do
  wave_pids=()
  wave_names=()
  for (( j=0; j<STEP_N && idx+j<${#C0_GROUPS[@]}; j++ )); do
    IFS=':' read -r g_nm l_sp <<< "${C0_GROUPS[$((idx + j))]}"
    run_one_c0_group "${g_nm}" "${l_sp}" &
    wave_pids+=("$!")
    wave_names+=("${g_nm}")
  done
  wave_fail=0
  for (( j=0; j<${#wave_pids[@]}; j++ )); do
    rc=0
    wait "${wave_pids[$j]}" || rc=$?
    if (( rc != 0 )); then
      log "[ERROR] Group ${wave_names[$j]} failed with exit code ${rc}"
      wave_fail=1
    fi
  done
  if (( wave_fail != 0 )); then
    log "[FATAL] Training wave failed. Check ${OUT_ROOT}/c0_*/train.log"
    exit 1
  fi
done

EVAL_JSON="${OUT_ROOT}/c0_seedC_transfer_report.json"
EVAL_DEVICE="cuda"
if [[ "${GPU_INFO}" == "cpu" || "${GPU_INFO}" == "unknown" ]]; then
  EVAL_DEVICE="cpu"
fi
if [[ "${DEVICE}" != "auto" ]]; then
  EVAL_DEVICE="${DEVICE}"
fi

log "=== All 4 C-0 Groups Completed (${FINAL_TAG})! Launching Isolated Seed-C Paired Transfer Evaluation ==="
"${PYTHON_BIN}" -m training.v2.eval_c0_transfer \
  --base-policy "${INIT_U127}" \
  --mix-policy "${OUT_ROOT}/c0_mix11/updates/${FINAL_TAG}" \
  --group "c0_dragapult:preset-dragapult=${OUT_ROOT}/c0_dragapult/updates/${FINAL_TAG}" \
  --group "c0_froslass:preset-froslass=${OUT_ROOT}/c0_froslass/updates/${FINAL_TAG}" \
  --group "c0_joltik:preset-joltik=${OUT_ROOT}/c0_joltik/updates/${FINAL_TAG}" \
  --opp-policy "${REF_B2}" \
  --opp-version v2 \
  --decks "${EVAL_DECKS}" \
  --cross-matchups "${EVAL_CROSS}" \
  --pairs-per-seed "${EVAL_PAIRS_PER_SEED}" \
  --extra-focus-pairs "${EVAL_EXTRA_FOCUS}" \
  --workers "${EVAL_WORKERS}" \
  --max-steps "${EVAL_MAX_STEPS}" \
  --device "${EVAL_DEVICE}" \
  --out "${EVAL_JSON}" 2>&1 | tee -a "${LOG_FILE}"

log "=== Route C-0 Stage-1 Rapid Screening Complete! Report saved to ${EVAL_JSON} ==="
