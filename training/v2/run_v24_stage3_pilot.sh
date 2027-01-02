#!/usr/bin/env bash
set -euo pipefail

# V2.4 Stage-3 Low-Cost Pilot & Single-Variable Ablation Pipeline (~328k steps/arm)
#
# Runs 2 matched Stage-3 arms in ONE safe 2-job parallel wave on 32GB vGPU (~21GB/32GB VRAM, 0 OOM!),
# using the exact Stage-2 validated learning rate (`1.5e-5 -> 1.125e-5`), all 19 decks, 1.6x-1.8x
# weak/toolbox weights, 20% decklist jitter, and 50/30/10/10 dynamic league:
#
#   1. `s3_curr_only`    : PPO (1.5e-5) + 15% Live Zero-Leak Reverse Curriculum (`aux_coef=0.0`)
#   2. `s3_curr_synccrn` : PPO (1.5e-5) + 15% Live Reverse Curriculum + Sync-CRN Multi-Branch
#                          Verified-Winner Distillation (`aux_coef=0.08`, 128 probes/upd x 6 worlds x 4 cands)
#
# Automatically pairs against `u127_base` AND auto-includes `/root/autodl-tmp/v24-stage2-lr/s2_lr_15e6`
# (if present on disk!) as the matched 0-extra-cost Plain-PPO Control across the exact same:
#   - 472 All-19 Seed-C paired full games (`236 vs u127_base` + `236 vs R1 B2`)
#   - 200 zero-leak mid-game comeback takeover positions (`u127 -> u0010 -> u0020` trajectory!)
#
# Usage:
#   # Local 2-minute end-to-end smoke test:
#   bash training/v2/run_v24_stage3_pilot.sh smoke /tmp/v24-s3-smoke
#
#   # AutoDL Cloud Low-Cost Stage-3 Pilot (~50-60m training + ~15m eval on 24 vCPU + 32GB vGPU):
#   mkdir -p /root/autodl-tmp/v24-stage3-pilot && \
#   setsid nohup bash training/v2/run_v24_stage3_pilot.sh pilot /root/autodl-tmp/v24-stage3-pilot \
#     < /dev/null > /root/autodl-tmp/v24-stage3-pilot/nohup.out 2>&1 &

MODE="${1:-pilot}"
OUT_ROOT="${2:-/root/autodl-tmp/v24-stage3-pilot}"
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

R2_VALUE="${R2_VALUE:-/root/autodl-tmp/v2-full-r2/value-selected/best.pt}"
if [[ ! -f "${R2_VALUE}" ]]; then
  for cand_p in \
    "models/v2-full-r2/value-selected/best.pt" \
    "models/v2-full-r2/value-refined/best.pt" \
    "models/v2-full-r1/b4-value-refined/best.pt"; do
    if [[ -f "${cand_p}" ]]; then
      R2_VALUE="${cand_p}"
      break
    fi
  done
fi

V1_ANCHOR="${V1_ANCHOR:-/root/autodl-tmp/stage9-exit-r2/best.pt}"
if [[ ! -f "${V1_ANCHOR}" ]]; then
  V1_ANCHOR="models/ppo-stage7-latest.pt"
fi

S2_PLAIN_CTRL="${S2_PLAIN_CTRL:-/root/autodl-tmp/v24-stage2-lr/s2_lr_15e6/updates/u0020.pt}"
S2_PLAIN_MID="${S2_PLAIN_MID:-/root/autodl-tmp/v24-stage2-lr/s2_lr_15e6/updates/u0010.pt}"
COMEBACK_DS="${COMEBACK_DS:-training/v2/data/comeback_200.json.gz}"

command -v node >/dev/null 2>&1 || { echo "[ERROR] node not found in PATH" >&2; exit 1; }
[[ -f "dist/engine.js" ]] || { echo "[ERROR] dist/engine.js missing in ${REPO_ROOT}" >&2; exit 1; }
[[ -f "training/configs/stage7-decks-phase3.json" ]] || { echo "[ERROR] Missing custom deck file" >&2; exit 1; }
[[ -f "${INIT_U127}" ]] || { echo "[ERROR] Missing R3 u127 base checkpoint: ${INIT_U127}" >&2; exit 1; }
[[ -f "${REF_B2}" ]] || { echo "[ERROR] Missing R1 B2 reference checkpoint: ${REF_B2}" >&2; exit 1; }

SELF_PLAY_RATIO="${SELF_PLAY_RATIO:-0.50}"
SNAP_RATIO="${SNAP_RATIO:-0.30}"
REF_V2_RATIO="${REF_V2_RATIO:-0.10}"
V1_RATIO="${V1_RATIO:-0.10}"
if [[ ! -f "${V1_ANCHOR}" ]]; then
  V1_RATIO="0.0"
  SNAP_RATIO="0.40"
fi

DEFAULT_STAGE3_WEIGHTS="preset-raging-bolt=1.8,preset-eevee-box=1.8,preset-gardevoir=1.8,preset-joltik=1.7,preset-n-zoroark=1.4,s7-prism=1.6,s7-embrace=1.6,s7-ancient=1.6,s7-thorns=1.6,s7-alakazam=1.4,s7-generator=1.2,s7-poison=1.2,s7-blissey=1.2"
S3_DECK_WEIGHTS="${S3_DECK_WEIGHTS:-${DEFAULT_STAGE3_WEIGHTS}}"

mkdir -p "${OUT_ROOT}"
LOG_FILE="${OUT_ROOT}/pipeline_stage3.log"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOG_FILE}"
}

GPU_MEM_MB="$("${PYTHON_BIN}" -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory // (1024*1024)) if torch.cuda.is_available() else 0)" 2>/dev/null || echo 0)"
GPU_INFO="$("${PYTHON_BIN}" -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" 2>/dev/null || echo unknown)"

if [[ "${MODE}" == "smoke" ]]; then
  S3_UPDATES="${S3_UPDATES:-2}"
  S3_ROLLOUT="${S3_ROLLOUT:-256}"
  S3_MINIBATCH="${S3_MINIBATCH:-128}"
  S3_EPOCHS="${S3_EPOCHS:-2}"
  S3_CKPT_EVERY=1
  S3_STATE_EVERY=1
  S3_SNAP_EVERY=1
  S3_MAX_STEPS=90
  EVAL_MAX_STEPS=350
  S3_SEED="${S3_SEED:-202730}"
  S3_WARMUP_GAMES=6
  S3_PROBES=4
  S3_WORLDS=3
  S3_CANDS=3
  S3_SIM_STEPS=20
  S3_AUX_BS=16
  PARALLEL_JOBS="${PARALLEL_JOBS:-2}"
  ENVS_PER_JOB="${ENVS_PER_JOB:-2}"
  EVAL_DECKS="preset-dragapult,preset-joltik,s7-prism"
  EVAL_CROSS="s7-prism:preset-dragapult"
  EVAL_PAIRS_PER_SEED=1
  EVAL_COMEBACK_LIMIT=6
  EVAL_WORKERS=2
elif [[ "${MODE}" == "pilot" ]]; then
  S3_UPDATES="${S3_UPDATES:-20}"
  S3_ROLLOUT="${S3_ROLLOUT:-16384}"
  S3_MINIBATCH="${S3_MINIBATCH:-2048}"
  S3_EPOCHS="${S3_EPOCHS:-2}"
  S3_CKPT_EVERY="${S3_CKPT_EVERY:-5}"
  S3_STATE_EVERY="${S3_STATE_EVERY:-5}"
  S3_SNAP_EVERY="${S3_SNAP_EVERY:-3}"
  S3_MAX_STEPS="${S3_MAX_STEPS:-550}"
  EVAL_MAX_STEPS="${EVAL_MAX_STEPS:-${S3_MAX_STEPS}}"
  S3_SEED="${S3_SEED:-202730}"
  S3_WARMUP_GAMES="${S3_WARMUP_GAMES:-36}"
  S3_PROBES="${S3_PROBES:-128}"
  S3_WORLDS="${S3_WORLDS:-6}"
  S3_CANDS="${S3_CANDS:-4}"
  S3_SIM_STEPS="${S3_SIM_STEPS:-64}"
  S3_AUX_BS="${S3_AUX_BS:-64}"
  EVAL_DECKS="${EVAL_DECKS:-all19}"
  EVAL_CROSS="${EVAL_CROSS:-stage2_all19}"
  EVAL_PAIRS_PER_SEED="${EVAL_PAIRS_PER_SEED:-1}"
  EVAL_COMEBACK_LIMIT="${EVAL_COMEBACK_LIMIT:-0}"
  if [[ -z "${PARALLEL_JOBS:-}" ]]; then
    if (( GPU_MEM_MB >= 22000 && CPUS >= 14 )); then
      # 32GB vGPU: 2 Stage-3 jobs run safely in 1 single wave (~21GB/32GB VRAM, zero OOM!)
      PARALLEL_JOBS=2
    else
      PARALLEL_JOBS=1
    fi
  fi
  if (( PARALLEL_JOBS >= 2 )); then
    ENVS_PER_JOB="${ENVS_PER_JOB:-11}"
    EVAL_WORKERS="${EVAL_WORKERS:-16}"
  else
    ENVS_PER_JOB="${ENVS_PER_JOB:-16}"
    EVAL_WORKERS="${EVAL_WORKERS:-10}"
  fi
else
  echo "[ERROR] Unknown mode: ${MODE} (expected smoke | pilot)" >&2
  exit 2
fi

FINAL_TAG="$(printf 'u%04d.pt' "${S3_UPDATES}")"
MID_UPD=$(( S3_UPDATES / 2 ))
MID_TAG="$(printf 'u%04d.pt' "${MID_UPD}")"
TOTAL_STEPS_CAP=$(( S3_UPDATES * S3_ROLLOUT * 3 ))

VAL_FLAG=""
if [[ -f "${R2_VALUE}" ]]; then
  VAL_FLAG="${R2_VALUE}"
fi

log "Pre-flight: mode=${MODE} | eff_vCPUs=${CPUS} (host=${HOST_CPUS}) | gpu=${GPU_INFO} (${GPU_MEM_MB}MB) | parallel_jobs=${PARALLEL_JOBS} | envs_per_job=${ENVS_PER_JOB} | eval_workers=${EVAL_WORKERS} | out=${OUT_ROOT}"
log "Checkpoints: init_u127=${INIT_U127} | r2_value=${VAL_FLAG:-none(online_critic)} | ref_b2=${REF_B2} | v1=${V1_ANCHOR}"
log "Stage-3 Pilot: lr=1.5e-5->1.125e-5 | updates=${S3_UPDATES} (${FINAL_TAG}, mid=${MID_TAG}) | comeback_prob=0.15 | synccrn=(${S3_PROBES} probes x ${S3_WORLDS}w x ${S3_CANDS}c x ${S3_SIM_STEPS}steps, aux_coef=0.08)"

run_one_s3_arm() {
  local arm_name="$1"
  local cb_prob="$2"
  local aux_c="$3"
  local arm_dir="${OUT_ROOT}/${arm_name}"
  local arm_log="${arm_dir}/train.log"
  local target_ckpt="${arm_dir}/updates/${FINAL_TAG}"
  mkdir -p "${arm_dir}"

  if [[ -f "${target_ckpt}" && -f "${arm_dir}/summary.json" ]]; then
    log "[SKIP] ${arm_name} already completed (${target_ckpt})"
    return 0
  fi

  log "[START] ${arm_name} (comeback=${cb_prob}, aux_coef=${aux_c}, updates=${S3_UPDATES}, envs=${ENVS_PER_JOB}) -> ${arm_log}"
  local v1_flag=""
  if [[ -f "${V1_ANCHOR}" && "${V1_RATIO}" != "0.0" ]]; then
    v1_flag="${V1_ANCHOR}"
  fi

  "${PYTHON_BIN}" -m training.v2.ppo_v24_stage3 \
    --init-checkpoint "${INIT_U127}" \
    --value-checkpoint "${VAL_FLAG}" \
    --val-critic-mix 0.25 \
    --ref-v2-opponent "${REF_B2}" \
    --v1-anchor "${v1_flag}" \
    --output "${arm_dir}" \
    --tier "${TIER}" \
    --cancel-credit repeat_joint \
    --cancel-zero-entropy \
    --decks all19 \
    --deck-weights "${S3_DECK_WEIGHTS}" \
    --mirror-prob 0.25 \
    --deck-jitter-prob 0.20 \
    --deck-jitter-slots 3 \
    --comeback-start-prob "${cb_prob}" \
    --curriculum-warmup-games "${S3_WARMUP_GAMES}" \
    --aux-coef "${aux_c}" \
    --aux-batch-size "${S3_AUX_BS}" \
    --synccrn-probes-per-update "${S3_PROBES}" \
    --synccrn-worlds "${S3_WORLDS}" \
    --synccrn-cands "${S3_CANDS}" \
    --synccrn-sim-steps "${S3_SIM_STEPS}" \
    --synccrn-min-gain 0.10 \
    --envs "${ENVS_PER_JOB}" \
    --total-steps "${TOTAL_STEPS_CAP}" \
    --max-updates "${S3_UPDATES}" \
    --rollout-steps "${S3_ROLLOUT}" \
    --epochs "${S3_EPOCHS}" \
    --minibatch-size "${S3_MINIBATCH}" \
    --lr 1.5e-5 \
    --lr-end 1.125e-5 \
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
    --snapshot-every "${S3_SNAP_EVERY}" \
    --snapshot-pool-size 8 \
    --checkpoint-every "${S3_CKPT_EVERY}" \
    --state-save-every "${S3_STATE_EVERY}" \
    --resume-if-exists \
    --max-steps "${S3_MAX_STEPS}" \
    --device "${DEVICE}" \
    --seed "${S3_SEED}" \
    >> "${arm_log}" 2>&1

  [[ -f "${target_ckpt}" ]] || { echo "[ERROR] ${arm_name} finished without expected ${target_ckpt}!" >&2; return 1; }
  log "[DONE] ${arm_name} -> ${target_ckpt}"
}

S3_ARMS=(
  "s3_curr_only:0.15:0.0"
  "s3_curr_synccrn:0.15:0.08"
)

STEP_N=$(( PARALLEL_JOBS > 0 ? PARALLEL_JOBS : 1 ))
for (( idx=0; idx<${#S3_ARMS[@]}; idx+=STEP_N )); do
  wave_pids=()
  wave_names=()
  for (( j=0; j<STEP_N && idx+j<${#S3_ARMS[@]}; j++ )); do
    IFS=':' read -r a_nm cb_p ax_c <<< "${S3_ARMS[$((idx + j))]}"
    run_one_s3_arm "${a_nm}" "${cb_p}" "${ax_c}" &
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
    log "[FATAL] Stage-3 pilot wave failed. Inspect ${OUT_ROOT}/s3_*/train.log"
    exit 1
  fi
done

EVAL_JSON="${OUT_ROOT}/stage3_pilot_ablation_report.json"
EVAL_DEVICE="cuda"
if [[ "${GPU_INFO}" == "cpu" || "${GPU_INFO}" == "unknown" ]]; then
  EVAL_DEVICE="cpu"
fi
if [[ "${DEVICE}" != "auto" ]]; then
  EVAL_DEVICE="${DEVICE}"
fi

CAND_ARGS=()
MID_ARGS=()
if [[ "${MODE}" != "smoke" && -f "${S2_PLAIN_CTRL}" ]]; then
  CAND_ARGS+=(--candidate "s2_plain_15e6=${S2_PLAIN_CTRL}")
  if [[ -f "${S2_PLAIN_MID}" ]]; then
    MID_ARGS+=(--mid-candidate "s2_plain_15e6@u10=${S2_PLAIN_MID}")
  fi
fi

for entry in "${S3_ARMS[@]}"; do
  IFS=':' read -r a_nm _ _ <<< "${entry}"
  CAND_ARGS+=(--candidate "${a_nm}=${OUT_ROOT}/${a_nm}/updates/${FINAL_TAG}")
  if (( MID_UPD > 0 && MID_UPD < S3_UPDATES )); then
    mid_p="${OUT_ROOT}/${a_nm}/updates/${MID_TAG}"
    if [[ -f "${mid_p}" ]]; then
      MID_ARGS+=(--mid-candidate "${a_nm}@u${MID_UPD}=${mid_p}")
    fi
  fi
done

R1_OPP_VAL=""
if [[ "${MODE}" != "smoke" && -f "${REF_B2}" && "${REF_B2}" != "${INIT_U127}" ]]; then
  R1_OPP_VAL="${REF_B2}"
fi

log "=== All Stage-3 Pilot Arms Completed (${FINAL_TAG})! Launching Unified Paired Ablation Evaluation ==="
"${PYTHON_BIN}" -m training.v2.eval_stage2_lr \
  --base-policy "${INIT_U127}" \
  --r1-opp-policy "${R1_OPP_VAL}" \
  "${CAND_ARGS[@]}" \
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

log "=== V2.4 Stage-3 Low-Cost Pilot Finished! Report: ${EVAL_JSON} ==="
