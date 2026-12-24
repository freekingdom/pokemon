#!/usr/bin/env bash
# Run from the extracted project. Existing training directories are never reused by "train".
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
OUT="${RUN_DIR:-$PWD/../stage7-run}"
WARMUP_OUT="${WARMUP_DIR:-$PWD/../stage7-bc-warmup}"
DEVICE="${DEVICE:-cuda}"
ENVS="${ENVS:-20}"
CFG="${CONFIG:-training/configs/stage7.json}"
INIT="${INIT:-models/stage7-u1361.pt}"
WARMUP_GAMES="${WARMUP_GAMES:-640}"
FREEZE_EPOCHS="${FREEZE_EPOCHS:-4}"
FREEZE_LR="${FREEZE_LR:-1e-3}"
FREEZE_LR_END="${FREEZE_LR_END:-2e-4}"
UNFREEZE_EPOCHS="${UNFREEZE_EPOCHS:-1}"
UNFREEZE_SCOPE="${UNFREEZE_SCOPE:-partial}"
UNFREEZE_LR="${UNFREEZE_LR:-2e-5}"
UNFREEZE_LR_END="${UNFREEZE_LR_END:-5e-6}"
ANCHOR_KL="${ANCHOR_KL:-0.25}"
TOTAL_STEPS="${TOTAL_STEPS:-500000}"
PPO_LR="${PPO_LR:-1.5e-5}"
PPO_LR_END="${PPO_LR_END:-5e-6}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mode="${1:-help}"
if (( $# )); then shift; fi
preflight() {
  command -v node >/dev/null || { echo '未找到 Node.js，请切回可运行 Stage6 的环境。' >&2; exit 1; }
  node -e "if(+process.versions.node.split('.')[0]<22) console.warn('Node.js 22.13+ recommended; checking actual compatibility')"
  "$PY" -c 'import numpy, torch, sys; print("Python",sys.version.split()[0],"NumPy",numpy.__version__,"Torch",torch.__version__,"CUDA",torch.cuda.is_available())'
}
common=(--config "$CFG" --init-weights "$INIT" --device "$DEVICE")
warmup_common=(--config "$CFG" --init-weights "$INIT" --device "$DEVICE" --envs "$ENVS" \
  --games "$WARMUP_GAMES" --freeze-epochs "$FREEZE_EPOCHS" --freeze-lr "$FREEZE_LR" --freeze-lr-end "$FREEZE_LR_END" \
  --unfreeze-epochs "$UNFREEZE_EPOCHS" --unfreeze-scope "$UNFREEZE_SCOPE" \
  --unfreeze-lr "$UNFREEZE_LR" --unfreeze-lr-end "$UNFREEZE_LR_END" --anchor-kl-coef "$ANCHOR_KL")
case "$mode" in
  check)
    preflight
    "$PY" -m training.train_ppo --check "${common[@]}" --envs "$ENVS" "$@" ;;
  warmup-check)
    preflight
    "$PY" -m training.stage7_bc_warmup --check "${warmup_common[@]}" "$@" ;;
  warmup-smoke)
    preflight
    tmp=$(mktemp -d "$PWD/../stage7-warmup-smoke.XXXXXX")
    echo "BC 预热短训输出 $tmp/warmup -> PPO 短训输出 $tmp/ppo"
    "$PY" -m training.stage7_bc_warmup --train --config "$CFG" --init-weights "$INIT" --device "$DEVICE" \
      --envs 2 --threads 1 --games 4 --freeze-epochs 1 --unfreeze-epochs 1 --batch-size 32 --output "$tmp/warmup"
    "$PY" -m training.train_ppo --train --config "$CFG" --init-weights "$tmp/warmup/best.pt" --device "$DEVICE" \
      --envs 2 --threads 1 --rollout-steps 128 --minibatch-size 64 --eval-every 0 --total-steps 128 --output "$tmp/ppo"
    "$PY" -m training.train_ppo --check --resume "$tmp/ppo/latest.pt" --device "$DEVICE"
    "$PY" -m training.stage7_status "$tmp/ppo" ;;
  warmup)
    preflight
    "$PY" -m training.stage7_bc_warmup --train "${warmup_common[@]}" --output "$WARMUP_OUT" "$@" ;;
  warmup-resume)
    preflight
    [[ -f "$WARMUP_OUT/resume_state.pt" ]] || { echo "找不到 $WARMUP_OUT/resume_state.pt" >&2; exit 1; }
    "$PY" -m training.stage7_bc_warmup --resume "$WARMUP_OUT" --device "$DEVICE" --envs "$ENVS" "$@" ;;
  full)
    preflight
    if [[ -f "$WARMUP_OUT/best.pt" ]]; then
      echo "=== 复用已有 BC 预热权重: $WARMUP_OUT/best.pt ==="
    elif [[ -f "$WARMUP_OUT/resume_state.pt" ]]; then
      echo "=== Step 1/2: 断点恢复 Stage 7 BC 预热 ($WARMUP_OUT) ==="
      "$PY" -m training.stage7_bc_warmup --resume "$WARMUP_OUT" --device "$DEVICE" --envs "$ENVS"
    else
      echo "=== Step 1/2: Stage 7 冻结主干 + 局部温和解冻 Teacher BC 预热 ($WARMUP_OUT) ==="
      "$PY" -m training.stage7_bc_warmup --train "${warmup_common[@]}" --output "$WARMUP_OUT"
    fi
    echo "=== Step 2/2: 启动带 CancelGuard 的 Stage 7 PPO ($OUT, total_steps=$TOTAL_STEPS, lr=$PPO_LR->$PPO_LR_END) ==="
    "$PY" -m training.train_ppo --train --config "$CFG" --init-weights "$WARMUP_OUT/best.pt" \
      --device "$DEVICE" --envs "$ENVS" --lr "$PPO_LR" --lr-end "$PPO_LR_END" \
      --total-steps "$TOTAL_STEPS" --output "$OUT" "$@" ;;
  smoke)
    preflight
    tmp=$(mktemp -d "$PWD/../stage7-smoke.XXXXXX")
    echo "短训输出 $tmp/run"
    "$PY" -m training.train_ppo --train "${common[@]}" --envs 2 --threads 1 --rollout-steps 128 \
      --minibatch-size 64 --eval-every 0 --total-steps 128 --output "$tmp/run"
    "$PY" -m training.train_ppo --check --resume "$tmp/run/latest.pt" --device "$DEVICE"
    "$PY" -m training.stage7_status "$tmp/run" ;;
  train)
    preflight
    "$PY" -m training.train_ppo --train "${common[@]}" --envs "$ENVS" --output "$OUT" "$@" ;;
  resume)
    preflight
    [[ -f "$OUT/latest.pt" ]] || { echo "找不到 $OUT/latest.pt" >&2; exit 1; }
    options=(--device "$DEVICE")
    if [[ -n "${ENVS_OVERRIDE:-}" ]]; then options+=(--envs "$ENVS_OVERRIDE"); fi
    "$PY" -m training.train_ppo --train --resume "$OUT/latest.pt" "${options[@]}" "$@" ;;
  status)
    "$PY" -m training.stage7_status "$OUT" ;;
  eval)
    preflight
    report="$OUT/independent/$(date +%Y%m%d-%H%M%S)"
    echo "独立评测输出 $report"
    "$PY" -m training.evaluate_stage7 --checkpoint "${CKPT:-$OUT/latest.pt}" --config "$CFG" \
      --device "$DEVICE" --envs "$ENVS" --output "$report" "$@" ;;
  pack)
    [[ -f "$OUT/latest.pt" ]] || { echo "找不到 $OUT/latest.pt" >&2; exit 1; }
    archive="$OUT-reports-$(date +%Y%m%d-%H%M%S).tar.gz"
    files=(manifest.json catalog.json metrics.jsonl episodes.jsonl latest.pt)
    if [[ -f "$OUT/self_play_pool/anchor.pt" ]]; then files+=(self_play_pool/anchor.pt); fi
    for name in evaluations independent; do
      if [[ -d "$OUT/$name" ]]; then files+=("$name"); fi
    done
    tar -czf "$archive" -C "$OUT" "${files[@]}"
    echo "$archive" ;;
  *)
    echo 'bash stage7.sh {check|warmup-check|warmup-smoke|warmup|warmup-resume|full|smoke|train|resume|status|eval|pack}'
    echo '推荐流程: bash stage7.sh warmup-check && RUN_DIR=../stage7-run-v2 bash stage7.sh full'
    echo '用法与示例见 training/STAGE7.md' ;;
esac
