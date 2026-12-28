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
# Stage 7.2 targeted BC nudge + high-custom-weight PPO defaults
PHASE2_CFG="${PHASE2_CONFIG:-training/configs/stage7-phase2.json}"
NUDGE_INIT="${NUDGE_INIT:-$OUT/latest.pt}"
NUDGE_OUT="${NUDGE_DIR:-$PWD/../stage7-bc-nudge}"
PHASE2_OUT="${PHASE2_DIR:-$PWD/../stage7-run-phase2}"
NUDGE_GAMES="${NUDGE_GAMES:-400}"
NUDGE_FOCUS="${NUDGE_FOCUS:-preset-joltik,s7-generator,s7-alakazam,s7-poison,s7-blissey,s7-ancient,s7-thorns}"
NUDGE_FOCUS_RATIO="${NUDGE_FOCUS_RATIO:-0.70}"
NUDGE_EPOCHS="${NUDGE_EPOCHS:-1}"
NUDGE_SCOPE="${NUDGE_SCOPE:-partial}"
NUDGE_LR="${NUDGE_LR:-3e-5}"
NUDGE_LR_END="${NUDGE_LR_END:-1e-5}"
NUDGE_ANCHOR_KL="${NUDGE_ANCHOR_KL:-0.25}"
NUDGE_REPLAY_KL="${NUDGE_REPLAY_KL:-1.0}"
PHASE2_STEPS="${PHASE2_STEPS:-1500000}"
# Stage 7.3 repeat_joint PPO + failure-state Teacher correction defaults (isolated from Phase 1/2 dirs!)
PHASE3_CFG="${PHASE3_CONFIG:-training/configs/stage7-phase3.json}"
PHASE3_INIT="${PHASE3_INIT:-$PHASE2_OUT/latest.pt}"
PHASE3_NUDGE_OUT="${PHASE3_NUDGE_DIR:-$PWD/../stage7-bc-nudge-p3}"
PHASE3_OUT="${PHASE3_DIR:-$PWD/../stage7-run-phase3}"
PHASE3_STEPS="${PHASE3_STEPS:-2000000}"
PHASE3_FOCUS="${PHASE3_FOCUS:-preset-joltik,preset-eevee-box,preset-gardevoir,s7-generator,s7-alakazam,s7-poison,s7-blissey,s7-thorns}"
FAILURE_MAX_GAMES="${FAILURE_MAX_GAMES:-64}"
FAILURE_MODE="${FAILURE_MODE:-all}"
# Stage 7 RLHF-PPO (Critic Warmup + Reverse Anchor-KL + Cancel Zero-Entropy) defaults
RLHF_CFG="${RLHF_CONFIG:-training/configs/stage7-rlhf.json}"
RLHF_INIT="${RLHF_INIT:-$PWD/../stage7-bc-nudge-p3a/best.pt}"
RLHF_OUT="${RLHF_DIR:-$PWD/../stage7-run-rlhf}"
RLHF_STEPS="${RLHF_STEPS:-1500000}"
# Stage 8 (2.22M expanded EntityAttention) Policy+Value Distillation & RLHF-PPO defaults
STAGE8_CFG="${STAGE8_CONFIG:-training/configs/stage8-rlhf.json}"
STAGE8_TEACHER="${STAGE8_TEACHER:-$PWD/../stage7-bc-nudge-r2/best.pt}"
STAGE8_DISTILL_OUT="${STAGE8_DISTILL_DIR:-$PWD/../stage8-distill}"
STAGE8_DISTILL_GAMES="${STAGE8_DISTILL_GAMES:-800}"
STAGE8_DISTILL_EPOCHS="${STAGE8_DISTILL_EPOCHS:-6}"
STAGE8_RLHF_OUT="${STAGE8_RLHF_DIR:-$PWD/../stage8-run-rlhf}"
STAGE8_RLHF_STEPS="${STAGE8_RLHF_STEPS:-1500000}"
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
nudge_common=(--config "$PHASE2_CFG" --init-weights "$NUDGE_INIT" --device "$DEVICE" --envs "$ENVS" \
  --games "$NUDGE_GAMES" --focus-decks "$NUDGE_FOCUS" --focus-ratio "$NUDGE_FOCUS_RATIO" \
  --replay-kl-only --replay-kl-coef "$NUDGE_REPLAY_KL" \
  --freeze-epochs 0 --unfreeze-epochs "$NUDGE_EPOCHS" --unfreeze-scope "$NUDGE_SCOPE" \
  --unfreeze-lr "$NUDGE_LR" --unfreeze-lr-end "$NUDGE_LR_END" --anchor-kl-coef "$NUDGE_ANCHOR_KL")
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
    if [[ -f "$OUT/latest.pt" ]]; then
      done_msg=$("$PY" -c 'import sys, torch; p=torch.load(sys.argv[1], map_location="cpu", weights_only=False)["progress"]["steps"]; t=int(sys.argv[2]); print(f"DONE:{p}:{t}" if p>=t else f"RESUME:{p}:{t}")' "$OUT/latest.pt" "$TOTAL_STEPS")
      if [[ "$done_msg" == DONE:* ]]; then
        echo "=== Stage 7 PPO 已完成目标步数 ($done_msg, dir=$OUT)，无需重复训练；如需加训请提高 TOTAL_STEPS ==="
        exit 0
      fi
      echo "=== Step 2/2: 断点恢复 Stage 7 PPO ($OUT, $done_msg) ==="
      "$PY" -m training.train_ppo --train --resume "$OUT/latest.pt" --device "$DEVICE" --total-steps "$TOTAL_STEPS" "$@"
      exit 0
    fi
    if [[ -f "$WARMUP_OUT/best.pt" ]]; then
      echo "=== 校验并复用已有 BC 预热权重: $WARMUP_OUT/best.pt ==="
      "$PY" -m training.stage7_bc_warmup --verify-reuse "$WARMUP_OUT" "${warmup_common[@]}"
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
  nudge-check)
    preflight
    [[ -f "$NUDGE_INIT" ]] || { echo "找不到定向 BC 起点权重 $NUDGE_INIT（请设置 NUDGE_INIT 或 RUN_DIR）" >&2; exit 1; }
    "$PY" -m training.stage7_bc_warmup --check "${nudge_common[@]}" "$@" ;;
  nudge)
    preflight
    [[ -f "$NUDGE_INIT" ]] || { echo "找不到定向 BC 起点权重 $NUDGE_INIT（请设置 NUDGE_INIT 或 RUN_DIR）" >&2; exit 1; }
    "$PY" -m training.stage7_bc_warmup --train "${nudge_common[@]}" --output "$NUDGE_OUT" "$@" ;;
  nudge-resume)
    preflight
    [[ -f "$NUDGE_OUT/resume_state.pt" ]] || { echo "找不到 $NUDGE_OUT/resume_state.pt" >&2; exit 1; }
    "$PY" -m training.stage7_bc_warmup --resume "$NUDGE_OUT" --device "$DEVICE" --envs "$ENVS" "$@" ;;
  phase2)
    preflight
    if [[ -f "$PHASE2_OUT/latest.pt" ]]; then
      done_msg=$("$PY" -c 'import sys, torch; p=torch.load(sys.argv[1], map_location="cpu", weights_only=False)["progress"]["steps"]; t=int(sys.argv[2]); print(f"DONE:{p}:{t}" if p>=t else f"RESUME:{p}:{t}")' "$PHASE2_OUT/latest.pt" "$PHASE2_STEPS")
      if [[ "$done_msg" == DONE:* ]]; then
        echo "=== Stage 7.2 PPO 已完成目标步数 ($done_msg, dir=$PHASE2_OUT)，无需重复训练；如需加训请提高 PHASE2_STEPS ==="
        exit 0
      fi
      echo "=== Step 2/2: 断点恢复 Stage 7.2 加权 PPO ($PHASE2_OUT, $done_msg) ==="
      "$PY" -m training.train_ppo --train --resume "$PHASE2_OUT/latest.pt" --device "$DEVICE" --total-steps "$PHASE2_STEPS" "$@"
      exit 0
    fi
    if [[ -f "$NUDGE_OUT/best.pt" ]]; then
      [[ -f "$NUDGE_INIT" ]] || { echo "找不到定向 BC 起点权重 $NUDGE_INIT（校验复用 $NUDGE_OUT/best.pt 需要比对起点模型）" >&2; exit 1; }
      echo "=== 校验并复用已有定向 BC 撬锁权重: $NUDGE_OUT/best.pt ==="
      "$PY" -m training.stage7_bc_warmup --verify-reuse "$NUDGE_OUT" "${nudge_common[@]}"
    elif [[ -f "$NUDGE_OUT/resume_state.pt" ]]; then
      echo "=== Step 1/2: 断点恢复定向 BC 撬锁 ($NUDGE_OUT) ==="
      "$PY" -m training.stage7_bc_warmup --resume "$NUDGE_OUT" --device "$DEVICE" --envs "$ENVS"
    else
      [[ -f "$NUDGE_INIT" ]] || { echo "找不到定向 BC 起点权重 $NUDGE_INIT（请设置 NUDGE_INIT 或 RUN_DIR）" >&2; exit 1; }
      echo "=== Step 1/2: 弱卡组定向 BC 撬锁 ($NUDGE_OUT, focus=$NUDGE_FOCUS) ==="
      "$PY" -m training.stage7_bc_warmup --train "${nudge_common[@]}" --output "$NUDGE_OUT"
    fi
    echo "=== Step 2/2: 启动 Stage 7.2 加权 PPO ($PHASE2_OUT, cfg=$PHASE2_CFG, total_steps=$PHASE2_STEPS) ==="
    "$PY" -m training.train_ppo --train --config "$PHASE2_CFG" --init-weights "$NUDGE_OUT/best.pt" \
      --device "$DEVICE" --envs "$ENVS" --total-steps "$PHASE2_STEPS" --output "$PHASE2_OUT" "$@" ;;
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
  eval-ab)
    preflight
    report="$OUT/independent/guard-ab-$(date +%Y%m%d-%H%M%S)"
    echo "CancelGuard 开关对照评测输出 $report"
    "$PY" -m training.evaluate_stage7 --checkpoint "${CKPT:-$OUT/latest.pt}" --config "$CFG" \
      --device "$DEVICE" --envs "$ENVS" --compare-guard --output "$report" "$@" ;;
  replay-failures)
    preflight
    "$PY" -m training.replay_failures --checkpoint "${CKPT:-$OUT/latest.pt}" --config "$PHASE3_CFG" \
      --device "$DEVICE" "$@" ;;
  phase3-nudge)
    preflight
    p3_nudge_common=(--config "$PHASE3_CFG" --init-weights "$PHASE3_INIT" --device "$DEVICE" --envs "$ENVS" \
      --games "$NUDGE_GAMES" --focus-decks "$PHASE3_FOCUS" --focus-ratio "$NUDGE_FOCUS_RATIO" \
      --replay-kl-only --replay-kl-coef "$NUDGE_REPLAY_KL" \
      --freeze-epochs 0 --unfreeze-epochs "$NUDGE_EPOCHS" --unfreeze-scope "$NUDGE_SCOPE" \
      --unfreeze-lr "$NUDGE_LR" --unfreeze-lr-end "$NUDGE_LR_END" --anchor-kl-coef "$NUDGE_ANCHOR_KL")
    if [[ -n "${FAILURE_REPORTS:-}" ]]; then
      shopt -s nullglob
      # shellcheck disable=SC2206
      matched_reports=(${FAILURE_REPORTS})
      shopt -u nullglob
      [[ ${#matched_reports[@]} -gt 0 ]] || { echo "FAILURE_REPORTS 未匹配到任何评测报告文件: $FAILURE_REPORTS" >&2; exit 1; }
      p3_nudge_common+=(--failure-reports "${matched_reports[@]}" --failure-max-games "$FAILURE_MAX_GAMES" --failure-mode "$FAILURE_MODE")
      if [[ -n "${FAILURE_INIT_CKPT:-}" ]]; then
        p3_nudge_common+=(--failure-init-checkpoint "$FAILURE_INIT_CKPT")
      fi
    fi
    if [[ -f "$PHASE3_NUDGE_OUT/resume_state.pt" && ! -f "$PHASE3_NUDGE_OUT/best.pt" ]]; then
      echo "=== 断点恢复失败纠正 BC ($PHASE3_NUDGE_OUT) ==="
      "$PY" -m training.stage7_bc_warmup --resume "$PHASE3_NUDGE_OUT" --device "$DEVICE" --envs "$ENVS" "$@"
    else
      [[ -f "$PHASE3_INIT" ]] || { echo "找不到 Phase 3 起点权重 $PHASE3_INIT（请设置 PHASE3_INIT=/root/autodl-tmp/stage7-run-phase2/latest.pt）" >&2; exit 1; }
      echo "=== 单独运行真实失败局面 Teacher 纠正 + 非焦点 KL 回放 ($PHASE3_NUDGE_OUT) ==="
      "$PY" -m training.stage7_bc_warmup --train "${p3_nudge_common[@]}" --output "$PHASE3_NUDGE_OUT" "$@"
    fi ;;
  phase3)
    preflight
    if [[ -f "$PHASE3_OUT/latest.pt" ]]; then
      done_msg=$("$PY" -c 'import sys, torch; p=torch.load(sys.argv[1], map_location="cpu", weights_only=False)["progress"]["steps"]; t=int(sys.argv[2]); print(f"DONE:{p}:{t}" if p>=t else f"RESUME:{p}:{t}")' "$PHASE3_OUT/latest.pt" "$PHASE3_STEPS")
      if [[ "$done_msg" == DONE:* ]]; then
        echo "=== Stage 7.3 PPO 已完成目标步数 ($done_msg, dir=$PHASE3_OUT)，无需重复训练；如需加训请提高 PHASE3_STEPS ==="
        exit 0
      fi
      echo "=== Step 2/2: 断点恢复 Stage 7.3 PPO ($PHASE3_OUT, $done_msg) ==="
      "$PY" -m training.train_ppo --train --resume "$PHASE3_OUT/latest.pt" --device "$DEVICE" --total-steps "$PHASE3_STEPS" "$@"
      exit 0
    fi
    p3_nudge_common=(--config "$PHASE3_CFG" --init-weights "$PHASE3_INIT" --device "$DEVICE" --envs "$ENVS" \
      --games "$NUDGE_GAMES" --focus-decks "$PHASE3_FOCUS" --focus-ratio "$NUDGE_FOCUS_RATIO" \
      --replay-kl-only --replay-kl-coef "$NUDGE_REPLAY_KL" \
      --freeze-epochs 0 --unfreeze-epochs "$NUDGE_EPOCHS" --unfreeze-scope "$NUDGE_SCOPE" \
      --unfreeze-lr "$NUDGE_LR" --unfreeze-lr-end "$NUDGE_LR_END" --anchor-kl-coef "$NUDGE_ANCHOR_KL")
    if [[ -n "${FAILURE_REPORTS:-}" ]]; then
      # Expand globs safely and verify every matched report exists!
      shopt -s nullglob
      # shellcheck disable=SC2206
      matched_reports=(${FAILURE_REPORTS})
      shopt -u nullglob
      [[ ${#matched_reports[@]} -gt 0 ]] || { echo "FAILURE_REPORTS 未匹配到任何评测报告文件: $FAILURE_REPORTS" >&2; exit 1; }
      p3_nudge_common+=(--failure-reports "${matched_reports[@]}" --failure-max-games "$FAILURE_MAX_GAMES" --failure-mode "$FAILURE_MODE")
      if [[ -n "${FAILURE_INIT_CKPT:-}" ]]; then
        p3_nudge_common+=(--failure-init-checkpoint "$FAILURE_INIT_CKPT")
      fi
    fi
    if [[ -f "$PHASE3_NUDGE_OUT/best.pt" ]]; then
      [[ -f "$PHASE3_INIT" ]] || { echo "找不到 Phase 3 起点权重 $PHASE3_INIT" >&2; exit 1; }
      echo "=== 校验并复用已有失败纠正 BC 权重: $PHASE3_NUDGE_OUT/best.pt ==="
      "$PY" -m training.stage7_bc_warmup --verify-reuse "$PHASE3_NUDGE_OUT" "${p3_nudge_common[@]}"
    elif [[ -f "$PHASE3_NUDGE_OUT/resume_state.pt" ]]; then
      echo "=== Step 1/2: 断点恢复失败纠正 BC ($PHASE3_NUDGE_OUT) ==="
      "$PY" -m training.stage7_bc_warmup --resume "$PHASE3_NUDGE_OUT" --device "$DEVICE" --envs "$ENVS"
    else
      [[ -f "$PHASE3_INIT" ]] || { echo "找不到 Phase 3 起点权重 $PHASE3_INIT（请设置 PHASE3_INIT=/root/autodl-tmp/stage7-run-phase2/latest.pt）" >&2; exit 1; }
      echo "=== Step 1/2: 真实失败局面 Teacher 纠正 + 非焦点 KL 回放 ($PHASE3_NUDGE_OUT) ==="
      "$PY" -m training.stage7_bc_warmup --train "${p3_nudge_common[@]}" --output "$PHASE3_NUDGE_OUT"
    fi
    echo "=== Step 2/2: 启动 Stage 7.3 repeat_joint PPO ($PHASE3_OUT, cfg=$PHASE3_CFG, total_steps=$PHASE3_STEPS) ==="
    "$PY" -m training.train_ppo --train --config "$PHASE3_CFG" --init-weights "$PHASE3_NUDGE_OUT/best.pt" \
      --device "$DEVICE" --envs "$ENVS" --total-steps "$PHASE3_STEPS" --output "$PHASE3_OUT" "$@" ;;
  rlhf)
    preflight
    if [[ -f "$RLHF_OUT/latest.pt" ]]; then
      done_msg=$("$PY" -c 'import sys, torch; p=torch.load(sys.argv[1], map_location="cpu", weights_only=False)["progress"]["steps"]; t=int(sys.argv[2]); print(f"DONE:{p}:{t}" if p>=t else f"RESUME:{p}:{t}")' "$RLHF_OUT/latest.pt" "$RLHF_STEPS")
      if [[ "$done_msg" == DONE:* ]]; then
        echo "=== Stage 7 RLHF-PPO 已完成目标步数 ($done_msg, dir=$RLHF_OUT)，无需重复训练；如需加训请提高 RLHF_STEPS ==="
        exit 0
      fi
      echo "=== 断点恢复 Stage 7 RLHF-PPO ($RLHF_OUT, $done_msg) ==="
      "$PY" -m training.train_ppo --train --resume "$RLHF_OUT/latest.pt" --device "$DEVICE" --envs "$ENVS" --total-steps "$RLHF_STEPS" "$@"
      exit 0
    fi
    [[ -f "$RLHF_INIT" ]] || { echo "找不到 RLHF 起点权重 $RLHF_INIT（请设置 RLHF_INIT=.../best.pt）" >&2; exit 1; }
    echo "=== 启动 Stage 7 RLHF-PPO (Critic 预热 + Anchor-KL + 取消零熵, dir=$RLHF_OUT, steps=$RLHF_STEPS) ==="
    "$PY" -m training.train_ppo --train --config "$RLHF_CFG" --init-weights "$RLHF_INIT" \
      --device "$DEVICE" --envs "$ENVS" --total-steps "$RLHF_STEPS" --output "$RLHF_OUT" "$@" ;;
  stage8-distill)
    preflight
    [[ -f "$STAGE8_TEACHER" ]] || { echo "找不到 Stage 8 蒸馏教师权重 $STAGE8_TEACHER" >&2; exit 1; }
    echo "=== Stage 8 全量策略+价值蒸馏 (928k -> 2.22M, games=$STAGE8_DISTILL_GAMES, epochs=$STAGE8_DISTILL_EPOCHS, out=$STAGE8_DISTILL_OUT) ==="
    "$PY" -m training.stage8_distill --train --config "$STAGE8_CFG" --teacher-checkpoint "$STAGE8_TEACHER" \
      --device "$DEVICE" --envs "$ENVS" --games "$STAGE8_DISTILL_GAMES" --epochs "$STAGE8_DISTILL_EPOCHS" \
      --output "$STAGE8_DISTILL_OUT" "$@" ;;
  stage8-rlhf)
    preflight
    if [[ -f "$STAGE8_RLHF_OUT/latest.pt" ]]; then
      done_msg=$("$PY" -c 'import sys, torch; p=torch.load(sys.argv[1], map_location="cpu", weights_only=False)["progress"]["steps"]; t=int(sys.argv[2]); print(f"DONE:{p}:{t}" if p>=t else f"RESUME:{p}:{t}")' "$STAGE8_RLHF_OUT/latest.pt" "$STAGE8_RLHF_STEPS")
      if [[ "$done_msg" == DONE:* ]]; then
        echo "=== Stage 8 RLHF-PPO 已完成目标步数 ($done_msg, dir=$STAGE8_RLHF_OUT) ==="
        exit 0
      fi
      echo "=== 断点恢复 Stage 8 RLHF-PPO ($STAGE8_RLHF_OUT, $done_msg) ==="
      "$PY" -m training.train_ppo --train --resume "$STAGE8_RLHF_OUT/latest.pt" --device "$DEVICE" --envs "$ENVS" --total-steps "$STAGE8_RLHF_STEPS" "$@"
      exit 0
    fi
    init_s8="${STAGE8_INIT:-$STAGE8_DISTILL_OUT/best.pt}"
    [[ -f "$init_s8" ]] || { echo "找不到 Stage 8 起点权重 $init_s8（请先运行 bash stage7.sh stage8-distill）" >&2; exit 1; }
    echo "=== 启动 Stage 8 2.22M RLHF-PPO (dir=$STAGE8_RLHF_OUT, steps=$STAGE8_RLHF_STEPS) ==="
    "$PY" -m training.train_ppo --train --config "$STAGE8_CFG" --init-weights "$init_s8" \
      --device "$DEVICE" --envs "$ENVS" --total-steps "$STAGE8_RLHF_STEPS" --output "$STAGE8_RLHF_OUT" "$@" ;;
  stage9-value)
    preflight
    s9v_policy="${STAGE9_VALUE_POLICY:-$PWD/../stage7-bc-nudge-r2/best.pt}"
    s9v_cfg="${STAGE9_VALUE_CONFIG:-training/configs/stage7-rlhf.json}"
    s9v_games="${STAGE9_VALUE_GAMES:-4000}"
    s9v_epochs="${STAGE9_VALUE_EPOCHS:-10}"
    s9v_workers="${STAGE9_VALUE_WORKERS:-1}"
    s9v_out="${STAGE9_VALUE_DIR:-$PWD/../stage9-value-v1}"
    [[ -f "$s9v_policy" ]] || { echo "找不到 ValueNet 采样策略权重 $s9v_policy" >&2; exit 1; }
    echo "=== Stage 9.1c 独立 ValueNet 训练 (policy=$s9v_policy, games=$s9v_games, workers=$s9v_workers, epochs=$s9v_epochs, out=$s9v_out) ==="
    s9v_extra=()
    if [[ -n "${STAGE9_VALUE_ENVS_PER_WORKER:-}" ]]; then
      s9v_extra+=(--envs-per-worker "$STAGE9_VALUE_ENVS_PER_WORKER")
    fi
    "$PY" -m training.stage9_value_net --config "$s9v_cfg" --policy-checkpoint "$s9v_policy" \
      --device "$DEVICE" --envs "$ENVS" --workers "$s9v_workers" "${s9v_extra[@]}" \
      --games "$s9v_games" --epochs "$s9v_epochs" \
      --output "$s9v_out" "$@" ;;
  stage9-eval)
    preflight
    s9_ckpt="${CKPT:-$STAGE8_DISTILL_OUT/best.pt}"
    s9_out="${STAGE9_EVAL_DIR:-$PWD/../stage9-search-eval/$(date +%Y%m%d-%H%M%S)}"
    [[ -f "$s9_ckpt" ]] || { echo "找不到 Stage 9.1 评测权重 $s9_ckpt" >&2; exit 1; }
    echo "=== Stage 9.1 零训练成本暗表 Gumbel 搜索对照评测 ($s9_ckpt -> $s9_out) ==="
    "$PY" -m training.stage9_search_eval --checkpoint "$s9_ckpt" --config "$STAGE8_CFG" \
      --device "$DEVICE" --envs "$ENVS" --output "$s9_out" "$@" ;;
  stage10-migrate)
    preflight
    "$PY" -m training.stage10_migrate "$@" ;;
  stage10-exit)
    # Reuse the ExIt optimizer defaults, but isolate results from the teacher.
    export STAGE9_EXIT_INIT="${CKPT:-$PWD/../stage9-exit-r2/best.pt}"
    export STAGE9_EXIT_VALUE="${STAGE10_VALUE:-$PWD/../stage9-value-v3/best.pt}"
    export STAGE9_EXIT_CONFIG="${STAGE10_CFG:-training/configs/stage7-rlhf.json}"
    export STAGE9_EXIT_DIR="${STAGE10_EXIT_DIR:-$PWD/../stage10-exit-$(date +%Y%m%d-%H%M%S)}"
    [[ -f "$STAGE9_EXIT_VALUE" ]] || { echo "找不到 Stage 10 估值权重 $STAGE9_EXIT_VALUE" >&2; exit 1; }
    pool_args=(--both-sides-search --choice-scope "${STAGE10_CHOICE_SCOPE:-board_hand_deck}"
               --turn-horizon "${STAGE10_HORIZON:-2}" --max-sim-steps "${STAGE10_MAX_SIM_STEPS:-64}")
    if [[ -n "${STAGE10_DECKS:-}" && "$STAGE10_DECKS" != all19 ]]; then
      pool_args+=(--decks "$STAGE10_DECKS" --restrict-both-sides)
    fi
    exec bash "$PWD/stage7.sh" stage9-exit "${pool_args[@]}" "$@" ;;
  stage9-exit)
    preflight
    s9e_init="${STAGE9_EXIT_INIT:-$PWD/../stage7-bc-nudge-r2/best.pt}"
    s9e_val="${STAGE9_EXIT_VALUE:-$PWD/../stage9-value-v2/best.pt}"
    if [[ ! -f "$s9e_val" && -f "$PWD/../stage9-value-v1/best.pt" ]]; then
      s9e_val="$PWD/../stage9-value-v1/best.pt"
    fi
    s9e_cfg="${STAGE9_EXIT_CONFIG:-training/configs/stage7-rlhf.json}"
    s9e_games="${STAGE9_EXIT_GAMES:-2000}"
    s9e_workers="${STAGE9_EXIT_WORKERS:-6}"
    s9e_envs="${STAGE9_EXIT_ENVS_PER_WORKER:-4}"
    s9e_epochs="${STAGE9_EXIT_EPOCHS:-8}"
    s9e_out="${STAGE9_EXIT_DIR:-$PWD/../stage9-exit-r2}"
    [[ -f "$s9e_init" ]] || { echo "找不到 Stage 9.3b 起点策略权重 $s9e_init" >&2; exit 1; }
    echo "=== Stage 9.3b Expert Iteration 多进程搜索蒸馏 (init=$s9e_init, val=$s9e_val, games=$s9e_games, workers=$s9e_workers x $s9e_envs envs, out=$s9e_out) ==="
    s9e_extra=()
    if [[ -f "$s9e_val" ]]; then
      s9e_extra+=(--value-checkpoint "$s9e_val")
    fi
    "$PY" -m training.stage9_exit --config "$s9e_cfg" --init-checkpoint "$s9e_init" \
      "${s9e_extra[@]}" --device "$DEVICE" --games "$s9e_games" \
      --workers "$s9e_workers" --envs-per-worker "$s9e_envs" \
      --worlds 3 --top-k 3 --turn-horizon 2 --max-sim-steps 48 --skip-prior 0.85 \
      --choice-scope board_hand --choice-top-k 3 --choice-skip-prior 0.85 \
      --search-depth 3 --ply2-top-k 2 --ply2-skip-prior 0.70 --ply3-skip-prior 0.65 \
      --deep-q-scale 1.0 --max-deep-splits 4 --terminal-progress-tiebreak 0.12 \
      --min-flip-margin 0.10 --min-world-agreement 0.66 --min-q-margin 0.05 --drop-noisy-flips \
      --flipped-weight 2.5 --flipped-one-hot-blend 0.25 --anchor-kl-coef 0.10 --select-by flipped \
      --epochs "$s9e_epochs" --lr 4e-5 \
      --output "$s9e_out" "$@" ;;
  stage10-duel)
    export STAGE10_EVAL_DIR="${STAGE10_EVAL_DIR:-$PWD/../stage10-duel-$(date +%Y%m%d-%H%M%S)}"
    exec bash "$PWD/stage7.sh" stage10-ablate --opponent-search --paired-seats --skip-raw "$@" ;;
  stage10-ablate)
    preflight
    s10_ckpt="${CKPT:-$PWD/../stage9-exit-r2/best.pt}"
    s10_val="${STAGE10_VALUE:-$PWD/../stage9-value-v3/best.pt}"
    s10_cfg="${STAGE10_CFG:-training/configs/stage7-rlhf.json}"
    s10_scope="${STAGE10_CHOICE_SCOPE:-board_hand_deck}"
    s10_horizon="${STAGE10_HORIZON:-2}"
    s10_steps="${STAGE10_MAX_SIM_STEPS:-64}"
    s10_games="${STAGE10_GAMES_PER_DECK:-10}"
    s10_decks="${STAGE10_DECKS:-all19}"
    s10_out="${STAGE10_EVAL_DIR:-$PWD/../stage10-ablate-${s10_scope}-h${s10_horizon}}"
    [[ -f "$s10_ckpt" ]] || { echo "找不到 Stage 10 评测策略权重 $s10_ckpt" >&2; exit 1; }
    echo "=== Stage 10 Step 1 离线消融评测 (scope=$s10_scope, horizon=$s10_horizon, decks=$s10_decks, games/deck=$s10_games, out=$s10_out) ==="
    s10_extra=()
    if [[ "$s10_val" != "none" ]]; then
      [[ -f "$s10_val" ]] || { echo "找不到 Stage 10 估值权重 ${s10_val}（如确认不使用 ValueNet 请显式设置 STAGE10_VALUE=none）" >&2; exit 1; }
      s10_extra+=(--value-checkpoint "$s10_val")
    fi
    "$PY" -m training.stage9_search_eval --checkpoint "$s10_ckpt" "${s10_extra[@]}" \
      --config "$s10_cfg" --opponent self --mirror --decks "$s10_decks" --games-per-deck "$s10_games" \
      --device "$DEVICE" --envs "$ENVS" \
      --worlds 3 --top-k 3 --turn-horizon "$s10_horizon" --max-sim-steps "$s10_steps" --skip-prior 0.85 \
      --choice-scope "$s10_scope" --choice-top-k 3 --choice-skip-prior 0.85 \
      --deck-search-top-k 3 --deck-search-skip-prior 0.85 \
      --search-depth 3 --ply2-top-k 2 --ply2-skip-prior 0.70 --ply3-skip-prior 0.65 \
      --deep-q-scale 1.0 --max-deep-splits 4 --terminal-progress-tiebreak 0.12 \
      --output "$s10_out" "$@" ;;
  stage10-value-v4)
    preflight
    s10v_policy="${STAGE10_VALUE_POLICY:-$PWD/../stage9-exit-r2/best.pt}"
    s10v_warm="${STAGE10_VALUE_WARM:-$PWD/../stage9-value-v3/best.pt}"
    s10v_cfg="${STAGE10_VALUE_CONFIG:-training/configs/stage7-rlhf.json}"
    s10v_games="${STAGE10_VALUE_GAMES:-8000}"
    s10v_epochs="${STAGE10_VALUE_EPOCHS:-10}"
    s10v_workers="${STAGE10_VALUE_WORKERS:-6}"
    s10v_aux="${STAGE10_AUX_WEIGHT:-0.25}"
    s10v_out="${STAGE10_VALUE_DIR:-$PWD/../stage10-value-v4}"
    [[ -f "$s10v_policy" ]] || { echo "找不到 Stage 10 ValueNet V4 采样策略权重 $s10v_policy" >&2; exit 1; }
    echo "=== Stage 10 Step 2 多任务辅助头 ValueNet V4 训练 (policy=$s10v_policy, aux=$s10v_aux, games=$s10v_games, workers=$s10v_workers, out=$s10v_out) ==="
    s10v_extra=()
    if [[ -n "${STAGE10_VALUE_ENVS_PER_WORKER:-}" ]]; then
      s10v_extra+=(--envs-per-worker "$STAGE10_VALUE_ENVS_PER_WORKER")
    fi
    if [[ "$s10v_warm" != "none" ]]; then
      [[ -f "$s10v_warm" ]] || { echo "找不到 Stage 10 ValueNet 热启动权重 ${s10v_warm}（如确认从策略主干冷启动请显式设置 STAGE10_VALUE_WARM=none）" >&2; exit 1; }
      s10v_extra+=(--warm-start-value "$s10v_warm")
    fi
    "$PY" -m training.stage9_value_net --config "$s10v_cfg" --policy-checkpoint "$s10v_policy" \
      --device "$DEVICE" --envs "$ENVS" --workers "$s10v_workers" "${s10v_extra[@]}" \
      --games "$s10v_games" --epochs "$s10v_epochs" --aux-weight "$s10v_aux" \
      --lr 1e-4 --lr-end 1e-5 \
      --output "$s10v_out" "$@" ;;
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
    echo 'bash stage7.sh {check|warmup-check|warmup-smoke|warmup|warmup-resume|full|nudge-check|nudge|nudge-resume|phase2|smoke|train|resume|status|eval|pack}'
    echo 'Phase 1: bash stage7.sh warmup-check && RUN_DIR=../stage7-run-v2 bash stage7.sh full'
    echo 'Phase 2: NUDGE_INIT=../stage7-run-v2/latest.pt bash stage7.sh phase2'
    echo 'Stage 10: stage10-migrate | stage10-duel | stage10-ablate | stage10-exit | stage10-value-v4'
    echo '用法与示例见 training/STAGE7.md 和 training/STAGE10.md' ;;
esac
