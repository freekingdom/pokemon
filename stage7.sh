#!/usr/bin/env bash
# Run from the extracted project. Existing training directories are never reused by "train".
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
OUT="${RUN_DIR:-$PWD/../stage7-run}"
DEVICE="${DEVICE:-cuda}"
ENVS="${ENVS:-20}"
CFG="${CONFIG:-training/configs/stage7.json}"
INIT="${INIT:-models/stage7-u1361.pt}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mode="${1:-help}"
if (( $# )); then shift; fi
preflight() {
  command -v node >/dev/null || { echo '未找到 Node.js，请切回可运行 Stage6 的环境。' >&2; exit 1; }
  node -e "if(+process.versions.node.split('.')[0]<22) console.warn('Node.js 22.13+ recommended; checking actual compatibility')"
  "$PY" -c 'import numpy, torch, sys; print("Python",sys.version.split()[0],"NumPy",numpy.__version__,"Torch",torch.__version__,"CUDA",torch.cuda.is_available())'
}
common=(--config "$CFG" --init-weights "$INIT" --device "$DEVICE")
case "$mode" in
  check)
    preflight
    "$PY" -m training.train_ppo --check "${common[@]}" --envs "$ENVS" "$@" ;;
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
    "$PY" -m training.evaluate_stage7 --checkpoint "${CKPT:-$OUT/latest.pt}" --device "$DEVICE" \
      --envs "$ENVS" --output "$report" "$@" ;;
  pack)
    [[ -f "$OUT/latest.pt" ]] || { echo "找不到 $OUT/latest.pt" >&2; exit 1; }
    archive="$OUT-reports-$(date +%Y%m%d-%H%M%S).tar.gz"
    files=(manifest.json catalog.json metrics.jsonl episodes.jsonl latest.pt)
    for name in evaluations independent; do
      if [[ -d "$OUT/$name" ]]; then files+=("$name"); fi
    done
    tar -czf "$archive" -C "$OUT" "${files[@]}"
    echo "$archive" ;;
  *)
    echo 'bash stage7.sh {check|smoke|train|resume|status|eval|pack}'
    echo '用法与示例见 training/STAGE7.md' ;;
esac
