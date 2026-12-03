#!/bin/zsh
# Start the parent run and then its fork the way the Caliper app's model runner does: each run gets
# CALIPER_RUN_ID and CALIPER_RUN_DIR, and the fork also gets CALIPER_RUN_PARENT, CALIPER_RUN_RESUME
# (the parent's checkpoint at FORK_AT) and CALIPER_RUN_PARAMS (its changed learning rate).
# Usage: finetune/run.sh <out dir> <steps> <fork step> <fork lr> [sample every] [--noaa-dir DIR]
set -e
OUT=${1:A}; STEPS=$2; FORK=$3; FLR=$4
ROOT=${0:A:h:h}
shift 4
EVERY=50
if (( $# )) && [[ "$1" != --* ]]; then
  EVERY=$1
  shift
fi
PHOTO_ARGS=("$@")
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x "$ROOT/../venv/bin/python" ]]; then
  PY="$ROOT/../venv/bin/python"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="python3"
fi
mkdir -p "$OUT/parent" "$OUT/fork"
cd "$ROOT"
CALIPER_RUN_ID=parent CALIPER_RUN_DIR="$OUT/parent" FORK_AT=$FORK \
  "$PY" -m caliper_diffusion.finetune --steps "$STEPS" --sample-every "$EVERY" "${PHOTO_ARGS[@]}"
CALIPER_RUN_ID=fork CALIPER_RUN_PARENT=parent CALIPER_RUN_DIR="$OUT/fork" \
  CALIPER_RUN_RESUME="$OUT/parent/checkpoint-$FORK.pt" CALIPER_RUN_PARAMS="{\"lr\": $FLR}" \
  "$PY" -m caliper_diffusion.finetune --steps "$STEPS" --sample-every "$EVERY" "${PHOTO_ARGS[@]}"
