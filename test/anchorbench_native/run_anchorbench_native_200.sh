#!/usr/bin/env bash
# Detached 200-case AnchorBench evaluation launcher for 100% Native Official MiniCPM-o 4.5
# Zero Gander (mcpmft) code; runs Count (100) -> Step (100) on 4xH100 via real-time wall-clock pacing.
#
# Usage:
#   nohup bash test/anchorbench_native/run_anchorbench_native_200.sh > AnchorBench-main/Evaluation/minicpm_o45_native_anchorbench/run.log 2>&1 < /dev/null &
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="${PROJECT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
BENCH_DIR="${BENCH_DIR:-$PROJECT/AnchorBench-main}"
OUT_ROOT="${OUT_ROOT:-$BENCH_DIR/Evaluation/minicpm_o45_native_anchorbench}"
SUITE="$SCRIPT_DIR/run_anchorbench_native_suite.sh"
NUM_GPUS="${NUM_GPUS:-4}"

mkdir -p "$OUT_ROOT"
if [[ ! -d "$OUT_ROOT/anchor_count_100/1" ]]; then
  cp -a "$BENCH_DIR/datasets/anchor_count_100" "$OUT_ROOT/anchor_count_100"
fi
if [[ ! -d "$OUT_ROOT/anchor_step_100/1" ]]; then
  cp -a "$BENCH_DIR/datasets/anchor_step_100" "$OUT_ROOT/anchor_step_100"
fi

echo "{\"status\": \"RUNNING_COUNT\", \"started_at\": \"$(date -u +%FT%TZ)\"}" > "$OUT_ROOT/NATIVE_ANCHORBENCH_STATUS.json"
bash "$SUITE" count "$OUT_ROOT/anchor_count_100" "$NUM_GPUS"

echo "{\"status\": \"RUNNING_STEP\", \"count_done_at\": \"$(date -u +%FT%TZ)\"}" > "$OUT_ROOT/NATIVE_ANCHORBENCH_STATUS.json"
bash "$SUITE" step "$OUT_ROOT/anchor_step_100" "$NUM_GPUS"

echo "{\"status\": \"ALL_COMPLETED\", \"finished_at\": \"$(date -u +%FT%TZ)\"}" > "$OUT_ROOT/NATIVE_ANCHORBENCH_STATUS.json"
echo "=== ALL 200 CASES COMPLETED (NATIVE OFFICIAL MINICPM-O 4.5 ON ANCHORBENCH) ==="
