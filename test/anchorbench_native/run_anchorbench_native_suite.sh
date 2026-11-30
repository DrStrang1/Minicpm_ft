#!/usr/bin/env bash
# End-to-end AnchorBench official evaluation suite for 100% Native Official MiniCPM-o 4.5
# Zero Gander (mcpmft) code; strictly read-only outside /mnt/afs/260010245!
#
# Usage:
#   bash run_anchorbench_native_suite.sh <task:count|step> <target_dir> [num_gpus:4] [case_ids_optional]
set -euo pipefail

TASK="${1:?task (count|step) required}"
TARGET_DIR="${2:?target_dir required}"
NUM_GPUS="${3:-4}"
CASE_IDS="${4:-}"

PROJECT="/mnt/afs/260010245/minicpm_o45_anchor_tail"
BENCH_DIR="$PROJECT/AnchorBench-main"
INFER_PY="$PROJECT/venv/bin/python"
EVAL_PY="/data/250010188/miniconda3/envs/tri/bin/python"
INFER_SCRIPT="$PROJECT/test/anchorbench_native/anchorbench_minicpm_native.py"
EVAL_SHIM="$PROJECT/cache/eval_shim"

# Strictly isolate all caches inside /mnt/afs/260010245
export HOME="$PROJECT/cache/home"
export HF_HOME="$PROJECT/cache/hf"
export HF_ENDPOINT="https://hf-mirror.com"
export TORCH_HOME="$PROJECT/cache/torch"
export XDG_CACHE_HOME="$PROJECT/cache/xdg"
export TMPDIR="$PROJECT/cache/tmp"
export NEMO_CACHE_DIR="$PROJECT/cache/nemo"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HOME" "$HF_HOME" "$TORCH_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$NEMO_CACHE_DIR"

run_infer_sharded() {
  local mode="$1"
  local pids=()
  local extra=()
  if [[ -n "$CASE_IDS" ]]; then
    extra+=(--case-ids "$CASE_IDS")
  fi
  echo "[$(date -u +%FT%TZ)] >>> Native MiniCPM-o 4.5 real-time inference: task=$TASK mode=$mode gpus=$NUM_GPUS dir=$TARGET_DIR"
  for ((g=0; g<NUM_GPUS; g++)); do
    CUDA_VISIBLE_DEVICES="$g" "$INFER_PY" "$INFER_SCRIPT" "$TARGET_DIR" \
      --anchorbench-root "$BENCH_DIR" \
      --mode "$mode" \
      --task "$TASK" \
      --shard-id "$g" \
      --num-shards "$NUM_GPUS" \
      --skip-existing \
      "${extra[@]}" &
    pids+=($!)
  done
  local fail=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      fail=1
    fi
  done
  if [[ "$fail" -ne 0 ]]; then
    echo "[ERROR] Inference shard failed for task=$TASK mode=$mode" >&2
    exit 1
  fi
}

cd "$BENCH_DIR"

# 1. Clean inference (real-time wall-clock)
run_infer_sharded clean

# 2. Official AnchorBench Clean ASR + VAD metadata
echo "[$(date -u +%FT%TZ)] >>> Clean ASR (Parakeet) + VAD metadata..."
PYTHONPATH="$EVAL_SHIM" CUDA_VISIBLE_DEVICES=0 "$EVAL_PY" eval/transcribe.py "$TARGET_DIR" --audio-name clean_output.wav
PYTHONPATH="$EVAL_SHIM" CUDA_VISIBLE_DEVICES=0 "$EVAL_PY" eval/build_metadata.py "$TARGET_DIR" --source clean_output

# 3. Official AnchorBench dynamic input construction
echo "[$(date -u +%FT%TZ)] >>> Constructing dynamic_input.wav (task=$TASK)..."
PYTHONPATH="$EVAL_SHIM" "$EVAL_PY" eval/get_dynamic_input.py "$TARGET_DIR" --task "$TASK" --overwrite

# 4. Dynamic inference (real-time wall-clock)
run_infer_sharded dynamic

# 5. Official AnchorBench Dynamic ASR (+ Step VAD metadata)
echo "[$(date -u +%FT%TZ)] >>> Dynamic ASR (Parakeet)..."
if [[ "$TASK" == "count" ]]; then
  PYTHONPATH="$EVAL_SHIM" CUDA_VISIBLE_DEVICES=0 "$EVAL_PY" eval/transcribe.py "$TARGET_DIR" --audio-name dynamic_input.wav
  PYTHONPATH="$EVAL_SHIM" CUDA_VISIBLE_DEVICES=0 "$EVAL_PY" eval/transcribe.py "$TARGET_DIR" --audio-name dynamic_output.wav
else
  PYTHONPATH="$EVAL_SHIM" CUDA_VISIBLE_DEVICES=0 "$EVAL_PY" eval/transcribe.py "$TARGET_DIR" --audio-name dynamic_output.wav
  PYTHONPATH="$EVAL_SHIM" CUDA_VISIBLE_DEVICES=0 "$EVAL_PY" eval/build_metadata.py "$TARGET_DIR" --source dynamic_output
fi

# 6. Official AnchorBench LLM Judge scoring
echo "[$(date -u +%FT%TZ)] >>> Running Official LLM Judge scoring (task=$TASK)..."
PYTHONPATH="$EVAL_SHIM" "$EVAL_PY" eval/evaluate.py "$TARGET_DIR" --task "$TASK" --workers 8

# 7. Official AnchorBench VAD Timing + Latency summary
echo "[$(date -u +%FT%TZ)] >>> Computing Official STOP & RESPONSE latency (task=$TASK)..."
PYTHONPATH="$EVAL_SHIM" "$EVAL_PY" eval/get_timing.py "$TARGET_DIR"
PYTHONPATH="$EVAL_SHIM" "$EVAL_PY" eval/compute_latency.py "$TARGET_DIR" --task "$TASK"

echo "[$(date -u +%FT%TZ)] >>> COMPLETED NATIVE ANCHORBENCH: task=$TASK"
echo "=== summary.json ==="
cat "$TARGET_DIR/summary.json"
echo "=== dynamic_latency_summary.json ==="
cat "$TARGET_DIR/dynamic_latency_summary.json"
