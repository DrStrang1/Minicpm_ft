#!/usr/bin/env bash
# End-to-end AnchorSpeech-test runner for MiniCPM-o 4.5 (tail vs base)
# Strictly read-only outside /mnt/afs/260010245!
#
# Usage:
#   bash run_anchor_eval_suite.sh <variant:tail|base> <task:count|step> <target_dir> <num_gpus:1|4> [talker_ckpt_or_none] [thinker_ckpt]
set -euo pipefail

VARIANT="${1:?variant (tail|base) required}"
TASK="${2:?task (count|step) required}"
TARGET_DIR="${3:?target_dir required}"
NUM_GPUS="${4:-4}"
TALKER_CKPT="${5:-}"
THINKER_CKPT="${6:-}"

PROJECT="/mnt/afs/260010245/minicpm_o45_anchor_tail"
ANCHOR_DIR="$PROJECT/AnchorSpeech-test"
INFER_PY="$PROJECT/venv/bin/python"
EVAL_PY="/data/250010188/miniconda3/envs/tri/bin/python"
INFER_SCRIPT="$PROJECT/test/gander_eval/run_eval_minicpm_gander.py"

# Isolate ALL caches strictly inside /mnt/afs/260010245 (zero writes to /root, /tmp, /data/250010188)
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
  local extra_args=()
  if [[ -n "$TALKER_CKPT" ]]; then
    extra_args+=(--talker-ckpt "$TALKER_CKPT")
  fi
  if [[ -n "$THINKER_CKPT" ]]; then
    extra_args+=(--thinker-ckpt "$THINKER_CKPT")
  fi
  echo "[$(date -u +%FT%TZ)] >>> Running inference: variant=$VARIANT task=$TASK mode=$mode gpus=$NUM_GPUS thinker_ckpt=${THINKER_CKPT:-default} talker_ckpt=${TALKER_CKPT:-default} dir=$TARGET_DIR"
  for ((g=0; g<NUM_GPUS; g++)); do
    CUDA_VISIBLE_DEVICES="$g" "$INFER_PY" "$INFER_SCRIPT" "$TARGET_DIR" \
      --variant "$VARIANT" \
      --mode "$mode" \
      --task "$TASK" \
      --shard-id "$g" \
      --num-shards "$NUM_GPUS" \
      --skip-existing \
      "${extra_args[@]}" &
    pids+=($!)
  done
  local fail=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      fail=1
    fi
  done
  if [[ "$fail" -ne 0 ]]; then
    echo "[ERROR] Inference shard failed for variant=$VARIANT task=$TASK mode=$mode" >&2
    exit 1
  fi
}

cd "$ANCHOR_DIR"

# 1. Clean inference
run_infer_sharded clean

# 2. Clean ASR + VAD metadata
EVAL_SHIM="$PROJECT/cache/eval_shim"
echo "[$(date -u +%FT%TZ)] >>> Clean ASR (Parakeet) + VAD metadata..."
PYTHONPATH="$EVAL_SHIM" CUDA_VISIBLE_DEVICES=0 "$EVAL_PY" eval/transcribe.py "$TARGET_DIR" --audio-name clean_output.wav
PYTHONPATH="$EVAL_SHIM" CUDA_VISIBLE_DEVICES=0 "$EVAL_PY" eval/build_metadata.py "$TARGET_DIR" --source clean_output

# 3. Build dynamic inputs
echo "[$(date -u +%FT%TZ)] >>> Constructing dynamic_input.wav (task=$TASK)..."
PYTHONPATH="$EVAL_SHIM" "$EVAL_PY" eval/get_dynamic_input.py "$TARGET_DIR" --task "$TASK" --overwrite

# 4. Dynamic inference
run_infer_sharded dynamic

# 5. Dynamic ASR (+ Step VAD metadata)
echo "[$(date -u +%FT%TZ)] >>> Dynamic ASR (Parakeet)..."
if [[ "$TASK" == "count" ]]; then
  PYTHONPATH="$EVAL_SHIM" CUDA_VISIBLE_DEVICES=0 "$EVAL_PY" eval/transcribe.py "$TARGET_DIR" --audio-name dynamic_input.wav
  PYTHONPATH="$EVAL_SHIM" CUDA_VISIBLE_DEVICES=0 "$EVAL_PY" eval/transcribe.py "$TARGET_DIR" --audio-name dynamic_output.wav
else
  PYTHONPATH="$EVAL_SHIM" CUDA_VISIBLE_DEVICES=0 "$EVAL_PY" eval/transcribe.py "$TARGET_DIR" --audio-name dynamic_output.wav
  PYTHONPATH="$EVAL_SHIM" CUDA_VISIBLE_DEVICES=0 "$EVAL_PY" eval/build_metadata.py "$TARGET_DIR" --source dynamic_output
fi

# 6. LLM Judge scoring
echo "[$(date -u +%FT%TZ)] >>> Running LLM Judge scoring (task=$TASK)..."
PYTHONPATH="$EVAL_SHIM" "$EVAL_PY" eval/evaluate.py "$TARGET_DIR" --task "$TASK" --workers 8

# 7. VAD Timing + Latency summary
echo "[$(date -u +%FT%TZ)] >>> Computing STOP & RESPONSE latency (task=$TASK)..."
PYTHONPATH="$EVAL_SHIM" "$EVAL_PY" eval/get_timing.py "$TARGET_DIR"
PYTHONPATH="$EVAL_SHIM" "$EVAL_PY" eval/compute_latency.py "$TARGET_DIR" --task "$TASK"

echo "[$(date -u +%FT%TZ)] >>> COMPLETED: variant=$VARIANT task=$TASK"
echo "=== summary.json ==="
cat "$TARGET_DIR/summary.json"
