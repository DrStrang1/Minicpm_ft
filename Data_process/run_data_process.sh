#!/usr/bin/env bash
# Data_process: End-to-End MiniCPM-o 4.5 Omni-Flow + TAIL Data Preparation Pipeline
# Strictly READ-ONLY on AFS source datasets!
#
# Stages: align | build | verify | s3 | check | all
# Example:
#   MODEL_DIR=/mnt/afs/260010245/ME2605_project/models/MiniCPM-o-4_5 \
#   WORK_DIR=/mnt/afs/260010245/minicpm_o45_anchor_tail/work_out \
#   NUM_GPUS=4 LOOKAHEAD_MS=300 bash Data_process/run_data_process.sh all
set -euo pipefail

STAGE="${1:-all}"
DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$DATA_DIR/.." && pwd)"
FT_DIR="$PROJECT_ROOT/Finetune"
MCPMFT_DIR="$FT_DIR/minicpm_ft"

MODEL_DIR="${MODEL_DIR:-/mnt/afs/260010245/ME2605_project/models/MiniCPM-o-4_5}"
WORK_DIR="${WORK_DIR:-$PROJECT_ROOT/work_out}"
ALIGN_PYTHON="${ALIGN_PYTHON:-/opt/conda/envs/llm/bin/python}"
VENV_PYTHON="${VENV_PYTHON:-$PROJECT_ROOT/venv/bin/python}"

STAGE2_DIR="${STAGE2_DIR:-/data/250010188/FDpipeline/data/training_data/stage2}"
COUNT_META="${COUNT_META:-/data/250010188/dongpeng/dialogue-data-outputs-track-sequence-progress-long-batch10-s2pro-synth/training/training_user_wav_16k/segment_clip_metainfo.jsonl}"
STEP_META="${STEP_META:-/data/250010188/dongpeng/dialogue-data-outputs-sampled-batch7-resumed/training/training_user_wav_16k/segment_clip_metainfo.jsonl}"

NUM_GPUS="${NUM_GPUS:-4}"
ALIGN_BACKEND="${ALIGN_BACKEND:-mms_fa}"
LOOKAHEAD_MS="${LOOKAHEAD_MS:-300}"
MAX_TOKENS_PER_UNIT="${MAX_TOKENS_PER_UNIT:-18}"
S3_BATCH_SIZE="${S3_BATCH_SIZE:-64}"

ALIGN_DIR="$WORK_DIR/word_alignments"
MANIFEST_DIR="$WORK_DIR/manifests"
THINKER_CFG="$WORK_DIR/anchor_tail_thinker.resolved.yaml"
TALKER_CFG="$WORK_DIR/anchor_tail_talker.resolved.yaml"

mkdir -p "$ALIGN_DIR" "$MANIFEST_DIR"

render_configs() {
  for name in anchor_tail_thinker anchor_tail_talker; do
    "$VENV_PYTHON" - "$FT_DIR/configs/${name}.yaml" "$WORK_DIR/${name}.resolved.yaml" "$MODEL_DIR" "$WORK_DIR" <<'PY'
import sys
from pathlib import Path
src, dst, model_dir, work_dir = sys.argv[1:]
text = Path(src).read_text(encoding="utf-8")
text = text.replace("/ABSOLUTE/PATH/TO/MiniCPM-o-4_5", model_dir)
text = text.replace("/ABSOLUTE/PATH/TO/work_out", work_dir)
Path(dst).write_text(text, encoding="utf-8")
PY
  done
}

run_align() {
  echo "=== [Step 1] Word-level Forced Alignment (${ALIGN_BACKEND}, ${NUM_GPUS} GPUs) ==="
  pids=()
  for ((i=0; i<NUM_GPUS; i++)); do
    "$ALIGN_PYTHON" "$DATA_DIR/step1_align_words.py" \
      --stage2-dir "$STAGE2_DIR" --count-meta "$COUNT_META" --step-meta "$STEP_META" \
      --backend "$ALIGN_BACKEND" --device "cuda:$i" \
      --num-shards "$NUM_GPUS" --shard-index "$i" \
      --out-cache "$ALIGN_DIR/shard_${i}.jsonl" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
}

run_build() {
  echo "=== [Step 2] Building 4 TAIL OmniSample JSONL manifests (lookahead_ms=${LOOKAHEAD_MS}) ==="
  shopt -s nullglob
  caches=("$ALIGN_DIR"/shard_*.jsonl)
  shopt -u nullglob
  "$VENV_PYTHON" "$DATA_DIR/step2_build_tail_manifest.py" \
    --stage2-dir "$STAGE2_DIR" --count-meta "$COUNT_META" --step-meta "$STEP_META" \
    --mcpmft-root "$MCPMFT_DIR" \
    --out-dir "$MANIFEST_DIR" \
    --align-cache "${caches[@]}" \
    --tokenizer-mode hf --tokenizer-path "$MODEL_DIR" \
    --lookahead-ms "$LOOKAHEAD_MS" \
    --max-tokens-per-unit "$MAX_TOKENS_PER_UNIT"
}

run_verify() {
  echo "=== [Step 3] Full Zero-Leakage & Strict Word-Order Verification ==="
  "$VENV_PYTHON" "$DATA_DIR/step3_verify_tail_manifest.py" \
    --manifests \
      "$MANIFEST_DIR/anchor_count_interruption.tail.jsonl" \
      "$MANIFEST_DIR/anchor_step_interruption.tail.jsonl" \
      "$MANIFEST_DIR/anchor_count_backchannel.tail.jsonl" \
      "$MANIFEST_DIR/anchor_step_backchannel.tail.jsonl" \
    --mcpmft-root "$MCPMFT_DIR" \
    --tokenizer-mode hf --tokenizer-path "$MODEL_DIR" \
    --s-speech 25 \
    --report-json "$WORK_DIR/validation_report.json" \
    --report-md "$WORK_DIR/validation_report.md"
}

run_s3() {
  echo "=== [Step 4] Extracting 25Hz S3Tokenizer v2 Cache (${NUM_GPUS} GPUs) ==="
  render_configs
  cd "$MCPMFT_DIR"
  pids=()
  for ((i=0; i<NUM_GPUS; i++)); do
    "$VENV_PYTHON" -m mcpmft.data_cli s3 \
      --config "$TALKER_CFG" --device "cuda:$i" \
      --batch-size "$S3_BATCH_SIZE" --audio-workers 8 \
      --num-shards "$NUM_GPUS" --shard-index "$i" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  "$VENV_PYTHON" -m mcpmft.data_cli s3 --config "$TALKER_CFG" --finalize-only
}

run_check() {
  echo "=== [Step 5] Pre-Training Data Readiness Check ==="
  render_configs
  cd "$MCPMFT_DIR"
  "$VENV_PYTHON" -m mcpmft.data_cli check --config "$THINKER_CFG"
  "$VENV_PYTHON" -m mcpmft.data_cli check --config "$TALKER_CFG"
}

case "$STAGE" in
  align)  run_align ;;
  build)  run_build ;;
  verify) run_verify ;;
  s3)     run_s3 ;;
  check)  run_check ;;
  all)    run_align; run_build; run_verify; run_s3; run_check ;;
  *)      echo "Usage: $0 {align|build|verify|s3|check|all}" >&2; exit 2 ;;
esac
