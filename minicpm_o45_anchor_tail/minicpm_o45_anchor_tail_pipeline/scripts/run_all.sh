#!/usr/bin/env bash
# End-to-End MiniCPM-o 4.5 Omni-Flow + TAIL Data Preprocessing & Training Pipeline
# (Strictly READ-ONLY on AFS source data!)
#
# Usage:
#   REPO_ROOT=/path/to/Omni-Interaction-Agent \
#   MODEL_DIR=/path/to/MiniCPM-o-4_5 \
#   WORK_DIR=/path/to/work_out \
#   NUM_GPUS=8 \
#   ./scripts/run_all.sh <stage>
#
# Stages: patch | align | build | verify | s3 | check | thinker | talker | prep_all | all

set -euo pipefail

STAGE="${1:-prep_all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

REPO_ROOT="${REPO_ROOT:-/ABSOLUTE/PATH/TO/Omni-Interaction-Agent}"
MODEL_DIR="${MODEL_DIR:-/ABSOLUTE/PATH/TO/MiniCPM-o-4_5}"
WORK_DIR="${WORK_DIR:-$PIPE_ROOT/work_out}"

STAGE2_DIR="${STAGE2_DIR:-/path/to/stage2}"
COUNT_META="${COUNT_META:-/path/to/count/segment_clip_metainfo.jsonl}"
STEP_META="${STEP_META:-/path/to/step/segment_clip_metainfo.jsonl}"

NUM_GPUS="${NUM_GPUS:-8}"
ALIGN_BACKEND="${ALIGN_BACKEND:-mms_fa}"
LOOKAHEAD_MS="${LOOKAHEAD_MS:-300}"
S3_BATCH_SIZE="${S3_BATCH_SIZE:-64}"

ALIGN_DIR="$WORK_DIR/word_alignments"
MANIFEST_DIR="$WORK_DIR/manifests"
THINKER_CFG="$WORK_DIR/anchor_tail_thinker.resolved.yaml"
TALKER_CFG="$WORK_DIR/anchor_tail_talker.resolved.yaml"

mkdir -p "$ALIGN_DIR" "$MANIFEST_DIR"

render_configs() {
  for name in anchor_tail_thinker anchor_tail_talker; do
    python3 - "$PIPE_ROOT/configs/${name}.yaml" "$WORK_DIR/${name}.resolved.yaml" "$MODEL_DIR" "$WORK_DIR" <<'PY'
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

run_patch() {
  echo "=== [0/7] Applying minimal TAIL patch to minicpm_ft ==="
  cd "$REPO_ROOT"
  if git apply --check "$PIPE_ROOT/patches/minicpm_ft_tail.patch" 2>/dev/null; then
    git apply "$PIPE_ROOT/patches/minicpm_ft_tail.patch"
    echo "Applied minicpm_ft_tail.patch cleanly."
  else
    echo "Patch already applied (or check `git status` in $REPO_ROOT)."
  fi
}

run_align() {
  echo "=== [1/7] Running word-level Forced Alignment (${ALIGN_BACKEND}, ${NUM_GPUS} shards) ==="
  if [[ "$NUM_GPUS" -le 1 ]]; then
    python3 "$SCRIPT_DIR/step1_align_words.py" \
      --stage2-dir "$STAGE2_DIR" --count-meta "$COUNT_META" --step-meta "$STEP_META" \
      --backend "$ALIGN_BACKEND" --device cuda:0 \
      --out-cache "$ALIGN_DIR/shard_0.jsonl"
  else
    pids=()
    for ((i=0; i<NUM_GPUS; i++)); do
      python3 "$SCRIPT_DIR/step1_align_words.py" \
        --stage2-dir "$STAGE2_DIR" --count-meta "$COUNT_META" --step-meta "$STEP_META" \
        --backend "$ALIGN_BACKEND" --device "cuda:$i" \
        --num-shards "$NUM_GPUS" --shard-index "$i" \
        --out-cache "$ALIGN_DIR/shard_${i}.jsonl" &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
  fi
}

run_build() {
  echo "=== [2/7] Building 4 TAIL OmniSample JSONL manifests (skipping unreadable 0o600 backchannel) ==="
  shopt -s nullglob
  caches=("$ALIGN_DIR"/shard_*.jsonl)
  shopt -u nullglob
  python3 "$SCRIPT_DIR/step2_build_tail_manifest.py" \
    --stage2-dir "$STAGE2_DIR" --count-meta "$COUNT_META" --step-meta "$STEP_META" \
    --mcpmft-root "$REPO_ROOT/minicpm_ft" \
    --out-dir "$MANIFEST_DIR" \
    --align-cache "${caches[@]}" \
    --tokenizer-mode hf --tokenizer-path "$MODEL_DIR" \
    --lookahead-ms "$LOOKAHEAD_MS"
}

run_verify() {
  echo "=== [3/7] Verifying all 4 TAIL manifests against patched minicpm_ft ==="
  python3 "$SCRIPT_DIR/step3_verify_tail_manifest.py" \
    --manifests \
      "$MANIFEST_DIR/anchor_count_interruption.tail.jsonl" \
      "$MANIFEST_DIR/anchor_step_interruption.tail.jsonl" \
      "$MANIFEST_DIR/anchor_count_backchannel.tail.jsonl" \
      "$MANIFEST_DIR/anchor_step_backchannel.tail.jsonl" \
    --mcpmft-root "$REPO_ROOT/minicpm_ft" \
    --tokenizer-mode hf --tokenizer-path "$MODEL_DIR" \
    --s-speech 25 \
    --report-json "$WORK_DIR/validation_report.json" \
    --report-md "$WORK_DIR/validation_report.md"
}

run_s3() {
  echo "=== [4/7] Extracting S3Tokenizer v2 (25Hz) cache (${NUM_GPUS} shards) ==="
  render_configs
  cd "$REPO_ROOT"
  if [[ "$NUM_GPUS" -le 1 ]]; then
    ./scripts/prepare_data.sh s3 "$TALKER_CFG" --device cuda:0 --batch-size "$S3_BATCH_SIZE" --audio-workers 8
  else
    pids=()
    for ((i=0; i<NUM_GPUS; i++)); do
      ./scripts/prepare_data.sh s3 "$TALKER_CFG" \
        --device "cuda:$i" --num-shards "$NUM_GPUS" --shard-index "$i" \
        --batch-size "$S3_BATCH_SIZE" --audio-workers 4 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
  fi
}

run_check() {
  echo "=== [5/7] Running official minicpm_ft prepare_data.sh check ==="
  render_configs
  cd "$REPO_ROOT"
  ./scripts/prepare_data.sh check "$THINKER_CFG"
  ./scripts/prepare_data.sh check "$TALKER_CFG"
}

run_thinker() {
  echo "=== [6/7] Stage 1: Training Audio Omni-Flow + TAIL Thinker ==="
  render_configs
  cd "$REPO_ROOT/minicpm_ft"
  "${MCPMFT_PYTHON:-python3}" -m mcpmft.launch --config "$THINKER_CFG" --launch.python "${MCPMFT_PYTHON:-python3}" --launch.gpus_per_node "$NUM_GPUS"
}

run_talker() {
  echo "=== [7/7] Stage 2: Training Audio Omni-Flow + TAIL Talker ==="
  render_configs
  cd "$REPO_ROOT/minicpm_ft"
  "${MCPMFT_PYTHON:-python3}" -m mcpmft.launch --config "$TALKER_CFG" --launch.python "${MCPMFT_PYTHON:-python3}" --launch.gpus_per_node "$NUM_GPUS"
}

case "$STAGE" in
  patch)    run_patch ;;
  align)    run_align ;;
  build)    run_build ;;
  verify)   run_verify ;;
  s3)       run_s3 ;;
  check)    run_check ;;
  thinker)  run_thinker ;;
  talker)   run_talker ;;
  prep_all)
    run_patch; run_align; run_build; run_verify; run_s3; run_check ;;
  all)
    run_patch; run_align; run_build; run_verify; run_s3; run_check; run_thinker; run_talker ;;
  *)
    echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
