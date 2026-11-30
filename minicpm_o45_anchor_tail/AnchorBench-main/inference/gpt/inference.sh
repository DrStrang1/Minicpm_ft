#!/bin/bash

# Defaults: MAX_JOBS=4, MODEL_NAME=gpt-realtime-2.1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

usage() {
  echo "Usage: $0 /path/to/dataset [MAX_JOBS] [MODEL_NAME] [--filename FILENAME] [--metadata-filename METADATA_FILENAME] [--limit N] [--overwrite]"
}

# Keep any proxy settings provided by the caller; do not force a localhost proxy.
DATASET_DIR=""
MAX_JOBS="4"
MODEL_NAME="gpt-realtime-2.1"
FILENAME="input"
METADATA_FILENAME="metadata.json"
OVERWRITE=0
LIMIT=""

POSITIONAL_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --filename)
      if [[ -z "${2:-}" ]]; then
        echo "--filename requires a value"
        exit 1
      fi
      FILENAME="$2"
      shift 2
      ;;
    --metadata-filename|--metadata-name)
      if [[ -z "${2:-}" ]]; then
        echo "$1 requires a value"
        exit 1
      fi
      METADATA_FILENAME="$2"
      shift 2
      ;;
    --overwrite)
      OVERWRITE=1
      shift
      ;;
    --limit)
      if ! [[ "${2:-}" =~ ^[1-9][0-9]*$ ]]; then
        echo "--limit requires a positive integer" >&2
        exit 1
      fi
      LIMIT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --*)
      echo "Unknown option: $1"
      exit 1
      ;;
    *)
      POSITIONAL_ARGS+=("$1")
      shift
      ;;
  esac
done

DATASET_DIR="${POSITIONAL_ARGS[0]:-}"
MAX_JOBS="${POSITIONAL_ARGS[1]:-4}"
MODEL_NAME="${POSITIONAL_ARGS[2]:-gpt-realtime-2.1}"

if [[ -z "$DATASET_DIR" ]]; then
  usage
  exit 1
fi

if (( ${#POSITIONAL_ARGS[@]} > 3 )); then
  echo "Too many positional arguments"
  usage
  exit 1
fi

if ! [[ "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "MAX_JOBS must be a positive integer"
  exit 1
fi

folders=("$DATASET_DIR"/*)
if [[ -n "$LIMIT" ]]; then
  # Select by numeric case ID before checking for existing outputs.
  mapfile -d '' -t case_ids < <(
    for folder in "${folders[@]}"; do
      case_id="${folder##*/}"
      if [[ -d "$folder" && "$case_id" =~ ^[0-9]+$ ]]; then
        printf '%s\0' "$case_id"
      fi
    done | LC_ALL=C sort -z -n
  )
  folders=()
  for case_id in "${case_ids[@]}"; do
    folders+=("$DATASET_DIR/$case_id")
    if [[ "${#folders[@]}" == "$LIMIT" ]]; then
      break
    fi
  done
  if (( ${#folders[@]} == 0 )); then
    echo "No numbered sample directories: $DATASET_DIR" >&2
    exit 1
  fi
fi

ERROR_LOG="$DATASET_DIR/errors.log"

# Clear previous error log
echo "" > "$ERROR_LOG"

# Function to process a single folder
process_folder() {
  FOLDER="$1"
  INPUT_WAV="$FOLDER/${FILENAME}.wav"
  METADATA_JSON="$FOLDER/${METADATA_FILENAME}"
  OUTPUT_STEM="${FILENAME%input}output"
  OUTPUT_WAV="$FOLDER/${OUTPUT_STEM}.wav"
  LOG_FILE="$FOLDER/${OUTPUT_STEM}_cli.log"

  if [[ ! -f "$INPUT_WAV" ]]; then
    echo "[$FOLDER] input wav not found: $INPUT_WAV" >> "$ERROR_LOG"
    return
  fi

  if [[ -f "$OUTPUT_WAV" && "$OVERWRITE" -ne 1 ]]; then
    echo "[$FOLDER] output exists, skipped: $OUTPUT_WAV"
    return
  fi

  # Run the CLI
  if ! npm run cli -- --input "$INPUT_WAV" --output "$OUTPUT_WAV" --model "$MODEL_NAME" --metadata "$METADATA_JSON" > "$LOG_FILE" 2>&1; then
    echo "[$FOLDER] CLI failed (see $LOG_FILE)" >> "$ERROR_LOG"
    return
  fi
}

# Job control for parallelism
pids=()
for FOLDER in "${folders[@]}"; do
  [[ -d "$FOLDER" ]] || continue

  process_folder "$FOLDER" &
  pids+=("$!")

  # Limit parallel jobs
  while (( ${#pids[@]} >= MAX_JOBS )); do
    wait -n || true
    running=()
    for pid in "${pids[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        running+=("$pid")
      fi
    done
    pids=("${running[@]}")
  done

done

# Wait for all jobs to finish
while (( ${#pids[@]} > 0 )); do
  wait -n || true
  running=()
  for pid in "${pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      running+=("$pid")
    fi
  done
  pids=("${running[@]}")
done

echo "Processing complete. Check $ERROR_LOG for any errors." 
