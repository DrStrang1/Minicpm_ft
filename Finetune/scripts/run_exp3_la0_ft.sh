#!/usr/bin/env bash
set -euo pipefail

PROJECT=/mnt/afs/260010245/minicpm_o45_anchor_tail
DATA_DIR="$PROJECT/Data_process"
FT_DIR="$PROJECT/Finetune"
MCPMFT_DIR="$PROJECT/Finetune/minicpm_ft"
ANCHOR="$PROJECT/AnchorSpeech-test"
MODEL=/mnt/afs/260010245/ME2605_project/models/MiniCPM-o-4_5
WORK_OLD="$PROJECT/work_out"
WORK="$PROJECT/work_out_exp3_la0"
PY="$PROJECT/venv/bin/python"
SUITE="$PROJECT/test/gander_eval/run_eval_gander_suite.sh"
STATUS="$WORK/logs/EXP3_STATUS.json"
EVAL_ROOT="$ANCHOR/Evaluation/minicpm_o45_exp3_la0_thinker_only_tail"

export HOME="$PROJECT/cache/home"
export HF_HOME="$PROJECT/cache/hf"
export HF_ENDPOINT="https://hf-mirror.com"
export TORCH_HOME="$PROJECT/cache/torch"
export XDG_CACHE_HOME="$PROJECT/cache/xdg"
export TMPDIR="$PROJECT/cache/tmp"
export NEMO_CACHE_DIR="$PROJECT/cache/nemo"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$HOME" "$HF_HOME" "$TORCH_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$NEMO_CACHE_DIR" "$WORK/logs"

update_status() {
  "$PY" - "$STATUS" "$1" "$2" << "PY"
import datetime, json, sys
from pathlib import Path
p, stage, state = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
d = json.loads(p.read_text()) if p.is_file() else {"experiment": "exp3_la0_thinker_only_tail", "lookahead_ms": 0, "history": []}
now = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
d["current_stage"] = stage
d["status"] = state
d["updated_at_utc"] = now
d["history"].append({"time_utc": now, "stage": stage, "status": state})
p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
}

on_err() {
  update_status "error" "FAILED"
}
trap on_err ERR

echo "[$(date -u +%FT%TZ)] === EXP3 START: lookahead_ms=0, Thinker-Only FT + Base Talker, strict TAIL ==="

# Step 1: Rebuild TAIL manifests with --lookahead-ms 0 (reusing verified Step 1 MMS_FA alignments)
update_status "step1_build_manifests_la0" "RUNNING"
rm -rf "$WORK/manifests"
"$PY" "$DATA_DIR/step2_build_tail_manifest.py" \
  --mcpmft-root "$MCPMFT_DIR" \
  --out-dir "$WORK/manifests" \
  --align-cache "$WORK_OLD/word_alignments"/shard_*.jsonl \
  --tokenizer-mode hf \
  --tokenizer-path "$MODEL" \
  --lookahead-ms 0 \
  --max-tokens-per-unit 18
update_status "step1_build_manifests_la0" "PASSED"

# Step 2: Full 11,004-sample verification + mcpmft.data_cli check
update_status "step2_verify_manifests_la0" "RUNNING"
"$PY" "$DATA_DIR/step3_verify_tail_manifest.py" \
  --manifests \
    "$WORK/manifests/anchor_count_interruption.tail.jsonl" \
    "$WORK/manifests/anchor_step_interruption.tail.jsonl" \
    "$WORK/manifests/anchor_count_backchannel.tail.jsonl" \
    "$WORK/manifests/anchor_step_backchannel.tail.jsonl" \
  --mcpmft-root "$MCPMFT_DIR" \
  --tokenizer-mode hf \
  --tokenizer-path "$MODEL" \
  --report-json "$WORK/validation_report.json" \
  --report-md "$WORK/validation_report.md"

"$PY" - "$FT_DIR/configs/anchor_tail_thinker.yaml" "$WORK/anchor_tail_thinker_la0.resolved.yaml" "$MODEL" "$WORK" << "PY"
import sys
from pathlib import Path
src, dst, model_dir, work_dir = sys.argv[1:]
text = Path(src).read_text(encoding="utf-8")
text = text.replace("/ABSOLUTE/PATH/TO/MiniCPM-o-4_5", model_dir)
text = text.replace("/ABSOLUTE/PATH/TO/work_out", work_dir)
Path(dst).write_text(text, encoding="utf-8")
PY

cd "$MCPMFT_DIR"
"$PY" -m mcpmft.data_cli check --config "$WORK/anchor_tail_thinker_la0.resolved.yaml"
update_status "step2_verify_manifests_la0" "PASSED"

# Step 3: Stage 1 Thinker-Only Full Fine-Tuning (4xH100 ZeRO-2, 2.0 epochs, 1,276 steps)
update_status "step3_train_thinker_la0" "RUNNING"
rm -rf "$WORK/outputs/thinker" "$WORK/logs/launcher_thinker"
"$PY" -m mcpmft.launch \
  --config "$WORK/anchor_tail_thinker_la0.resolved.yaml" \
  --launch.python "$PY" \
  --launch.gpus_per_node 4

# Verify Thinker checkpoint integrity & 0 NaN/Inf
"$PY" - "$WORK/outputs/thinker" "$WORK/outputs/thinker_verify.json" << "PY"
import json, sys
from pathlib import Path
import torch
from safetensors import safe_open

ckpt_dir, out_json = Path(sys.argv[1]), Path(sys.argv[2])
for req in ["config.json", "project_config.yaml"]:
    if not (ckpt_dir / req).is_file():
        raise RuntimeError(f"Missing {req} in {ckpt_dir}")
index_file = ckpt_dir / "model.safetensors.index.json"
shard_files = sorted(set(json.loads(index_file.read_text())["weight_map"].values())) if index_file.is_file() else ["model.safetensors"]
llm_cnt = proj_cnt = tts_cnt = total = 0
nan_keys = []
for sf in shard_files:
    with safe_open(str(ckpt_dir / sf), framework="pt", device="cpu") as f:
        for k in f.keys():
            total += 1
            if k.startswith("llm."): llm_cnt += 1
            elif k.startswith("audio_projection_layer."): proj_cnt += 1
            elif k.startswith("tts."): tts_cnt += 1
            t = f.get_tensor(k)
            if t.is_floating_point() and (torch.isnan(t).any().item() or torch.isinf(t).any().item()):
                nan_keys.append(k)
if llm_cnt == 0 or proj_cnt == 0 or tts_cnt != 0 or nan_keys:
    raise RuntimeError(f"Thinker verify failed: llm={llm_cnt}, proj={proj_cnt}, tts={tts_cnt}, nan={nan_keys[:5]}")
report = {
    "stage": "exp3_la0_thinker_only",
    "passed": True,
    "checkpoint_dir": str(ckpt_dir),
    "shards": shard_files,
    "total_tensors": total,
    "llm_tensors": llm_cnt,
    "audio_projection_layer_tensors": proj_cnt,
    "tts_tensors": tts_cnt,
    "nan_or_inf_tensors": 0,
}
out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("[verify_exp3_thinker] PASS:", json.dumps(report), flush=True)
PY
update_status "step3_train_thinker_la0" "PASSED"

# Step 4: Full 200-Case AnchorSpeech Evaluation (Base Talker + Exp3 la=0 Thinker, strict TAIL)
update_status "step4_prepare_eval" "RUNNING"
rm -rf "$EVAL_ROOT"
mkdir -p "$EVAL_ROOT"
cp -a "$ANCHOR/datasets/anchor_count_100" "$EVAL_ROOT/anchor_count_100"
cp -a "$ANCHOR/datasets/anchor_step_100"  "$EVAL_ROOT/anchor_step_100"

update_status "step4a_eval_count_100" "RUNNING"
bash "$SUITE" tail count "$EVAL_ROOT/anchor_count_100" 4 none "$WORK/outputs/thinker"
update_status "step4a_eval_count_100" "PASSED"

update_status "step4b_eval_step_100" "RUNNING"
bash "$SUITE" tail step  "$EVAL_ROOT/anchor_step_100"  4 none "$WORK/outputs/thinker"
update_status "step4b_eval_step_100" "PASSED"

update_status "completed" "ALL_COMPLETED"
echo "[$(date -u +%FT%TZ)] === EXP3 ALL STAGES (DATA + FT + 200-CASE EVAL) COMPLETED ==="
