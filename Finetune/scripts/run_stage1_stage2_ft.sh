#!/usr/bin/env bash
# Detached Full-Scale 4xH100 MiniCPM-o 4.5 Omni-Flow + TAIL Fine-Tuning Runner
# Stage 1 (Thinker) -> Automated Integrity & NaN Check -> Stage 2 (Talker) -> Final Check
# Strictly writes ONLY inside /mnt/afs/260010245/minicpm_o45_anchor_tail/

set -euo pipefail

export HOME=/mnt/afs/260010245/minicpm_o45_anchor_tail/cache/home
export HF_HOME=/mnt/afs/260010245/minicpm_o45_anchor_tail/cache/hf
export TORCH_HOME=/mnt/afs/260010245/minicpm_o45_anchor_tail/cache/torch
export XDG_CACHE_HOME=/mnt/afs/260010245/minicpm_o45_anchor_tail/cache/xdg
export TMPDIR=/mnt/afs/260010245/minicpm_o45_anchor_tail/cache/tmp
export MCPMFT_PYTHON=/mnt/afs/260010245/minicpm_o45_anchor_tail/venv/bin/python
export TOKENIZERS_PARALLELISM=false

PROJECT=/mnt/afs/260010245/minicpm_o45_anchor_tail
DATA_DIR="$PROJECT/Data_process"
FT_DIR="$PROJECT/Finetune"
MCPMFT_DIR="$PROJECT/Finetune/minicpm_ft"
MODEL=/mnt/afs/260010245/ME2605_project/models/MiniCPM-o-4_5
WORK="$PROJECT/work_out"
STATUS_JSON="$WORK/outputs/FULL_FT_STATUS.json"

mkdir -p "$HOME" "$HF_HOME" "$TORCH_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$WORK/outputs" "$WORK/logs"

write_status() {
  "$MCPMFT_PYTHON" - "$STATUS_JSON" "$1" "$2" <<'PY'
import datetime, json, sys
from pathlib import Path
path, stage, state = sys.argv[1:]
p = Path(path)
data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"history": []}
now = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
data["current_stage"] = stage
data["status"] = state
data["updated_at_utc"] = now
data["history"].append({"time_utc": now, "stage": stage, "status": state})
p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
}

trap 'write_status "${CURRENT_STAGE:-unknown}" "FAILED"' ERR

echo "================================================================="
echo "[$(date -u +%FT%TZ)] Full-Scale MiniCPM-o 4.5 Omni-Flow + TAIL FT"
echo "Master PID: $$"
echo "================================================================="

CURRENT_STAGE="init_cleanup"
write_status "$CURRENT_STAGE" "RUNNING"

# Clean temporary smoke artifacts and stale launcher logs
rm -rf "$WORK/smoke_thinker" "$WORK/smoke_talker" \
       "$WORK/logs/launcher_thinker" "$WORK/logs/launcher_talker" \
       "$WORK/outputs/thinker" "$WORK/outputs/talker" \
       "$WORK/outputs/thinker_verify.json" "$WORK/outputs/talker_verify.json"

# Re-render resolved YAMLs cleanly from canonical templates
for name in anchor_tail_thinker anchor_tail_talker; do
  "$MCPMFT_PYTHON" - "$FT_DIR/configs/${name}.yaml" "$WORK/${name}.resolved.yaml" "$MODEL" "$WORK" <<'PY'
import sys
from pathlib import Path
src, dst, model_dir, work_dir = sys.argv[1:]
text = Path(src).read_text(encoding="utf-8")
text = text.replace("/ABSOLUTE/PATH/TO/MiniCPM-o-4_5", model_dir)
text = text.replace("/ABSOLUTE/PATH/TO/work_out", work_dir)
Path(dst).write_text(text, encoding="utf-8")
PY
done

cd "$MCPMFT_DIR"

# Pre-flight config check on both resolved YAMLs
"$MCPMFT_PYTHON" - "$WORK/anchor_tail_thinker.resolved.yaml" "$WORK/anchor_tail_talker.resolved.yaml" <<'PY'
import sys
from mcpmft.args import ProjectConfig, load_project_document
from mcpmft.train.main import validate_project_config
for p in sys.argv[1:]:
    doc = load_project_document([p], [])
    cfg = ProjectConfig.from_dict(doc)
    validate_project_config(cfg)
    print("[precheck] CONFIG_VALID:", p, flush=True)
PY

# -----------------------------------------------------------------
# STAGE 1: THINKER (4xH100 ZeRO-2, 2.0 epochs, 20% Backchannel)
# -----------------------------------------------------------------
CURRENT_STAGE="stage1_thinker"
write_status "$CURRENT_STAGE" "RUNNING"
echo "[$(date -u +%FT%TZ)] >>> Starting Stage 1: Thinker (4xH100 ZeRO-2)"

"$MCPMFT_PYTHON" -m mcpmft.launch \
  --config "$WORK/anchor_tail_thinker.resolved.yaml" \
  --launch.python "$MCPMFT_PYTHON" \
  --launch.gpus_per_node 4

echo "[$(date -u +%FT%TZ)] >>> Stage 1 Thinker process exited 0; running integrity & NaN verification..."

# -----------------------------------------------------------------
# GATE: VERIFY STAGE 1 THINKER CHECKPOINT BEFORE STARTING STAGE 2
# -----------------------------------------------------------------
CURRENT_STAGE="verify_stage1_thinker"
write_status "$CURRENT_STAGE" "RUNNING"

"$MCPMFT_PYTHON" - "$WORK/outputs/thinker" "$WORK/outputs/thinker_verify.json" <<'PY'
import json, sys
from pathlib import Path
import torch
from safetensors import safe_open

ckpt_dir = Path(sys.argv[1])
out_json = Path(sys.argv[2])

required = ["config.json", "tokenizer.json", "project_config.yaml"]
missing = [f for f in required if not (ckpt_dir / f).is_file()]
if missing:
    raise RuntimeError(f"Stage 1 Thinker checkpoint missing files: {missing}")

index_file = ckpt_dir / "model.safetensors.index.json"
single_file = ckpt_dir / "model.safetensors"
if index_file.is_file():
    index = json.loads(index_file.read_text(encoding="utf-8"))
    shard_files = sorted(set(index["weight_map"].values()))
    weight_keys = list(index["weight_map"].keys())
elif single_file.is_file():
    shard_files = ["model.safetensors"]
    weight_keys = []
else:
    raise RuntimeError(f"No safetensors weights found in {ckpt_dir}")

llm_count = 0
proj_count = 0
total_tensors = 0
nan_tensors = []

for sf_name in shard_files:
    sf_path = ckpt_dir / sf_name
    if not sf_path.is_file() or sf_path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty shard: {sf_path}")
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            total_tensors += 1
            if k.startswith("llm."):
                llm_count += 1
            elif k.startswith("audio_projection_layer."):
                proj_count += 1
            t = f.get_tensor(k)
            if t.is_floating_point() and (torch.isnan(t).any().item() or torch.isinf(t).any().item()):
                nan_tensors.append(k)

if llm_count == 0 or proj_count == 0:
    raise RuntimeError(f"Expected llm.* and audio_projection_layer.* tensors, got llm={llm_count}, proj={proj_count}")
if nan_tensors:
    raise RuntimeError(f"Stage 1 Thinker checkpoint has NaN/Inf tensors: {nan_tensors[:5]}")

report = {
    "stage": "stage1_thinker",
    "passed": True,
    "checkpoint_dir": str(ckpt_dir),
    "shards": shard_files,
    "total_tensors": total_tensors,
    "llm_tensors": llm_count,
    "audio_projection_layer_tensors": proj_count,
    "nan_or_inf_tensors": 0,
}
out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("[verify_stage1] PASS:", json.dumps(report), flush=True)
PY

write_status "stage1_thinker" "PASSED"

# -----------------------------------------------------------------
# STAGE 2: TALKER (4xH100 ZeRO-2, 2.0 epochs, loading Stage 1 Thinker)
# -----------------------------------------------------------------
CURRENT_STAGE="stage2_talker"
write_status "$CURRENT_STAGE" "RUNNING"
echo "[$(date -u +%FT%TZ)] >>> Starting Stage 2: Talker (4xH100 ZeRO-2, loading Stage 1 Thinker + s3_cache)"

"$MCPMFT_PYTHON" -m mcpmft.launch \
  --config "$WORK/anchor_tail_talker.resolved.yaml" \
  --launch.python "$MCPMFT_PYTHON" \
  --launch.gpus_per_node 4

echo "[$(date -u +%FT%TZ)] >>> Stage 2 Talker process exited 0; running integrity & NaN verification..."

# -----------------------------------------------------------------
# FINAL VERIFY: STAGE 2 TALKER CHECKPOINT
# -----------------------------------------------------------------
CURRENT_STAGE="verify_stage2_talker"
write_status "$CURRENT_STAGE" "RUNNING"

"$MCPMFT_PYTHON" - "$WORK/outputs/talker" "$WORK/outputs/talker_verify.json" <<'PY'
import json, sys
from pathlib import Path
import torch
from safetensors import safe_open

ckpt_dir = Path(sys.argv[1])
out_json = Path(sys.argv[2])

required = ["config.json", "project_config.yaml"]
missing = [f for f in required if not (ckpt_dir / f).is_file()]
if missing:
    raise RuntimeError(f"Stage 2 Talker checkpoint missing files: {missing}")

index_file = ckpt_dir / "model.safetensors.index.json"
single_file = ckpt_dir / "model.safetensors"
if index_file.is_file():
    index = json.loads(index_file.read_text(encoding="utf-8"))
    shard_files = sorted(set(index["weight_map"].values()))
elif single_file.is_file():
    shard_files = ["model.safetensors"]
else:
    raise RuntimeError(f"No safetensors weights found in {ckpt_dir}")

tts_count = 0
total_tensors = 0
nan_tensors = []

for sf_name in shard_files:
    sf_path = ckpt_dir / sf_name
    if not sf_path.is_file() or sf_path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty shard: {sf_path}")
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            total_tensors += 1
            if k.startswith("tts."):
                tts_count += 1
            t = f.get_tensor(k)
            if t.is_floating_point() and (torch.isnan(t).any().item() or torch.isinf(t).any().item()):
                nan_tensors.append(k)

if tts_count == 0:
    raise RuntimeError(f"Expected tts.* tensors in Stage 2 checkpoint, got {tts_count}")
if nan_tensors:
    raise RuntimeError(f"Stage 2 Talker checkpoint has NaN/Inf tensors: {nan_tensors[:5]}")

report = {
    "stage": "stage2_talker",
    "passed": True,
    "checkpoint_dir": str(ckpt_dir),
    "shards": shard_files,
    "total_tensors": total_tensors,
    "tts_tensors": tts_count,
    "nan_or_inf_tensors": 0,
}
out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("[verify_stage2] PASS:", json.dumps(report), flush=True)
PY

CURRENT_STAGE="completed"
write_status "$CURRENT_STAGE" "ALL_COMPLETED"
echo "================================================================="
echo "[$(date -u +%FT%TZ)] ALL_COMPLETED! Stage 1 Thinker + Stage 2 Talker PASSED!"
echo "  Thinker weights: $WORK/outputs/thinker"
echo "  Talker  weights: $WORK/outputs/talker"
echo "================================================================="
