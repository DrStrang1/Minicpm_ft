#!/usr/bin/env bash
set -euo pipefail

PROJECT=/mnt/afs/260010245/minicpm_o45_anchor_tail
ANCHOR="$PROJECT/AnchorSpeech-test"
SUITE="$PROJECT/Finetune/scripts/run_eval_gander_suite.sh"
OUT_ROOT="$ANCHOR/Evaluation/minicpm_o45_thinker_only_tail"
STATUS="$PROJECT/work_out/logs/EXP2_STATUS.json"
PY="$PROJECT/venv/bin/python"

update_status() {
  "$PY" - "$STATUS" "$1" "$2" << "PY"
import datetime, json, sys
from pathlib import Path
p, stage, state = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
d = json.loads(p.read_text()) if p.is_file() else {"experiment": "exp2_thinker_only_tail", "history": []}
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

echo "[$(date -u +%FT%TZ)] === EXP2 START: Thinker-Only FT (Stage1 outputs/thinker + Base Talker, tail_adaptive=True, max_speak=18) ==="
update_status "prepare_data" "RUNNING"
rm -rf "$OUT_ROOT"
mkdir -p "$OUT_ROOT"
cp -a "$ANCHOR/datasets/anchor_count_100" "$OUT_ROOT/anchor_count_100"
cp -a "$ANCHOR/datasets/anchor_step_100"  "$OUT_ROOT/anchor_step_100"

update_status "anchor_count_100" "RUNNING"
bash "$SUITE" tail count "$OUT_ROOT/anchor_count_100" 4 none
update_status "anchor_count_100" "PASSED"

update_status "anchor_step_100" "RUNNING"
bash "$SUITE" tail step  "$OUT_ROOT/anchor_step_100"  4 none
update_status "anchor_step_100" "PASSED"

update_status "completed" "ALL_COMPLETED"
echo "[$(date -u +%FT%TZ)] === EXP2 ALL 200 CASES COMPLETED ==="
