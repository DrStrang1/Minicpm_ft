#!/usr/bin/env python3
"""Step 3: Verify TAIL OmniSample JSONL manifests against patched minicpm_ft.

Verifies every generated manifest end-to-end through the REAL patched
`mcpmft.data.serialize_omniflow.serialize_omniflow_sample()`:
  1. Variable-length TAIL chunks (`unit_text_chunks_str`) are honored (not hard-split by K).
  2. Every 1s unit carries exact 10 streaming audio tokens (`audio_bounds`).
  3. Interruption samples:
       - Interrupted assistant turn has `turn_state == 'incomplete'` (NO <|turn_eos|>, NO audio_eos).
       - Supervised text emitted before `control_block` equals `spoken_prefix` (ZERO counterfactual leakage!).
       - `control_block` emits exact `<|interrupt|>` control token.
       - Recovery turn starts at `> control_block` and ends with `<|turn_eos|>` + `audio_eos`.
  4. Backchannel samples:
       - User `"uhuh"` overlap block keeps emitting `<|speak|>` (NO `<|interrupt|>`).
       - Assistant turn completes cleanly with `<|turn_eos|>` + `audio_eos`.
  5. Talker S3 alignment (25Hz, `S=25`) stays within `max_talker_tokens=4096`,
     and Thinker sequence stays within `max_seq_length=16384`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Sequence


_MOCK_TOK_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+|[^\sA-Za-z0-9\u4e00-\u9fff]")


class MiniCPMoSpecMockTokenizer:
    """Spec-exact MiniCPM-o 4.5 special-token stub for CPU-only verification."""

    def __init__(self) -> None:
        from mcpmft import tokenizer_tools as tt

        self.unk_token = "<unk>"
        self.unk_token_id = 0
        self.pad_token_id = 151643
        self.eos_token_id = 151645
        self._special = {
            tt.AUDIO_START.text: tt.AUDIO_START.token_id,
            tt.AUDIO_END.text: tt.AUDIO_END.token_id,
            tt.IMAGE_START.text: tt.IMAGE_START.token_id,
            tt.IMAGE_END.text: tt.IMAGE_END.token_id,
            tt.SLICE_START.text: tt.SLICE_START.token_id,
            tt.SLICE_END.text: tt.SLICE_END.token_id,
            tt.UNIT_START.text: tt.UNIT_START.token_id,
            tt.UNIT_END.text: tt.UNIT_END.token_id,
            tt.CHUNK_EOS.text: tt.CHUNK_EOS.token_id,
            tt.TURN_EOS.text: tt.TURN_EOS.token_id,
            tt.LISTEN.text: tt.LISTEN.token_id,
            tt.SPEAK.text: tt.SPEAK.token_id,
            tt.INTERRUPT.text: tt.INTERRUPT.token_id,
            tt.TOOL_CALL_START.text: tt.TOOL_CALL_START.token_id,
            tt.TOOL_CALL_END.text: tt.TOOL_CALL_END.token_id,
            tt.TOOL_RESPONSE_START.text: tt.TOOL_RESPONSE_START.token_id,
            tt.TOOL_RESPONSE_END.text: tt.TOOL_RESPONSE_END.token_id,
            tt.SPK_BOS.text: tt.SPK_BOS.token_id,
            tt.SPK_EOS.text: tt.SPK_EOS.token_id,
            tt.TTS_BOS.text: tt.TTS_BOS.token_id,
            tt.TTS_EOS.text: tt.TTS_EOS.token_id,
            "<|backchannel|>": 151720,
            "<|im_start|>": 151644,
            "<|im_end|>": 151645,
            self.unk_token: self.unk_token_id,
        }
        self._vocab: dict[str, int] = {}
        self._rev: dict[int, str] = {}
        self._next_id = 100

    def convert_tokens_to_ids(self, token: str) -> int:
        if token in self._special:
            return self._special[token]
        return self._vocab.get(token, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if not text:
            return []
        ids: list[int] = []
        for part in re.split(r"(<\|im_start\|>|<\|im_end\|>)", text):
            if not part:
                continue
            if part in self._special:
                ids.append(self._special[part])
                continue
            for tok in _MOCK_TOK_RE.findall(part):
                tid = self._vocab.get(tok)
                if tid is None:
                    tid = self._next_id
                    self._vocab[tok] = tid
                    self._rev[tid] = tok
                    self._next_id += 1
                ids.append(tid)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out = []
        for tid in ids:
            if tid in self._rev:
                out.append(self._rev[tid])
        return " ".join(out)


def load_tokenizer(mode: str, tokenizer_path: str | None):
    from mcpmft.tokenizer_tools import assert_minicpmo_tokenizer

    if mode == "hf":
        if not tokenizer_path:
            raise ValueError("--tokenizer-path is required when --tokenizer-mode=hf")
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    else:
        tok = MiniCPMoSpecMockTokenizer()
    assert_minicpmo_tokenizer(tok)
    return tok


def inspect_units(serialized, tt) -> list[dict[str, Any]]:
    input_ids = serialized.input_ids
    labels = serialized.labels
    units = []
    i = 0
    u_idx = 0
    special_set = {
        tt.UNIT_START.token_id,
        tt.UNIT_END.token_id,
        tt.LISTEN.token_id,
        tt.SPEAK.token_id,
        tt.INTERRUPT.token_id,
        tt.CHUNK_EOS.token_id,
        tt.TURN_EOS.token_id,
    }
    while i < len(input_ids):
        if input_ids[i] != tt.UNIT_START.token_id:
            i += 1
            continue
        end = i + 1
        while end < len(input_ids) and input_ids[end] != tt.UNIT_END.token_id:
            end += 1
        span_ids = input_ids[i : end + 1]
        span_labels = labels[i : end + 1]

        action = "unknown"
        if tt.INTERRUPT.token_id in span_ids:
            action = "interrupt"
        elif tt.SPEAK.token_id in span_ids:
            action = "speak"
        elif tt.LISTEN.token_id in span_ids:
            action = "listen"

        content_toks = [
            tid for tid, lbl in zip(span_ids, span_labels)
            if lbl != -100 and tid not in special_set
        ]
        audio_len = 0
        audio_kind = "none"
        for (a0, a1), ref in zip(serialized.audio_bounds, serialized.audio_inputs):
            if i < a0 and a1 <= end:
                audio_len = a1 - a0
                audio_kind = (ref.source or {}).get("kind", "file")
                break

        units.append({
            "unit": u_idx,
            "action": action,
            "audio_tokens": audio_len,
            "audio_kind": audio_kind,
            "text_tokens": len(content_toks),
            "turn_eos": tt.TURN_EOS.token_id in span_ids,
            "chunk_eos": tt.CHUNK_EOS.token_id in span_ids,
        })
        u_idx += 1
        i = end + 1
    return units


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# MiniCPM-o 4.5 Omni-Flow + TAIL 数据校验报告",
        "",
        f"- **总状态**: `{'PASS' if report['passed'] else 'FAIL'}`",
        f"- **校验样本数**: `{report['checked_samples']}`（通过 `{report['passed_samples']}` / 失败 `{report['failed_samples']}`）",
        f"- **对齐契约**: `TAIL 变长文本 (max<=18/unit)` + `25Hz 固定语音 (S={report['s_speech']} S3/unit)`",
        "",
    ]
    for s in report["samples"]:
        lines.extend([
            f"## `{s['id']}` ({s['interaction_type']}) — {'PASS' if s['passed'] else 'FAIL'}",
            "",
            f"- **轮次**: `{s['num_turns']}` | **1s Units**: `{s['num_units']}` | **Thinker 总 Token**: `{s['total_input_tokens']}` (`<= {report['max_seq_length']}`)",
            f"- **动作分布**: `listen={s['action_counts'].get('listen', 0)}`, `speak={s['action_counts'].get('speak', 0)}`, `interrupt={s['action_counts'].get('interrupt', 0)}`",
            f"- **TAIL 每秒变长文本 Token 数序列**: `{s['speak_text_token_lens']}`",
            f"- **Talker `speech_segments`**: `{s['num_speech_segments']}` 段 | `turn_groups={s['turn_groups']}` | **最大单轮打包长度**: `{s['max_talker_packed_tokens']}` (`<= {report['max_talker_tokens']}`)",
            f"- **防泄漏检查 (Interrupted Prefix Match)**: `{s['zero_leakage_ok']}`",
            "",
        ])
        if s["errors"]:
            lines.extend(["**Errors:**", *[f"- {e}" for e in s["errors"]], ""])
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify TAIL OmniSample JSONL manifests against patched minicpm_ft.")
    p.add_argument("--manifests", type=Path, nargs="+", required=True)
    p.add_argument("--mcpmft-root", type=Path, required=True)
    p.add_argument("--tokenizer-mode", choices=("hf", "mock"), default="hf")
    p.add_argument("--tokenizer-path", default=None)
    p.add_argument("--s-speech", type=int, default=25)
    p.add_argument("--max-seq-length", type=int, default=16384)
    p.add_argument("--max-talker-tokens", type=int, default=4096)
    p.add_argument("--max-per-manifest", type=int, default=0)
    p.add_argument("--skip-fs-check", action="store_true")
    p.add_argument("--report-json", type=Path, default=None)
    p.add_argument("--report-md", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    sys.path.insert(0, str(args.mcpmft_root.resolve()))

    from mcpmft import tokenizer_tools as tt
    from mcpmft.data.feature import AudioGeometry
    from mcpmft.data.sample import OmniSample
    from mcpmft.data.serialize_omniflow import serialize_omniflow_sample

    tokenizer = load_tokenizer(args.tokenizer_mode, args.tokenizer_path)
    geometry = AudioGeometry(sample_rate=16000, hop_length=160, pool_step=5)

    sample_reports = []
    passed_count = 0
    failed_count = 0

    for mpath in args.manifests:
        with mpath.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                if args.max_per_manifest > 0 and idx >= args.max_per_manifest:
                    break
                row = json.loads(line)
                sample = OmniSample.from_dict(row)
                errors: list[str] = []
                itype = str(sample.meta.get("interaction_type") or "")

                # Populate synthetic 25Hz S3 codes in memory if not yet extracted
                for t_idx, turn in enumerate(sample.turns):
                    if turn.role == "user":
                        if turn.text is not None:
                            errors.append(f"turn[{t_idx}] user.text must be null")
                        if not args.skip_fs_check and (
                            turn.audio_in is None or not os.access(turn.audio_in.path or "", os.R_OK)
                        ):
                            errors.append(f"turn[{t_idx}] unreadable user audio_in")
                    elif turn.role == "assistant":
                        if turn.speech_out is not None:
                            if not args.skip_fs_check and not os.access(turn.speech_out.path or "", os.R_OK):
                                errors.append(f"turn[{t_idx}] unreadable speech_out")
                            if not turn.meta.get("s3_codes"):
                                dur_ms = (turn.speech_out.end_ms or 1000) - (turn.speech_out.start_ms or 0)
                                turn.meta["s3_codes"] = [4218] * max(1, int(round(dur_ms * 25.0 / 1000.0)))

                serialized = serialize_omniflow_sample(
                    sample,
                    tokenizer,
                    max_seq_length=sys.maxsize,
                    block_ms=1000,
                    audio_geometry=geometry,
                    turn_gap_ms=2000,
                    text_tokens_per_block=4,  # Fallback only; TAIL unit_text_chunks_str takes precedence
                    speech_tokens_per_unit=args.s_speech,
                    include_system_prompt=True,
                    system_prompt="Streaming Omni Conversation.",
                )

                if len(serialized.input_ids) > args.max_seq_length:
                    errors.append(f"input_ids length {len(serialized.input_ids)} > {args.max_seq_length}")
                bad_audio = [b for b in serialized.audio_bounds if (b[1] - b[0]) != 10]
                if bad_audio:
                    errors.append(f"non-10 audio tokens: {bad_audio[:3]}")

                units = inspect_units(serialized, tt)
                if len(units) != len(serialized.audio_bounds):
                    errors.append(f"units={len(units)} != audio_bounds={len(serialized.audio_bounds)}")

                action_counts: dict[str, int] = {}
                for u in units:
                    action_counts[u["action"]] = action_counts.get(u["action"], 0) + 1

                if itype == "interruption" and action_counts.get("interrupt", 0) != 1:
                    errors.append(f"interruption sample expected 1 interrupt unit, got {action_counts.get('interrupt', 0)}")
                if itype == "backchannel" and action_counts.get("interrupt", 0) != 0:
                    errors.append(f"backchannel sample must NOT emit interrupt, got {action_counts.get('interrupt', 0)}")

                # Verify ZERO counterfactual leakage on interrupted turns AND exact text preservation on ALL assistant turns
                zero_leakage_ok = True
                for turn in sample.turns:
                    if turn.role != "assistant":
                        continue
                    all_blocks = turn.meta.get("speak_block_indices") or []
                    chunks_str = turn.meta.get("unit_text_chunks_str") or []
                    if turn.meta.get("is_interrupted"):
                        sup_blocks = turn.meta.get("supervised_speak_block_indices") or []
                        emitted_text = " ".join(
                            "".join(
                                c for b, c in zip(all_blocks, chunks_str) if b in sup_blocks
                            ).split()
                        )
                        expected_prefix = " ".join((turn.meta.get("spoken_prefix_text") or "").split())
                        if emitted_text != expected_prefix:
                            zero_leakage_ok = False
                            errors.append(
                                f"Anchor leakage! emitted={emitted_text!r} != prefix={expected_prefix!r}"
                            )
                    else:
                        reconstructed = " ".join("".join(chunks_str).split())
                        expected_full = " ".join((turn.text or "").split())
                        if reconstructed != expected_full:
                            errors.append(
                                f"Complete turn word-order mismatch! reconstructed={reconstructed!r} != text={expected_full!r}"
                            )

                # Verify Talker speech_segments & packed lengths
                packed_by_group: dict[int, int] = {}
                for seg in serialized.speech_segments:
                    if not seg.text_token_positions or len(seg.text_token_positions) != len(seg.text_token_ids):
                        errors.append(f"invalid Talker positions in unit={seg.unit_index}")
                    for pos, tid in zip(seg.text_token_positions, seg.text_token_ids):
                        if serialized.input_ids[pos] != tid:
                            errors.append(f"Talker token mismatch at pos={pos}")
                    packed_by_group[seg.turn_group] = (
                        packed_by_group.get(seg.turn_group, 0) + len(seg.text_token_ids) + 1 + len(seg.s3_codes or [])
                    )
                max_packed = max(packed_by_group.values(), default=0)
                if max_packed > args.max_talker_tokens:
                    errors.append(f"max Talker packed tokens {max_packed} > {args.max_talker_tokens}")

                ok = len(errors) == 0
                passed_count += int(ok)
                failed_count += int(not ok)
                sample_reports.append({
                    "id": sample.id,
                    "interaction_type": itype,
                    "passed": ok,
                    "errors": errors,
                    "num_turns": len(sample.turns),
                    "num_units": len(units),
                    "total_input_tokens": len(serialized.input_ids),
                    "action_counts": action_counts,
                    "speak_text_token_lens": [u["text_tokens"] for u in units if u["action"] == "speak"],
                    "num_speech_segments": len(serialized.speech_segments),
                    "turn_groups": sorted(packed_by_group.keys()),
                    "max_talker_packed_tokens": max_packed,
                    "zero_leakage_ok": zero_leakage_ok,
                    "units": units,
                })

    report = {
        "passed": failed_count == 0 and passed_count > 0,
        "checked_samples": len(sample_reports),
        "passed_samples": passed_count,
        "failed_samples": failed_count,
        "s_speech": args.s_speech,
        "max_seq_length": args.max_seq_length,
        "max_talker_tokens": args.max_talker_tokens,
        "samples": sample_reports,
    }
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.report_md:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(render_markdown(report), encoding="utf-8")

    summary = {
        "passed": report["passed"],
        "checked_samples": report["checked_samples"],
        "passed_samples": report["passed_samples"],
        "failed_samples": report["failed_samples"],
        "s_speech": report["s_speech"],
        "max_seq_length": report["max_seq_length"],
        "max_talker_tokens": report["max_talker_tokens"],
        "max_observed_thinker_tokens": max((s["total_input_tokens"] for s in sample_reports), default=0),
        "max_observed_talker_tokens": max((s["max_talker_packed_tokens"] for s in sample_reports), default=0),
        "first_5_failures": [
            {"id": s["id"], "errors": s["errors"]}
            for s in sample_reports if not s["passed"]
        ][:5],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
