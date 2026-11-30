#!/usr/bin/env python3
"""Step 2: Build MiniCPM-o 4.5 Omni-Flow + TAIL OmniSample JSONL Manifests.

Strictly READ-ONLY on AFS!
Processes all 4 Anchor datasets (automatically skipping unreadable 0o600 backchannel records):
  1. anchor_count_interruption.json  -> anchor_count_interruption.tail.jsonl (all 936 readable)
  2. anchor_step_interruption.json   -> anchor_step_interruption.tail.jsonl  (all 7,238 readable)
  3. anchor_count_backchannel.json   -> anchor_count_backchannel.tail.jsonl  (30 readable, skips 906)
  4. anchor_step_backchannel.json    -> anchor_step_backchannel.tail.jsonl   (2,800 readable, skips 4,438)

Key TAIL & Interruption guarantees:
  - Uses word-level timestamps from Step 1 (or proportional fallback) + bounded
    look-ahead (`--lookahead-ms 300`) to build variable-length per-second
    `unit_text_chunks_str` locked to 25Hz speech (`S=25` S3 tokens/unit).
  - Enforces Anchor zero-leakage: for interrupted turns, ONLY the actually spoken
    prefix (`segment_clip_metainfo.jsonl` -> `text`) is scheduled strictly before
    `control_block`; a single counterfactual placeholder sits at `control_block`
    and is suppressed by `mcpmft.data.interrupts.label_interruption_controls()`.
  - Uses 100% readable real interrupted WAVs from main `model_turn_wavs/` dirs.
  - For backchannel records, overlapping user `"uhuh"` turns are emitted as
    ordinary user turns (NOT `competitive_interruption`) so the model learns to
    ignore backchannels and keep speaking until `<|turn_eos|>`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

from step1_align_words import (
    DEFAULT_COUNT_META,
    DEFAULT_STAGE2_DIR,
    DEFAULT_STEP_META,
    align_key,
    clean_spoken_prefix,
    is_readable_file,
    load_segment_metainfo,
    proportional_align,
    resolve_meta_wav_path,
    wav_duration_ms,
)


BLOCK_MS = 1000
SPEECH_TOKENS_PER_UNIT = 25  # 25Hz S3Tokenizer v2 == 1.0s per unit (MiniCPM-o 4.5 native TAIL)
AUDIO_TOKENS_PER_SEC = 10
_APPROX_TOK_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+|[^\sA-Za-z0-9\u4e00-\u9fff]")


def build_token_counter(mode: str, tokenizer_path: str | None) -> Callable[[str], int]:
    if mode == "hf":
        if not tokenizer_path:
            raise ValueError("--tokenizer-path is required when --tokenizer-mode=hf")
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        return lambda s: len(tok.encode(s, add_special_tokens=False))
    if mode == "approx":
        return lambda s: len(_APPROX_TOK_RE.findall(s))
    raise ValueError(f"Unsupported tokenizer mode: {mode!r}")


def load_alignment_cache(cache_paths: Sequence[Path]) -> dict[str, list[list[Any]]]:
    cache: dict[str, list[list[Any]]] = {}
    for p in cache_paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("key") and row.get("word_timestamps"):
                    cache[row["key"]] = row["word_timestamps"]
    return cache


def extract_unsaid_suffix(spoken_prefix: str, full_text: str) -> str:
    """Return the counterfactual text after spoken_prefix (used only for suppressed block)."""
    prefix_words = spoken_prefix.split()
    full_words = full_text.split()
    if len(full_words) > len(prefix_words):
        suffix = " ".join(full_words[len(prefix_words) :]).strip()
        if suffix:
            return suffix
    return "and so on."


def build_tail_variable_chunks(
    *,
    word_timestamps: list[list[Any]],
    target_blocks: list[int],
    turn_start_ms: int,
    lookahead_ms: int,
    max_tokens_per_unit: int,
    count_tokens: Callable[[str], int],
) -> tuple[list[int], list[str]]:
    """Assign words to 1-second blocks using MiniCPM-o 4.5 TAIL + bounded look-ahead.

    Returns `(used_blocks, unit_text_chunks_str)` with `len(used_blocks) == len(chunks)`,
    every chunk having `1 <= tokens <= max_tokens_per_unit` (when possible), and
    joining all chunks reconstructs the exact spoken text.
    """
    if not word_timestamps or not target_blocks:
        raise ValueError("TAIL chunking requires non-empty word_timestamps and target_blocks")

    orig_words = [str(item[0]) for item in word_timestamps]
    n_slots = len(target_blocks)
    # Map each word monotonically to the slot index whose 1s window + lookahead first covers its onset
    buckets: list[list[str]] = [[] for _ in range(n_slots)]
    prev_chosen = 0
    for item in word_timestamps:
        word = str(item[0])
        rel_start_ms = int(item[1])
        abs_word_ms = turn_start_ms + rel_start_ms
        # Find earliest block b where (b+1)*1000 + lookahead_ms > abs_word_ms
        chosen = n_slots - 1
        for idx, b in enumerate(target_blocks):
            if abs_word_ms < (b + 1) * BLOCK_MS + lookahead_ms:
                chosen = idx
                break
        chosen = max(chosen, prev_chosen)
        prev_chosen = chosen
        buckets[chosen].append(word)

    # Pass 1: Respect max_tokens_per_unit by spilling overflow words forward
    def chunk_str(slot_idx: int, words: list[str]) -> str:
        joined = " ".join(words)
        return joined if slot_idx == 0 else (" " + joined)

    for i in range(n_slots - 1):
        while len(buckets[i]) > 1 and count_tokens(chunk_str(i, buckets[i])) > max_tokens_per_unit:
            buckets[i + 1].insert(0, buckets[i].pop())

    # Pass 2: Handle empty pause slots by order-preserving ripple-shift borrowing from nearest
    # donor bucket with >1 words (never jumping across non-empty buckets!), else compacting.
    total_words = sum(len(b) for b in buckets)
    if total_words >= n_slots:
        for i in range(n_slots):
            if buckets[i]:
                continue
            borrowed = False
            for j in range(i + 1, n_slots):
                if len(buckets[j]) > 1:
                    chain = [i] + [m for m in range(i + 1, j) if buckets[m]] + [j]
                    for dst, src in zip(chain[:-1], chain[1:]):
                        buckets[dst].append(buckets[src].pop(0))
                    borrowed = True
                    break
            if not borrowed:
                for j in range(i - 1, -1, -1):
                    if len(buckets[j]) > 1:
                        chain = [i] + [m for m in range(i - 1, j, -1) if buckets[m]] + [j]
                        for dst, src in zip(chain[:-1], chain[1:]):
                            buckets[dst].insert(0, buckets[src].pop())
                        borrowed = True
                        break

    # Compact any remaining empty slots, preserving strictly increasing blocks and final anchor
    used_blocks: list[int] = []
    used_words: list[list[str]] = []
    for b, wlist in zip(target_blocks, buckets):
        if wlist:
            used_blocks.append(b)
            used_words.append(wlist)

    if [w for wlist in used_words for w in wlist] != orig_words:
        raise AssertionError("TAIL chunking violated strict word-order preservation!")

    # Ensure the final target block is anchored if compacted (critical for onset_block coverage)
    if used_blocks and used_blocks[-1] != target_blocks[-1]:
        used_blocks[-1] = target_blocks[-1]

    chunks: list[str] = []
    for idx, wlist in enumerate(used_words):
        chunks.append(" ".join(wlist) if idx == 0 else (" " + " ".join(wlist)))
    return used_blocks, chunks


def _choose_block_range(start_block: int, end_block: int) -> list[int]:
    if end_block < start_block:
        return [start_block]
    return list(range(start_block, end_block + 1))


def convert_record(
    *,
    item: dict[str, Any],
    split_name: str,
    is_backchannel_split: bool,
    meta_idx: dict[tuple[str, int], dict[str, Any]],
    align_cache: dict[str, list[list[Any]]],
    count_tokens: Callable[[str], int],
    lookahead_ms: int,
    max_tokens_per_unit: int,
    max_seq_length: int,
    max_talker_tokens: int,
    label_interruption_controls_fn: Callable[..., int],
    skip_fs_check: bool = False,
) -> tuple[dict[str, Any] | None, str | None]:
    """Convert one raw AFS stage2 record into a TAIL-aligned OmniSample dict."""
    did = str(item["id"])
    user_wav = (item.get("audios") or [None])[0]
    if not skip_fs_check and not is_readable_file(user_wav):
        return None, "unreadable_user_wav"

    alignments = item.get("alignments") or []
    alignment_user = item.get("alignment_user") or []
    if not alignments or not alignment_user:
        return None, "missing_alignments"

    # For backchannel split: strictly ignore records with ANY unreadable WAV
    if is_backchannel_split and not skip_fs_check:
        for a in alignments:
            if not is_readable_file(a.get("audios")):
                return None, "skipped_unreadable_backchannel_wav"

    raw_events: list[tuple[int, int, dict[str, Any]]] = []
    # Map interrupted user onset times to tag competitive_interruption
    interrupt_onset_times_ms: list[int] = []
    for a in alignments:
        if a.get("fd_event") == "interruption" and a.get("interrupted_absolute_time_s") is not None:
            interrupt_onset_times_ms.append(int(round(float(a["interrupted_absolute_time_s"]) * 1000)))

    # 1. Build User turns (slicing the full-session 16kHz user WAV in place)
    user_turns_meta: list[dict[str, Any]] = []
    for u_idx, ua in enumerate(alignment_user):
        u_start_ms = int(round(float(ua["start"]) * 1000))
        u_end_ms = int(round(float(ua["end"]) * 1000))
        if u_end_ms <= u_start_ms:
            return None, "zero_duration_user_turn"

        is_comp_int = False
        if not is_backchannel_split:
            is_comp_int = any(abs(u_start_ms - t) <= 25 for t in interrupt_onset_times_ms)
        is_bc_utterance = bool(
            is_backchannel_split
            and any(
                abs(u_start_ms - int(round(float(ev["start_s"]) * 1000))) <= 25
                for ev in (item.get("backchannel_events") or [])
            )
        )

        u_meta: dict[str, Any] = {
            "transcript": (ua.get("text") or "").strip(),
            "user_turn_index": u_idx,
        }
        if is_comp_int:
            u_meta["event_type"] = "competitive_interruption"
        elif is_bc_utterance:
            u_meta["event_type"] = "user_backchannel"

        u_turn = {
            "role": "user",
            "text": None,  # Duplex S2T observes audio_in; raw transcript stays in meta
            "audio_in": {
                "path": user_wav,
                "sample_rate": 16000,
                "start_ms": u_start_ms,
                "end_ms": u_end_ms,
                "channel": None,
                "source": {"kind": "file"},
            },
            "speech_out": None,
            "images": [],
            "start_ms": u_start_ms,
            "end_ms": u_end_ms,
            "channel": None,
            "turn_state": "complete",
            "word_timestamps": None,
            "tool_calls": [],
            "tool_response": None,
            "meta": u_meta,
        }
        user_turns_meta.append(u_turn)
        raw_events.append((u_start_ms, 0, u_turn))

    # 2. Build Assistant turns with TAIL variable-length chunking
    next_free_block = 0
    total_text_tokens = 0
    for j, a in enumerate(alignments):
        a_start_ms = int(round(float(a["start"]) * 1000))
        is_interrupted = (not is_backchannel_split) and (a.get("fd_event") == "interruption")

        if is_interrupted:
            seg = meta_idx.get((did, 2 * (j + 1)))
            if seg is None:
                return None, "missing_segment_metainfo"
            wav_path = resolve_meta_wav_path(seg.get("wav_path"))
            if not skip_fs_check and not is_readable_file(wav_path):
                return None, "unreadable_interrupted_model_wav"
            spoken_prefix = clean_spoken_prefix(seg.get("text") or "")
            full_text = (seg.get("full_text") or a.get("text") or "").strip()
            if not spoken_prefix:
                return None, "empty_spoken_prefix"
            unsaid_suffix = extract_unsaid_suffix(spoken_prefix, full_text)
            release_ms = int(round(float(seg["end"]) * 1000))
            iat_ms = int(round(float(a["interrupted_absolute_time_s"]) * 1000))
            if release_ms <= iat_ms:
                release_ms = iat_ms + 500
            wav_dur_ms = int(round(float(seg["duration"]) * 1000)) if skip_fs_check else wav_duration_ms(wav_path)

            # Find matching interrupting user turn to respect last_user_block
            matching_u = min(
                (u for u in user_turns_meta if u["meta"].get("event_type") == "competitive_interruption"),
                key=lambda u: abs(u["start_ms"] - iat_ms),
                default=None,
            )
            if matching_u is None:
                return None, "missing_matching_interrupt_user_turn"

            onset_block = matching_u["start_ms"] // BLOCK_MS
            control_block = (release_ms - 1) // BLOCK_MS
            start_block = max(next_free_block, a_start_ms // BLOCK_MS)
            if start_block >= control_block:
                # Edge case: interruption happened within the very first block; shift release by 1 block
                control_block = start_block + 1
                release_ms = (control_block + 1) * BLOCK_MS

            # Schedule spoken_prefix STRICTLY inside [start_block, control_block - 1]
            # and place 1 counterfactual placeholder at control_block (suppressed by interrupts.py).
            prefix_target_blocks = _choose_block_range(start_block, control_block - 1)
            key = align_key(wav_path, spoken_prefix)
            wt = align_cache.get(key) or proportional_align(spoken_prefix, max(1, iat_ms - a_start_ms))
            prefix_blocks, prefix_chunks = build_tail_variable_chunks(
                word_timestamps=wt,
                target_blocks=prefix_target_blocks,
                turn_start_ms=a_start_ms,
                lookahead_ms=lookahead_ms,
                max_tokens_per_unit=max_tokens_per_unit,
                count_tokens=count_tokens,
            )

            # Ensure onset_block is present in planned blocks (required by interrupts.py:74):
            # - If onset_block == control_block: the counterfactual placeholder sits at control_block == onset_block!
            # - If onset_block < control_block: prefix_blocks[-1] == control_block - 1 >= onset_block;
            #   guarantee onset_block is explicitly included in prefix_blocks.
            if onset_block < control_block and onset_block not in prefix_blocks:
                prefix_blocks[-1] = onset_block
                prefix_blocks = sorted(set(prefix_blocks))
                if len(prefix_blocks) != len(prefix_chunks):
                    prefix_blocks, prefix_chunks = build_tail_variable_chunks(
                        word_timestamps=wt,
                        target_blocks=prefix_blocks,
                        turn_start_ms=a_start_ms,
                        lookahead_ms=lookahead_ms,
                        max_tokens_per_unit=max_tokens_per_unit,
                        count_tokens=count_tokens,
                    )

            # Suppressed counterfactual placeholder chunk at control_block (never enters model input or loss)
            placeholder_words = unsaid_suffix.split()[:4]
            placeholder_str = " " + " ".join(placeholder_words)
            planned_blocks = prefix_blocks + [control_block]
            planned_chunks = prefix_chunks + [placeholder_str]
            combined_text = "".join(planned_chunks)

            prefix_tok_count = sum(count_tokens(c) for c in prefix_chunks)
            est_s3 = int(math.ceil(wav_dur_ms * 25.0 / 1000.0))
            if prefix_tok_count + len(prefix_chunks) + est_s3 > max_talker_tokens:
                return None, "exceeds_max_talker_tokens"
            total_text_tokens += prefix_tok_count

            a_turn = {
                "role": "assistant",
                "text": combined_text,
                "audio_in": None,
                "speech_out": {
                    "path": wav_path,
                    "sample_rate": 16000,
                    "start_ms": 0,
                    "end_ms": wav_dur_ms,
                    "channel": None,
                    "source": {"kind": "file"},
                },
                "images": [],
                "start_ms": a_start_ms,
                "end_ms": release_ms,
                "channel": None,
                "turn_state": "incomplete",  # Interrupted turns NEVER emit <|turn_eos|> or audio_eos
                "word_timestamps": wt,
                "tool_calls": [],
                "tool_response": None,
                "meta": {
                    "assistant_turn_index": j,
                    "is_interrupted": True,
                    "spoken_prefix_text": spoken_prefix,
                    "counterfactual_suffix_text": unsaid_suffix,
                    "interrupted_absolute_time_s": float(a["interrupted_absolute_time_s"]),
                    "speak_block_indices": planned_blocks,
                    "unit_text_chunks_str": planned_chunks,
                    "tail_lookahead_ms": lookahead_ms,
                    "duration_sec": round(wav_dur_ms / 1000.0, 4),
                },
            }
            next_free_block = control_block + 1
            raw_events.append((a_start_ms, 1, a_turn))
        else:
            wav_path = a.get("audios")
            if not skip_fs_check and not is_readable_file(wav_path):
                return None, "unreadable_normal_model_wav"
            text = (a.get("text") or "").strip()
            if not text:
                return None, "empty_assistant_text"
            a_end_ms = int(round(float(a["end"]) * 1000))
            wav_dur_ms = max(1, a_end_ms - a_start_ms) if skip_fs_check else wav_duration_ms(wav_path)

            start_block = max(next_free_block, a_start_ms // BLOCK_MS)
            raw_end_block = max(start_block, (a_end_ms - 1) // BLOCK_MS)
            target_blocks = _choose_block_range(start_block, raw_end_block)

            key = align_key(wav_path, text)
            wt = align_cache.get(key) or proportional_align(text, wav_dur_ms)
            used_blocks, tail_chunks = build_tail_variable_chunks(
                word_timestamps=wt,
                target_blocks=target_blocks,
                turn_start_ms=a_start_ms,
                lookahead_ms=lookahead_ms,
                max_tokens_per_unit=max_tokens_per_unit,
                count_tokens=count_tokens,
            )

            turn_tok_count = sum(count_tokens(c) for c in tail_chunks)
            est_s3 = int(math.ceil(wav_dur_ms * 25.0 / 1000.0))
            if turn_tok_count + 1 + len(tail_chunks) + est_s3 > max_talker_tokens:
                return None, "exceeds_max_talker_tokens"
            total_text_tokens += turn_tok_count

            a_turn = {
                "role": "assistant",
                "text": text,
                "audio_in": None,
                "speech_out": {
                    "path": wav_path,
                    "sample_rate": 16000,
                    "start_ms": 0,
                    "end_ms": wav_dur_ms,
                    "channel": None,
                    "source": {"kind": "file"},
                },
                "images": [],
                "start_ms": a_start_ms,
                "end_ms": a_end_ms,
                "channel": None,
                "turn_state": "complete",
                "word_timestamps": wt,
                "tool_calls": [],
                "tool_response": None,
                "meta": {
                    "assistant_turn_index": j,
                    "is_interrupted": False,
                    "fd_event": a.get("fd_event"),
                    "speak_block_indices": used_blocks,
                    "unit_text_chunks_str": tail_chunks,
                    "tail_lookahead_ms": lookahead_ms,
                    "duration_sec": round(wav_dur_ms / 1000.0, 4),
                },
            }
            next_free_block = used_blocks[-1] + 1
            raw_events.append((a_start_ms, 1, a_turn))

    # 3. Sort turns chronologically and apply official minicpm_ft interruption labeling
    raw_events.sort(key=lambda x: (x[0], x[1]))
    turns = [ev[2] for ev in raw_events]

    if not is_backchannel_split:
        try:
            labeled = label_interruption_controls_fn(turns, block_ms=BLOCK_MS)
        except ValueError as exc:
            return None, f"interrupt_label_error:{exc}"
        if labeled <= 0:
            return None, "no_interruption_labeled"

    # 4. Thinker sequence length bound (strict_no_truncation guard)
    max_block = max(
        [t["end_ms"] // BLOCK_MS for t in turns]
        + [b for t in turns if t["role"] == "assistant" for b in (t["meta"].get("speak_block_indices") or [])]
    )
    total_units = max_block + 1
    est_thinker_tokens = 128 + total_units * (AUDIO_TOKENS_PER_SEC + 4) + total_text_tokens
    if est_thinker_tokens > max_seq_length:
        return None, "exceeds_max_seq_length"

    sample = {
        "id": f"{split_name}:{did}",
        "caps": {
            "has_audio_in": True,
            "has_text_out": True,
            "has_speech_out": True,
            "has_timestamps": True,
            "multichannel": False,
            "has_vision": False,
            "has_omniflow": True,
            "has_backbrain": False,
            "has_tools": False,
        },
        "tools": [],
        "meta": {
            "source_split": split_name,
            "source_id": did,
            "category": item.get("category"),
            "interaction_type": "backchannel" if is_backchannel_split else "interruption",
            "tail_contract": {
                "mode": "tail_adaptive_text_25hz_speech",
                "block_ms": BLOCK_MS,
                "speech_tokens_per_unit": SPEECH_TOKENS_PER_UNIT,
                "lookahead_ms": lookahead_ms,
                "max_tokens_per_unit": max_tokens_per_unit,
            },
            "serialized_timeline_units": total_units,
            "num_turns": len(turns),
        },
        "turns": turns,
    }
    return sample, None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build TAIL-aligned MiniCPM-o 4.5 OmniSample JSONL manifests.")
    p.add_argument("--stage2-dir", type=Path, default=Path(DEFAULT_STAGE2_DIR))
    p.add_argument("--count-meta", type=Path, default=Path(DEFAULT_COUNT_META))
    p.add_argument("--step-meta", type=Path, default=Path(DEFAULT_STEP_META))
    p.add_argument("--mcpmft-root", type=Path, required=True, help="Path to Omni-Interaction-Agent/minicpm_ft")
    p.add_argument("--out-dir", type=Path, required=True, help="Directory to write 4 output JSONL files + stats.")
    p.add_argument("--align-cache", type=Path, nargs="*", default=[], help="Word alignment JSONL file(s) from Step 1.")
    p.add_argument("--tokenizer-mode", choices=("hf", "approx"), default="hf")
    p.add_argument("--tokenizer-path", default=None)
    p.add_argument("--lookahead-ms", type=int, default=300, help="TAIL bounded look-ahead in ms (default: 300).")
    p.add_argument("--max-tokens-per-unit", type=int, default=18, help="Safety cap per 1s unit (<20).")
    p.add_argument("--max-seq-length", type=int, default=16384)
    p.add_argument("--max-talker-tokens", type=int, default=4096)
    p.add_argument("--max-per-split", type=int, default=0, help="Limit kept samples per split (0=all).")
    p.add_argument("--skip-fs-check", action="store_true", help="Skip AFS file existence check (offline unit test only).")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    sys.path.insert(0, str(args.mcpmft_root.resolve()))
    from mcpmft.data.interrupts import label_interruption_controls

    count_tokens = build_token_counter(args.tokenizer_mode, args.tokenizer_path)
    align_cache = load_alignment_cache(args.align_cache)
    count_meta = load_segment_metainfo(args.count_meta) if args.count_meta.is_file() else {}
    step_meta = load_segment_metainfo(args.step_meta) if args.step_meta.is_file() else {}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits = [
        ("anchor_count_interruption", args.stage2_dir / "anchor_count_interruption.json", count_meta, False),
        ("anchor_step_interruption", args.stage2_dir / "anchor_step_interruption.json", step_meta, False),
        ("anchor_count_backchannel", args.stage2_dir / "anchor_count_backchannel.json", count_meta, True),
        ("anchor_step_backchannel", args.stage2_dir / "anchor_step_backchannel.json", step_meta, True),
    ]

    summary: dict[str, Any] = {
        "tail_contract": {
            "block_ms": BLOCK_MS,
            "speech_tokens_per_unit": SPEECH_TOKENS_PER_UNIT,
            "lookahead_ms": args.lookahead_ms,
            "max_tokens_per_unit": args.max_tokens_per_unit,
        },
        "alignment_cache_entries": len(align_cache),
        "splits": {},
    }

    for split_name, json_path, meta_idx, is_bc in splits:
        if not json_path.is_file():
            continue
        with json_path.open("r", encoding="utf-8") as f:
            records = json.load(f)

        out_path = args.out_dir / f"{split_name}.tail.jsonl"
        counts: Counter[str] = Counter()
        rejections: Counter[str] = Counter()

        with out_path.open("w", encoding="utf-8") as out_f:
            for item in records:
                if args.max_per_split > 0 and counts["written"] >= args.max_per_split:
                    break
                counts["scanned"] += 1
                sample, reason = convert_record(
                    item=item,
                    split_name=split_name,
                    is_backchannel_split=is_bc,
                    meta_idx=meta_idx,
                    align_cache=align_cache,
                    count_tokens=count_tokens,
                    lookahead_ms=args.lookahead_ms,
                    max_tokens_per_unit=args.max_tokens_per_unit,
                    max_seq_length=args.max_seq_length,
                    max_talker_tokens=args.max_talker_tokens,
                    label_interruption_controls_fn=label_interruption_controls,
                    skip_fs_check=args.skip_fs_check,
                )
                if sample is None:
                    counts["skipped"] += 1
                    rejections[reason or "unknown"] += 1
                    continue
                out_f.write(json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n")
                counts["written"] += 1

        summary["splits"][split_name] = {
            "source_file": str(json_path),
            "output_file": str(out_path),
            "total_source_records": len(records),
            "counts": dict(counts),
            "rejections": dict(rejections),
        }

    stats_path = args.out_dir / "build_stats.json"
    stats_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
