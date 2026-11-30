#!/usr/bin/env python3
"""Step 1: Word-level Forced Alignment for MiniCPM-o 4.5 TAIL Preprocessing.

Strictly READ-ONLY on AFS source JSONs and WAVs!
Extracts per-word timestamps `[word, rel_start_ms, rel_end_ms]` for every
readable assistant turn WAV across:
  - anchor_count_interruption.json  (936 samples, 100% readable via main dir)
  - anchor_step_interruption.json   (7,238 samples, 100% readable via main dir)
  - anchor_count_backchannel.json   (30 all-turns-readable samples; skips 906 0o600)
  - anchor_step_backchannel.json    (2,800 all-turns-readable samples; skips 4,438 0o600)

Backends (--backend):
  - mms_fa (default on GPU): torchaudio.pipelines.MMS_FA CTC forced aligner
  - whisperx: whisperx wav2vec2 aligner
  - proportional: deterministic syllable/char-weighted alignment (CPU dry-run / fallback)

Outputs a resumable JSONL cache keyed by `sha1(wav_path + "\\0" + target_text)`.
Supports multi-GPU sharding via `--num-shards` and `--shard-index`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import wave
from pathlib import Path
from typing import Any, Sequence


DEFAULT_STAGE2_DIR = os.environ.get("STAGE2_DIR", "/path/to/stage2")
DEFAULT_COUNT_META = os.environ.get("COUNT_META", "/path/to/count/segment_clip_metainfo.jsonl")
DEFAULT_STEP_META = os.environ.get("STEP_META", "/path/to/step/segment_clip_metainfo.jsonl")
AFS_PREFIX = os.environ.get("AFS_PREFIX", "/path/to/audio-root")


def is_readable_file(path: str | None) -> bool:
    return bool(path and os.path.isfile(path) and os.access(path, os.R_OK))


def wav_duration_ms(path: str) -> int:
    with wave.open(path, "rb") as w:
        return int(round(w.getnframes() * 1000.0 / float(w.getframerate())))


def clean_spoken_prefix(raw_text: str) -> str:
    """Strip synthetic trailing ellipsis ('...' / '…') from interrupted prefixes."""
    text = (raw_text or "").strip()
    text = re.sub(r"(?:\.{2,}|…)+\s*$", "", text).strip()
    return text


def resolve_meta_wav_path(raw_wav_path: str | None) -> str | None:
    if not raw_wav_path:
        return None
    p = raw_wav_path
    if p.startswith("/dongpeng/"):
        p = AFS_PREFIX + p
    if not os.path.exists(p) and "/segment_wavs/" in p:
        p = p.replace("/segment_wavs/", "/model_turn_wavs/")
    return p


def load_segment_metainfo(meta_jsonl: Path) -> dict[tuple[str, int], dict[str, Any]]:
    index: dict[tuple[str, int], dict[str, Any]] = {}
    with meta_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            did = row.get("dialogue_id")
            tidx = row.get("turn_index")
            if did is not None and tidx is not None:
                index[(str(did), int(tidx))] = row
    return index


def align_key(wav_path: str, text: str) -> str:
    payload = f"{wav_path}\0{text}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def split_words_preserve(text: str) -> list[str]:
    return [w for w in text.strip().split() if w]


def proportional_align(text: str, duration_ms: int) -> list[list[Any]]:
    """Deterministic character/punctuation-weighted word timestamp fallback."""
    words = split_words_preserve(text)
    if not words:
        return []
    weights = []
    for w in words:
        core = max(1, len(re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]", "", w)))
        pause_bonus = 2.0 if w[-1:] in ".!?" else (1.0 if w[-1:] in ",;:" else 0.0)
        weights.append(float(core) + pause_bonus)
    total_w = sum(weights)
    dur = max(1, int(duration_ms))
    cursor = 0.0
    result: list[list[Any]] = []
    for w, wt in zip(words, weights):
        start_ms = int(round(cursor))
        cursor += dur * (wt / total_w)
        end_ms = max(start_ms + 1, min(dur, int(round(cursor))))
        result.append([w, start_ms, end_ms])
    result[-1][2] = dur
    return result


class MMSForcedAligner:
    """Wrapper over torchaudio.pipelines.MMS_FA for GPU CTC forced alignment."""

    def __init__(self, device: str = "cuda:0") -> None:
        import torch
        import torchaudio

        self.torch = torch
        self.torchaudio = torchaudio
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        bundle = torchaudio.pipelines.MMS_FA
        self.sample_rate = int(bundle.sample_rate)
        self.model = bundle.get_model(with_star=False).to(self.device).eval()
        self.tokenizer = bundle.get_tokenizer()
        self.aligner = bundle.get_aligner()

    @staticmethod
    def _num_to_alpha(n: int) -> str:
        ones = [
            "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
            "seventeen", "eighteen", "nineteen",
        ]
        tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
        if n < 20:
            return ones[n]
        if n < 100:
            return tens[n // 10] + (ones[n % 10] if n % 10 else "")
        if n < 1000:
            rem = n % 100
            return ones[n // 100] + "hundred" + (MMSForcedAligner._num_to_alpha(rem) if rem else "")
        return "".join(ones[int(ch)] for ch in str(n))

    @staticmethod
    def _norm_word(word: str) -> str:
        low = word.lower()
        stripped = re.sub(r"[^a-z0-9']", "", low)
        if stripped.isdigit():
            return MMSForcedAligner._num_to_alpha(int(stripped))
        if any(ch.isdigit() for ch in stripped):
            stripped = re.sub(
                r"\d+",
                lambda m: MMSForcedAligner._num_to_alpha(int(m.group(0))),
                stripped,
            )
        return re.sub(r"[^a-z']", "", stripped)

    def _load_mono_tensor(self, wav_path: str):
        import numpy as np

        try:
            import soundfile as sf  # type: ignore

            data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
            mono = data.mean(axis=1)
            return self.torch.from_numpy(np.ascontiguousarray(mono)).unsqueeze(0), int(sr)
        except Exception:
            pass
        try:
            from scipy.io import wavfile  # type: ignore

            sr, data = wavfile.read(wav_path)
            arr = np.asarray(data)
            if arr.dtype == np.int16:
                arr = arr.astype(np.float32) / 32768.0
            elif arr.dtype == np.int32:
                arr = arr.astype(np.float32) / 2147483648.0
            elif arr.dtype == np.uint8:
                arr = (arr.astype(np.float32) - 128.0) / 128.0
            else:
                arr = arr.astype(np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            return self.torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0), int(sr)
        except Exception:
            waveform, sr = self.torchaudio.load(wav_path)
            if waveform.size(0) > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            return waveform.float(), int(sr)

    def align(self, wav_path: str, text: str) -> tuple[list[list[Any]], str]:
        words = split_words_preserve(text)
        dur_ms = wav_duration_ms(wav_path)
        if not words:
            return [], "empty"
        norm_words = [self._norm_word(w) for w in words]
        valid_indices = [i for i, nw in enumerate(norm_words) if nw]
        if not valid_indices:
            return proportional_align(text, dur_ms), "fallback_no_alpha"

        waveform, sr = self._load_mono_tensor(wav_path)
        if sr != self.sample_rate:
            waveform = self.torchaudio.functional.resample(waveform, sr, self.sample_rate)

        with self.torch.inference_mode():
            emission, _ = self.model(waveform.to(self.device))
            tokens = self.tokenizer([norm_words[i] for i in valid_indices])
            token_spans = self.aligner(emission[0].cpu(), tokens)

        num_frames = int(emission.size(1))
        ms_per_frame = dur_ms / float(max(num_frames, 1))

        aligned_map: dict[int, tuple[int, int]] = {}
        for orig_idx, spans in zip(valid_indices, token_spans):
            if not spans:
                continue
            s_ms = int(round(spans[0].start * ms_per_frame))
            e_ms = int(round(spans[-1].end * ms_per_frame))
            aligned_map[orig_idx] = (max(0, s_ms), min(dur_ms, max(s_ms + 1, e_ms)))

        if len(aligned_map) < max(1, int(0.85 * len(valid_indices))):
            return proportional_align(text, dur_ms), "fallback_low_coverage"

        # Fill any non-alpha / punctuation-only tokens monotonically between neighbors
        out: list[list[Any]] = []
        last_end = 0
        for i, w in enumerate(words):
            if i in aligned_map:
                s_ms, e_ms = aligned_map[i]
                s_ms = max(last_end, s_ms)
                e_ms = max(s_ms + 1, min(dur_ms, e_ms))
                out.append([w, s_ms, e_ms])
                last_end = e_ms
            else:
                out.append([w, last_end, min(dur_ms, last_end + 40)])
                last_end = out[-1][2]
        return out, "mms_fa"


def collect_alignment_tasks(
    stage2_dir: Path,
    count_meta_path: Path,
    step_meta_path: Path,
    *,
    include_backchannel: bool = True,
    max_per_file: int = 0,
) -> list[dict[str, Any]]:
    """Collect unique readable `(wav_path, text)` tasks across the 4 datasets."""
    count_meta = load_segment_metainfo(count_meta_path)
    step_meta = load_segment_metainfo(step_meta_path)

    sources = [
        ("anchor_count_interruption", stage2_dir / "anchor_count_interruption.json", count_meta, False),
        ("anchor_step_interruption", stage2_dir / "anchor_step_interruption.json", step_meta, False),
    ]
    if include_backchannel:
        sources.extend(
            [
                ("anchor_count_backchannel", stage2_dir / "anchor_count_backchannel.json", count_meta, True),
                ("anchor_step_backchannel", stage2_dir / "anchor_step_backchannel.json", step_meta, True),
            ]
        )

    tasks: dict[str, dict[str, Any]] = {}
    for split_name, json_path, meta_idx, is_bc in sources:
        with json_path.open("r", encoding="utf-8") as f:
            records = json.load(f)
        kept = 0
        for it in records:
            if max_per_file > 0 and kept >= max_per_file:
                break
            user_wav = (it.get("audios") or [None])[0]
            if not is_readable_file(user_wav):
                continue
            als = it.get("alignments") or []
            if is_bc:
                # Skip any backchannel record with ANY unreadable turn WAV
                if not all(is_readable_file(a.get("audios")) for a in als):
                    continue
                kept += 1
                for j, a in enumerate(als):
                    wav = a["audios"]
                    txt = (a.get("text") or "").strip()
                    key = align_key(wav, txt)
                    tasks.setdefault(key, {"key": key, "wav_path": wav, "text": txt, "split": split_name})
            else:
                kept += 1
                did = str(it["id"])
                for j, a in enumerate(als):
                    if a.get("fd_event") == "interruption":
                        seg = meta_idx.get((did, 2 * (j + 1)))
                        if seg is None:
                            continue
                        wav = resolve_meta_wav_path(seg.get("wav_path"))
                        txt = clean_spoken_prefix(seg.get("text") or "")
                    else:
                        wav = a.get("audios")
                        txt = (a.get("text") or "").strip()
                    if not is_readable_file(wav) or not txt:
                        continue
                    key = align_key(wav, txt)
                    tasks.setdefault(key, {"key": key, "wav_path": wav, "text": txt, "split": split_name})
    return list(tasks.values())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract word-level timestamps for TAIL preprocessing.")
    p.add_argument("--stage2-dir", type=Path, default=Path(DEFAULT_STAGE2_DIR))
    p.add_argument("--count-meta", type=Path, default=Path(DEFAULT_COUNT_META))
    p.add_argument("--step-meta", type=Path, default=Path(DEFAULT_STEP_META))
    p.add_argument("--out-cache", type=Path, required=True, help="Output JSONL cache path.")
    p.add_argument("--backend", choices=("mms_fa", "proportional"), default="mms_fa")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--max-per-file", type=int, default=0, help="Limit readable records per file (0=all).")
    p.add_argument("--skip-backchannel", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    tasks = collect_alignment_tasks(
        args.stage2_dir,
        args.count_meta,
        args.step_meta,
        include_backchannel=not args.skip_backchannel,
        max_per_file=args.max_per_file,
    )
    shard_tasks = [t for idx, t in enumerate(tasks) if idx % args.num_shards == args.shard_index]

    existing: set[str] = set()
    if args.out_cache.is_file():
        with args.out_cache.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    existing.add(json.loads(line)["key"])

    aligner = MMSForcedAligner(device=args.device) if args.backend == "mms_fa" else None
    args.out_cache.parent.mkdir(parents=True, exist_ok=True)

    done = 0
    fallback = 0
    with args.out_cache.open("a", encoding="utf-8") as out_f:
        for task in shard_tasks:
            if task["key"] in existing:
                continue
            dur_ms = wav_duration_ms(task["wav_path"])
            if aligner is not None:
                try:
                    wt, source = aligner.align(task["wav_path"], task["text"])
                except Exception as exc:
                    wt = proportional_align(task["text"], dur_ms)
                    source = f"fallback_error:{type(exc).__name__}"
            else:
                wt = proportional_align(task["text"], dur_ms)
                source = "proportional"

            if source != "mms_fa":
                fallback += 1
            record = {
                "key": task["key"],
                "wav_path": task["wav_path"],
                "duration_ms": dur_ms,
                "align_source": source,
                "word_timestamps": wt,
            }
            out_f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            done += 1
            if done % 500 == 0:
                out_f.flush()
                print(f"[shard {args.shard_index}/{args.num_shards}] aligned={done}/{len(shard_tasks)} fallback={fallback}", flush=True)

    print(json.dumps({
        "total_tasks": len(tasks),
        "shard_tasks": len(shard_tasks),
        "newly_aligned": done,
        "skipped_cached": len(shard_tasks) - done,
        "fallback_count": fallback,
        "out_cache": str(args.out_cache),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
