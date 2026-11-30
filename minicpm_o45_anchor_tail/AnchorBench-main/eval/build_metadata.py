#!/usr/bin/env python3
"""Build speech segments using Parakeet word timestamps and Silero VAD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf
from common import sample_directories

if TYPE_CHECKING:
    import torch

SR = 16_000
USER_MERGE_GAP = 0.8
_VAD_MODEL = None


def get_vad_model() -> Any:
    from silero_vad import load_silero_vad

    global _VAD_MODEL
    if _VAD_MODEL is None:
        _VAD_MODEL = load_silero_vad(onnx=False)
    return _VAD_MODEL


def load_wav(path: Path) -> torch.Tensor:
    import torch
    import torchaudio.functional as F

    wav, sr = sf.read(path)
    wav = torch.tensor(np.asarray(wav), dtype=torch.float32)
    if wav.ndim == 2:
        wav = wav.mean(dim=1).unsqueeze(0)
    else:
        wav = wav.unsqueeze(0)
    if sr != SR:
        wav = F.resample(wav, sr, SR)
    return wav.squeeze(0)


def merge_short_gaps(segments: list[list[float]], gap: float = 0.35) -> list[list[float]]:
    merged = []
    for start, end in segments:
        if merged and start - merged[-1][1] <= gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged


def silero_segments(wav: torch.Tensor) -> list[list[float]]:
    from silero_vad import get_speech_timestamps

    timestamps = get_speech_timestamps(
        wav,
        get_vad_model(),
        sampling_rate=SR,
    )
    return [[item["start"] / SR, item["end"] / SR] for item in timestamps]


def speech_intervals(wav_path: Path) -> list[list[float]]:
    wav = load_wav(wav_path)
    duration = len(wav) / SR
    intervals = merge_short_gaps(silero_segments(wav), gap=USER_MERGE_GAP)
    intervals = [[round(max(0.0, start), 3), round(min(duration, end), 3)] for start, end in intervals]
    return intervals


def texts_for_intervals(chunks: list[dict[str, Any]], intervals: list[list[float]]) -> list[str]:
    if not intervals:
        return []

    grouped_words = [[] for _ in intervals]
    boundaries = [(intervals[idx][1] + intervals[idx + 1][0]) / 2 for idx in range(len(intervals) - 1)]

    for chunk in chunks:
        word_start, word_end = chunk["timestamp"]
        midpoint = (word_start + word_end) / 2
        interval_idx = int(np.searchsorted(boundaries, midpoint, side="right"))
        grouped_words[interval_idx].append(chunk["text"])

    return [" ".join(words).strip() for words in grouped_words]


def segment_gap(segments: list[dict[str, Any]]) -> list[float]:
    gaps = []
    for idx in range(len(segments) - 1):
        gap_start = segments[idx]["timestamp"][1]
        gap_end = segments[idx + 1]["timestamp"][0]
        gaps.append(round(max(0.0, gap_end - gap_start), 3))
    return gaps


def process_sample(sample_dir: Path, source: str) -> bool:
    wav_path = sample_dir / f"{source}.wav"
    asr_path = sample_dir / f"{source}.json"
    metadata_path = sample_dir / "metadata.json" if source == "input" else sample_dir / f"{source}_metadata.json"
    if not wav_path.exists() or not asr_path.exists():
        return False

    asr_data = json.loads(asr_path.read_text(encoding="utf-8"))
    chunks = asr_data.get("chunks", [])
    intervals = speech_intervals(wav_path)
    segment_texts = texts_for_intervals(chunks, intervals)

    segments = []
    for idx, interval in enumerate(intervals, start=1):
        segments.append(
            {
                "index": idx,
                "text": segment_texts[idx - 1],
                "timestamp": interval,
            }
        )

    metadata = {
        "text": asr_data.get("text", ""),
        "segments": segments,
        "segment_gap": segment_gap(segments),
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=4) + "\n",
        encoding="utf-8",
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Build anchored_interrupt metadata from ASR and Silero VAD.")
    parser.add_argument("root_dir")
    parser.add_argument(
        "--source",
        default="input",
        help=(
            "Audio/ASR basename to process. input writes metadata.json; other sources write <source>_metadata.json."
        ),
    )
    args = parser.parse_args()

    root = Path(args.root_dir)
    written = 0
    skipped = 0
    for sample_dir in sample_directories(root):
        if process_sample(sample_dir, args.source):
            written += 1
        else:
            skipped += 1
    output_name = "metadata.json" if args.source == "input" else f"{args.source}_metadata.json"
    print(f"{output_name} written={written} skipped={skipped}")


if __name__ == "__main__":
    main()
