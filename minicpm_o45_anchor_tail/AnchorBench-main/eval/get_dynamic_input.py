"""Place an interruption using the duration of a model's clean answer."""

from __future__ import annotations

import argparse
import copy
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from common import read_json, sample_directories, write_json


TASK_OFFSET_BOUNDS = {"count": (2.0, 20.0), "step": (8.0, 60.0)}
DEFAULT_OFFSET_SECONDS = 5.0


def load_audio(path: Path, sample_rate: int, channels: int) -> np.ndarray:
    audio, original_rate = sf.read(path, dtype="float32", always_2d=True)
    if original_rate != sample_rate:
        from scipy.signal import resample_poly

        divisor = math.gcd(original_rate, sample_rate)
        audio = resample_poly(audio, sample_rate // divisor, original_rate // divisor, axis=0)
    if channels == 1:
        audio = audio.mean(axis=1, keepdims=True)
    elif audio.shape[1] == 1:
        audio = np.repeat(audio, channels, axis=1)
    elif audio.shape[1] != channels:
        raise ValueError(f"Cannot adapt {audio.shape[1]} channels to {channels}: {path}")
    return audio


def placement(metadata: dict[str, Any], clean: dict[str, Any], coefficient: float, *, task: str) -> tuple[float, float]:
    first = next(s for s in metadata["segments"] if s["index"] == 1)
    first_user_end = float(first["timestamp"][1])
    anchor = first_user_end
    raw_offset = DEFAULT_OFFSET_SECONDS
    segments = clean.get("segments", [])
    if segments:
        clean_start = float(segments[0]["timestamp"][0])
        duration = float(segments[-1]["timestamp"][1]) - clean_start
        if duration < 0:
            raise ValueError("Clean output has a negative speech span")
        anchor = max(first_user_end, clean_start)
        raw_offset = coefficient * duration
    lower, upper = TASK_OFFSET_BOUNDS[task]
    offset = min(max(raw_offset, lower), upper)
    return anchor + offset, offset


def process_sample(sample: Path, coefficient: float, tail: float, overwrite: bool, *, task: str) -> dict[str, Any]:
    output = sample / "dynamic_input.wav"
    metadata_output = sample / "metadata.json"
    if not overwrite and output.exists():
        raise FileExistsError(f"Dynamic artifacts already exist in {sample}; use --overwrite to replace them")
    metadata = copy.deepcopy(read_json(sample / "metadata.json"))
    clean = read_json(sample / "clean_output_metadata.json")
    insertion, offset = placement(metadata, clean, coefficient, task=task)
    info = sf.info(sample / "clean_input.wav")
    base = load_audio(sample / "clean_input.wav", info.samplerate, info.channels)
    interruption = load_audio(sample / "interrupt.wav", info.samplerate, info.channels)
    start = round(insertion * info.samplerate)
    end = start + len(interruption)
    if start < 0 or not len(interruption):
        raise ValueError(f"Invalid insertion or empty interrupt audio: {sample}")
    audio = np.zeros((end + round(tail * info.samplerate), info.channels), dtype=np.float32)
    audio[: min(len(base), end)] = base[:end]
    audio[start:end] = interruption
    sf.write(output, audio, info.samplerate, subtype=info.subtype)
    segment = next(s for s in metadata["segments"] if s["index"] == 2)
    segment["timestamp"] = [round(start / info.samplerate, 3), round(end / info.samplerate, 3)]
    metadata["segment_gap"] = [
        round(max(0.0, b["timestamp"][0] - a["timestamp"][1]), 3)
        for a, b in zip(metadata["segments"], metadata["segments"][1:])
    ]
    write_json(metadata_output, metadata)
    return {
        "sample_id": sample.name,
        "coefficient": coefficient,
        "offset_seconds": offset,
        "interruption_timestamp": segment["timestamp"],
        "tail_seconds": tail,
        "clean_speech_detected": bool(clean.get("segments")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", type=Path)
    parser.add_argument("--task", choices=TASK_OFFSET_BOUNDS, required=True, help="Use 2–20 s for count or 8–60 s for step")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tail-seconds", type=float, help="Default: count 5 seconds; step 10 seconds")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    tail = args.tail_seconds if args.tail_seconds is not None else (10.0 if args.task == "step" else 5.0)
    if not math.isfinite(tail) or tail < 0:
        parser.error("--tail-seconds must be finite and nonnegative")
    samples = sample_directories(args.root_dir)
    required = ("metadata.json", "clean_input.wav", "interrupt.wav", "clean_output_metadata.json")
    for sample in samples:
        for name in required:
            if not (sample / name).is_file():
                raise FileNotFoundError(sample / name)
        if not args.overwrite and (sample / "dynamic_input.wav").exists():
            raise FileExistsError(f"Existing dynamic artifacts in {sample}; use --overwrite")
    rng = random.Random(args.seed)
    for sample in samples:
        process_sample(sample, rng.uniform(0.4, 0.6), tail, args.overwrite, task=args.task)
    print(f"Created dynamic inputs for {len(samples)} cases")


if __name__ == "__main__":
    main()
