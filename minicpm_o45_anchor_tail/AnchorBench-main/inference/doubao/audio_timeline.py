from __future__ import annotations

import math
import sys
import wave
from array import array
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PcmWav:
    pcm: bytes
    sample_rate: int
    channels: int
    sample_width: int
    frame_count: int

    @property
    def duration_ms(self) -> float:
        return self.frame_count / self.sample_rate * 1000.0


@dataclass
class ReceivedAudioChunk:
    received_ns: int
    pcm: bytes
    response_id: str | None = None


@dataclass
class PlaybackClear:
    received_ns: int
    response_id: str | None = None
    reason: str = "interruption"


@dataclass
class AlignmentResult:
    pcm: bytes
    first_chunk_ms: float | None
    inserted_silence_samples: int
    max_inserted_gap_ms: float
    dropped_audio_samples: int = 0
    clear_count: int = 0


def read_pcm16_mono_wav(path: str | Path, expected_sample_rate: int = 16000) -> PcmWav:
    """Read PCM from a WAV container without assuming a 44-byte header."""
    wav_path = Path(path)
    try:
        with wave.open(str(wav_path), "rb") as reader:
            channels = reader.getnchannels()
            sample_width = reader.getsampwidth()
            sample_rate = reader.getframerate()
            frame_count = reader.getnframes()
            compression = reader.getcomptype()
            pcm = reader.readframes(frame_count)
    except (wave.Error, OSError) as error:
        raise ValueError(f"failed to read WAV {wav_path}: {error}")

    if compression != "NONE":
        raise ValueError(f"input WAV must be uncompressed PCM, got {compression}")
    if channels != 1:
        raise ValueError(f"input WAV must be mono, got {channels} channels")
    if sample_width != 2:
        raise ValueError(f"input WAV must be 16-bit PCM, got {sample_width} bytes/sample")
    if sample_rate != expected_sample_rate:
        raise ValueError(f"input WAV must be {expected_sample_rate} Hz, got {sample_rate} Hz")
    if len(pcm) != frame_count * channels * sample_width:
        raise ValueError("WAV data length does not match its frame count")
    if frame_count == 0:
        raise ValueError("input WAV contains no audio frames")

    return PcmWav(
        pcm=pcm,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        frame_count=frame_count,
    )


def write_pcm16_mono_wav(path: str | Path, pcm: bytes, sample_rate: int) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(pcm) % 2:
        raise ValueError("PCM16 output contains an odd number of bytes")
    with wave.open(str(output_path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm)


def build_aligned_audio(
    chunks: Iterable[ReceivedAudioChunk],
    input_start_ns: int,
    sample_rate: int,
    gap_tolerance_ms: float = 30.0,
) -> AlignmentResult:
    ordered = list(chunks)
    if not ordered:
        return AlignmentResult(b"", None, 0, 0.0)

    tolerance_samples = round(gap_tolerance_ms * sample_rate / 1000.0)
    placements: list[tuple[int, bytes]] = []
    next_offset = 0
    inserted_silence_samples = 0
    max_inserted_gap_samples = 0
    first_chunk_ms: float | None = None

    for chunk in ordered:
        if len(chunk.pcm) % 2:
            raise ValueError("received PCM16 chunk contains an odd number of bytes")
        delta_ns = chunk.received_ns - input_start_ns
        wall_offset = max(0, round(delta_ns / 1_000_000_000.0 * sample_rate))
        if first_chunk_ms is None:
            first_chunk_ms = delta_ns / 1_000_000.0

        if not placements:
            offset = wall_offset
            inserted_silence_samples += offset
            max_inserted_gap_samples = max(max_inserted_gap_samples, offset)
        else:
            forward_gap = wall_offset - next_offset
            if forward_gap > tolerance_samples:
                offset = wall_offset
                inserted_silence_samples += forward_gap
                max_inserted_gap_samples = max(max_inserted_gap_samples, forward_gap)
            else:
                # Small callback jitter and late/batched callbacks are kept
                # contiguous instead of creating artificial tiny gaps.
                offset = next_offset

        placements.append((offset, chunk.pcm))
        next_offset = offset + len(chunk.pcm) // 2

    aligned = bytearray(next_offset * 2)
    for offset, pcm in placements:
        start = offset * 2
        aligned[start : start + len(pcm)] = pcm

    return AlignmentResult(
        pcm=bytes(aligned),
        first_chunk_ms=first_chunk_ms,
        inserted_silence_samples=inserted_silence_samples,
        max_inserted_gap_ms=max_inserted_gap_samples / sample_rate * 1000.0,
    )


def build_playback_audio(
    chunks: Iterable[ReceivedAudioChunk],
    clears: Iterable[PlaybackClear],
    input_start_ns: int,
    sample_rate: int,
    gap_tolerance_ms: float = 30.0,
) -> AlignmentResult:
    """Reconstruct FIFO playback and remove queued audio at interruptions.

    Realtime servers may deliver PCM faster than a speaker can play it. A clear
    therefore truncates scheduled-but-unplayed samples at its wall-clock time
    and rejects later chunks from the interrupted response.
    """
    tolerance_samples = round(gap_tolerance_ms * sample_rate / 1000.0)
    events = []
    for chunk in chunks:
        events.append((chunk.received_ns, 1, "chunk", chunk))
    for clear in clears:
        # A clear wins over a chunk carrying the same timestamp.
        events.append((clear.received_ns, 0, "clear", clear))
    events.sort(key=lambda item: (item[0], item[1]))
    if not events:
        return AlignmentResult(b"", None, 0, 0.0)

    placements = []  # type: List[Tuple[int, bytes, Optional[str]]]
    cursor = 0
    inserted_silence_samples = 0
    max_inserted_gap_samples = 0
    dropped_audio_samples = 0
    clear_count = 0
    first_chunk_ms: float | None = None
    interrupted_response_ids = set()  # type: ignore[var-annotated]

    for timestamp_ns, _, event_kind, payload in events:
        wall_offset = max(
            0,
            round((timestamp_ns - input_start_ns) / 1_000_000_000.0 * sample_rate),
        )
        if event_kind == "clear":
            clear = payload
            clear_count += 1
            if clear.response_id:
                interrupted_response_ids.add(clear.response_id)
            retained = []  # type: List[Tuple[int, bytes, Optional[str]]]
            for offset, pcm, response_id in placements:
                sample_count = len(pcm) // 2
                end = offset + sample_count
                if offset >= wall_offset:
                    dropped_audio_samples += sample_count
                    continue
                if end > wall_offset:
                    keep_samples = wall_offset - offset
                    dropped_audio_samples += sample_count - keep_samples
                    pcm = pcm[: keep_samples * 2]
                retained.append((offset, pcm, response_id))
            placements = retained
            cursor = wall_offset
            continue

        chunk = payload
        if len(chunk.pcm) % 2:
            raise ValueError("received PCM16 chunk contains an odd number of bytes")
        sample_count = len(chunk.pcm) // 2
        if chunk.response_id and chunk.response_id in interrupted_response_ids:
            dropped_audio_samples += sample_count
            continue
        if first_chunk_ms is None:
            first_chunk_ms = (timestamp_ns - input_start_ns) / 1_000_000.0

        if not placements:
            offset = wall_offset
            inserted_silence_samples += offset
            max_inserted_gap_samples = max(max_inserted_gap_samples, offset)
        else:
            forward_gap = wall_offset - cursor
            if forward_gap > tolerance_samples:
                offset = wall_offset
                inserted_silence_samples += forward_gap
                max_inserted_gap_samples = max(max_inserted_gap_samples, forward_gap)
            else:
                offset = cursor
        placements.append((offset, chunk.pcm, chunk.response_id))
        cursor = offset + sample_count

    output_samples = max(
        (offset + len(pcm) // 2 for offset, pcm, _ in placements),
        default=0,
    )
    aligned = bytearray(output_samples * 2)
    for offset, pcm, _ in placements:
        start = offset * 2
        aligned[start : start + len(pcm)] = pcm

    return AlignmentResult(
        pcm=bytes(aligned),
        first_chunk_ms=first_chunk_ms,
        inserted_silence_samples=inserted_silence_samples,
        max_inserted_gap_ms=max_inserted_gap_samples / sample_rate * 1000.0,
        dropped_audio_samples=dropped_audio_samples,
        clear_count=clear_count,
    )


def find_voiced_bounds_ms(
    pcm: bytes,
    sample_rate: int,
    threshold_dbfs: float = -50.0,
    frame_ms: float = 10.0,
) -> tuple[float | None, float | None]:
    if not pcm:
        return None, None
    samples = array("h")
    samples.frombytes(pcm)
    if sys.byteorder != "little":
        samples.byteswap()

    frame_size = max(1, round(frame_ms * sample_rate / 1000.0))
    first_sample: int | None = None
    last_sample: int | None = None
    for offset in range(0, len(samples), frame_size):
        frame = samples[offset : offset + frame_size]
        if not frame:
            continue
        mean_square = sum(value * value for value in frame) / float(len(frame))
        if mean_square <= 0:
            continue
        rms = mean_square**0.5
        dbfs = 20.0 * math.log10(rms / 32768.0)
        if dbfs > threshold_dbfs:
            if first_sample is None:
                first_sample = offset
            last_sample = min(offset + frame_size, len(samples))

    first_ms = None if first_sample is None else first_sample / sample_rate * 1000.0
    last_ms = None if last_sample is None else last_sample / sample_rate * 1000.0
    return first_ms, last_ms
