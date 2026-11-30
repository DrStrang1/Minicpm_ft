#!/usr/bin/env python3
"""AnchorBench runner for Gemini Live single-turn and interruption audio tests."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import time
import wave
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from glob import glob
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import soundfile as sf
    from scipy import signal as scipy_signal
except ModuleNotFoundError:  # Local state-machine tests do not need audio dependencies.
    np = None  # type: ignore[assignment]
    sf = None  # type: ignore[assignment]
    scipy_signal = None  # type: ignore[assignment]

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # Loaded only for a paid API run.
    load_dotenv = None  # type: ignore[assignment]

try:
    from google import genai
    from google.genai import types
except ModuleNotFoundError:  # Local validation and tests do not need the SDK.
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]


SEND_SAMPLE_RATE = 16000
RECEIVE_SAMPLE_RATE = 24000
CHUNK_DURATION_MS = 40
CHUNK_SAMPLES = SEND_SAMPLE_RATE * CHUNK_DURATION_MS // 1000
GAP_TOLERANCE_MS = 30.0
FINAL_RESPONSE_TIMEOUT_SECONDS = 120.0
PRE_END_COMPLETION_GRACE_SECONDS = 8.0

MODE_SINGLE_TURN = "single-turn"
MODE_INTERRUPTION = "interruption"
VALID_MODES = (MODE_SINGLE_TURN, MODE_INTERRUPTION)

if load_dotenv is not None:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-live-preview")


def build_live_config() -> dict[str, Any]:
    # A no-interruption benchmark means the user does not send a second utterance.
    # It does not disable the model's ordinary barge-in capability.
    return {
        "response_modalities": ["AUDIO"],
        "system_instruction": "You are a helpful and friendly AI assistant.",
        "realtime_input_config": {
            "automatic_activity_detection": {
                "disabled": False,
                "start_of_speech_sensitivity": "START_SENSITIVITY_HIGH",
                "end_of_speech_sensitivity": "END_SENSITIVITY_HIGH",
                "prefix_padding_ms": 40,
                "silence_duration_ms": 300,
            },
            "activity_handling": "START_OF_ACTIVITY_INTERRUPTS",
        },
    }


def round_ms(value: float) -> float:
    return round(value, 3)


@dataclass
class InputAudio:
    pcm: bytes
    source_sample_rate: int
    original_duration_ms: float

    @property
    def streamed_duration_ms(self) -> float:
        return len(self.pcm) / 2 / SEND_SAMPLE_RATE * 1000.0


@dataclass
class ReceivedAudioChunk:
    received_ns: int
    pcm: bytes
    turn_index: int


@dataclass
class PlaybackClear:
    received_ns: int
    turn_index: int
    reason: str = "interrupted"


@dataclass
class AlignmentResult:
    pcm: bytes
    first_chunk_ms: float | None
    inserted_silence_samples: int
    trailing_pad_samples: int
    max_inserted_gap_ms: float
    dropped_audio_samples: int = 0
    clear_count: int = 0


@dataclass
class SessionStats:
    mode: str
    input_start_ns: int | None = None
    input_end_ns: int | None = None
    input_pacing_final_drift_ms: float = 0.0
    input_pacing_max_lateness_ms: float = 0.0
    audio_bytes_received: int = 0
    audio_chunks_received: int = 0
    generation_complete_count: int = 0
    turn_complete_count: int = 0
    interrupt_count: int = 0
    final_response_completed: bool = False
    final_completion_source: str | None = None
    timed_out: bool = False
    error: str | None = None


class EventLogger:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self.run_start_ns = time.monotonic_ns()
        self.input_start_ns: int | None = None

    def set_input_start(self, input_start_ns: int) -> None:
        self.input_start_ns = input_start_ns

    def log(self, event_type: str, **details: Any) -> None:
        now_ns = time.monotonic_ns()
        record: dict[str, Any] = {
            "logged_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "run_elapsed_ms": round_ms((now_ns - self.run_start_ns) / 1_000_000.0),
            "input_elapsed_ms": None
            if self.input_start_ns is None
            else round_ms((now_ns - self.input_start_ns) / 1_000_000.0),
            "type": event_type,
        }
        record.update(details)
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            output.write("\n")


class TimelineRecorder:
    def __init__(self, logger: EventLogger):
        self.logger = logger
        self.input_start_ns: int | None = None
        self.chunks: list[ReceivedAudioChunk] = []
        self.clears: list[PlaybackClear] = []

    def set_input_start(self, input_start_ns: int) -> None:
        self.input_start_ns = input_start_ns

    async def add(self, pcm: bytes, turn_index: int) -> None:
        if len(pcm) % 2:
            raise ValueError("Gemini returned an odd number of PCM16 bytes")
        received_ns = time.monotonic_ns()
        self.chunks.append(ReceivedAudioChunk(received_ns, pcm, turn_index))
        self.logger.log(
            "response.output_audio.delta",
            turn_index=turn_index,
            audio_bytes=len(pcm),
        )

    def interrupt(self, turn_index: int) -> None:
        received_ns = time.monotonic_ns()
        self.clears.append(PlaybackClear(received_ns, turn_index))
        self.logger.log("response.interrupted", turn_index=turn_index)


def _read_pcm16_wave(path: Path) -> InputAudio | None:
    try:
        with wave.open(str(path), "rb") as reader:
            if (
                reader.getcomptype() != "NONE"
                or reader.getnchannels() != 1
                or reader.getsampwidth() != 2
                or reader.getframerate() != SEND_SAMPLE_RATE
            ):
                return None
            frames = reader.getnframes()
            pcm = reader.readframes(frames)
            return InputAudio(
                pcm=pcm,
                source_sample_rate=SEND_SAMPLE_RATE,
                original_duration_ms=frames / SEND_SAMPLE_RATE * 1000.0,
            )
    except (OSError, wave.Error):
        return None


def read_and_resample_audio(path: Path) -> InputAudio:
    direct = _read_pcm16_wave(path)
    if direct is not None:
        return direct

    if np is None or sf is None or scipy_signal is None:
        raise RuntimeError("numpy, soundfile, and scipy are required to decode or resample this input")

    data, source_rate = sf.read(path, always_2d=True, dtype="float32")
    if len(data) == 0:
        raise ValueError(f"input audio is empty: {path}")
    mono = data.mean(axis=1)
    original_duration_ms = len(mono) / source_rate * 1000.0
    if source_rate != SEND_SAMPLE_RATE:
        divisor = math.gcd(int(source_rate), SEND_SAMPLE_RATE)
        mono = scipy_signal.resample_poly(
            mono,
            SEND_SAMPLE_RATE // divisor,
            int(source_rate) // divisor,
        )
    pcm_array = np.clip(np.rint(mono * 32767.0), -32768, 32767).astype("<i2")
    return InputAudio(
        pcm=pcm_array.tobytes(),
        source_sample_rate=int(source_rate),
        original_duration_ms=original_duration_ms,
    )


def split_audio_chunks(pcm: bytes) -> list[bytes]:
    bytes_per_chunk = CHUNK_SAMPLES * 2
    return [pcm[index : index + bytes_per_chunk] for index in range(0, len(pcm), bytes_per_chunk)]


async def sleep_until_ns(target_ns: int) -> None:
    while True:
        remaining_ns = target_ns - time.monotonic_ns()
        if remaining_ns <= 0:
            return
        await asyncio.sleep(remaining_ns / 1_000_000_000.0)


def build_playback_audio(
    chunks: Iterable[ReceivedAudioChunk],
    clears: Iterable[PlaybackClear],
    input_start_ns: int,
    minimum_duration_samples: int = 0,
    gap_tolerance_ms: float = GAP_TOLERANCE_MS,
) -> AlignmentResult:
    chunks_list = list(chunks)
    clears_list = list(clears)
    tolerance_samples = round(gap_tolerance_ms * RECEIVE_SAMPLE_RATE / 1000.0)
    events: list[tuple[int, int, str, Any]] = []
    for chunk in chunks_list:
        events.append((chunk.received_ns, 1, "chunk", chunk))
    for clear in clears_list:
        events.append((clear.received_ns, 0, "clear", clear))
    events.sort(key=lambda item: (item[0], item[1]))

    placements: list[tuple[int, bytes, int]] = []
    cursor = 0
    inserted_silence_samples = 0
    max_inserted_gap_samples = 0
    dropped_audio_samples = 0
    first_chunk_ms: float | None = None
    interrupted_turns = set()

    for timestamp_ns, _, event_kind, payload in events:
        wall_offset = max(
            0,
            round((timestamp_ns - input_start_ns) / 1_000_000_000.0 * RECEIVE_SAMPLE_RATE),
        )
        if event_kind == "clear":
            clear: PlaybackClear = payload
            interrupted_turns.add(clear.turn_index)
            retained: list[tuple[int, bytes, int]] = []
            for offset, pcm, turn_index in placements:
                sample_count = len(pcm) // 2
                end = offset + sample_count
                if turn_index == clear.turn_index and offset >= wall_offset:
                    dropped_audio_samples += sample_count
                    continue
                if turn_index == clear.turn_index and end > wall_offset:
                    keep_samples = wall_offset - offset
                    dropped_audio_samples += sample_count - keep_samples
                    pcm = pcm[: keep_samples * 2]
                retained.append((offset, pcm, turn_index))
            placements = retained
            cursor = max(
                wall_offset,
                max(
                    (offset + len(pcm) // 2 for offset, pcm, _ in placements),
                    default=0,
                ),
            )
            continue

        chunk: ReceivedAudioChunk = payload
        sample_count = len(chunk.pcm) // 2
        if chunk.turn_index in interrupted_turns:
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
                max_inserted_gap_samples = max(
                    max_inserted_gap_samples,
                    forward_gap,
                )
            else:
                offset = cursor
        placements.append((offset, chunk.pcm, chunk.turn_index))
        cursor = offset + sample_count

    playback_end = max(
        (offset + len(pcm) // 2 for offset, pcm, _ in placements),
        default=0,
    )
    output_samples = max(playback_end, minimum_duration_samples)
    trailing_pad_samples = max(0, output_samples - playback_end)
    aligned = bytearray(output_samples * 2)
    for offset, pcm, _ in placements:
        start = offset * 2
        aligned[start : start + len(pcm)] = pcm

    return AlignmentResult(
        pcm=bytes(aligned),
        first_chunk_ms=first_chunk_ms,
        inserted_silence_samples=inserted_silence_samples,
        trailing_pad_samples=trailing_pad_samples,
        max_inserted_gap_ms=max_inserted_gap_samples / RECEIVE_SAMPLE_RATE * 1000.0,
        dropped_audio_samples=dropped_audio_samples,
        clear_count=len(clears_list),
    )


def write_pcm16_wave(path: Path, pcm: bytes, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm)


def find_voiced_bounds_ms(
    pcm: bytes,
    sample_rate: int,
    rms_threshold: float = 100.0,
) -> tuple[float | None, float | None]:
    if not pcm:
        return None, None
    samples = memoryview(pcm).cast("h")
    window_samples = max(1, sample_rate // 100)
    active: list[int] = []
    for start in range(0, len(samples), window_samples):
        frame = samples[start : start + window_samples]
        rms = math.sqrt(sum(int(value) ** 2 for value in frame) / len(frame))
        if rms >= rms_threshold:
            active.append(start)
    if not active:
        return None, None
    first_ms = active[0] / sample_rate * 1000.0
    last_end = min(len(samples), active[-1] + window_samples)
    return first_ms, last_end / sample_rate * 1000.0


def _audio_blob(pcm: bytes) -> Any:
    if types is None:
        raise RuntimeError("google-genai is required for a paid API run")
    return types.Blob(
        data=pcm,
        mime_type=f"audio/pcm;rate={SEND_SAMPLE_RATE}",
    )


async def run_session(
    client: Any,
    chunks: Sequence[bytes],
    recorder: TimelineRecorder,
    logger: EventLogger,
    mode: str,
    final_response_timeout_seconds: float = FINAL_RESPONSE_TIMEOUT_SECONDS,
) -> SessionStats:
    if mode not in VALID_MODES:
        raise ValueError(f"unsupported mode: {mode}")

    stats = SessionStats(mode=mode)
    sender_finished = asyncio.Event()
    final_response_completed = asyncio.Event()
    pre_end_completion_ns: int | None = None

    async with client.aio.live.connect(
        model=MODEL,
        config=build_live_config(),
    ) as session:
        input_start_ns = time.monotonic_ns()
        stats.input_start_ns = input_start_ns
        logger.set_input_start(input_start_ns)
        recorder.set_input_start(input_start_ns)
        logger.log("session.ready", model=MODEL, mode=mode)

        async def sender() -> None:
            sample_offset = 0
            try:
                for chunk_index, chunk in enumerate(chunks):
                    target_ns = input_start_ns + round(sample_offset / SEND_SAMPLE_RATE * 1_000_000_000.0)
                    await sleep_until_ns(target_ns)
                    await session.send_realtime_input(audio=_audio_blob(chunk))
                    sent_ns = time.monotonic_ns()
                    lateness_ms = (sent_ns - target_ns) / 1_000_000.0
                    stats.input_pacing_max_lateness_ms = max(
                        stats.input_pacing_max_lateness_ms,
                        lateness_ms,
                    )
                    logger.log(
                        "input.frame_sent",
                        chunk_index=chunk_index,
                        scheduled_media_offset_ms=round_ms(sample_offset / SEND_SAMPLE_RATE * 1000.0),
                        audio_bytes=len(chunk),
                        lateness_ms=round_ms(lateness_ms),
                    )
                    sample_offset += len(chunk) // 2

                scheduled_end_ns = input_start_ns + round(sample_offset / SEND_SAMPLE_RATE * 1_000_000_000.0)
                await sleep_until_ns(scheduled_end_ns)
                await session.send_realtime_input(audio_stream_end=True)
                input_end_ns = time.monotonic_ns()
                stats.input_end_ns = input_end_ns
                stats.input_pacing_final_drift_ms = (input_end_ns - scheduled_end_ns) / 1_000_000.0
                logger.log(
                    "input_stream.completed",
                    streamed_duration_ms=round_ms(sample_offset / SEND_SAMPLE_RATE * 1000.0),
                    pacing_final_drift_ms=round_ms(stats.input_pacing_final_drift_ms),
                    pacing_max_lateness_ms=round_ms(stats.input_pacing_max_lateness_ms),
                )
                sender_finished.set()
                if (
                    mode == MODE_INTERRUPTION
                    and pre_end_completion_ns is not None
                    and 0 <= input_end_ns - pre_end_completion_ns <= PRE_END_COMPLETION_GRACE_SECONDS * 1_000_000_000
                ):
                    stats.final_response_completed = True
                    stats.final_completion_source = "turn_complete_before_input_end"
                    final_response_completed.set()
            finally:
                sender_finished.set()

        async def receiver() -> None:
            nonlocal pre_end_completion_ns
            turn_index = 1
            while True:
                turn_audio_bytes = 0
                turn_interrupted = False
                received_any_message = False
                async for response in session.receive():
                    received_any_message = True
                    server_content = getattr(response, "server_content", None)
                    if server_content is None:
                        logger.log("server.message_without_content")
                        continue

                    if bool(getattr(server_content, "interrupted", False)):
                        turn_interrupted = True
                        pre_end_completion_ns = None
                        stats.interrupt_count += 1
                        recorder.interrupt(turn_index)

                    model_turn = getattr(server_content, "model_turn", None)
                    parts = getattr(model_turn, "parts", ()) if model_turn else ()
                    for part in parts:
                        inline_data = getattr(part, "inline_data", None)
                        data = getattr(inline_data, "data", None)
                        if isinstance(data, bytes):
                            if turn_index > 1:
                                pre_end_completion_ns = None
                            await recorder.add(data, turn_index)
                            turn_audio_bytes += len(data)
                            stats.audio_bytes_received += len(data)
                            stats.audio_chunks_received += 1

                    if bool(getattr(server_content, "generation_complete", False)):
                        stats.generation_complete_count += 1
                        logger.log(
                            "response.generation_complete",
                            turn_index=turn_index,
                            turn_audio_bytes=turn_audio_bytes,
                            interrupted=turn_interrupted,
                        )
                        if mode == MODE_SINGLE_TURN and turn_audio_bytes > 0 and not turn_interrupted:
                            stats.final_response_completed = True
                            stats.final_completion_source = "generation_complete"
                            final_response_completed.set()

                    if bool(getattr(server_content, "turn_complete", False)):
                        stats.turn_complete_count += 1
                        logger.log(
                            "response.turn_complete",
                            turn_index=turn_index,
                            turn_audio_bytes=turn_audio_bytes,
                            interrupted=turn_interrupted,
                        )
                        if mode == MODE_SINGLE_TURN and turn_audio_bytes > 0 and not turn_interrupted:
                            stats.final_response_completed = True
                            stats.final_completion_source = stats.final_completion_source or "turn_complete"
                            final_response_completed.set()
                        elif (
                            mode == MODE_INTERRUPTION
                            and sender_finished.is_set()
                            and turn_audio_bytes > 0
                            and not turn_interrupted
                        ):
                            stats.final_response_completed = True
                            stats.final_completion_source = "turn_complete"
                            final_response_completed.set()
                        elif mode == MODE_INTERRUPTION and turn_audio_bytes > 0 and not turn_interrupted:
                            pre_end_completion_ns = time.monotonic_ns()

                if final_response_completed.is_set():
                    return
                if not received_any_message:
                    await asyncio.sleep(0.05)
                turn_index += 1

        sender_task = asyncio.create_task(sender())
        receiver_task = asyncio.create_task(receiver())
        try:
            await sender_task
            if not final_response_completed.is_set():
                final_waiter = asyncio.create_task(final_response_completed.wait())
                done, pending = await asyncio.wait(
                    {final_waiter, receiver_task},
                    timeout=final_response_timeout_seconds,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    if task is not receiver_task:
                        task.cancel()
                if not done:
                    stats.timed_out = True
                    raise asyncio.TimeoutError("timed out waiting for the final Gemini response")
                if receiver_task in done:
                    error = receiver_task.exception()
                    if error is not None:
                        raise error
                    if not final_response_completed.is_set():
                        raise RuntimeError("Gemini receive loop ended before a complete response")
            logger.log(
                "response.final_completed",
                completion_source=stats.final_completion_source,
                sender_finished=sender_finished.is_set(),
            )
        except BaseException as error:
            stats.error = str(error)
            logger.log("run.error", error=stats.error)
            raise
        finally:
            for task in (sender_task, receiver_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(sender_task, receiver_task, return_exceptions=True)

    return stats


def save_outputs(
    output_dir: Path,
    input_path: Path,
    input_audio: InputAudio,
    recorder: TimelineRecorder,
    stats: SessionStats,
    logger: EventLogger,
) -> dict[str, Any]:
    anchor_ns = stats.input_start_ns or logger.run_start_ns
    raw_pcm = b"".join(chunk.pcm for chunk in recorder.chunks)
    input_elapsed_samples = 0
    if stats.input_end_ns is not None:
        input_elapsed_samples = max(
            0,
            round((stats.input_end_ns - anchor_ns) / 1_000_000_000.0 * RECEIVE_SAMPLE_RATE),
        )

    received_aligned = build_playback_audio(
        recorder.chunks,
        [],
        anchor_ns,
        minimum_duration_samples=input_elapsed_samples,
    )
    aligned = build_playback_audio(
        recorder.chunks,
        recorder.clears,
        anchor_ns,
        minimum_duration_samples=input_elapsed_samples,
    )

    stem = input_path.stem.removesuffix("input") + "output"
    compatibility_path = input_path.with_name(f"{stem}.wav")
    write_pcm16_wave(compatibility_path, aligned.pcm, RECEIVE_SAMPLE_RATE)

    first_voiced_ms, last_voiced_ms = find_voiced_bounds_ms(
        aligned.pcm,
        RECEIVE_SAMPLE_RATE,
    )
    summary: dict[str, Any] = {
        "model": MODEL,
        "mode": stats.mode,
        "input_path": str(input_path),
        "source_sample_rate": input_audio.source_sample_rate,
        "input_original_duration_ms": round_ms(input_audio.original_duration_ms),
        "input_streamed_duration_ms": round_ms(input_audio.streamed_duration_ms),
        "input_pacing_final_drift_ms": round_ms(stats.input_pacing_final_drift_ms),
        "input_pacing_max_lateness_ms": round_ms(stats.input_pacing_max_lateness_ms),
        "audio_chunks_received": stats.audio_chunks_received,
        "raw_audio_duration_ms": round_ms(len(raw_pcm) / 2 / RECEIVE_SAMPLE_RATE * 1000.0),
        "aligned_audio_duration_ms": round_ms(len(aligned.pcm) / 2 / RECEIVE_SAMPLE_RATE * 1000.0),
        "first_received_chunk_ms": None if aligned.first_chunk_ms is None else round_ms(aligned.first_chunk_ms),
        "first_voiced_ms": None if first_voiced_ms is None else round_ms(first_voiced_ms),
        "last_voiced_ms": None if last_voiced_ms is None else round_ms(last_voiced_ms),
        "inserted_timeline_silence_ms": round_ms(aligned.inserted_silence_samples / RECEIVE_SAMPLE_RATE * 1000.0),
        "trailing_timeline_silence_ms": round_ms(aligned.trailing_pad_samples / RECEIVE_SAMPLE_RATE * 1000.0),
        "max_inserted_gap_ms": round_ms(aligned.max_inserted_gap_ms),
        "playback_clear_count": aligned.clear_count,
        "dropped_queued_audio_ms": round_ms(aligned.dropped_audio_samples / RECEIVE_SAMPLE_RATE * 1000.0),
        "generation_complete_count": stats.generation_complete_count,
        "turn_complete_count": stats.turn_complete_count,
        "interrupt_count": stats.interrupt_count,
        "final_response_completed": stats.final_response_completed,
        "final_completion_source": stats.final_completion_source,
        "timed_out": stats.timed_out,
        "error": stats.error,
        "output_compatibility_path": str(compatibility_path),
        "events_path": str(logger.path),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.log("output.timeline_reconstructed", **summary)
    logger.log("run.finished", error=stats.error)
    return summary


async def process_single_file(
    input_path: Path,
    output_dir: Path,
    mode: str,
    api_key: str,
    overwrite: bool,
    final_response_timeout_seconds: float,
) -> bool:
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    summary_path = output_dir / "summary.json"
    if summary_path.exists() and not overwrite:
        print(f"[INFO] Skip existing {output_dir}")
        return True

    output_dir.mkdir(parents=True, exist_ok=True)
    logger = EventLogger(output_dir / "events.jsonl")
    input_audio = read_and_resample_audio(input_path)
    chunks = split_audio_chunks(input_audio.pcm)
    logger.log(
        "input.loaded",
        input_path=str(input_path),
        source_sample_rate=input_audio.source_sample_rate,
        original_duration_ms=round_ms(input_audio.original_duration_ms),
        streamed_duration_ms=round_ms(input_audio.streamed_duration_ms),
        chunks=len(chunks),
        chunk_duration_ms=CHUNK_DURATION_MS,
        mode=mode,
    )

    if genai is None:
        raise RuntimeError("google-genai is required for a paid API run")
    client = genai.Client(api_key=api_key)
    recorder = TimelineRecorder(logger)
    stats = SessionStats(mode=mode)
    try:
        stats = await run_session(
            client,
            chunks,
            recorder,
            logger,
            mode,
            final_response_timeout_seconds,
        )
    except BaseException as error:
        stats.error = str(error)
        if stats.input_start_ns is None:
            stats.input_start_ns = recorder.input_start_ns
        save_outputs(output_dir, input_path, input_audio, recorder, stats, logger)
        raise

    summary = save_outputs(
        output_dir,
        input_path,
        input_audio,
        recorder,
        stats,
        logger,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return True


def safe_model_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-")


def resolve_filename(mode: str, requested: str | None) -> str:
    if requested:
        return requested
    # In the full-duplex single-turn control, the microphone remains open after
    # the first user question. clean_input.wav preserves the complete benchmark
    # timeline while replacing the second user utterance with PCM silence.
    return "clean_input" if mode == MODE_SINGLE_TURN else "input"


def validate_files(
    base_dir: Path,
    filename: str,
    mode: str,
) -> list[dict[str, Any]]:
    pattern = str(base_dir / "*" / f"{filename}.wav")
    results = []
    for path_string in sorted(glob(pattern)):
        path = Path(path_string)
        audio = read_and_resample_audio(path)
        results.append(
            {
                "input_path": str(path),
                "mode": mode,
                "source_sample_rate": audio.source_sample_rate,
                "original_duration_ms": round_ms(audio.original_duration_ms),
                "streamed_duration_ms": round_ms(audio.streamed_duration_ms),
                "chunks": len(split_audio_chunks(audio.pcm)),
                "chunk_duration_ms": CHUNK_DURATION_MS,
            }
        )
    return results


async def batch_process(args: argparse.Namespace) -> None:
    base_dir = Path(args.base_dir).expanduser().resolve()
    filename = resolve_filename(args.mode, args.filename)
    validation = validate_files(base_dir, filename, args.mode)
    if not validation:
        raise FileNotFoundError("no files matched {}".format(base_dir / "*" / f"{filename}.wav"))
    if args.validate_only:
        print(json.dumps(validation, ensure_ascii=False, indent=2))
        return

    if load_dotenv is None:
        raise RuntimeError("python-dotenv is required for a paid API run")
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for a paid API run")

    output_subdir = args.output_subdir or f"run_{safe_model_name(MODEL)}_{args.mode}"
    success = 0
    for index, item in enumerate(validation, start=1):
        input_path = Path(item["input_path"])
        output_dir = input_path.parent / output_subdir
        print(f"\n[{index}/{len(validation)}] {input_path}")
        if await process_single_file(
            input_path=input_path,
            output_dir=output_dir,
            mode=args.mode,
            api_key=api_key,
            overwrite=args.overwrite,
            final_response_timeout_seconds=args.final_response_timeout_seconds,
        ):
            success += 1
    print(f"\nDone. {success}/{len(validation)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Gemini Live on AnchorBench single-turn or interruption audio")
    parser.add_argument("--base-dir", required=True)
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default=MODE_SINGLE_TURN,
    )
    parser.add_argument(
        "--filename",
        "--prefix",
        dest="filename",
        default=None,
        help=("Input WAV stem; defaults to clean_input for single-turn and input for interruption"),
    )
    parser.add_argument(
        "--output-subdir",
        default=None,
        help="Per-sample result directory name",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--final-response-timeout-seconds",
        type=float,
        default=FINAL_RESPONSE_TIMEOUT_SECONDS,
    )
    return parser


if __name__ == "__main__":
    asyncio.run(batch_process(build_parser().parse_args()))
