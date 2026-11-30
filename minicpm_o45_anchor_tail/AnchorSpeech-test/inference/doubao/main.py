#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import time
from pathlib import Path
from typing import Any

from audio_timeline import (
    PlaybackClear,
    ReceivedAudioChunk,
    build_aligned_audio,
    build_playback_audio,
    find_voiced_bounds_ms,
    read_pcm16_mono_wav,
    write_pcm16_mono_wav,
)
from config import DEFAULT_PCM, PCM_S16LE, DemoConfig, load_config
from protocol import (
    TYPE_ERROR,
    TYPE_RESPONSE_CANCELED,
    TYPE_RESPONSE_DONE,
    TYPE_RESPONSE_OUTPUT_AUDIO_DELTA,
    TYPE_RESPONSE_OUTPUT_AUDIO_DONE,
    TYPE_RESPONSE_OUTPUT_AUDIO_STARTED,
    TYPE_TRANSCRIPTION_COMPLETED,
    TYPE_TRANSCRIPTION_FAILED,
    TYPE_TRANSCRIPTION_STARTED,
)

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
FRAME_DURATION_MS = 20
FRAME_BYTES = INPUT_SAMPLE_RATE * 2 * FRAME_DURATION_MS // 1000
DEFAULT_FINAL_RESPONSE_TIMEOUT_MS = 60000
DEFAULT_DRAIN_MS = 1000
DEFAULT_GAP_TOLERANCE_MS = 30.0
MODE_INTERRUPTION = "interruption"
MODE_SINGLE_TURN = "single-turn"
VALID_MODES = (MODE_INTERRUPTION, MODE_SINGLE_TURN)


def round_ms(value: float) -> float:
    return round(value, 3)


def extract_response_id(event: dict[str, Any]) -> str | None:
    value = event.get("response_id")
    if value:
        return str(value)
    response = event.get("response")
    if isinstance(response, dict) and response.get("id"):
        return str(response["id"])
    item = event.get("item")
    if isinstance(item, dict) and item.get("response_id"):
        return str(item["response_id"])
    return None


def extract_response_status(event: dict[str, Any]) -> Any:
    response = event.get("response")
    if isinstance(response, dict) and response.get("status") is not None:
        return response.get("status")
    if event.get("status") is not None:
        return event.get("status")
    return event.get("status_code")


def status_is_failure(status: Any) -> bool:
    if status is None:
        return False
    if isinstance(status, int):
        return status not in (0, 200)
    return str(status).lower() in {"failed", "error", "cancelled", "canceled", "incomplete"}


def load_interrupt_timestamps(metadata_path: Path | None) -> tuple[float | None, float | None]:
    if metadata_path is None or not metadata_path.exists():
        return None, None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"failed to read metadata {metadata_path}: {error}")
    segments = metadata.get("segments")
    segment = (
        next(
            (item for item in segments if isinstance(item, dict) and item.get("index") == 2),
            None,
        )
        if isinstance(segments, list)
        else None
    )
    if segment is None:
        raise ValueError("metadata.segments must contain a segment with index 2")
    timestamps = segment.get("timestamp")
    if not isinstance(timestamps, list) or len(timestamps) < 2:
        raise ValueError("metadata segment index 2 timestamp must contain start and end seconds")
    try:
        start_ms = float(timestamps[0]) * 1000.0
        end_ms = float(timestamps[1]) * 1000.0
    except (TypeError, ValueError):
        raise ValueError("metadata timestamps must be numeric")
    if start_ms < 0 or end_ms <= start_ms:
        raise ValueError("metadata interrupt timestamps are invalid")
    return start_ms, end_ms


class EventLogger:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self.run_start_ns = time.monotonic_ns()
        self.input_start_ns: int | None = None

    def set_input_start(self, timestamp_ns: int) -> None:
        self.input_start_ns = timestamp_ns

    def log(self, source: str, event_type: str, **details: Any) -> None:
        now_ns = time.monotonic_ns()
        record = {
            "logged_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
            "run_elapsed_ms": round_ms((now_ns - self.run_start_ns) / 1_000_000.0),
            "input_elapsed_ms": None
            if self.input_start_ns is None
            else round_ms((now_ns - self.input_start_ns) / 1_000_000.0),
            "source": source,
            "type": event_type,
        }
        record.update(details)
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            output.write("\n")


class BenchmarkSession:
    def __init__(
        self,
        client: Any,
        audio_path: Path,
        metadata_path: Path | None,
        output_dir: Path,
        final_response_timeout_ms: int = DEFAULT_FINAL_RESPONSE_TIMEOUT_MS,
        drain_ms: int = DEFAULT_DRAIN_MS,
        gap_tolerance_ms: float = DEFAULT_GAP_TOLERANCE_MS,
        mode: str = MODE_INTERRUPTION,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"unsupported mode: {mode}")

        self.client = client
        self.audio_path = audio_path
        self.mode = mode
        # A sibling metadata.json may still describe the original two-turn
        # interruption sample. It must not affect an explicit single-turn run.
        self.metadata_path = None if mode == MODE_SINGLE_TURN else metadata_path
        self.output_dir = output_dir
        self.final_response_timeout_ms = final_response_timeout_ms
        self.drain_ms = drain_ms
        self.gap_tolerance_ms = gap_tolerance_ms

        self.wav = read_pcm16_mono_wav(audio_path, INPUT_SAMPLE_RATE)
        self.interrupt_start_ms, self.interrupt_end_ms = load_interrupt_timestamps(self.metadata_path)
        if self.interrupt_end_ms is not None and self.interrupt_end_ms > self.wav.duration_ms:
            raise ValueError("interrupt end is outside the input WAV")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = EventLogger(self.output_dir / "events.jsonl")
        self.received_audio: list[ReceivedAudioChunk] = []
        self.playback_clears: list[PlaybackClear] = []
        self.input_start_ns: int | None = None
        self.input_media_completed = asyncio.Event()
        self.interrupt_audio_started_sending = asyncio.Event()
        self.final_response_completed = asyncio.Event()
        self.terminal_error = asyncio.Event()
        self.running = True

        self.transcription_started_count = 0
        self.transcription_completed_count = 0
        self.post_interrupt_transcription_started = False
        self.post_interrupt_transcription_completed = False
        self.pre_interrupt_response_ids = set()  # type: ignore[var-annotated]
        self.final_response_id: str | None = None
        self.active_output_response_id: str | None = None
        self.final_completion_source: str | None = None
        self.error_message: str | None = None
        self.pacing_max_lateness_ms = 0.0
        self.pacing_final_drift_ms = 0.0
        self.post_roll_frames = 0

    def _set_error(self, message: str) -> None:
        if self.error_message is None:
            self.error_message = message
            self.logger.log("local", "run.error", error=message)
        self.terminal_error.set()

    def _is_final_response_candidate(self, response_id: str | None) -> bool:
        if self.mode == MODE_SINGLE_TURN:
            return self.transcription_completed_count >= 1
        if not self.post_interrupt_transcription_completed:
            return False
        return response_id is None or response_id not in self.pre_interrupt_response_ids

    def _idless_final_response_id(self) -> str:
        if self.mode == MODE_SINGLE_TURN:
            return "single_turn_response_without_id"
        return "post_interrupt_response_without_id"

    def _response_matches_final(self, response_id: str | None) -> bool:
        return self.final_response_id is not None and (
            response_id == self.final_response_id
            or response_id is None
            or self.final_response_id == self._idless_final_response_id()
        )

    def _final_response_label(self) -> str:
        if self.mode == MODE_SINGLE_TURN:
            return "single-turn"
        return "post-interruption"

    def _consider_final_response(self, response_id: str | None, event_type: str) -> None:
        if not self._is_final_response_candidate(response_id):
            return
        # A response.done without an ID could be a delayed completion for the
        # interrupted first response. Only audio-start/delta evidence may
        # introduce an ID-less final candidate; a later done event may finish it.
        if (
            response_id is None
            and self.final_response_id is None
            and event_type
            not in (
                TYPE_RESPONSE_OUTPUT_AUDIO_STARTED,
                TYPE_RESPONSE_OUTPUT_AUDIO_DELTA,
            )
        ):
            return
        candidate = response_id or self._idless_final_response_id()
        if self.final_response_id is None:
            self.final_response_id = candidate
            self.logger.log(
                "local",
                "response.final_identified",
                response_id=candidate,
                evidence_event=event_type,
                mode=self.mode,
            )

    async def handle_event(self, event: dict[str, Any]) -> None:
        event_type = str(event.get("type") or "unknown")
        event_received_ns = time.monotonic_ns()
        response_id = extract_response_id(event)
        if event_type == TYPE_RESPONSE_OUTPUT_AUDIO_DELTA and response_id is None:
            response_id = self.active_output_response_id

        if event_type == TYPE_RESPONSE_OUTPUT_AUDIO_DELTA:
            delta = event.get("delta") or ""
            try:
                pcm = base64.b64decode(delta, validate=True)
            except (ValueError, TypeError) as error:
                self._set_error(f"invalid response audio base64: {error}")
                return
            self.received_audio.append(ReceivedAudioChunk(event_received_ns, pcm, response_id))
            self.logger.log(
                "server",
                event_type,
                response_id=response_id,
                audio_bytes=len(pcm),
            )
        else:
            self.logger.log("server", event_type, event=event)

        if event_type == TYPE_TRANSCRIPTION_STARTED:
            self.transcription_started_count += 1
            self.logger.log(
                "local",
                "transcription.started_count",
                count=self.transcription_started_count,
            )
            after_metadata_boundary = (
                self.interrupt_start_ms is not None and self.interrupt_audio_started_sending.is_set()
            )
            count_fallback = self.interrupt_start_ms is None and self.transcription_started_count >= 2
            if after_metadata_boundary or count_fallback:
                if not self.post_interrupt_transcription_started:
                    self.post_interrupt_transcription_started = True
                    self.playback_clears.append(
                        PlaybackClear(
                            event_received_ns,
                            self.active_output_response_id,
                            "post_interrupt_transcription.started",
                        )
                    )
                    self.logger.log(
                        "local",
                        "interruption.server_detected",
                        interrupted_response_id=self.active_output_response_id,
                    )

        elif event_type == TYPE_TRANSCRIPTION_COMPLETED:
            self.transcription_completed_count += 1
            if self.post_interrupt_transcription_started:
                self.post_interrupt_transcription_completed = True
            self.logger.log(
                "local",
                "transcription.completed_count",
                count=self.transcription_completed_count,
                transcript=event.get("transcript") or event.get("text"),
            )
            # A response may start immediately before the transcription-completed
            # event. Promote that active response once the single user turn ends.
            if self.mode == MODE_SINGLE_TURN and self.active_output_response_id:
                self._consider_final_response(
                    self.active_output_response_id,
                    TYPE_TRANSCRIPTION_COMPLETED,
                )

        elif event_type == TYPE_TRANSCRIPTION_FAILED:
            self._set_error(f"input transcription failed: {event}")

        elif event_type in (TYPE_RESPONSE_OUTPUT_AUDIO_STARTED, TYPE_RESPONSE_OUTPUT_AUDIO_DELTA):
            if event_type == TYPE_RESPONSE_OUTPUT_AUDIO_STARTED:
                self.active_output_response_id = response_id
            # Any response already observed before the second utterance has
            # completed belongs to the pre-interruption side of the boundary.
            if self.mode == MODE_INTERRUPTION and not self.post_interrupt_transcription_completed and response_id:
                self.pre_interrupt_response_ids.add(response_id)
            self._consider_final_response(response_id, event_type)

        elif event_type == TYPE_RESPONSE_OUTPUT_AUDIO_DONE:
            self._consider_final_response(response_id, event_type)
            status = extract_response_status(event)
            if self._response_matches_final(response_id):
                if status_is_failure(status):
                    self._set_error(f"{self._final_response_label()} audio ended with failure status {status}")
                else:
                    self.final_completion_source = event_type
                    self.final_response_completed.set()
            if response_id is None or response_id == self.active_output_response_id:
                self.active_output_response_id = None

        elif event_type == TYPE_RESPONSE_DONE:
            self._consider_final_response(response_id, event_type)
            status = extract_response_status(event)
            if self._response_matches_final(response_id):
                if status_is_failure(status):
                    self._set_error(f"{self._final_response_label()} response ended with failure status {status}")
                else:
                    self.final_completion_source = event_type
                    self.final_response_completed.set()

        elif event_type == TYPE_RESPONSE_CANCELED:
            if self.final_response_id is not None and response_id == self.final_response_id:
                self._set_error(f"{self._final_response_label()} response was canceled")

        elif event_type == TYPE_ERROR:
            self._set_error("server error: {}".format(event.get("error") or event))

    async def receive_loop(self) -> None:
        try:
            while self.running:
                event = await self.client.recv_event()
                await self.handle_event(event)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if self.running:
                self._set_error(f"receive loop failed: {error}")

    async def _sleep_until_ns(self, target_ns: int) -> None:
        while True:
            remaining_ns = target_ns - time.monotonic_ns()
            if remaining_ns <= 0:
                return
            await asyncio.sleep(remaining_ns / 1_000_000_000.0)

    async def send_audio_file(self) -> None:
        total_frames = int(math.ceil(len(self.wav.pcm) / float(FRAME_BYTES)))
        frame_duration_ns = FRAME_DURATION_MS * 1_000_000
        self.input_start_ns = time.monotonic_ns()
        self.logger.set_input_start(self.input_start_ns)
        self.logger.log(
            "local",
            "input_stream.started",
            input_path=str(self.audio_path),
            sample_rate=self.wav.sample_rate,
            original_duration_ms=round_ms(self.wav.duration_ms),
            scheduled_duration_ms=total_frames * FRAME_DURATION_MS,
            frame_duration_ms=FRAME_DURATION_MS,
            frame_bytes=FRAME_BYTES,
            mode=self.mode,
            interrupt_start_ms=self.interrupt_start_ms,
            interrupt_end_ms=self.interrupt_end_ms,
        )

        interrupt_started_logged = False
        interrupt_ended_logged = False
        for frame_index in range(total_frames):
            target_ns = self.input_start_ns + frame_index * frame_duration_ns
            await self._sleep_until_ns(target_ns)
            offset = frame_index * FRAME_BYTES
            valid_chunk = self.wav.pcm[offset : offset + FRAME_BYTES]
            valid_bytes = len(valid_chunk)
            chunk = valid_chunk.ljust(FRAME_BYTES, b"\x00")
            frame_start_ms = frame_index * FRAME_DURATION_MS
            frame_end_ms = frame_start_ms + FRAME_DURATION_MS
            contains_interrupt_start = (
                not interrupt_started_logged
                and self.interrupt_start_ms is not None
                and frame_start_ms <= self.interrupt_start_ms < frame_end_ms
            )
            if contains_interrupt_start:
                # Set before the WebSocket send so a very fast server callback
                # cannot race ahead of the local benchmark boundary.
                self.interrupt_audio_started_sending.set()
            await self.client.input_audio_append(chunk)
            sent_ns = time.monotonic_ns()
            lateness_ms = (sent_ns - target_ns) / 1_000_000.0
            self.pacing_max_lateness_ms = max(self.pacing_max_lateness_ms, lateness_ms)
            self.logger.log(
                "local",
                "input.frame_sent",
                frame_index=frame_index,
                scheduled_media_offset_ms=frame_start_ms,
                actual_send_elapsed_ms=round_ms((sent_ns - self.input_start_ns) / 1_000_000.0),
                lateness_ms=round_ms(lateness_ms),
                valid_bytes=valid_bytes,
                padded_bytes=FRAME_BYTES - valid_bytes,
            )

            if contains_interrupt_start:
                interrupt_started_logged = True
                self.logger.log(
                    "local",
                    "input.interrupt_audio.started",
                    scheduled_media_offset_ms=round_ms(self.interrupt_start_ms),
                    containing_frame_start_ms=frame_start_ms,
                    frame_actual_send_elapsed_ms=round_ms((sent_ns - self.input_start_ns) / 1_000_000.0),
                )
            if (
                not interrupt_ended_logged
                and self.interrupt_end_ms is not None
                and frame_start_ms < self.interrupt_end_ms <= frame_end_ms
            ):
                interrupt_ended_logged = True
                self.logger.log(
                    "local",
                    "input.interrupt_audio.ended",
                    scheduled_media_offset_ms=round_ms(self.interrupt_end_ms),
                    containing_frame_end_ms=frame_end_ms,
                    frame_actual_send_elapsed_ms=round_ms((sent_ns - self.input_start_ns) / 1_000_000.0),
                )

        scheduled_end_ns = self.input_start_ns + total_frames * frame_duration_ns
        await self._sleep_until_ns(scheduled_end_ns)
        actual_end_ns = time.monotonic_ns()
        self.pacing_final_drift_ms = (actual_end_ns - scheduled_end_ns) / 1_000_000.0
        self.input_media_completed.set()
        self.logger.log(
            "local",
            "input_stream.completed",
            original_duration_ms=round_ms(self.wav.duration_ms),
            scheduled_duration_ms=total_frames * FRAME_DURATION_MS,
            actual_elapsed_ms=round_ms((actual_end_ns - self.input_start_ns) / 1_000_000.0),
            pacing_final_drift_ms=round_ms(self.pacing_final_drift_ms),
            pacing_max_lateness_ms=round_ms(self.pacing_max_lateness_ms),
        )

        # Keep the realtime input clock alive only until the final response is
        # complete. The outer timeout bounds this post-roll.
        post_roll_index = total_frames
        while self.running and not self.final_response_completed.is_set() and not self.terminal_error.is_set():
            target_ns = self.input_start_ns + post_roll_index * frame_duration_ns
            await self._sleep_until_ns(target_ns)
            await self.client.input_audio_append(b"\x00" * FRAME_BYTES)
            post_roll_index += 1
            self.post_roll_frames += 1
            if self.post_roll_frames == 1 or self.post_roll_frames % 50 == 0:
                self.logger.log(
                    "local",
                    "input.post_roll_progress",
                    frames=self.post_roll_frames,
                    duration_ms=self.post_roll_frames * FRAME_DURATION_MS,
                )

    async def guarded_send_audio_file(self) -> None:
        try:
            await self.send_audio_file()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if self.running:
                self._set_error(f"send loop failed: {error}")

    async def _wait_for_event_or_error(self, event: asyncio.Event, timeout_seconds: float) -> None:
        event_task = asyncio.ensure_future(event.wait())
        error_task = asyncio.ensure_future(self.terminal_error.wait())
        done, pending = await asyncio.wait(
            {event_task, error_task},
            timeout=timeout_seconds,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if not done:
            raise asyncio.TimeoutError()
        if error_task in done and self.terminal_error.is_set():
            raise RuntimeError(self.error_message or "benchmark session failed")

    def save_outputs(self) -> dict[str, Any]:
        raw_pcm = b"".join(chunk.pcm for chunk in self.received_audio)
        anchor_ns = self.input_start_ns or self.logger.run_start_ns
        received_aligned = build_aligned_audio(
            self.received_audio,
            anchor_ns,
            OUTPUT_SAMPLE_RATE,
            self.gap_tolerance_ms,
        )
        aligned = build_playback_audio(
            self.received_audio,
            self.playback_clears,
            anchor_ns,
            OUTPUT_SAMPLE_RATE,
            self.gap_tolerance_ms,
        )
        stem = self.audio_path.stem.removesuffix("input") + "output"
        compatibility_path = self.audio_path.with_name(f"{stem}.wav")
        write_pcm16_mono_wav(compatibility_path, aligned.pcm, OUTPUT_SAMPLE_RATE)
        first_voiced_ms, last_voiced_ms = find_voiced_bounds_ms(aligned.pcm, OUTPUT_SAMPLE_RATE)
        audio_by_response: dict[str, dict[str, Any]] = {}
        for chunk in self.received_audio:
            response_key = chunk.response_id or "unknown"
            bucket = audio_by_response.setdefault(
                response_key,
                {"chunks": 0, "bytes": 0, "first_receive_ms": None, "last_receive_ms": None},
            )
            receive_ms = (chunk.received_ns - anchor_ns) / 1_000_000.0
            bucket["chunks"] += 1
            bucket["bytes"] += len(chunk.pcm)
            if bucket["first_receive_ms"] is None:
                bucket["first_receive_ms"] = round_ms(receive_ms)
            bucket["last_receive_ms"] = round_ms(receive_ms)
        for bucket in audio_by_response.values():
            bucket["audio_duration_ms"] = round_ms(bucket["bytes"] / 2 / OUTPUT_SAMPLE_RATE * 1000.0)
        summary = {
            "model": self.client.cfg.model,
            "mode": self.mode,
            "input_path": str(self.audio_path),
            "metadata_path": None if self.metadata_path is None else str(self.metadata_path),
            "output_compatibility_path": str(compatibility_path),
            "events_path": str(self.logger.path),
            "input_original_duration_ms": round_ms(self.wav.duration_ms),
            "interrupt_start_ms": self.interrupt_start_ms,
            "interrupt_end_ms": self.interrupt_end_ms,
            "transcription_started_count": self.transcription_started_count,
            "transcription_completed_count": self.transcription_completed_count,
            "post_interrupt_transcription_started": self.post_interrupt_transcription_started,
            "post_interrupt_transcription_completed": self.post_interrupt_transcription_completed,
            "final_response_id": self.final_response_id,
            "final_completion_source": self.final_completion_source,
            "received_audio_chunks": len(self.received_audio),
            "audio_by_response": audio_by_response,
            "raw_audio_duration_ms": round_ms(len(raw_pcm) / 2 / OUTPUT_SAMPLE_RATE * 1000.0),
            "aligned_audio_duration_ms": round_ms(len(aligned.pcm) / 2 / OUTPUT_SAMPLE_RATE * 1000.0),
            "first_received_chunk_ms": None if aligned.first_chunk_ms is None else round_ms(aligned.first_chunk_ms),
            "first_voiced_ms": None if first_voiced_ms is None else round_ms(first_voiced_ms),
            "last_voiced_ms": None if last_voiced_ms is None else round_ms(last_voiced_ms),
            "inserted_timeline_silence_ms": round_ms(aligned.inserted_silence_samples / OUTPUT_SAMPLE_RATE * 1000.0),
            "max_inserted_gap_ms": round_ms(aligned.max_inserted_gap_ms),
            "received_aligned_audio_duration_ms": round_ms(
                len(received_aligned.pcm) / 2 / OUTPUT_SAMPLE_RATE * 1000.0
            ),
            "received_inserted_timeline_silence_ms": round_ms(
                received_aligned.inserted_silence_samples / OUTPUT_SAMPLE_RATE * 1000.0
            ),
            "playback_clear_count": aligned.clear_count,
            "dropped_queued_audio_ms": round_ms(aligned.dropped_audio_samples / OUTPUT_SAMPLE_RATE * 1000.0),
            "gap_tolerance_ms": self.gap_tolerance_ms,
            "pacing_final_drift_ms": round_ms(self.pacing_final_drift_ms),
            "pacing_max_lateness_ms": round_ms(self.pacing_max_lateness_ms),
            "post_roll_ms": self.post_roll_frames * FRAME_DURATION_MS,
            "error": self.error_message,
        }
        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        self.logger.log("local", "output.timeline_reconstructed", **summary)
        self.logger.log(
            "local",
            "run.finished",
            final_response_id=self.final_response_id,
            error=self.error_message,
        )
        return summary

    async def run(self) -> dict[str, Any]:
        receiver: asyncio.Task | None = None
        sender: asyncio.Task | None = None
        run_exception: BaseException | None = None
        try:
            await self.client.connect()
            session_created = await self.client.session_create()
            self.logger.log("server", str(session_created.get("type")), event=session_created)
            self.logger.log(
                "local",
                "realtime.ready",
                model=self.client.cfg.model,
                mode=self.mode,
                input_path=str(self.audio_path),
                metadata_path=None if self.metadata_path is None else str(self.metadata_path),
            )

            receiver = asyncio.ensure_future(self.receive_loop())
            sender = asyncio.ensure_future(self.guarded_send_audio_file())
            input_timeout = self.wav.duration_ms / 1000.0 + 10.0
            try:
                await self._wait_for_event_or_error(self.input_media_completed, input_timeout)
            except asyncio.TimeoutError:
                self._set_error(f"timed out while streaming the input WAV after {input_timeout * 1000.0:.0f} ms")
                raise RuntimeError(self.error_message)
            try:
                await self._wait_for_event_or_error(
                    self.final_response_completed,
                    self.final_response_timeout_ms / 1000.0,
                )
            except asyncio.TimeoutError:
                expected_response = (
                    "single-turn response" if self.mode == MODE_SINGLE_TURN else "post-interruption response"
                )
                self._set_error(
                    f"timed out after {self.final_response_timeout_ms} ms waiting for the {expected_response}; "
                    f"transcription counts were {self.transcription_started_count}/{self.transcription_completed_count}"
                )
                raise RuntimeError(self.error_message)

            self.logger.log(
                "local",
                "response.final_completed",
                response_id=self.final_response_id,
                completion_source=self.final_completion_source,
            )
            await asyncio.sleep(self.drain_ms / 1000.0)
        except BaseException as error:
            run_exception = error
            if not isinstance(error, asyncio.CancelledError):
                self._set_error(str(error))
        finally:
            self.running = False
            for task in (sender, receiver):
                if task is not None and not task.done():
                    task.cancel()
            for task in (sender, receiver):
                if task is not None:
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass
            try:
                await self.client.close()
            except Exception as error:
                self.logger.log("local", "session.close_failed", error=str(error))

        summary = self.save_outputs()
        if run_exception is not None:
            raise RuntimeError(self.error_message or str(run_exception))
        return summary


def validate_input(
    audio_path: Path,
    metadata_path: Path | None,
    mode: str = MODE_INTERRUPTION,
) -> dict[str, Any]:
    if mode not in VALID_MODES:
        raise ValueError(f"unsupported mode: {mode}")
    wav = read_pcm16_mono_wav(audio_path, INPUT_SAMPLE_RATE)
    effective_metadata_path = None if mode == MODE_SINGLE_TURN else metadata_path
    interrupt_start_ms, interrupt_end_ms = load_interrupt_timestamps(effective_metadata_path)
    if interrupt_end_ms is not None and interrupt_end_ms > wav.duration_ms:
        raise ValueError("interrupt end is outside the input WAV")
    total_frames = int(math.ceil(len(wav.pcm) / float(FRAME_BYTES)))
    final_valid_bytes = len(wav.pcm) - (total_frames - 1) * FRAME_BYTES
    return {
        "audio_path": str(audio_path),
        "mode": mode,
        "metadata_path": None if effective_metadata_path is None else str(effective_metadata_path),
        "sample_rate": wav.sample_rate,
        "channels": wav.channels,
        "sample_width_bytes": wav.sample_width,
        "frame_count": wav.frame_count,
        "duration_ms": round_ms(wav.duration_ms),
        "stream_frame_duration_ms": FRAME_DURATION_MS,
        "stream_frames": total_frames,
        "final_frame_valid_bytes": final_valid_bytes,
        "final_frame_padded_bytes": FRAME_BYTES - final_valid_bytes,
        "scheduled_stream_duration_ms": total_frames * FRAME_DURATION_MS,
        "interrupt_start_ms": interrupt_start_ms,
        "interrupt_end_ms": interrupt_end_ms,
        "valid": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stream single-turn or interruption WAV audio to Doubao realtime")
    parser.add_argument("--audio", required=True, help="16 kHz mono PCM16 WAV")
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default=MODE_INTERRUPTION,
        help="single-turn finishes after the first reply; interruption waits for the second turn",
    )
    parser.add_argument(
        "--metadata",
        default=None,
        help="metadata.json; defaults to the audio file's directory",
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("config.toml")),
        help="Path to config.toml",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Result directory; required for a paid run, ignored by --validate-only",
    )
    parser.add_argument(
        "--final-response-timeout-ms",
        type=int,
        default=DEFAULT_FINAL_RESPONSE_TIMEOUT_MS,
    )
    parser.add_argument("--drain-ms", type=int, default=DEFAULT_DRAIN_MS)
    parser.add_argument("--gap-tolerance-ms", type=float, default=DEFAULT_GAP_TOLERANCE_MS)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate WAV/metadata locally without connecting to the API",
    )
    return parser


async def async_main() -> None:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    args = build_parser().parse_args()
    audio_path = Path(args.audio).expanduser().resolve()
    if args.mode == MODE_SINGLE_TURN:
        metadata_path = None
    else:
        metadata_path = (
            Path(args.metadata).expanduser().resolve() if args.metadata else audio_path.with_name("metadata.json")
        )
        if not metadata_path.exists():
            metadata_path = None

    validation = validate_input(audio_path, metadata_path, args.mode)
    if args.validate_only:
        print(json.dumps(validation, ensure_ascii=False, indent=2))
        return

    if not args.output_dir:
        raise ValueError("--output-dir is required unless --validate-only is used")
    if args.final_response_timeout_ms <= 0 or args.drain_ms < 0:
        raise ValueError("timeouts must be positive")
    if args.gap_tolerance_ms < 0:
        raise ValueError("--gap-tolerance-ms must be non-negative")

    cfg: DemoConfig = load_config(args.config)
    cfg.asr_format = DEFAULT_PCM
    cfg.tts_format = PCM_S16LE
    cfg.enable_tools = False
    if not cfg.api_key:
        raise RuntimeError("DOUBAO_API_KEY is required for a paid API run")

    # Import the network transport only for real runs. Local validation and
    # unit tests therefore work without installing websockets or using a key.
    from realtime_client import RealtimeClient

    client = RealtimeClient(cfg)
    session = BenchmarkSession(
        client=client,
        audio_path=audio_path,
        metadata_path=metadata_path,
        output_dir=Path(args.output_dir).expanduser().resolve(),
        mode=args.mode,
        final_response_timeout_ms=args.final_response_timeout_ms,
        drain_ms=args.drain_ms,
        gap_tolerance_ms=args.gap_tolerance_ms,
    )
    summary = await session.run()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(async_main())
