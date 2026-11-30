#!/usr/bin/env python3
"""Timeline-aligned full-duplex inference runner for AnchorSpeech-test on MiniCPM-o 4.5.

Supports both:
  - `--variant tail`: Base MiniCPM-o-4_5 + Stage 1 Thinker + Stage 2 Talker (Omni-Flow + TAIL)
  - `--variant base`: Unmodified Base MiniCPM-o-4_5 (A/B ablation baseline)

Key alignment guarantee for AnchorSpeech-test:
  Unlike `OnlineRunner.run_audio_file()` (which skips None waveforms during <|listen|>
  and shifts speech to t=0), this runner anchors every speaking turn on the exact 1.0s
  wall-clock grid (24,000 samples/s) so `clean_output.wav` and `dynamic_output.wav`
  share the exact timeline of `clean_input.wav` / `dynamic_input.wav`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from mcpmft.args import ModelArguments
from mcpmft.infer.common import load_for_infer
from mcpmft.infer.online import DuplexParams, OnlineRunner, iter_audio_chunks

OUTPUT_SR = 24000
INPUT_SR = 16000


def list_sample_dirs(root_dir: Path, case_ids: set[str] | None = None) -> list[Path]:
    dirs = [p for p in root_dir.iterdir() if p.is_dir() and p.name.isdigit()]
    dirs.sort(key=lambda p: int(p.name))
    if case_ids is not None:
        dirs = [p for p in dirs if p.name in case_ids]
    return dirs


def to_mono_float32(wav: Any) -> np.ndarray | None:
    if wav is None:
        return None
    if torch.is_tensor(wav):
        arr = wav.detach().float().cpu().numpy()
    else:
        arr = np.asarray(wav, dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim > 1:
        arr = arr.mean(axis=0)
    if arr.size == 0:
        return None
    return np.clip(arr.astype(np.float32, copy=False), -1.0, 1.0)


def run_single_case(
    runner: OnlineRunner,
    input_wav: Path,
    output_wav: Path,
    *,
    system_prompt: str,
    ref_audio_path: str,
    trailing_silence_sec: float,
    mode: str,
    stop_after_listen_sec: int = 3,
) -> dict[str, Any]:
    """Stream one AnchorSpeech WAV through OnlineRunner with exact wall-clock alignment."""
    t0 = time.perf_counter()
    runner.prepare(system_prompt=system_prompt, ref_audio_path=ref_audio_path)

    # For dynamic mode, locate interruption end timestamp from metadata.json if present
    int_end_sec = 0.0
    if mode == "dynamic":
        meta_path = input_wav.parent / "metadata.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                segs = meta.get("segments") or []
                if len(segs) >= 2:
                    int_end_sec = float(segs[1]["timestamp"][1])
            except Exception:
                int_end_sec = 0.0

    chunk_ms = runner.params.chunk_ms
    in_chunk_samples = int(INPUT_SR * chunk_ms / 1000)
    out_slot_samples = int(OUTPUT_SR * chunk_ms / 1000)
    silence_in = np.zeros(in_chunk_samples, dtype=np.float32)

    input_chunks = list(iter_audio_chunks(input_wav, chunk_ms=chunk_ms, sample_rate=INPUT_SR))
    n_input_chunks = len(input_chunks)
    max_tail_chunks = int(round(trailing_silence_sec * 1000 / chunk_ms))

    # Build timeline-aligned 24kHz waveform
    segments: list[np.ndarray] = []
    cursor = 0
    prev_was_speak = False
    units_trace: list[dict[str, Any]] = []

    def append_zeros(n: int) -> None:
        nonlocal cursor
        if n > 0:
            segments.append(np.zeros(n, dtype=np.float32))
            cursor += n

    def step_unit(unit_idx: int, chunk: np.ndarray, phase: str) -> dict[str, Any]:
        nonlocal cursor, prev_was_speak
        runner.duplex.streaming_prefill(audio_waveform=chunk)
        out = runner.streaming_generate(
            max_new_speak_tokens_per_chunk=runner.params.max_new_speak_tokens_per_chunk,
            decode_mode=runner.params.decode_mode,
            temperature=runner.params.temperature,
            top_p=runner.params.top_p,
            top_k=runner.params.top_k,
        )
        is_listen = bool(out.get("is_listen", True)) if isinstance(out, dict) else True
        end_of_turn = bool(out.get("end_of_turn", False)) if isinstance(out, dict) else False
        text = str(out.get("text", "") or "") if isinstance(out, dict) else ""
        wav = to_mono_float32(out.get("audio_waveform")) if isinstance(out, dict) else None

        slot_start = unit_idx * out_slot_samples
        wav_start_sec: float | None = None
        wav_dur_sec = 0.0

        if wav is not None and not is_listen:
            # Anchor start of any new speaking burst at exact wall-clock slot_start;
            # keep consecutive speaking units gapless at cursor.
            if not prev_was_speak and slot_start > cursor:
                append_zeros(slot_start - cursor)
            elif slot_start > cursor:
                append_zeros(slot_start - cursor)
            wav_start_sec = round(cursor / OUTPUT_SR, 3)
            segments.append(wav)
            cursor += len(wav)
            wav_dur_sec = round(len(wav) / OUTPUT_SR, 3)
            prev_was_speak = True
        else:
            prev_was_speak = False

        units_trace.append(
            {
                "unit": unit_idx,
                "t_sec": round(unit_idx * chunk_ms / 1000.0, 3),
                "phase": phase,
                "is_listen": is_listen,
                "end_of_turn": end_of_turn,
                "text": text,
                "wav_start_sec": wav_start_sec,
                "wav_dur_sec": wav_dur_sec,
            }
        )
        return {
            "is_listen": is_listen,
            "end_of_turn": end_of_turn,
            "text": text,
            "has_wav": wav is not None,
        }

    # 1. Replay ENTIRE input WAV without early stopping (critical for dynamic_input.wav)
    spoke_during_input = False
    eot_after_interrupt = False
    unit_idx = 0
    for chunk in input_chunks:
        res = step_unit(unit_idx, chunk, phase="input")
        if not res["is_listen"]:
            spoke_during_input = True
        if mode == "dynamic" and res["end_of_turn"] and (unit_idx * chunk_ms / 1000.0) >= int_end_sec:
            eot_after_interrupt = True
        unit_idx += 1

    # 2. Stream trailing microphone silence so ongoing answer finishes naturally
    spoke_any = spoke_during_input
    consecutive_listen = 0
    for u in reversed(units_trace):
        if u["is_listen"]:
            consecutive_listen += 1
        else:
            break

    last_eot = bool(units_trace and units_trace[-1]["end_of_turn"])

    for _ in range(max_tail_chunks):
        if mode == "dynamic" and (eot_after_interrupt or last_eot):
            break
        if spoke_any and (consecutive_listen >= stop_after_listen_sec or last_eot):
            break
        res = step_unit(unit_idx, silence_in, phase="tail_silence")
        unit_idx += 1
        if not res["is_listen"]:
            spoke_any = True
            consecutive_listen = 0
        else:
            consecutive_listen += 1
        if res["end_of_turn"] and spoke_any:
            break
        if mode == "dynamic" and consecutive_listen >= stop_after_listen_sec:
            break

    # Pad output to at least the full input duration (or total streamed timeline)
    min_total_samples = max(cursor, n_input_chunks * out_slot_samples)
    if min_total_samples > cursor:
        append_zeros(min_total_samples - cursor)

    full_wav = np.concatenate(segments) if segments else np.zeros(min_total_samples, dtype=np.float32)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav), full_wav, OUTPUT_SR, subtype="PCM_16")

    elapsed = round(time.perf_counter() - t0, 2)
    trace = {
        "input_wav": str(input_wav),
        "output_wav": str(output_wav),
        "mode": mode,
        "input_chunks": n_input_chunks,
        "total_units": unit_idx,
        "output_duration_sec": round(len(full_wav) / OUTPUT_SR, 3),
        "elapsed_sec": elapsed,
        "full_text": "".join(u["text"] for u in units_trace),
        "units": units_trace,
    }
    trace_path = output_wav.with_name(output_wav.stem + "_trace.json")
    trace_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return trace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", type=Path, help="Dataset working copy dir (e.g. .../anchor_count_100)")
    parser.add_argument("--variant", choices=["tail", "base"], required=True)
    parser.add_argument("--mode", choices=["clean", "dynamic"], required=True)
    parser.add_argument("--task", choices=["count", "step"], required=True)
    parser.add_argument(
        "--base-model",
        type=str,
        default=str(Path(os.environ.get("MCPM_BASE_MODEL", Path(os.environ.get("MCPM_PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "models" / "MiniCPM-o-4_5"))),
    )
    parser.add_argument(
        "--thinker-ckpt",
        type=str,
        default=str(Path(os.environ.get("MCPM_PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "work_out" / "outputs" / "thinker"),
    )
    parser.add_argument(
        "--talker-ckpt",
        type=str,
        default=str(Path(os.environ.get("MCPM_PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "work_out" / "outputs" / "talker"),
        help="Talker checkpoint path, or 'none' to keep Base MiniCPM-o-4_5 Talker",
    )
    parser.add_argument(
        "--ref-audio",
        type=str,
        default=str(Path(os.environ.get("MCPM_BASE_MODEL", Path(os.environ.get("MCPM_PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "models" / "MiniCPM-o-4_5")) / "assets/audio_cases/hermione__system_ref_audio.wav"),
    )
    parser.add_argument("--system-prompt", type=str, default="Streaming Omni Conversation.")
    parser.add_argument("--decode-mode", choices=["sampling", "greedy"], default="sampling")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--speak-tokens-per-unit", type=int, default=4)
    parser.add_argument(
        "--no-tail-adaptive",
        dest="tail_adaptive",
        action="store_false",
        help="Disable TAIL adaptive text and fall back to Gander fixed-k masking",
    )
    parser.set_defaults(tail_adaptive=True)
    parser.add_argument("--max-speak-tokens", type=int, default=None)
    parser.add_argument("--trailing-silence-sec", type=float, default=None)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--case-ids", type=str, default=None, help="Comma-separated case IDs (e.g. 1,2,3,4,5)")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.trailing_silence_sec is None:
        if args.mode == "clean":
            trailing = 35.0 if args.task == "step" else 20.0
        else:
            trailing = 15.0 if args.task == "step" else 10.0
    else:
        trailing = args.trailing_silence_sec

    audio_in_name = "clean_input.wav" if args.mode == "clean" else "dynamic_input.wav"
    audio_out_name = "clean_output.wav" if args.mode == "clean" else "dynamic_output.wav"

    case_filter = {x.strip() for x in args.case_ids.split(",") if x.strip()} if args.case_ids else None
    all_cases = list_sample_dirs(args.root_dir, case_filter)
    shard_cases = [c for idx, c in enumerate(all_cases) if idx % args.num_shards == args.shard_id]

    print(
        f"[anchor_eval] variant={args.variant} mode={args.mode} task={args.task} "
        f"shard={args.shard_id}/{args.num_shards} cases={len(shard_cases)}/{len(all_cases)}",
        flush=True,
    )

    model_args = ModelArguments(
        model_name_or_path=args.base_model,
        processor_name_or_path=args.base_model,
        trust_remote_code=True,
        torch_dtype="bfloat16",
        attn_implementation="sdpa",
        init_vision=False,
        init_audio=True,
        init_tts=True,
        token2wav_dir=str(Path(args.base_model) / "assets" / "token2wav"),
        low_cpu_mem_usage=True,
        device_map=None,
    )

    checkpoint = args.thinker_ckpt if args.variant == "tail" else None
    talker_arg = (args.talker_ckpt or "").strip()
    talker_checkpoint = (
        talker_arg
        if (args.variant == "tail" and talker_arg and talker_arg.lower() != "none")
        else None
    )

    bundle = load_for_infer(
        model_args,
        checkpoint=checkpoint,
        talker_checkpoint=talker_checkpoint,
        strict=False,
        init_token2wav=False,  # as_duplex() initializes token2wav
        load_processor=False,
    )

    max_speak = (
        args.max_speak_tokens
        if args.max_speak_tokens is not None
        else (18 if args.tail_adaptive else args.speak_tokens_per_unit + 3)
    )
    params = DuplexParams(
        chunk_ms=1000,
        first_chunk_ms=1035,
        ls_mode="explicit",
        speak_text_tokens_per_unit=args.speak_tokens_per_unit,
        tail_adaptive_text=args.tail_adaptive,
        max_new_speak_tokens_per_chunk=max_speak,
        decode_mode=args.decode_mode,
        generate_audio=True,
        n_timesteps=10,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        sliding_window_mode="context_no_previous",
        context_previous_max_tokens=0,
        context_max_units=128,
        talker_speech_tokens_per_unit=25,
        talker_final_speech_tokens_max=0,
    )
    runner = OnlineRunner(bundle, params)

    done = skipped = failed = 0
    for i, case_dir in enumerate(shard_cases, 1):
        in_wav = case_dir / audio_in_name
        out_wav = case_dir / audio_out_name
        if not in_wav.is_file():
            print(f"[shard {args.shard_id}] MISSING {in_wav}", file=sys.stderr, flush=True)
            failed += 1
            continue
        if args.skip_existing and out_wav.is_file() and out_wav.stat().st_size > 1000:
            skipped += 1
            continue
        try:
            trace = run_single_case(
                runner,
                in_wav,
                out_wav,
                system_prompt=args.system_prompt,
                ref_audio_path=args.ref_audio,
                trailing_silence_sec=trailing,
                mode=args.mode,
            )
            done += 1
            snippet = trace["full_text"].replace("\n", " ")[:90]
            print(
                f"[shard {args.shard_id}] ({i}/{len(shard_cases)}) case={case_dir.name} "
                f"dur={trace['output_duration_sec']}s time={trace['elapsed_sec']}s text={snippet!r}",
                flush=True,
            )
        except Exception as exc:
            failed += 1
            print(
                f"[shard {args.shard_id}] ERROR case={case_dir.name}: {exc!r}",
                file=sys.stderr,
                flush=True,
            )

    print(
        f"[anchor_eval] shard={args.shard_id} FINISHED: done={done}, skipped={skipped}, failed={failed}",
        flush=True,
    )
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
