#!/usr/bin/env python3
"""100% Native Official MiniCPM-o 4.5 Real-Time Adapter for AnchorBench.

Zero Gander (mcpmft) code, zero vocab modifications, zero Talker monkeypatches.
Uses:
  - Official `AutoModel.from_pretrained(...).as_duplex()` with untouched official defaults:
    max_new_speak_tokens_per_chunk=20, top_k=100, top_p=0.8, temperature=0.7,
    text_repetition_penalty=1.05, sliding_window_mode="off",
    first_chunk_ms=1035, chunk_ms=1000, cnn_redundancy_ms=20, n_timesteps=10,
    native first-chunk min_token_per_chunk=0.
  - Official AnchorBench `audio_timeline.py` real-time wall-clock pacing and
    `build_aligned_audio(..., gap_tolerance_ms=30.0)` reconstruction.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import os
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
from transformers import AutoModel

INPUT_SR = 16000
OUTPUT_SR = 24000
FIRST_CHUNK_MS = 1035
CHUNK_MS = 1000
GAP_TOLERANCE_MS = 30.0


def _import_anchorbench_timeline(anchorbench_root: Path):
    doubao_dir = anchorbench_root / "inference" / "doubao"
    if str(doubao_dir) not in sys.path:
        sys.path.insert(0, str(doubao_dir))
    from audio_timeline import (  # type: ignore
        ReceivedAudioChunk,
        build_aligned_audio,
        find_voiced_bounds_ms,
        read_pcm16_mono_wav,
        write_pcm16_mono_wav,
    )

    return (
        ReceivedAudioChunk,
        build_aligned_audio,
        find_voiced_bounds_ms,
        read_pcm16_mono_wav,
        write_pcm16_mono_wav,
    )


def list_sample_dirs(root_dir: Path, case_ids: set[str] | None = None) -> list[Path]:
    dirs = [p for p in root_dir.iterdir() if p.is_dir() and p.name.isdigit()]
    dirs.sort(key=lambda p: int(p.name))
    if case_ids is not None:
        dirs = [p for p in dirs if p.name in case_ids]
    return dirs


def sleep_until_ns(target_ns: int) -> None:
    while True:
        remaining_ns = target_ns - time.monotonic_ns()
        if remaining_ns <= 0:
            return
        remaining_sec = remaining_ns / 1_000_000_000.0
        if remaining_sec > 0.002:
            time.sleep(remaining_sec - 0.001)
        else:
            time.sleep(0)


def float32_to_pcm16_bytes(wav: Any) -> bytes | None:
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
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    return pcm16.tobytes()


def slice_official_chunks(audio_f32: np.ndarray) -> list[tuple[np.ndarray, float, float]]:
    """Slice 16kHz audio strictly matching official MiniCPM-o 4.5 first_chunk_ms=1035, chunk_ms=1000."""
    first_samples = int(round(FIRST_CHUNK_MS * INPUT_SR / 1000.0))  # 16560
    chunk_samples = int(round(CHUNK_MS * INPUT_SR / 1000.0))  # 16000
    n = len(audio_f32)
    chunks: list[tuple[np.ndarray, float, float]] = []

    # Chunk 0: [0, 1035ms]
    c0 = audio_f32[:first_samples]
    if len(c0) < first_samples:
        c0 = np.pad(c0, (0, first_samples - len(c0)))
    chunks.append((c0.astype(np.float32, copy=False), 0.0, float(FIRST_CHUNK_MS)))

    pos = first_samples
    cur_ms = float(FIRST_CHUNK_MS)
    while pos < n:
        c = audio_f32[pos : pos + chunk_samples]
        if len(c) < chunk_samples:
            c = np.pad(c, (0, chunk_samples - len(c)))
        chunks.append((c.astype(np.float32, copy=False), cur_ms, cur_ms + float(CHUNK_MS)))
        pos += chunk_samples
        cur_ms += float(CHUNK_MS)
    return chunks


def load_input_16k_f32(input_wav: Path, read_pcm16_mono_wav) -> tuple[np.ndarray, float]:
    try:
        pcm_wav = read_pcm16_mono_wav(input_wav, expected_sample_rate=INPUT_SR)
        samples = np.frombuffer(pcm_wav.pcm, dtype="<i2").astype(np.float32) / 32768.0
        return samples, pcm_wav.duration_ms
    except ValueError:
        audio, _ = librosa.load(str(input_wav), sr=INPUT_SR, mono=True)
        return audio.astype(np.float32, copy=False), len(audio) / INPUT_SR * 1000.0


def warmup_duplex(duplex, system_prompt: str, ref_audio_16k: np.ndarray | None, ref_audio_path: str) -> None:
    duplex.model.reset_session(reset_token2wav_cache=False)
    duplex.prepare(
        prefix_system_prompt=system_prompt,
        ref_audio=ref_audio_16k,
        prompt_wav_path=ref_audio_path,
    )
    first_sil = np.zeros(int(round(FIRST_CHUNK_MS * INPUT_SR / 1000.0)), dtype=np.float32)
    next_sil = np.zeros(int(round(CHUNK_MS * INPUT_SR / 1000.0)), dtype=np.float32)
    duplex.streaming_prefill(audio_waveform=first_sil)
    duplex.streaming_generate()
    duplex.streaming_prefill(audio_waveform=next_sil)
    duplex.streaming_generate()
    torch.cuda.synchronize()


def run_single_case(
    duplex,
    input_wav: Path,
    output_wav: Path,
    *,
    system_prompt: str,
    ref_audio_16k: np.ndarray | None,
    ref_audio_path: str,
    mode: str,
    max_post_roll_sec: float,
    timeline_api,
) -> dict[str, Any]:
    (
        ReceivedAudioChunk,
        build_aligned_audio,
        find_voiced_bounds_ms,
        read_pcm16_mono_wav,
        write_pcm16_mono_wav,
    ) = timeline_api

    audio_f32, orig_dur_ms = load_input_16k_f32(input_wav, read_pcm16_mono_wav)
    input_chunks = slice_official_chunks(audio_f32)

    int_start_ms: float | None = None
    int_end_ms: float | None = None
    if mode == "dynamic":
        meta_path = input_wav.parent / "metadata.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                segs = meta.get("segments") or []
                if len(segs) >= 2:
                    int_start_ms = float(segs[1]["timestamp"][0]) * 1000.0
                    int_end_ms = float(segs[1]["timestamp"][1]) * 1000.0
            except Exception:
                pass

    # Reset & prepare native official MiniCPMODuplex before starting real-time clock
    duplex.model.reset_session(reset_token2wav_cache=False)
    duplex.prepare(
        prefix_system_prompt=system_prompt,
        ref_audio=ref_audio_16k,
        prompt_wav_path=ref_audio_path,
    )
    torch.cuda.synchronize()

    chunk_samples = int(round(CHUNK_MS * INPUT_SR / 1000.0))
    silence_chunk = np.zeros(chunk_samples, dtype=np.float32)

    received_chunks: list[Any] = []
    units_trace: list[dict[str, Any]] = []
    pacing_max_lateness_ms = 0.0

    input_start_ns = time.monotonic_ns()
    spoke_any = False
    spoke_after_interrupt = False
    eot_after_interrupt = False
    consecutive_listen = 0

    def run_step(unit_idx: int, chunk: np.ndarray, start_ms: float, end_ms: float, phase: str) -> dict[str, Any]:
        nonlocal pacing_max_lateness_ms, spoke_any, spoke_after_interrupt, eot_after_interrupt, consecutive_listen
        target_ns = input_start_ns + int(round(end_ms * 1_000_000.0))
        sleep_until_ns(target_ns)
        actual_feed_ns = time.monotonic_ns()
        lateness_ms = (actual_feed_ns - target_ns) / 1_000_000.0
        if lateness_ms > pacing_max_lateness_ms:
            pacing_max_lateness_ms = lateness_ms

        prefill_res = duplex.streaming_prefill(audio_waveform=chunk)
        # Call native streaming_generate() with 100% official defaults
        gen_res = duplex.streaming_generate()
        torch.cuda.synchronize()
        received_ns = time.monotonic_ns()

        is_listen = bool(gen_res.get("is_listen", True)) if isinstance(gen_res, dict) else True
        end_of_turn = bool(gen_res.get("end_of_turn", False)) if isinstance(gen_res, dict) else False
        text = str(gen_res.get("text", "") or "") if isinstance(gen_res, dict) else ""

        pcm_bytes = None
        if not is_listen and isinstance(gen_res, dict):
            pcm_bytes = float32_to_pcm16_bytes(gen_res.get("audio_waveform"))
            if pcm_bytes:
                received_chunks.append(ReceivedAudioChunk(received_ns=received_ns, pcm=pcm_bytes))

        if not is_listen:
            spoke_any = True
            consecutive_listen = 0
            if int_end_ms is not None and end_ms >= int_end_ms:
                spoke_after_interrupt = True
                if end_of_turn:
                    eot_after_interrupt = True
        else:
            consecutive_listen += 1

        units_trace.append(
            {
                "unit": unit_idx,
                "phase": phase,
                "media_start_ms": round(start_ms, 1),
                "media_end_ms": round(end_ms, 1),
                "feed_elapsed_ms": round((actual_feed_ns - input_start_ns) / 1_000_000.0, 2),
                "received_elapsed_ms": round((received_ns - input_start_ns) / 1_000_000.0, 2),
                "lateness_ms": round(lateness_ms, 2),
                "prefill_ok": bool(prefill_res.get("success", True)) if isinstance(prefill_res, dict) else True,
                "is_listen": is_listen,
                "end_of_turn": end_of_turn,
                "text": text,
                "audio_bytes": len(pcm_bytes) if pcm_bytes else 0,
                "cost_llm": round(float(gen_res.get("cost_llm", 0.0)), 4) if isinstance(gen_res, dict) else 0.0,
                "cost_tts": round(float(gen_res.get("cost_tts", 0.0)), 4) if isinstance(gen_res, dict) else 0.0,
                "cost_token2wav": round(float(gen_res.get("cost_token2wav", 0.0)), 4) if isinstance(gen_res, dict) else 0.0,
                "cost_all": round(float(gen_res.get("cost_all", 0.0)), 4) if isinstance(gen_res, dict) else 0.0,
            }
        )
        return {
            "is_listen": is_listen,
            "end_of_turn": end_of_turn,
            "text": text,
        }

    # 1. Stream entire input WAV in real-time wall-clock
    unit_idx = 0
    last_end_ms = 0.0
    for chunk, start_ms, end_ms in input_chunks:
        run_step(unit_idx, chunk, start_ms, end_ms, phase="input")
        unit_idx += 1
        last_end_ms = end_ms

    # 2. Real-time post-roll silence until final response finishes
    max_post_chunks = int(round(max_post_roll_sec * 1000.0 / CHUNK_MS))
    last_eot = bool(units_trace and units_trace[-1]["end_of_turn"])
    for _ in range(max_post_chunks):
        if mode == "clean":
            if spoke_any and (last_eot or consecutive_listen >= 4):
                break
        else:
            if eot_after_interrupt:
                break
            if spoke_after_interrupt and consecutive_listen >= 4:
                break
            if not spoke_after_interrupt and consecutive_listen >= 6:
                break

        start_ms = last_end_ms
        end_ms = start_ms + float(CHUNK_MS)
        res = run_step(unit_idx, silence_chunk, start_ms, end_ms, phase="post_roll")
        unit_idx += 1
        last_end_ms = end_ms
        last_eot = res["end_of_turn"]

    # 3. Reconstruct aligned 24kHz PCM16 WAV via official AnchorBench audio_timeline
    aligned = build_aligned_audio(
        received_chunks,
        input_start_ns,
        OUTPUT_SR,
        GAP_TOLERANCE_MS,
    )
    pcm_out = aligned.pcm
    # Ensure WAV is at least non-empty (pad 100ms silence if model never spoke)
    if not pcm_out:
        pcm_out = b"\x00" * (int(OUTPUT_SR * 0.1) * 2)
    write_pcm16_mono_wav(output_wav, pcm_out, OUTPUT_SR)
    first_voiced_ms, last_voiced_ms = find_voiced_bounds_ms(pcm_out, OUTPUT_SR)

    summary = {
        "model": "MiniCPM-o-4_5 (native official as_duplex)",
        "mode": mode,
        "input_wav": str(input_wav),
        "output_wav": str(output_wav),
        "input_original_duration_ms": round(orig_dur_ms, 2),
        "interrupt_start_ms": int_start_ms,
        "interrupt_end_ms": int_end_ms,
        "total_units": unit_idx,
        "received_audio_chunks": len(received_chunks),
        "aligned_audio_duration_ms": round(len(pcm_out) / 2 / OUTPUT_SR * 1000.0, 2),
        "first_received_chunk_ms": None if aligned.first_chunk_ms is None else round(aligned.first_chunk_ms, 2),
        "first_voiced_ms": None if first_voiced_ms is None else round(first_voiced_ms, 2),
        "last_voiced_ms": None if last_voiced_ms is None else round(last_voiced_ms, 2),
        "inserted_timeline_silence_ms": round(aligned.inserted_silence_samples / OUTPUT_SR * 1000.0, 2),
        "max_inserted_gap_ms": round(aligned.max_inserted_gap_ms, 2),
        "pacing_max_lateness_ms": round(pacing_max_lateness_ms, 2),
        "full_text": "".join(u["text"] for u in units_trace),
        "units": units_trace,
    }
    trace_path = output_wav.with_name(output_wav.stem + "_trace.json")
    trace_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", type=Path, help="Dataset working copy dir (e.g. .../anchor_count_100)")
    parser.add_argument("--anchorbench-root", type=Path, required=True)
    parser.add_argument("--mode", choices=["clean", "dynamic"], required=True)
    parser.add_argument("--task", choices=["count", "step"], required=True)
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(Path(os.environ.get("MCPM_BASE_MODEL", Path(os.environ.get("MCPM_PROJECT_ROOT", Path(__file__).resolve().parents[3])) / "models" / "MiniCPM-o-4_5"))),
    )
    parser.add_argument(
        "--ref-audio",
        type=str,
        default=str(Path(os.environ.get("MCPM_BASE_MODEL", Path(os.environ.get("MCPM_PROJECT_ROOT", Path(__file__).resolve().parents[3])) / "models" / "MiniCPM-o-4_5")) / "assets/audio_cases/hermione__system_ref_audio.wav"),
    )
    parser.add_argument(
        "--pass-sys-ref-audio",
        action="store_true",
        default=True,
        help="Pass ref_audio 16kHz waveform into Thinker system prompt in addition to prompt_wav_path (official default)",
    )
    parser.add_argument(
        "--no-sys-ref-audio",
        dest="pass_sys_ref_audio",
        action="store_false",
    )
    parser.add_argument("--system-prompt", type=str, default="Streaming Omni Conversation.")
    parser.add_argument("--max-post-roll-sec", type=float, default=None)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--case-ids", type=str, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    timeline_api = _import_anchorbench_timeline(args.anchorbench_root)

    if args.max_post_roll_sec is None:
        if args.mode == "clean":
            max_post_roll = 35.0 if args.task == "step" else 20.0
        else:
            max_post_roll = 15.0 if args.task == "step" else 12.0
    else:
        max_post_roll = args.max_post_roll_sec

    audio_in_name = "clean_input.wav" if args.mode == "clean" else "dynamic_input.wav"
    audio_out_name = "clean_output.wav" if args.mode == "clean" else "dynamic_output.wav"

    case_filter = {x.strip() for x in args.case_ids.split(",") if x.strip()} if args.case_ids else None
    all_cases = list_sample_dirs(args.root_dir, case_filter)
    shard_cases = [c for idx, c in enumerate(all_cases) if idx % args.num_shards == args.shard_id]

    print(
        f"[anchorbench_native_minicpm] mode={args.mode} task={args.task} "
        f"shard={args.shard_id}/{args.num_shards} cases={len(shard_cases)}/{len(all_cases)} "
        f"sys_ref_audio={args.pass_sys_ref_audio}",
        flush=True,
    )

    # Load 100% pure unmodified Official MiniCPM-o-4_5 (ZERO Gander)
    model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        init_vision=False,
        init_audio=True,
        init_tts=True,
        low_cpu_mem_usage=True,
    )
    model = model.eval().to("cuda")
    duplex = model.as_duplex()

    ref_audio_16k = None
    if args.pass_sys_ref_audio and args.ref_audio:
        ref_audio_16k, _ = librosa.load(args.ref_audio, sr=INPUT_SR, mono=True)
        ref_audio_16k = ref_audio_16k.astype(np.float32, copy=False)

    print(f"[shard {args.shard_id}] Warming up native MiniCPMODuplex...", flush=True)
    warmup_duplex(duplex, args.system_prompt, ref_audio_16k, args.ref_audio)
    print(f"[shard {args.shard_id}] Warmup complete.", flush=True)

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
            summary = run_single_case(
                duplex,
                in_wav,
                out_wav,
                system_prompt=args.system_prompt,
                ref_audio_16k=ref_audio_16k,
                ref_audio_path=args.ref_audio,
                mode=args.mode,
                max_post_roll_sec=max_post_roll,
                timeline_api=timeline_api,
            )
            done += 1
            snippet = summary["full_text"].replace("\n", " ")[:80]
            print(
                f"[shard {args.shard_id}] ({i}/{len(shard_cases)}) case={case_dir.name} "
                f"dur={summary['aligned_audio_duration_ms']/1000:.2f}s "
                f"first={summary['first_received_chunk_ms']}ms "
                f"max_late={summary['pacing_max_lateness_ms']}ms "
                f"text={snippet!r}",
                flush=True,
            )
        except Exception as exc:
            failed += 1
            print(f"[shard {args.shard_id}] ERROR case={case_dir.name}: {exc!r}", file=sys.stderr, flush=True)

    print(
        f"[anchorbench_native_minicpm] shard={args.shard_id} FINISHED: done={done}, skipped={skipped}, failed={failed}",
        flush=True,
    )
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
