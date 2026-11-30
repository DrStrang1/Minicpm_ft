"""Shared dataset interface; transport and response handling remain model-specific."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent


def run_case(model: str, sample: Path, args: argparse.Namespace) -> bool:
    audio = sample / f"{args.prefix}input.wav"
    output = sample / f"{args.prefix}output.wav"
    log_root = sample / "logs" / (args.prefix.rstrip("_") or "default") / model
    if output.exists() and output.stat().st_size > 44 and not args.overwrite and not args.validate_only:
        # Only successful adapter runs have a completion record. Legacy outputs
        # without it must be explicitly overwritten rather than silently accepted.
        if (log_root / "completed.json").exists():
            print(f"[skip] {sample.name}: {output.name}", flush=True)
            return True
        raise FileExistsError(f"Unverified output already exists: {output}; use --overwrite")
    metadata = sample / "metadata.json"
    if args.validate_only:
        if model == "gemini":
            engine = importlib.import_module("engine")
            engine.read_and_resample_audio(audio)
        elif model == "doubao":
            engine = importlib.import_module("main")
            engine.validate_input(audio, metadata if args.mode == "interruption" else None, args.mode)
        else:
            import wave

            with wave.open(str(audio), "rb") as wav:
                if wav.getsampwidth() not in (2, 4) or not wav.getnframes():
                    raise ValueError(f"Unsupported or empty GPT WAV: {audio}")
        return True
    (log_root / "completed.json").unlink(missing_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    attempt_dir = log_root / stamp
    attempt_dir.mkdir(parents=True, exist_ok=False)
    if model == "gpt":
        command = [
            "node",
            str(BASE / "gpt/cli.js"),
            "--input",
            str(audio),
            "--output",
            str(output),
            "--model",
            args.model,
            "--metadata",
            str(metadata),
            "--events",
            str(attempt_dir / "events.jsonl"),
        ]
    elif model == "doubao":
        command = [
            sys.executable,
            str(BASE / "doubao/main.py"),
            "--audio",
            str(audio),
            "--mode",
            args.mode,
            "--metadata",
            str(metadata),
            "--output-dir",
            str(attempt_dir),
        ]
    else:
        # Use the same single-file engine as the original retry script.
        import os

        engine = importlib.import_module("engine")
        with (attempt_dir / "request.json").open("w", encoding="utf-8") as handle:
            json.dump({"input": str(audio), "mode": args.mode, "model": engine.MODEL}, handle)
        result = asyncio.run(
            engine.process_single_file(
                input_path=audio,
                output_dir=attempt_dir,
                mode=args.mode,
                api_key=os.environ["GEMINI_API_KEY"],
                overwrite=True,
                final_response_timeout_seconds=engine.FINAL_RESPONSE_TIMEOUT_SECONDS,
            )
        )
        summary = json.loads((attempt_dir / "summary.json").read_text())
        success = bool(result and not summary.get("error") and not summary.get("timed_out"))
        if success:
            (log_root / "completed.json").write_text(json.dumps({"attempt": stamp}) + "\n")
        return success
    with (attempt_dir / "cli.log").open("w", encoding="utf-8") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    success = code == 0 and output.exists() and output.stat().st_size > 44
    if success:
        (log_root / "completed.json").write_text(json.dumps({"attempt": stamp}) + "\n")
    return success


def main(model: str) -> int:
    parser = argparse.ArgumentParser(description=f"Run {model} on numbered benchmark sample folders")
    parser.add_argument("root_dir", type=Path)
    parser.add_argument("--prefix", default="dynamic_", help="Exact prefix: clean_ reads clean_input.wav")
    parser.add_argument("--workers", type=int, default=4 if model == "gpt" else 1)
    parser.add_argument("--mode", choices=("single-turn", "interruption"))
    parser.add_argument(
        "--model",
        default="gpt-realtime-2.1" if model == "gpt" else None,
        help="GPT model; Gemini/Doubao keep their engine environment/config settings",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or any(c in args.prefix for c in ("/", "\\")):
        parser.error("workers must be positive and prefix must be a filename prefix")
    if model != "gpt" and (args.workers != 1 or args.model is not None):
        parser.error("Gemini/Doubao preserve sequential sessions and their original model configuration")
    args.mode = args.mode or ("single-turn" if args.prefix == "clean_" else "interruption")
    load_dotenv(BASE.parent / ".env", override=False)
    sys.path.insert(0, str(BASE / model))
    root = args.root_dir.expanduser().resolve()
    samples = sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    if not samples:
        parser.error("No numbered sample directories")
    missing = [str(s / f"{args.prefix}input.wav") for s in samples if not (s / f"{args.prefix}input.wav").is_file()]
    if missing:
        parser.error("Missing inputs: " + ", ".join(missing))
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(run_case, model, sample, args): sample for sample in samples}
        for future in as_completed(pending):
            try:
                success = future.result()
            except Exception as exc:
                success = False
                # Avoid leaking credentials from network exception strings.
                print(f"[error] {pending[future].name}: {type(exc).__name__}", flush=True)
            failures += not success
            print(f"[{model}] {pending[future].name}: {'ok' if success else 'failed'}", flush=True)
    return 1 if failures else 0
