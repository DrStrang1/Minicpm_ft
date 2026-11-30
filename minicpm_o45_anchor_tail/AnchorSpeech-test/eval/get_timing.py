"""Extract VAD overlap and response intervals for CORRECT/WRONG cases only."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import read_json, sample_directories, write_json

USER_MERGE_GAP = 0.6
MODEL_MERGE_GAP = 0.5


def evaluation_status(sample: Path) -> str:
    result = read_json(sample / "evaluation_result.json")
    if not isinstance(result, dict):
        raise ValueError("evaluation_result.json must contain an object")
    status = result.get("status", result.get("tag"))
    if not isinstance(status, str) or status not in {"CORRECT", "WRONG", "INVALID"}:
        raise ValueError(f"Missing/current judgment required, got {status!r}; rejudge old five-label results first")
    if "status" in result and "tag" in result and result["status"] != result["tag"]:
        raise ValueError("Conflicting status and tag")
    return status


def paired_filenames(filename: str) -> tuple[str, str, str]:
    stem = filename.removesuffix(".wav")
    if Path(stem).name != stem or not stem:
        raise ValueError("filename must be an audio basename")
    if stem == "output":
        return "input.wav", "output.wav", "latency_intervals.json"
    if stem.endswith("_output"):
        prefix = stem.removesuffix("_output")
        return f"{prefix}_input.wav", f"{stem}.wav", f"{prefix}_latency_intervals.json"
    return "input.wav", f"{stem}.wav", f"{stem}_latency_intervals.json"


def overlaps(user: list[list[float]], model: list[list[float]]) -> list[list[float]]:
    """Match utils/get_timing.py: shortest overlap per rounded end time."""
    best = {}
    i = j = 0
    while i < len(user) and j < len(model):
        us, ue = user[i]
        ms, me = model[j]
        start, end = max(us, ms), min(ue, me)
        if end > start:
            key = round(end * 1000)
            if key not in best or end - start < best[key][1] - best[key][0]:
                best[key] = (start, end)
        if ue < me:
            i += 1
        else:
            j += 1
    return [[round(s, 3), round(e, 3)] for s, e in sorted(best.values(), key=lambda item: item[1])]


def response_gaps(user: list[list[float]], model: list[list[float]]) -> list[list[float]]:
    """Match utils/get_timing.py: next model start strictly after user end."""
    best = {}
    for _, user_end in user:
        start = next((s for s, _ in model if s > user_end), None)
        if start is None:
            continue
        key = round(start * 1000)
        candidate = [round(user_end, 3), round(start, 3)]
        if key not in best or candidate[0] > best[key][0]:
            best[key] = candidate
    return sorted(best.values(), key=lambda interval: interval[1])


def process_sample(sample: Path, filename: str) -> bool:
    if evaluation_status(sample) == "INVALID":
        return False
    # Reuse the project's audio loading and Silero VAD; timing uses the
    # reference script's merge gaps, rather than build_metadata's 0.8 seconds.
    from build_metadata import load_wav, merge_short_gaps, silero_segments

    input_name, output_name, result_name = paired_filenames(filename)
    user = merge_short_gaps(silero_segments(load_wav(sample / input_name)), USER_MERGE_GAP)
    model = merge_short_gaps(silero_segments(load_wav(sample / output_name)), MODEL_MERGE_GAP)
    write_json(sample / result_name, {
        "latency_stop_list": overlaps(user, model),
        "latency_resp_list": response_gaps(user, model),
    })
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", type=Path)
    parser.add_argument("--filename", default="dynamic_output")
    args = parser.parse_args()
    paired_filenames(args.filename)
    # Small CPU VAD calls do not benefit from large BLAS thread pools.
    import torch

    torch.set_num_threads(1)
    written = excluded = 0
    errors = []
    for sample in sample_directories(args.root_dir):
        try:
            if process_sample(sample, args.filename):
                written += 1
            else:
                excluded += 1
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            errors.append(sample.name)
            print(f"{sample.name}: ERROR {exc}", flush=True)
    print(f"intervals written={written} excluded_invalid={excluded} errors={errors}", flush=True)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
