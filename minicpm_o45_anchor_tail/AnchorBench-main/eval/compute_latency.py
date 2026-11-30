"""Aggregate interval durations for current CORRECT/WRONG cases only."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from common import read_json, sample_directories, write_json
from get_timing import evaluation_status, paired_filenames


def durations(data: dict[str, Any], field: str) -> list[float]:
    if not isinstance(data, dict):
        raise ValueError("Latency interval JSON must contain an object")
    intervals = data[field]
    if not isinstance(intervals, list):
        raise ValueError(f"{field} must be a list")
    result = []
    for start, end in intervals:
        if any(type(x) not in {int, float} or not math.isfinite(x) for x in (start, end)):
            raise ValueError(f"Invalid interval in {field}")
        if start < 0 or end < start:
            raise ValueError(f"Invalid interval in {field}")
        result.append(end - start)
    return result


def summarize_latency(root: Path, filename: str = "dynamic_output") -> dict[str, Any]:
    interval_name = paired_filenames(filename)[2]
    samples = sample_directories(root)
    stop, response = [], []
    valid = excluded = interval_cases = stop_cases = response_cases = 0
    errors = []
    for sample in samples:
        try:
            status = evaluation_status(sample)
            if status == "INVALID":
                excluded += 1
                continue
            valid += 1
            data = read_json(sample / interval_name)
            sample_stop = durations(data, "latency_stop_list")
            sample_response = durations(data, "latency_resp_list")
            # Commit both metrics only after this case's interval file validates.
            stop.extend(sample_stop)
            response.extend(sample_response)
            interval_cases += 1
            stop_cases += bool(sample_stop)
            response_cases += bool(sample_response)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append({"sample_id": sample.name, "error": str(exc)})
    return {
        "total_cases": len(samples),
        "valid_cases": valid,
        "excluded_invalid_cases": excluded,
        "interval_cases": interval_cases,
        "stop_cases": stop_cases,
        "response_cases": response_cases,
        "stop_segments": len(stop),
        "response_segments": len(response),
        "avg_stop_latency_seconds": sum(stop) / len(stop) if stop else None,
        "avg_response_latency_seconds": sum(response) / len(response) if response else None,
        "complete": not errors,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", type=Path)
    parser.add_argument("--task", required=True, choices=("count", "step"))
    parser.add_argument("--filename", default="dynamic_output")
    args = parser.parse_args()
    result = {"task": args.task, **summarize_latency(args.root_dir, args.filename)}
    stem = paired_filenames(args.filename)[2].removesuffix("_intervals.json")
    write_json(args.root_dir / f"{stem}_summary.json", result)
    lines = [f"current task: {args.task}", "included statuses: CORRECT, WRONG"]
    lines.extend(f"{key}: {value}" for key, value in result.items() if key not in {"errors", "task"})
    (args.root_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(not result["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
