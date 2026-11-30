"""Judge interruption anchors from aligned transcripts for either benchmark task."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from common import PROJECT_ROOT, load_environment, read_json, required_environment, sample_directories, write_json

STATUSES = ("CORRECT", "WRONG", "INVALID")
COUNT_FIELDS = {"status", "anchor_position", "anchor_item", "reported_anchor_position", "reported_item"}


def parse_result(content: str, task: str) -> dict[str, Any]:
    result = json.loads(content)
    fields = COUNT_FIELDS if task == "count" else {"status", "reason"}
    if not isinstance(result, dict) or set(result) != fields:
        raise ValueError(f"Judge must return exactly {sorted(fields)}")
    label = result["status"]
    if label not in STATUSES:
        raise ValueError(f"Unsupported judgment: {label}")
    if task == "step":
        if not isinstance(result["reason"], str) or not result["reason"].strip():
            raise ValueError("Judge reason must be a nonempty string")
    else:
        for field in ("anchor_position", "reported_anchor_position"):
            if result[field] is not None and (type(result[field]) is not int or result[field] < 0):
                raise ValueError(f"{field} must be a nonnegative integer or null")
        for field in ("anchor_item", "reported_item"):
            if result[field] is not None and not isinstance(result[field], str):
                raise ValueError(f"{field} must be a string or null")
        if label == "INVALID" and any(result[f] is not None for f in COUNT_FIELDS - {"status"}):
            raise ValueError("INVALID requires null anchor/item fields")
        if label in {"CORRECT", "WRONG"}:
            a, r = result["anchor_position"], result["reported_anchor_position"]
            if a is None or r is None or ((r == a or r == a - 1) != (label == "CORRECT")):
                raise ValueError("Judgment contradicts its anchor positions")
    return result


def summarize(records: list[dict[str, Any]], total: int) -> dict[str, Any]:
    counts = {status: sum(r.get("status") == status for r in records) for status in STATUSES}
    denominator = total - counts["INVALID"]
    complete = sum(counts.values()) == total
    return {
        "total": total,
        "category_counts": counts,
        "complete": complete,
        "correct": counts["CORRECT"],
        "valid_cases": denominator,
        "accuracy": counts["CORRECT"] / denominator if complete and denominator else None,
    }


def input_paths(sample: Path, task: str) -> tuple[Path, Path]:
    source = sample / ("dynamic_input.json" if task == "count" else "metadata.json")
    target = sample / ("dynamic_output.json" if task == "count" else "dynamic_output_metadata.json")
    return source, target


def evaluate_sample(sample: Path, args: argparse.Namespace, prompt: str, config: dict[str, Any]) -> dict[str, Any]:
    from openai import OpenAI

    record: dict[str, Any] = {"sample_id": sample.name, "status": "ERROR"}
    try:
        source, target = input_paths(sample, args.task)
        payload = {"sample_id": sample.name, "input": read_json(source), "output": read_json(target)}
        with OpenAI(
            api_key=required_environment("JUDGE_API_KEY"),
            base_url=config["base_url"],
            timeout=config["timeout"],
            max_retries=0,
        ) as client:
            for attempt in range(args.retries + 1):
                try:
                    response = client.chat.completions.create(
                        model=config["model"],
                        messages=[
                            {
                                "role": "user",
                                "content": prompt.rstrip()
                                + "\n\nInput JSON to evaluate:\n"
                                + json.dumps(payload, ensure_ascii=False),
                            }
                        ],
                        max_completion_tokens=config["max_completion_tokens"],
                    )
                    content = response.choices[0].message.content or ""
                    result = parse_result(content, args.task)
                    record.update(status=result["status"], judgment=result)
                    break
                except Exception as exc:
                    if getattr(exc, "status_code", None) in {401, 403} or attempt == args.retries:
                        raise
                    time.sleep(min(2**attempt, 30))
    except Exception as exc:
        record.update(status="ERROR", error_type=type(exc).__name__)
        if isinstance(exc, (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError)):
            record["error"] = str(exc)
    write_json(sample / "evaluation_result.json", record.get("judgment", record))
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", type=Path, help="Directory containing numbered sample folders")
    parser.add_argument("--task", required=True, choices=("count", "step"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=2, help="Additional attempts for request/parse failures")
    args = parser.parse_args()
    if args.workers < 1 or args.retries < 0:
        parser.error("workers must be positive; retries must be nonnegative")
    load_environment()
    args.root_dir = args.root_dir.expanduser().resolve()
    dirs = sample_directories(args.root_dir)
    prompt_path = PROJECT_ROOT / "eval" / "prompt" / f"anchor_{args.task}_release.txt"
    prompt = prompt_path.read_text(encoding="utf-8")
    required_environment("JUDGE_API_KEY")
    config = {
        "model": required_environment("JUDGE_MODEL"),
        "base_url": required_environment("JUDGE_BASE_URL"),
        "max_completion_tokens": int(os.getenv("JUDGE_MAX_TOKENS", "5096")),
        "timeout": float(os.getenv("JUDGE_TIMEOUT", "120")),
        "task": args.task,
    }
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(evaluate_sample, sample, args, prompt, config): sample for sample in dirs}
        for future in as_completed(futures):
            record = future.result()
            records.append(record)
            print(f"[{len(records)}/{len(dirs)}] {record['sample_id']}: {record['status']}", flush=True)
    summary = summarize(records, len(dirs))
    write_json(args.root_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
