#!/usr/bin/env python3
"""Evaluate the local CMExam test split through a vLLM HTTP server."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import ProxyHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST = ROOT / "data" / "datasets--fzkuji--CMExam" / "test.json"
DEFAULT_MODEL = str(ROOT / "model" / "models--Qwen--Qwen2.5-7B-Instruct")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
    return rows


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def show_progress(done: int, total: int, started: float) -> None:
    width = 30
    ratio = done / total if total else 1.0
    filled = min(width, int(width * ratio))
    bar = ("=" * filled + (">" if filled < width else "")).ljust(width, ".")
    elapsed = max(time.monotonic() - started, 0.0)
    rate = done / elapsed if elapsed else 0.0
    sys.stdout.write(
        f"\r[cmexam] [{bar}] {done}/{total} ({ratio * 100:6.2f}%) "
        f"| {rate:6.2f} item/s | {elapsed:7.1f}s"
    )
    sys.stdout.flush()
    if done >= total:
        print()


def normalize_answer(text: str, allowed: list[str]) -> str | None:
    letters = re.findall(r"[A-E]", text.upper())
    if not letters or not set(letters) <= set(allowed):
        return None
    return "".join(label for label in allowed if label in set(letters))


def extract_answer(text: str, allowed: list[str]) -> str | None:
    patterns = [
        r"(?:最终答案|答案|Answer|Final answer)\s*(?:is)?\s*[:：]?\s*([A-E](?:\s*[,，、/和与]?\s*[A-E])*)",
        r"\\boxed\{\s*([A-E](?:\s*[,，、/和与]?\s*[A-E])*)\s*\}",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            answer = normalize_answer(matches[-1], allowed)
            if answer is not None:
                return answer
    compact = re.sub(r"[\s,，、/和与;；。.!！()（）\[\]]", "", text)
    if re.fullmatch(r"[A-E]+", compact, flags=re.IGNORECASE):
        return normalize_answer(compact, allowed)
    return None


def request_json(
    url: str, api_key: str, payload: dict[str, Any] | None, timeout: float
) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    method = "GET"
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, ensure_ascii=False).encode()
        method = "POST"
    request = Request(url, data=data, headers=headers, method=method)
    host = (urlparse(url).hostname or "").lower()
    # Force localhost requests to bypass HTTP_PROXY/ALL_PROXY.
    opener = build_opener(ProxyHandler({})) if host in {
        "127.0.0.1", "localhost", "::1"
    } else build_opener()
    try:
        with opener.open(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except HTTPError as exc:
        body = exc.read().decode(errors="replace")
        raise RuntimeError(f"vLLM HTTP {exc.code}: {body}") from exc
    except URLError as exc:
        raise RuntimeError(f"cannot reach vLLM at {url}: {exc.reason}") from exc


def endpoint(base_url: str, name: str) -> str:
    return f"{base_url.rstrip('/')}/{name}"


def generate(messages: list[dict[str, str]], args: argparse.Namespace) -> str:
    payload = {
        "model": args.model_name,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
    }
    last_error: Exception | None = None
    for attempt in range(args.max_retries + 1):
        try:
            response = request_json(
                endpoint(args.base_url, "chat/completions"),
                args.api_key,
                payload,
                args.request_timeout,
            )
            return str(response["choices"][0]["message"]["content"] or "")
        except (RuntimeError, KeyError, IndexError, TypeError) as exc:
            last_error = exc
            if attempt == args.max_retries:
                break
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"vLLM request failed after retries: {last_error}") from last_error


def prepare(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    examples, invalid = [], []
    system = (
        "你正在参加中文医学选择题考试。题目可能是单选或多选。"
        "不要解释，只输出答案：X；多选字母连写，例如答案：ABCE。"
    )
    for line_number, row in enumerate(rows, 1):
        try:
            options = row["Options"]
            labels = [str(option["key"]).strip().upper() for option in options]
            choices = "\n".join(
                f"{label}. {str(option['value']).strip()}"
                for label, option in zip(labels, options)
            )
            question = f"{str(row['Question']).strip()}\n{choices}"
            gold = normalize_answer(str(row.get("Answer") or ""), labels)
        except (KeyError, TypeError) as exc:
            invalid.append({"line": line_number, "reason": str(exc)})
            continue
        if gold is None:
            invalid.append({
                "line": line_number,
                "reason": "gold answer is empty or outside available options",
                "raw_answer": row.get("Answer"),
            })
            continue
        examples.append({
            "id": f"cmexam/test/{line_number}",
            "line": line_number,
            "question": question,
            "allowed": labels,
            "gold": gold,
            "answer_type": "multiple_choice" if len(gold) > 1 else "single_choice",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": question + "\n\n请只输出答案，不要解释。"},
            ],
        })
    return examples, invalid


def metric(rows: list[dict[str, Any]]) -> dict[str, Any]:
    correct = sum(bool(row["correct"]) for row in rows)
    return {
        "correct": correct,
        "total": len(rows),
        "accuracy": correct / len(rows) if rows else 0.0,
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(
        description="Evaluate CMExam using a localhost vLLM service.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    value.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    value.add_argument("--model-name", default=DEFAULT_MODEL)
    value.add_argument("--api-key", default="")
    value.add_argument("--test-file", type=Path, default=DEFAULT_TEST)
    value.add_argument("--output-dir", type=Path, required=True)
    value.add_argument("--batch-size", type=int, default=32)
    value.add_argument("--max-tokens", type=int, default=32)
    value.add_argument("--request-timeout", type=float, default=600)
    value.add_argument("--max-retries", type=int, default=3)
    value.add_argument("--seed", type=int, default=42)
    value.add_argument("--limit", type=int)
    value.add_argument("--resume", action="store_true")
    value.add_argument("--dry-run", action="store_true")
    return value


def main() -> int:
    args = parser().parse_args()
    if args.batch_size <= 0 or args.max_tokens <= 0:
        raise ValueError("batch-size and max-tokens must be positive")
    args.test_file = args.test_file.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = read_jsonl(args.test_file)
    examples, invalid = prepare(dataset)
    if args.limit is not None:
        examples = examples[: args.limit]
    config = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": args.base_url,
        "model_name": args.model_name,
        "test_file": str(args.test_file),
        "dataset_rows": len(dataset),
        "evaluable_rows": len(examples),
        "invalid_rows": invalid,
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "concurrency": args.batch_size,
        "localhost_proxy_bypass": True,
    }
    write_json(args.output_dir / "run_config.json", config)
    if args.dry_run:
        write_json(args.output_dir / "dry_run.json", {
            "run_config": config,
            "sample": examples[0] if examples else None,
        })
        print(f"[dry-run] dataset={len(dataset)}, evaluable={len(examples)}, invalid={len(invalid)}")
        return 0

    models = request_json(
        endpoint(args.base_url, "models"), args.api_key, None, args.request_timeout
    )
    available = [str(item.get("id")) for item in models.get("data", [])]
    if args.model_name not in available:
        raise RuntimeError(f"model {args.model_name!r} not served; available: {available}")

    output = args.output_dir / "predictions.jsonl"
    existing = {
        str(row["id"]): row for row in read_jsonl(output)
    } if args.resume and output.exists() else {}
    pending = [row for row in examples if row["id"] not in existing]
    mode = "a" if existing else "w"
    started = time.monotonic()
    initial = len(examples) - len(pending)
    print(
        f"[cmexam] dataset={len(dataset)}, evaluable={len(examples)}, "
        f"invalid={len(invalid)}, existing={initial}, pending={len(pending)}"
    )
    show_progress(initial, len(examples), started)

    with output.open(mode, encoding="utf-8") as handle:
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start : start + args.batch_size]
            with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                predictions = list(pool.map(lambda row: generate(row["messages"], args), batch))
            for example, prediction in zip(batch, predictions):
                parsed = extract_answer(prediction, example["allowed"])
                handle.write(json.dumps({
                    "id": example["id"],
                    "source_line": example["line"],
                    "question": example["question"],
                    "answer_type": example["answer_type"],
                    "gold": example["gold"],
                    "raw_output": prediction,
                    "parsed_answer": parsed,
                    "correct": parsed == example["gold"],
                    "parse_failed": parsed is None,
                }, ensure_ascii=False) + "\n")
                handle.flush()
            show_progress(initial + min(start + len(batch), len(pending)), len(examples), started)

    records = read_jsonl(output)
    single = [row for row in records if row["answer_type"] == "single_choice"]
    multiple = [row for row in records if row["answer_type"] == "multiple_choice"]
    summary = {
        "run_config": config,
        "overall": metric(records),
        "single_choice": metric(single),
        "multiple_choice": metric(multiple),
        "parse_failures": sum(bool(row["parse_failed"]) for row in records),
        "predictions_file": output.name,
    }
    write_json(args.output_dir / "summary.json", summary)
    overall = summary["overall"]
    print(f"[done] ACC={overall['accuracy']:.4f} ({overall['correct']}/{overall['total']})")
    print(f"[done] wrote {args.output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted; rerun with --resume.", file=sys.stderr)
        raise SystemExit(130)
