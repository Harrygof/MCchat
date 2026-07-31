#!/usr/bin/env python3
"""Score one vLLM-served model on four local general-capability datasets.

Each run writes:

* ``run_config.json``: exact model, data and generation settings.
* ``<task>.jsonl``: one auditable record per question.
* ``summary.json``: task scores and category/subject breakdowns.

The evaluator is an HTTP client and does not import vLLM. Runtime requirements
are PyArrow (or ``datasets`` as a Parquet fallback), NumPy for HumanEval+, and
``math-verify`` for MATH-500.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from code_execution import ExecutionResult, execute_code


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = REPO_ROOT / "data"
TASKS = ("ceval", "mmlu_pro", "math500", "humanevalplus")
TASK_MAX_TOKENS = {
    "ceval": 32,
    "mmlu_pro": 2048,
    "math500": 2048,
    "humanevalplus": 1024,
}


@dataclass
class EvalExample:
    """A normalized example consumed by the common generation loop."""

    example_id: str
    task: str
    messages: list[dict[str, str]]
    gold: str
    group: str
    input_text: str
    metadata: dict[str, Any]


def package_version(distribution: str) -> str | None:
    """Return an installed distribution version without importing the package."""

    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a local JSONL file and fail with a useful line number."""

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON in {path}:{line_number}: {exc}") from exc
    return rows


def read_parquet(path: Path) -> list[dict[str, Any]]:
    """Read Parquet through PyArrow, falling back to Hugging Face Datasets."""

    try:
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    except ImportError:
        try:
            from datasets import Dataset
        except ImportError as exc:
            raise RuntimeError(
                "Parquet support is missing. Install either `pyarrow` or `datasets` "
                "in the Python environment used to run this script."
            ) from exc
        return Dataset.from_parquet(str(path)).to_list()


def stable_hash(messages: Sequence[dict[str, str]]) -> str:
    """Hash the exact chat messages so base/LoRA runs can be audited."""

    payload = json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def format_ceval_question(row: dict[str, Any]) -> str:
    return (
        f"{row['question']}\n"
        f"A. {row['A']}\n"
        f"B. {row['B']}\n"
        f"C. {row['C']}\n"
        f"D. {row['D']}"
    )


def format_mmlu_question(row: dict[str, Any]) -> str:
    choices = "\n".join(
        f"{chr(65 + index)}. {choice}"
        for index, choice in enumerate(row["options"])
    )
    return f"{row['question']}\n{choices}"


def load_ceval(data_root: Path) -> list[EvalExample]:
    """Load all 52 C-Eval subjects, using each subject's five dev examples."""

    root = data_root / "datasets--ceval--ceval-exam"
    test_files = sorted(root.glob("*/test-*.parquet"))
    if len(test_files) != 52:
        raise RuntimeError(f"expected 52 C-Eval test files under {root}, found {len(test_files)}")

    examples: list[EvalExample] = []
    system = (
        "你正在参加中文多学科选择题考试。请根据题目选择唯一正确选项。"
        "对于最后一道题，只输出“答案：X”，其中 X 是 A、B、C、D 之一。"
    )

    for test_file in test_files:
        subject = test_file.parent.name
        dev_files = list(test_file.parent.glob("dev-*.parquet"))
        if len(dev_files) != 1:
            raise RuntimeError(f"expected one C-Eval dev file for {subject}, found {len(dev_files)}")
        dev_rows = read_parquet(dev_files[0])
        if len(dev_rows) != 5:
            raise RuntimeError(f"expected five C-Eval dev examples for {subject}, found {len(dev_rows)}")

        few_shot_messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        for row in dev_rows:
            few_shot_messages.append(
                {"role": "user", "content": format_ceval_question(row)}
            )
            explanation = str(row.get("explanation") or "").strip()
            answer = f"答案：{row['answer']}"
            if explanation:
                answer += f"\n解析：{explanation}"
            few_shot_messages.append({"role": "assistant", "content": answer})

        for row in read_parquet(test_file):
            question = format_ceval_question(row)
            messages = [
                *few_shot_messages,
                {
                    "role": "user",
                    "content": f"{question}\n\n请只输出“答案：X”。",
                },
            ]
            examples.append(
                EvalExample(
                    example_id=f"ceval/{subject}/{row['id']}",
                    task="ceval",
                    messages=messages,
                    gold=str(row["answer"]),
                    group=subject,
                    input_text=question,
                    metadata={"subject": subject, "row_id": row["id"]},
                )
            )
    return examples


def load_mmlu_pro(data_root: Path) -> list[EvalExample]:
    """Load MMLU-Pro with the official category-specific five-shot CoT setup."""

    root = data_root / "datasets--TIGER-Lab--MMLU-Pro" / "data"
    validation_path = root / "validation-00000-of-00001.parquet"
    test_path = root / "test-00000-of-00001.parquet"
    validation = read_parquet(validation_path)
    test = read_parquet(test_path)
    if len(validation) != 70 or len(test) != 12032:
        raise RuntimeError(
            f"unexpected MMLU-Pro size: validation={len(validation)}, test={len(test)}"
        )

    demonstrations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in validation:
        demonstrations[str(row["category"])].append(row)
    if set(map(len, demonstrations.values())) != {5}:
        sizes = {category: len(rows) for category, rows in demonstrations.items()}
        raise RuntimeError(f"MMLU-Pro validation is not five-shot per category: {sizes}")

    system = (
        "You are taking a challenging multiple-choice exam. Reason carefully, "
        "then put the selected letter on the final line exactly as `Answer: X`."
    )
    examples: list[EvalExample] = []
    for row in test:
        category = str(row["category"])
        messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        for demo in demonstrations[category]:
            messages.append(
                {"role": "user", "content": format_mmlu_question(demo)}
            )
            messages.append(
                {"role": "assistant", "content": str(demo["cot_content"]).strip()}
            )
        question = format_mmlu_question(row)
        messages.append(
            {
                "role": "user",
                "content": (
                    f"{question}\n\nThink step by step. End with one line in the "
                    "format `Answer: X`, where X is one of the listed option letters."
                ),
            }
        )
        examples.append(
            EvalExample(
                example_id=f"mmlu_pro/{row['question_id']}",
                task="mmlu_pro",
                messages=messages,
                gold=str(row["answer"]),
                group=category,
                input_text=question,
                metadata={
                    "category": category,
                    "question_id": row["question_id"],
                    "source": row["src"],
                    "num_options": len(row["options"]),
                },
            )
        )
    return examples


def load_math500(data_root: Path) -> list[EvalExample]:
    """Load MATH-500 and request a boxed final answer."""

    path = data_root / "datasets--HuggingFaceH4--MATH-500" / "test.jsonl"
    rows = read_jsonl(path)
    if len(rows) != 500:
        raise RuntimeError(f"expected 500 MATH-500 rows in {path}, found {len(rows)}")

    system = "You are a careful mathematical problem solver."
    examples: list[EvalExample] = []
    for row in rows:
        problem = str(row["problem"])
        prompt = (
            "Solve the following math problem efficiently and clearly. Think step "
            "by step. Put only the final number or expression inside \\boxed{} on "
            f"the last line.\n\n{problem}"
        )
        examples.append(
            EvalExample(
                example_id=f"math500/{row['unique_id']}",
                task="math500",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                gold=str(row["answer"]),
                group=str(row["subject"]),
                input_text=problem,
                metadata={
                    "subject": row["subject"],
                    "level": row["level"],
                    "unique_id": row["unique_id"],
                },
            )
        )
    return examples


def load_humanevalplus(data_root: Path) -> list[EvalExample]:
    """Load local HumanEval+ in HumanEval-compatible JSONL format."""

    path = data_root / "datasets--evalplus--humanevalplus" / "test.jsonl"
    rows = read_jsonl(path)
    if len(rows) != 164:
        raise RuntimeError(f"expected 164 HumanEval+ rows in {path}, found {len(rows)}")

    system = (
        "Complete the requested Python function. Return only executable Python "
        "code, preferably the complete function, without explanation."
    )
    examples: list[EvalExample] = []
    for row in rows:
        prompt = str(row["prompt"])
        examples.append(
            EvalExample(
                example_id=str(row["task_id"]),
                task="humanevalplus",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                gold="pass",
                group="HumanEval+",
                input_text=prompt,
                metadata={
                    "task_id": row["task_id"],
                    "entry_point": row["entry_point"],
                    # Tests are retained in memory but never written to predictions.
                    "_test": row["test"],
                    "_prompt": prompt,
                },
            )
        )
    return examples


LOADERS: dict[str, Callable[[Path], list[EvalExample]]] = {
    "ceval": load_ceval,
    "mmlu_pro": load_mmlu_pro,
    "math500": load_math500,
    "humanevalplus": load_humanevalplus,
}


def extract_choice(text: str, allowed: str) -> str | None:
    """Extract the final multiple-choice letter without rewarding random text."""

    patterns = [
        rf"(?:最终答案|答案|Answer|Final answer)\s*(?:is)?\s*[:：]?\s*[\(（]?\s*([{allowed}])",
        rf"\\boxed\{{\s*([{allowed}])\s*\}}",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper()

    # Fallback to the final standalone allowed letter.  This is useful if the
    # model followed the "one letter only" instruction but omitted the prefix.
    matches = re.findall(rf"(?<![A-Za-z])([{allowed}])(?![A-Za-z])", text, re.IGNORECASE)
    return matches[-1].upper() if matches else None


def extract_last_boxed(text: str) -> str | None:
    """Extract the last ``\boxed{...}``, including nested LaTeX braces."""

    starts = [match.start() for match in re.finditer(r"\\boxed\s*\{", text)]
    for start in reversed(starts):
        open_brace = text.find("{", start)
        depth = 0
        for index in range(open_brace, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    return text[open_brace + 1 : index].strip()
    return None


def normalize_math_text(text: str) -> str:
    """A conservative exact-match fallback when symbolic parsing fails."""

    value = extract_last_boxed(text) or text
    value = value.strip().strip("$")
    value = value.replace(r"\left", "").replace(r"\right", "")
    value = value.replace(r"\,", "").replace(" ", "").replace("\n", "")
    return value.lower()


def grade_math(gold: str, prediction: str) -> tuple[bool, str | None]:
    """Grade MATH-500 using Math-Verify, with normalized exact match fallback."""

    try:
        from math_verify import parse, verify

        gold_parsed = parse(f"${gold}$")
        prediction_parsed = parse(prediction)
        if verify(gold_parsed, prediction_parsed):
            return True, None
    except Exception as exc:  # Parsing individual malformed answers must not stop a run.
        error = f"{type(exc).__name__}: {exc}"
    else:
        error = None

    exact = normalize_math_text(gold) == normalize_math_text(prediction)
    return exact, error


CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_program(completion: str, prompt: str, entry_point: str) -> str:
    """Normalize either a complete function or a HumanEval-style body completion."""

    matches = CODE_BLOCK_RE.findall(completion)
    candidate = (matches[0] if matches else completion).strip()

    # Chat models commonly return the complete function.  Completion models may
    # return only the indented body, in which case append it to the given prompt.
    if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", candidate):
        return candidate
    return f"{prompt.rstrip()}\n{candidate}\n"


def grade_humanevalplus(
    example: EvalExample,
    prediction: str,
    timeout: float,
    memory_limit_mb: int,
) -> tuple[bool, dict[str, Any]]:
    """Build and execute one HumanEval+ candidate."""

    entry_point = str(example.metadata["entry_point"])
    prompt = str(example.metadata["_prompt"])
    test = str(example.metadata["_test"])
    candidate = extract_python_program(prediction, prompt, entry_point)
    program = f"{candidate}\n\n{test}\n\ncheck({entry_point})\n"
    result: ExecutionResult = execute_code(
        program,
        timeout=timeout,
        maximum_memory_bytes=memory_limit_mb * 1024 * 1024,
    )
    details = result.to_dict()
    # Avoid very large/malicious printed output bloating prediction files.
    details["stdout"] = details["stdout"][-4000:]
    details["stderr"] = details["stderr"][-4000:]
    details["candidate_code"] = candidate
    return result.success, details


def score_prediction(
    example: EvalExample,
    prediction: str,
    code_timeout: float,
    code_memory_mb: int,
) -> dict[str, Any]:
    """Apply the task-specific deterministic scorer."""

    if example.task == "ceval":
        parsed = extract_choice(prediction, "A-D")
        return {
            "parsed_answer": parsed,
            "correct": parsed == example.gold,
            "parse_failed": parsed is None,
        }
    if example.task == "mmlu_pro":
        allowed = "".join(chr(65 + i) for i in range(int(example.metadata["num_options"])))
        parsed = extract_choice(prediction, re.escape(allowed))
        return {
            "parsed_answer": parsed,
            "correct": parsed == example.gold,
            "parse_failed": parsed is None,
        }
    if example.task == "math500":
        correct, grader_error = grade_math(example.gold, prediction)
        return {
            "parsed_answer": extract_last_boxed(prediction),
            "correct": correct,
            "parse_failed": extract_last_boxed(prediction) is None,
            "grader_error": grader_error,
        }
    if example.task == "humanevalplus":
        correct, details = grade_humanevalplus(
            example,
            prediction,
            timeout=code_timeout,
            memory_limit_mb=code_memory_mb,
        )
        return {
            "parsed_answer": "pass" if correct else "fail",
            "correct": correct,
            "parse_failed": False,
            "execution": details,
        }
    raise ValueError(f"unsupported task: {example.task}")


def public_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Remove large/private scoring fields before writing prediction JSONL."""

    return {key: value for key, value in metadata.items() if not key.startswith("_")}


def batched(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def show_progress(task: str, completed: int, total: int, started_at: float) -> None:
    """Render one in-place progress bar without introducing a tqdm dependency."""

    width = 30
    fraction = completed / total if total else 1.0
    filled = min(width, int(width * fraction))
    bar = "=" * filled + (">" if filled < width else "")
    bar = bar.ljust(width, ".")
    elapsed = max(time.monotonic() - started_at, 0.0)
    rate = completed / elapsed if elapsed > 0 else 0.0
    line = (
        f"\r[{task}] [{bar}] {completed}/{total} "
        f"({fraction * 100:6.2f}%) | {rate:6.2f} item/s | {elapsed:7.1f}s"
    )
    sys.stdout.write(line)
    sys.stdout.flush()
    if completed >= total:
        sys.stdout.write("\n")
        sys.stdout.flush()


def load_existing_predictions(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {str(row["id"]): row for row in read_jsonl(path)}


def summarize_records(task: str, records: list[dict[str, Any]], path: Path) -> dict[str, Any]:
    """Aggregate accuracy, parsing failures and group-level results."""

    total = len(records)
    correct = sum(bool(record["correct"]) for record in records)
    parse_failures = sum(bool(record.get("parse_failed")) for record in records)
    grouped: dict[str, list[bool]] = defaultdict(list)
    for record in records:
        grouped[str(record["group"])].append(bool(record["correct"]))
    by_group = {
        group: {
            "correct": sum(values),
            "total": len(values),
            "accuracy": sum(values) / len(values),
        }
        for group, values in sorted(grouped.items())
    }

    summary: dict[str, Any] = {
        "task": task,
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else 0.0,
        "parse_failures": parse_failures,
        "predictions_file": path.name,
        "by_group": by_group,
    }
    if task == "humanevalplus":
        execution = [record.get("execution", {}) for record in records]
        summary["execution_failures"] = {
            "timeout": sum(bool(item.get("timeout")) for item in execution),
            "memory_exceeded": sum(bool(item.get("memory_exceeded")) for item in execution),
            "other_error": sum(
                bool(item.get("error"))
                and not item.get("timeout")
                and not item.get("memory_exceeded")
                for item in execution
            ),
        }
    return summary


def api_url(base_url: str, endpoint: str) -> str:
    """Join a /v1 base URL with one OpenAI-compatible endpoint."""

    return f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"


def request_json(url: str, api_key: str, payload: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    """Issue one JSON HTTP request using only the Python standard library."""

    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    method = "GET"
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        method = "POST"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"vLLM HTTP {exc.code} from {url}: {body}") from exc
    except URLError as exc:
        raise RuntimeError(f"cannot reach vLLM at {url}: {exc.reason}") from exc


def check_vllm_server(args: argparse.Namespace) -> None:
    """Fail early when the requested served model is unavailable."""

    response = request_json(api_url(args.base_url, "models"), args.api_key, None, args.request_timeout)
    available = [str(item.get("id")) for item in response.get("data", [])]
    if args.model_name not in available:
        raise RuntimeError(
            f"model {args.model_name!r} is not served by {args.base_url}; available: {available}"
        )


def generate_one(messages: list[dict[str, str]], max_tokens: int, args: argparse.Namespace) -> str:
    """Call vLLM chat completions, retrying transient request failures."""

    payload = {
        "model": args.model_name,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": args.seed,
    }
    last_error: Exception | None = None
    for attempt in range(args.max_retries + 1):
        try:
            response = request_json(
                api_url(args.base_url, "chat/completions"), args.api_key, payload, args.request_timeout
            )
            return str(response["choices"][0]["message"]["content"] or "")
        except (RuntimeError, KeyError, IndexError, TypeError) as exc:
            last_error = exc
            if attempt == args.max_retries:
                break
            time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"vLLM request failed after retries: {last_error}") from last_error


def run_task(
    task: str,
    examples: list[EvalExample],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Generate through HTTP, score, and persist one task in batches."""

    output_path = args.output_dir / f"{task}.jsonl"
    existing = load_existing_predictions(output_path) if args.resume else {}
    pending = [example for example in examples if example.example_id not in existing]
    mode = "a" if existing else "w"
    print(
        f"[{task}] total={len(examples)}, existing={len(existing)}, "
        f"pending={len(pending)}, max_tokens={TASK_MAX_TOKENS[task]}",
        flush=True,
    )
    started_at = time.monotonic()
    initially_completed = len(examples) - len(pending)
    show_progress(task, initially_completed, len(examples), started_at)
    with output_path.open(mode, encoding="utf-8") as handle:
        for batch_number, batch in enumerate(batched(pending, args.batch_size), start=1):
            # vLLM performs continuous batching server-side; this controls the
            # number of simultaneous client requests.
            with ThreadPoolExecutor(max_workers=min(args.batch_size, len(batch))) as pool:
                predictions = list(
                    pool.map(
                        lambda example: generate_one(example.messages, TASK_MAX_TOKENS[task], args),
                        batch,
                    )
                )
            for example, prediction in zip(batch, predictions):
                score = score_prediction(
                    example,
                    prediction,
                    code_timeout=args.code_timeout,
                    code_memory_mb=args.code_memory_mb,
                )
                record = {
                    "id": example.example_id,
                    "task": task,
                    "group": example.group,
                    "input": example.input_text,
                    "prompt_sha256": stable_hash(example.messages),
                    "gold": example.gold,
                    "raw_output": prediction,
                    "metadata": public_metadata(example.metadata),
                    **score,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
            processed = min(batch_number * args.batch_size, len(pending))
            show_progress(
                task,
                initially_completed + processed,
                len(examples),
                started_at,
            )

    records = read_jsonl(output_path)
    return summarize_records(task, records, output_path)


def write_json(path: Path, value: Any) -> None:
    """Atomically write a human-readable JSON file."""

    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_tasks(value: str) -> list[str]:
    tasks = [part.strip() for part in value.split(",") if part.strip()]
    invalid = sorted(set(tasks) - set(TASKS))
    if invalid:
        raise argparse.ArgumentTypeError(f"unknown tasks: {', '.join(invalid)}")
    if not tasks:
        raise argparse.ArgumentTypeError("at least one task is required")
    return tasks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a model exposed by vLLM's OpenAI-compatible server.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model-name", required=True, help="Name passed to vllm serve.")
    parser.add_argument("--api-key", default="", help="Bearer token, if configured.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=parse_tasks, default=list(TASKS))
    parser.add_argument("--batch-size", type=int, default=32, help="Concurrent HTTP requests.")
    parser.add_argument("--limit", type=int, default=None, help="Debug: evaluate at most N rows per task.")
    parser.add_argument("--resume", action="store_true", help="Append only missing IDs to existing JSONL files.")
    parser.add_argument("--dry-run", action="store_true", help="Load data/build prompts without contacting vLLM.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--code-timeout", type=float, default=10.0)
    parser.add_argument("--code-memory-mb", type=int, default=1024)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.request_timeout <= 0:
        parser.error("--request-timeout must be positive")
    if args.max_retries < 0:
        parser.error("--max-retries cannot be negative")

    args.data_root = args.data_root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    run_config = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": args.base_url,
        "model_name": args.model_name,
        "data_root": str(args.data_root),
        "output_dir": str(args.output_dir),
        "tasks": args.tasks,
        "generation": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": {task: TASK_MAX_TOKENS[task] for task in args.tasks},
            "seed": args.seed,
        },
        "http_client": {
            "concurrency": args.batch_size,
            "request_timeout_seconds": args.request_timeout,
            "max_retries": args.max_retries,
        },
        "code_execution": {
            "timeout_seconds": args.code_timeout,
            "memory_limit_mb": args.code_memory_mb,
            "warning": "Reliability guard only; not a kernel-level security sandbox.",
        },
        "versions": {
            name: package_version(name)
            for name in ("numpy", "pyarrow", "datasets", "math-verify")
        },
        "limit_per_task": args.limit,
    }
    write_json(args.output_dir / "run_config.json", run_config)

    loaded: dict[str, list[EvalExample]] = {}
    for task in args.tasks:
        examples = LOADERS[task](args.data_root)
        if args.limit is not None:
            examples = examples[: args.limit]
        loaded[task] = examples
        print(f"[data] {task}: {len(examples)} examples", flush=True)

    if args.dry_run:
        manifest = {
            "run_config": run_config,
            "counts": {task: len(rows) for task, rows in loaded.items()},
            "samples": {
                task: {
                    "id": rows[0].example_id,
                    "group": rows[0].group,
                    "gold": rows[0].gold,
                    "input": rows[0].input_text,
                    "messages": rows[0].messages,
                }
                for task, rows in loaded.items()
                if rows
            },
        }
        write_json(args.output_dir / "dry_run.json", manifest)
        print(f"[dry-run] wrote {args.output_dir / 'dry_run.json'}")
        return 0

    # Fail before loading a large model if the requested scorer is unavailable.
    if "math500" in args.tasks and package_version("math-verify") is None:
        raise RuntimeError(
            "MATH-500 requires `math-verify`; install it in the environment used "
            "for evaluation. This script never installs packages automatically."
        )

    check_vllm_server(args)
    task_summaries: dict[str, Any] = {}
    for task in args.tasks:
        task_summaries[task] = run_task(
            task,
            loaded[task],
            args,
        )

    scores = [summary["accuracy"] for summary in task_summaries.values()]
    summary = {
        "run_config": run_config,
        "tasks": task_summaries,
        # Equal task weighting prevents the two 12k multiple-choice datasets
        # from numerically drowning out MATH-500 and HumanEval+.
        "macro_average": sum(scores) / len(scores) if scores else 0.0,
    }
    write_json(args.output_dir / "summary.json", summary)
    print(f"[done] wrote {args.output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted; completed JSONL records remain on disk.", file=sys.stderr)
        raise SystemExit(130)
