#!/usr/bin/env bash
# Evaluate CMExam through a separately started localhost vLLM server.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

VLLM_BASE_URL="${VLLM_BASE_URL:-http://127.0.0.1:8000/v1}"
MODEL_NAME="${MODEL_NAME:-/home/u2023311705/programme/MCchat/model/models--Qwen--Qwen2.5-7B-Instruct}"
VLLM_API_KEY="${VLLM_API_KEY:-}"
TEST_FILE="${TEST_FILE:-${PROJECT_ROOT}/data/datasets--fzkuji--CMExam/test.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/eval_outputs/cmexam}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_TOKENS="${MAX_TOKENS:-32}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-600}"
MAX_RETRIES="${MAX_RETRIES:-3}"

args=(
  python "${PROJECT_ROOT}/eval/cmexam_eval.py"
  --base-url "${VLLM_BASE_URL}"
  --model-name "${MODEL_NAME}"
  --api-key "${VLLM_API_KEY}"
  --test-file "${TEST_FILE}"
  --output-dir "${OUTPUT_DIR}"
  --batch-size "${BATCH_SIZE}"
  --max-tokens "${MAX_TOKENS}"
  --request-timeout "${REQUEST_TIMEOUT}"
  --max-retries "${MAX_RETRIES}"
)

if [[ -n "${LIMIT:-}" ]]; then
  args+=(--limit "${LIMIT}")
fi
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  args+=(--dry-run)
fi

"${args[@]}" "$@"
