#!/usr/bin/env bash
#
# Run the four-dataset general-capability evaluation.
#
# Start vLLM's OpenAI-compatible server in another terminal first. This script
# is only an HTTP evaluation client and does not import vLLM.
#
# Example:
#   VLLM_BASE_URL=http://127.0.0.1:8000/v1 MODEL_NAME=eval-model \
#   OUTPUT_DIR=eval_outputs/base \
#   bash scripts/run_general_eval.sh
#
# CPU-only data/prompt validation (does not import or load vLLM):
#   DRY_RUN=1 LIMIT=2 OUTPUT_DIR=eval_outputs/dry_run \
#   bash scripts/run_general_eval.sh
#
# Extra command-line arguments are forwarded to general_eval.py, for example:
#   TASKS=ceval,mmlu_pro LIMIT=10 bash scripts/run_general_eval.sh --resume

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

VLLM_BASE_URL="${VLLM_BASE_URL:-http://127.0.0.1:8000/v1}"
MODEL_NAME="${MODEL_NAME:-/home/u2023311705/programme/MCchat/model/models--Qwen--Qwen2.5-7B-Instruct}"
VLLM_API_KEY="${VLLM_API_KEY:-}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/eval_outputs/base}"
TASKS="${TASKS:-ceval,mmlu_pro,math500,humanevalplus}"
BATCH_SIZE="${BATCH_SIZE:-32}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-600}"
MAX_RETRIES="${MAX_RETRIES:-3}"
CODE_TIMEOUT="${CODE_TIMEOUT:-10}"
CODE_MEMORY_MB="${CODE_MEMORY_MB:-1024}"

args=(
  python "${PROJECT_ROOT}/eval/general_eval.py"
  --base-url "${VLLM_BASE_URL}"
  --model-name "${MODEL_NAME}"
  --api-key "${VLLM_API_KEY}"
  --data-root "${DATA_ROOT}"
  --output-dir "${OUTPUT_DIR}"
  --tasks "${TASKS}"
  --batch-size "${BATCH_SIZE}"
  --request-timeout "${REQUEST_TIMEOUT}"
  --max-retries "${MAX_RETRIES}"
  --code-timeout "${CODE_TIMEOUT}"
  --code-memory-mb "${CODE_MEMORY_MB}"
)

if [[ -n "${LIMIT:-}" ]]; then
  args+=(--limit "${LIMIT}")
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  args+=(--dry-run)
fi

"${args[@]}" "$@"
