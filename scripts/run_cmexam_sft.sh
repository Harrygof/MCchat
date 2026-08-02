#!/usr/bin/env bash
# Train a Qwen2.5-7B-Instruct LoRA adapter on CMExam train.json.
# CUDA_VISIBLE_DEVICES is intentionally left to the caller.

set -euo pipefail

# Do not silently import packages from ~/.local when this Conda environment is
# missing a dependency. This makes environment problems fail clearly.
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/model/models--Qwen--Qwen2.5-7B-Instruct}"
TRAIN_FILE="${TRAIN_FILE:-${PROJECT_ROOT}/data/datasets--fzkuji--CMExam/train.json}"
VALID_FILE="${VALID_FILE:-${PROJECT_ROOT}/data/datasets--fzkuji--CMExam/valid.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/outputs/cmexam_lora}"

MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-2048}"
EPOCHS="${EPOCHS:-2}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-16}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
EVAL_STEPS="${EVAL_STEPS:-500}"
SAVE_STEPS="${SAVE_STEPS:-500}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-0}"
SEED="${SEED:-42}"
PRECISION="${PRECISION:-bf16}"
NUM_GPUS="${NUM_GPUS:-1}"

train_args=(
  "${PROJECT_ROOT}/training/sft/train_cmexam_lora.py"
  --model-path "${MODEL_PATH}"
  --train-file "${TRAIN_FILE}"
  --valid-file "${VALID_FILE}"
  --output-dir "${OUTPUT_DIR}"
  --max-seq-length "${MAX_SEQ_LENGTH}"
  --epochs "${EPOCHS}"
  --learning-rate "${LEARNING_RATE}"
  --train-batch-size "${TRAIN_BATCH_SIZE}"
  --eval-batch-size "${EVAL_BATCH_SIZE}"
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}"
  --lora-r "${LORA_R}"
  --lora-alpha "${LORA_ALPHA}"
  --lora-dropout "${LORA_DROPOUT}"
  --warmup-ratio "${WARMUP_RATIO}"
  --weight-decay "${WEIGHT_DECAY}"
  --max-grad-norm "${MAX_GRAD_NORM}"
  --logging-steps "${LOGGING_STEPS}"
  --eval-steps "${EVAL_STEPS}"
  --save-steps "${SAVE_STEPS}"
  --save-total-limit "${SAVE_TOTAL_LIMIT}"
  --dataloader-workers "${DATALOADER_WORKERS}"
  --seed "${SEED}"
  --precision "${PRECISION}"
)

if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  train_args+=(--resume-from-checkpoint "${RESUME_FROM_CHECKPOINT}")
fi
if [[ "${TRUST_REMOTE_CODE:-0}" == "1" ]]; then
  train_args+=(--trust-remote-code)
fi
if [[ "${DISABLE_TF32:-0}" == "1" ]]; then
  train_args+=(--disable-tf32)
fi

if (( NUM_GPUS > 1 )); then
  torchrun --standalone --nproc-per-node "${NUM_GPUS}" "${train_args[@]}" "$@"
else
  python "${train_args[@]}" "$@"
fi
