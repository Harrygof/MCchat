#!/usr/bin/env python3
"""LoRA supervised fine-tuning of Qwen2.5-Instruct on local CMExam data."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "model" / "models--Qwen--Qwen2.5-7B-Instruct"
DEFAULT_TRAIN = ROOT / "data" / "datasets--fzkuji--CMExam" / "train.json"
DEFAULT_VALID = ROOT / "data" / "datasets--fzkuji--CMExam" / "valid.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "cmexam_lora"
SYSTEM_PROMPT = (
    "你是一名中文医学考试助手。题目可能是单选题或多选题，"
    "请给出所有正确选项并进行解析。"
)
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read the CMExam files, which are JSONL despite their .json suffix."""

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
    return rows


def normalize_gold(value: Any, labels: list[str]) -> str | None:
    """Normalize single/multiple labels into option order."""

    compact = re.sub(r"[\s,，、/和与;；]+", "", str(value or "").upper())
    if not compact or re.fullmatch(r"[A-E]+", compact) is None:
        return None
    selected = set(compact)
    if not selected <= set(labels):
        return None
    return "".join(label for label in labels if label in selected)


def clean_rows(
    rows: list[dict[str, Any]],
    split: str,
    remove_duplicates: bool,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Validate fields, normalize labels, and optionally remove exact duplicates."""

    cleaned: list[dict[str, str]] = []
    seen: set[tuple[Any, ...]] = set()
    stats = {
        "raw": len(rows),
        "kept": 0,
        "invalid": 0,
        "duplicates": 0,
        "single_choice": 0,
        "multiple_choice": 0,
    }

    for line_number, row in enumerate(rows, start=1):
        try:
            question = str(row["Question"]).strip()
            explanation = str(row["Explanation"]).strip()
            options = row["Options"]
            if not question or not explanation or not isinstance(options, list) or not options:
                raise ValueError("empty question, explanation, or options")
            labels = [str(option["key"]).strip().upper() for option in options]
            values = [str(option["value"]).strip() for option in options]
            if len(labels) != len(set(labels)) or any(not value for value in values):
                raise ValueError("duplicate option labels or empty option")
            gold = normalize_gold(row.get("Answer"), labels)
            if gold is None:
                raise ValueError("answer is empty or outside available options")
        except (KeyError, TypeError, ValueError):
            stats["invalid"] += 1
            continue

        signature = (question, tuple(zip(labels, values)))
        if remove_duplicates and signature in seen:
            stats["duplicates"] += 1
            continue
        seen.add(signature)

        choices = "\n".join(
            f"{label}. {value}" for label, value in zip(labels, values)
        )
        cleaned.append(
            {
                "id": f"{split}/{line_number}",
                "user": f"{question}\n{choices}",
                # Put the label first so short answer-only evaluation remains robust.
                "assistant": f"答案：{gold}\n解析：{explanation}",
            }
        )
        stats[
            "multiple_choice" if len(gold) > 1 else "single_choice"
        ] += 1

    stats["kept"] = len(cleaned)
    return cleaned, stats


class CMExamSFTDataset(Dataset):
    """Lazily tokenize chats and mask all non-assistant tokens from the loss."""

    def __init__(
        self,
        records: list[dict[str, str]],
        tokenizer,
        max_length: int,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _input_ids(encoded: Any) -> list[int]:
        """Handle list returns from Transformers 4 and BatchEncoding from 5."""

        if isinstance(encoded, dict):
            encoded = encoded["input_ids"]
        elif hasattr(encoded, "input_ids"):
            encoded = encoded.input_ids
        if isinstance(encoded, torch.Tensor):
            encoded = encoded.tolist()
        if encoded and isinstance(encoded[0], list):
            if len(encoded) != 1:
                raise RuntimeError("expected one chat, received a tokenized batch")
            encoded = encoded[0]
        return list(encoded)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        record = self.records[index]
        prompt_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": record["user"]},
        ]
        full_messages = [
            *prompt_messages,
            {"role": "assistant", "content": record["assistant"]},
        ]
        prompt_ids = self._input_ids(
            self.tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        input_ids = self._input_ids(
            self.tokenizer.apply_chat_template(
                full_messages,
                tokenize=True,
                add_generation_prompt=False,
            )
        )
        if input_ids[: len(prompt_ids)] != prompt_ids:
            raise RuntimeError(
                "chat template prefix mismatch; cannot build a safe assistant-only loss mask"
            )

        input_ids = input_ids[: self.max_length]
        assistant_start = min(len(prompt_ids), len(input_ids))
        labels = [-100] * assistant_start + input_ids[assistant_start:]
        if not any(label != -100 for label in labels):
            raise RuntimeError(
                f"max length {self.max_length} removed the full assistant target "
                f"for record {record['id']}"
            )
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }


@dataclass
class AssistantOnlyCollator:
    """Dynamically right-pad inputs while keeping padding outside the loss."""

    pad_token_id: int

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        maximum = max(len(feature["input_ids"]) for feature in features)
        input_ids, attention_mask, labels = [], [], []
        for feature in features:
            padding = maximum - len(feature["input_ids"])
            input_ids.append(
                feature["input_ids"] + [self.pad_token_id] * padding
            )
            attention_mask.append(feature["attention_mask"] + [0] * padding)
            labels.append(feature["labels"] + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a PEFT LoRA adapter on CMExam.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--valid-file", type=Path, default=DEFAULT_VALID)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--dataloader-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--disable-tf32", action="store_true")
    return parser


def positive_arguments(args: argparse.Namespace) -> None:
    for name in (
        "max_seq_length",
        "epochs",
        "learning_rate",
        "train_batch_size",
        "eval_batch_size",
        "gradient_accumulation_steps",
        "lora_r",
        "lora_alpha",
        "logging_steps",
        "eval_steps",
        "save_steps",
        "save_total_limit",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if not 0.0 <= args.warmup_ratio < 1.0:
        raise ValueError("--warmup-ratio must be in [0, 1)")
    if args.dataloader_workers < 0:
        raise ValueError("--dataloader-workers cannot be negative")


def main() -> int:
    args = build_parser().parse_args()
    positive_arguments(args)
    for path, name in (
        (args.model_path, "model path"),
        (args.train_file, "train file"),
        (args.valid_file, "valid file"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{name} does not exist: {path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Qwen2.5-7B LoRA training")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("the selected GPU does not support BF16; use --precision fp16")

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_records, train_stats = clean_rows(
        read_jsonl(args.train_file), "train", remove_duplicates=True
    )
    valid_records, valid_stats = clean_rows(
        read_jsonl(args.valid_file), "valid", remove_duplicates=False
    )
    print(f"[data] train: {train_stats}", flush=True)
    print(f"[data] valid: {valid_stats}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
        ),
    )
    model.print_trainable_parameters()

    train_dataset = CMExamSFTDataset(
        train_records, tokenizer, args.max_seq_length
    )
    valid_dataset = CMExamSFTDataset(
        valid_records, tokenizer, args.max_seq_length
    )

    # Transformers 5 deprecates warmup_ratio. Preserve the requested 3% warmup
    # while passing an explicit optimizer-step count instead.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    samples_per_rank = math.ceil(len(train_dataset) / world_size)
    batches_per_epoch = math.ceil(samples_per_rank / args.train_batch_size)
    updates_per_epoch = math.ceil(
        batches_per_epoch / args.gradient_accumulation_steps
    )
    total_update_steps = math.ceil(updates_per_epoch * args.epochs)
    warmup_steps = math.ceil(total_update_steps * args.warmup_ratio)
    print(
        f"[train] total_update_steps={total_update_steps}, "
        f"warmup_steps={warmup_steps}, world_size={world_size}",
        flush=True,
    )

    training_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.train_batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "logging_strategy": "steps",
        "logging_steps": args.logging_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "save_total_limit": args.save_total_limit,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "bf16": args.precision == "bf16",
        "fp16": args.precision == "fp16",
        "tf32": not args.disable_tf32,
        "gradient_checkpointing": True,
        "optim": "adamw_torch_fused",
        "dataloader_num_workers": args.dataloader_workers,
        "remove_unused_columns": False,
        # Validation only needs loss; retaining vocabulary-sized logits for
        # 6,810 examples would waste substantial host/GPU memory.
        "prediction_loss_only": True,
        "ddp_find_unused_parameters": False,
        "report_to": "none",
        "seed": args.seed,
        "data_seed": args.seed,
    }
    # Transformers renamed evaluation_strategy to eval_strategy. Supporting both
    # keeps this script usable across common recent training environments.
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in parameters:
        training_kwargs["eval_strategy"] = "steps"
    else:
        training_kwargs["evaluation_strategy"] = "steps"
    # These options exist in Transformers 4.x but were removed in 5.x.
    # Safetensors is already the default in 5.x; dynamic padding remains active
    # even when its old length-grouped sampler option is unavailable.
    if "group_by_length" in parameters:
        training_kwargs["group_by_length"] = True
    if "save_safetensors" in parameters:
        training_kwargs["save_safetensors"] = True
    training_args = TrainingArguments(**training_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=AssistantOnlyCollator(tokenizer.pad_token_id),
    )
    resume: str | bool | None = args.resume_from_checkpoint
    if resume == "latest":
        resume = True
    result = trainer.train(resume_from_checkpoint=resume)
    trainer.log_metrics("train", result.metrics)
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()

    model.config.use_cache = True
    final_adapter = args.output_dir / "final_adapter"
    trainer.save_model(str(final_adapter))

    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(final_adapter)
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        total = sum(parameter.numel() for parameter in model.parameters())
        summary = {
            "model_path": str(args.model_path.resolve()),
            "train_file": str(args.train_file.resolve()),
            "valid_file": str(args.valid_file.resolve()),
            "final_adapter": str(final_adapter.resolve()),
            "train_data": train_stats,
            "valid_data": valid_stats,
            "trainable_parameters": trainable,
            "total_parameters": total,
            "trainable_fraction": trainable / total,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_metric": trainer.state.best_metric,
            "train_metrics": result.metrics,
            "effective_batch_size": (
                args.train_batch_size
                * args.gradient_accumulation_steps
                * training_args.world_size
            ),
        }
        (args.output_dir / "training_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[done] final adapter: {final_adapter}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
