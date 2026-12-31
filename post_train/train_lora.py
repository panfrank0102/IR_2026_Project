#!/usr/bin/env python3
"""LoRA SFT trainer for IR2026 multi-turn tool-use trajectories.

Key design guarantees (matching course post-training requirements):
- Input: filtered trajectories from `datas/train.jsonl` ONLY (`sft_train.jsonl`).
- Supervision: strict assistant-only loss masking (`label = -100` for system,
  user, and tool-response tokens; only assistant tool calls and final JSON
  answers contribute to cross-entropy loss).
- Outputs: inspectable PEFT LoRA adapter (`adapter_model.safetensors`,
  `adapter_config.json`), plus `train_config.json` and `train_summary.json`.

Example:
    python3 post_train/train_lora.py --config post_train/configs/qwen3_4b_lora.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IGNORE_INDEX = -100
CHATML_ASSISTANT_START = "<|im_start|>assistant\n"
CHATML_IM_END = "<|im_end|>"


def _find_chatml_assistant_char_spans(full_text: str) -> list[tuple[int, int]]:
    """Return (start_char, end_char) spans of assistant content + <|im_end|> in ChatML."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    start_marker = CHATML_ASSISTANT_START
    end_marker = CHATML_IM_END
    while True:
        idx = full_text.find(start_marker, cursor)
        if idx < 0:
            break
        content_start = idx + len(start_marker)
        end_idx = full_text.find(end_marker, content_start)
        if end_idx < 0:
            spans.append((content_start, len(full_text)))
            break
        content_end = end_idx + len(end_marker)
        spans.append((content_start, content_end))
        cursor = content_end
    return spans


def _apply_template_safe(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    add_generation_prompt: bool,
) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if tools:
        kwargs["tools"] = tools
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("tools", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def build_assistant_only_labels(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tokenizer: Any,
    max_seq_len: int = 16384,
    final_turn_weight: float = 1.0,
) -> dict[str, Any]:
    """Tokenize a multi-turn tool conversation and mask all non-assistant tokens.

    Optionally upweights the final assistant turn (final JSON answer + doc_ids)
    by `final_turn_weight` so multi-turn `<tool_call>` turns do not drown out
    stopping and final-answer supervision.

    Returns dict with `input_ids`, `attention_mask`, `labels`, `loss_weights`,
    `truncated`, `total_tokens`, and `supervised_tokens`.
    """
    full_text = _apply_template_safe(tokenizer, messages, tools, add_generation_prompt=False)
    chatml_spans = _find_chatml_assistant_char_spans(full_text)

    input_ids: list[int]
    labels: list[int]
    loss_weights: list[float]

    if chatml_spans:
        last_span_idx = len(chatml_spans) - 1
        # Fast & exact char-offset mapping for ChatML (Qwen2.5 / Qwen3).
        used_offsets = False
        try:
            encoded = tokenizer(
                full_text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
            )
            offsets = encoded.get("offset_mapping")
            if offsets is not None and len(offsets) == len(encoded["input_ids"]):
                input_ids = list(encoded["input_ids"])
                labels = [IGNORE_INDEX] * len(input_ids)
                loss_weights = [0.0] * len(input_ids)
                for tok_idx, (t_start, t_end) in enumerate(offsets):
                    matched_span: int | None = None
                    if t_end <= t_start:
                        for span_i, (s, e) in enumerate(chatml_spans):
                            if s <= t_start < e:
                                matched_span = span_i
                                break
                    else:
                        for span_i, (s, e) in enumerate(chatml_spans):
                            if t_start >= s and t_end <= e:
                                matched_span = span_i
                                break
                    if matched_span is not None:
                        labels[tok_idx] = input_ids[tok_idx]
                        loss_weights[tok_idx] = final_turn_weight if matched_span == last_span_idx else 1.0
                used_offsets = True
        except Exception:
            used_offsets = False

        if not used_offsets:
            # Fallback: tokenize slice-by-slice along exact ChatML boundaries.
            input_ids = []
            labels = []
            loss_weights = []
            pos = 0
            for span_i, (s, e) in enumerate(chatml_spans):
                if s > pos:
                    prefix_ids = tokenizer.encode(full_text[pos:s], add_special_tokens=False)
                    input_ids.extend(prefix_ids)
                    labels.extend([IGNORE_INDEX] * len(prefix_ids))
                    loss_weights.extend([0.0] * len(prefix_ids))
                asst_ids = tokenizer.encode(full_text[s:e], add_special_tokens=False)
                w = final_turn_weight if span_i == last_span_idx else 1.0
                input_ids.extend(asst_ids)
                labels.extend(asst_ids)
                loss_weights.extend([w] * len(asst_ids))
                pos = e
            if pos < len(full_text):
                tail_ids = tokenizer.encode(full_text[pos:], add_special_tokens=False)
                input_ids.extend(tail_ids)
                labels.extend([IGNORE_INDEX] * len(tail_ids))
                loss_weights.extend([0.0] * len(tail_ids))
    else:
        # Generic fallback for non-ChatML templates using incremental chat-template prefixes.
        input_ids = list(tokenizer.encode(full_text, add_special_tokens=False))
        labels = [IGNORE_INDEX] * len(input_ids)
        loss_weights = [0.0] * len(input_ids)
        asst_indices = [idx for idx, msg in enumerate(messages) if msg.get("role") == "assistant"]
        last_asst_idx = asst_indices[-1] if asst_indices else -1
        for idx in asst_indices:
            prefix_text = _apply_template_safe(tokenizer, messages[:idx], tools, add_generation_prompt=True)
            turn_text = _apply_template_safe(tokenizer, messages[: idx + 1], tools, add_generation_prompt=False)
            start_tok = len(tokenizer.encode(prefix_text, add_special_tokens=False))
            end_tok = len(tokenizer.encode(turn_text, add_special_tokens=False))
            w = final_turn_weight if idx == last_asst_idx else 1.0
            for tok_idx in range(start_tok, min(end_tok, len(input_ids))):
                labels[tok_idx] = input_ids[tok_idx]
                loss_weights[tok_idx] = w

    truncated = len(input_ids) > max_seq_len
    if truncated:
        input_ids = input_ids[:max_seq_len]
        labels = labels[:max_seq_len]
        loss_weights = loss_weights[:max_seq_len]

    supervised = sum(1 for y in labels if y != IGNORE_INDEX)
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "loss_weights": loss_weights,
        "truncated": truncated,
        "total_tokens": len(input_ids),
        "supervised_tokens": supervised,
    }


def load_sft_dataset(data_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with data_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj.get("messages"), list):
                raise ValueError(f"{data_path}:{line_no}: missing 'messages' list")
            rows.append(obj)
    if not rows:
        raise ValueError(f"SFT dataset is empty: {data_path}")
    return rows


def load_config(path: Path | None) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
        "data_path": "post_train/data/filtered/sft_train.jsonl",
        "output_dir": "post_train/checkpoints/qwen3-4b-ir-lora",
        "max_seq_len": 16384,
        "epochs": 3,
        "learning_rate": 5e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "max_grad_norm": 1.0,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "lora_target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "bf16": True,
        "gradient_checkpointing": True,
        "attn_implementation": "flash_attention_2",
        "seed": 2026,
        "logging_steps": 1,
        "save_each_epoch": True,
        "final_turn_weight": 1.0,
    }
    if path is not None:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        defaults.update(loaded)
    return defaults


def _resolve_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (ROOT / path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "post_train" / "configs" / "qwen3_4b_lora.json")
    parser.add_argument("--model", dest="model_name_or_path")
    parser.add_argument("--data", dest="data_path")
    parser.add_argument("--output-dir")
    parser.add_argument("--max-seq-len", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", dest="learning_rate", type=float)
    parser.add_argument("--grad-accum", dest="gradient_accumulation_steps", type=int)
    parser.add_argument("--lora-r", type=int)
    parser.add_argument("--lora-alpha", type=int)
    parser.add_argument("--lora-dropout", type=float)
    parser.add_argument("--final-turn-weight", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Tokenize and verify assistant-only loss masking statistics without running training.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config if args.config and args.config.is_file() else None)
    for key in (
        "model_name_or_path",
        "data_path",
        "output_dir",
        "max_seq_len",
        "epochs",
        "learning_rate",
        "gradient_accumulation_steps",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "final_turn_weight",
        "seed",
    ):
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val

    data_path = _resolve_path(cfg["data_path"])
    output_dir = _resolve_path(cfg["output_dir"])
    raw_rows = load_sft_dataset(data_path)

    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
            set_seed,
        )
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise SystemExit(
            f"Missing training dependency ({exc}). Install GPU training packages first:\n"
            "  pip install -r post_train/requirements_train.txt"
        ) from exc

    set_seed(int(cfg["seed"]))
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name_or_path"], trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    encoded_examples: list[dict[str, Any]] = []
    truncated_count = 0
    skipped_zero_sup = 0
    total_tokens = 0
    supervised_tokens = 0

    for row in raw_rows:
        item = build_assistant_only_labels(
            messages=row["messages"],
            tools=row.get("tools"),
            tokenizer=tokenizer,
            max_seq_len=int(cfg["max_seq_len"]),
            final_turn_weight=float(cfg.get("final_turn_weight", 1.0)),
        )
        if item["supervised_tokens"] == 0:
            skipped_zero_sup += 1
            continue
        truncated_count += int(item["truncated"])
        total_tokens += item["total_tokens"]
        supervised_tokens += item["supervised_tokens"]
        encoded_examples.append(item)

    data_report = {
        "raw_examples": len(raw_rows),
        "usable_examples": len(encoded_examples),
        "skipped_zero_supervised": skipped_zero_sup,
        "truncated_examples": truncated_count,
        "max_seq_len": int(cfg["max_seq_len"]),
        "total_tokens": total_tokens,
        "supervised_assistant_tokens": supervised_tokens,
        "supervised_token_ratio": round(supervised_tokens / total_tokens, 4) if total_tokens else 0.0,
        "mean_tokens_per_example": round(total_tokens / len(encoded_examples), 1) if encoded_examples else 0.0,
    }
    print("[train_lora] Tokenization & Assistant-Only Masking Report:")
    print(json.dumps(data_report, ensure_ascii=False, indent=2))

    if not encoded_examples:
        raise RuntimeError("No usable training examples with supervised assistant tokens.")
    if args.dry_run:
        return 0

    class TrajectoryDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]]):
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            it = self.items[idx]
            return {
                "input_ids": it["input_ids"],
                "attention_mask": it["attention_mask"],
                "labels": it["labels"],
                "loss_weights": it["loss_weights"],
            }

    pad_id = int(tokenizer.pad_token_id)

    def collate_fn(features: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        # Pad up to multiple of 8 for Tensor Core efficiency.
        max_len = int(math.ceil(max_len / 8.0) * 8)
        batch_input_ids = []
        batch_attention = []
        batch_labels = []
        batch_weights = []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [pad_id] * pad_len)
            batch_attention.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [IGNORE_INDEX] * pad_len)
            batch_weights.append(f["loss_weights"] + [0.0] * pad_len)
        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "loss_weights": torch.tensor(batch_weights, dtype=torch.float32),
        }

    dtype = torch.bfloat16 if (cfg["bf16"] and torch.cuda.is_available()) else torch.float16
    model_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "trust_remote_code": True,
    }
    attn_impl = cfg.get("attn_implementation")
    if attn_impl:
        model_kwargs["attn_implementation"] = attn_impl

    def _load_model(kwargs: dict[str, Any]):
        try:
            return AutoModelForCausalLM.from_pretrained(
                cfg["model_name_or_path"], use_kernels=False, **kwargs
            )
        except TypeError:
            try:
                return AutoModelForCausalLM.from_pretrained(cfg["model_name_or_path"], **kwargs)
            except TypeError:
                legacy = dict(kwargs)
                legacy["torch_dtype"] = legacy.pop("dtype")
                return AutoModelForCausalLM.from_pretrained(cfg["model_name_or_path"], **legacy)

    try:
        model = _load_model(model_kwargs)
    except Exception as exc:
        if "attn_implementation" in model_kwargs and model_kwargs["attn_implementation"] == "flash_attention_2":
            print(f"[train_lora] flash_attention_2 unavailable ({exc}); falling back to sdpa.")
            model_kwargs["attn_implementation"] = "sdpa"
            model = _load_model(model_kwargs)
        else:
            raise

    model.config.use_cache = False
    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        target_modules=list(cfg["lora_target_modules"]),
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    steps_per_epoch = max(
        1,
        math.ceil(
            len(encoded_examples)
            / (int(cfg["per_device_train_batch_size"]) * int(cfg["gradient_accumulation_steps"]))
        ),
    )
    total_optim_steps = max(1, int(math.ceil(steps_per_epoch * float(cfg["epochs"]))))
    warmup_steps = max(1, int(round(total_optim_steps * float(cfg["warmup_ratio"]))))

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=float(cfg["epochs"]),
        per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]),
        learning_rate=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        max_grad_norm=float(cfg["max_grad_norm"]),
        bf16=bool(cfg["bf16"] and torch.cuda.is_available()),
        fp16=bool((not cfg["bf16"]) and torch.cuda.is_available()),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        logging_steps=int(cfg["logging_steps"]),
        save_strategy="epoch" if cfg.get("save_each_epoch", True) else "no",
        save_total_limit=int(cfg["epochs"]) + 1,
        seed=int(cfg["seed"]),
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    use_weighted_loss = abs(float(cfg.get("final_turn_weight", 1.0)) - 1.0) > 1e-6

    class WeightedAssistantTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            loss_weights = inputs.pop("loss_weights", None)
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            per_tok_loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=IGNORE_INDEX,
                reduction="none",
            ).view(shift_labels.shape)
            if use_weighted_loss and loss_weights is not None:
                shift_w = loss_weights[..., 1:].to(per_tok_loss.dtype)
                valid_w = shift_w * (shift_labels != IGNORE_INDEX).to(per_tok_loss.dtype)
                loss = (per_tok_loss * valid_w).sum() / valid_w.sum().clamp_min(1.0)
            else:
                valid = (shift_labels != IGNORE_INDEX).to(per_tok_loss.dtype)
                loss = (per_tok_loss * valid).sum() / valid.sum().clamp_min(1.0)
            return (loss, outputs) if return_outputs else loss

    trainer = WeightedAssistantTrainer(
        model=model,
        args=training_args,
        train_dataset=TrajectoryDataset(encoded_examples),
        data_collator=collate_fn,
    )

    started = time.monotonic()
    train_output = trainer.train()
    wall_seconds = round(time.monotonic() - started, 2)

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary = {
        "model_name_or_path": cfg["model_name_or_path"],
        "output_dir": str(output_dir),
        "data_report": data_report,
        "train_runtime_seconds": wall_seconds,
        "global_step": int(train_output.global_step),
        "training_loss": round(float(train_output.training_loss), 6),
        "log_history": trainer.state.log_history,
    }
    (output_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[train_lora] Done in {wall_seconds}s. Adapter saved to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
