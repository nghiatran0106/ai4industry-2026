#!/usr/bin/env python3
"""
Task-Specialized QLoRA Fine-Tuning Pipeline for AI4Industry Challenge 2026 (Colab Pro GPU).
Specializes a <= 7B model (Qwen/Qwen2.5-7B-Instruct or Qwen/Qwen3-4B) strictly for:
  1. Vietnamese Industrial Communication Networks (Hoang Minh Son, 2006 - 5 chapters)
  2. Ultra-compact Answer-First JSON output (45-120 tokens -> <1.0s inference on L40S FP8!)
  3. Accurate handling of Single-Choice, Multi-Select (independent A/B/C/D checks), True/False, and Calculations

IMPORTANT:
  - Training data is synthesized strictly from textbook chunks (`data/index/chunks.json`)
  - Strictly excludes and deduplicates against `sample_questions.docx` and `data/eval/golden_dataset.json`
    (100% compliant with Competition Rule Article 7: zero hard-coding or leakage).

Usage on Colab Pro (T4 / L4 / A100):
    pip install -q peft trl bitsandbytes datasets accelerate
    python scripts/colab_finetune_lora.py --base-model Qwen/Qwen2.5-7B-Instruct --train-jsonl data/train/sft_mcq.jsonl
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from trl import SFTTrainer


def load_sft_dataset(jsonl_path: Path, tokenizer) -> Dataset:
    records = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        messages = item["messages"]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        records.append({"text": text})
    return Dataset.from_list(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--train-jsonl", required=True, help="JSONL file with chat messages format")
    parser.add_argument("--out-dir", default="/content/lora_ai4i_2026")
    parser.add_argument("--merged-dir", default="", help="Optional path to save merged HF weights for vLLM")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    args = parser.parse_args()

    major, _ = torch.cuda.get_device_capability() if torch.cuda.is_available() else (7, 5)
    compute_dtype = torch.bfloat16 if major >= 8 else torch.float16

    print(f"Loading tokenizer & 4-bit QLoRA base model: {args.base_model} (dtype={compute_dtype})")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    ds = load_sft_dataset(Path(args.train_jsonl), tokenizer)
    print(f"Loaded {len(ds)} SFT training examples from {args.train_jsonl}")

    train_args = TrainingArguments(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.08,
        logging_steps=10,
        save_strategy="epoch",
        bf16=(major >= 8),
        fp16=(major < 8),
        optim="paged_adamw_8bit",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=train_args,
    )
    trainer.train()
    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print(f"Saved specialized LoRA adapter -> {args.out_dir}")

    if args.merged_dir:
        print(f"Merging LoRA weights into full precision model -> {args.merged_dir}...")
        del model, trainer
        torch.cuda.empty_cache()
        from peft import PeftModel

        base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=compute_dtype, device_map="auto")
        merged = PeftModel.from_pretrained(base, args.out_dir).merge_and_unload()
        merged.save_pretrained(args.merged_dir)
        tokenizer.save_pretrained(args.merged_dir)
        print(f"Merged model ready for zero-overhead vLLM FP8 deployment: {args.merged_dir}")


if __name__ == "__main__":
    main()
