#!/usr/bin/env python3
"""Mr.A AI (V2) — Pilot SFT training (4-bit QLoRA).

Trains Qwen/Qwen2.5-1.5B-Instruct on the MrA-AI/mra-reasoning-mm-en dataset
(Myanmar/English high-density reasoning, ChatML-style records) and pushes the
LoRA adapter to MrA-AI/MrA-v2-1.5B-pilot.

Designed for a free Google Colab T4 (16 GB VRAM). See configs/base_model.yaml.

Dataset record format (JSONL / HF dataset with these columns):
    {"messages": [{"role": "system|user|assistant", "content": "..."}], "lang": "my|en|mixed"}

Usage (Colab):
    !pip install -q trl peft bitsandbytes accelerate datasets transformers
    !python scripts/train_sft_qlora.py --hf-token $HF_TOKEN
The HF token needs write access to the MrA-AI org repos. Never hard-code it.
"""

import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET_REPO = "MrA-AI/mra-reasoning-mm-en"
OUTPUT_REPO = "MrA-AI/MrA-v2-1.5B-pilot"
OUTPUT_DIR = "out/mra-v2-1.5b-pilot-sft"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-token", required=True, help="HF write token for the MrA-AI org")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0, help="Debug: cap training rows (0 = all)")
    args = ap.parse_args()

    ds = load_dataset(DATASET_REPO, split="train")
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(f"Dataset rows: {len(ds)}")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto", token=args.hf_token
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, token=args.hf_token)

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    cfg = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        bf16=True,
        max_length=args.max_seq_len,
        packing=False,
        report_to=[],
        push_to_hub=True,
        hub_model_id=OUTPUT_REPO,
        hub_token=args.hf_token,
    )

    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, peft_config=peft_cfg)
    trainer.train()
    trainer.push_to_hub()
    tokenizer.push_to_hub(OUTPUT_REPO, token=args.hf_token)
    print(f"Done. Adapter pushed to https://huggingface.co/{OUTPUT_REPO}")


if __name__ == "__main__":
    main()
