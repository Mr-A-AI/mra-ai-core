#!/usr/bin/env python3
"""Mr.A AI (V2) — Pilot SFT training (4-bit QLoRA).

Trains Qwen/Qwen2.5-1.5B-Instruct on the MrA-AI/mra-reasoning-mm-en dataset
(Myanmar/English high-density reasoning, ChatML-style records) and pushes the
LoRA adapter to MrA-AI/MrA-v2-1.5B-pilot.

Designed for a free Google Colab T4 (16 GB VRAM). See configs/base_model.yaml.

Dataset record format (JSONL / HF dataset):
    {"messages": [{"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}]}
Each record is converted to prompt/completion form (see to_prompt_completion)
so the loss is completion-only, per the approved recipe (plan §2.4):
gradient checkpointing on, paged AdamW, completion-only loss.

Usage (Colab):
    !pip install -q trl peft bitsandbytes accelerate datasets transformers
    !python scripts/train_sft_qlora.py --output-dir <drive-outputs-folder>
    # Later sessions (checkpoints are saved every --save-steps steps in the
    # same output dir; this resumes from the latest one):
    !python scripts/train_sft_qlora.py --output-dir <drive-outputs-folder> --resume
The HF write token (--hf-token) is optional: it is only used to push the
finished adapter to MrA-AI/MrA-v2-1.5B-pilot. The dataset and the base model
are public, and checkpoints are written to --output-dir either way.
Never hard-code a token.
"""

import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# --- T4 patch (PROVEN in the live run; do not remove) -----------------------
# TRL 1.19.0's chunked-logprob kernel has a bf16->fp32 addmm path that needs
# CUDA compute capability >= 8.0; the Tesla T4 is CC 7.5. Setting
# _MM_OUT_DTYPE = False switches the kernel to its own fp32 fallback — the
# loss math is unchanged. This is what lets the recipe keep bf16 compute on
# the T4. (The fp16-compute variant crashed at the first optimizer step:
# GradScaler "_amp_foreach_non_finite_check_and_unscale_cuda not implemented
# for BFloat16".) Guarded to pre-8.0 GPUs; newer GPUs keep the stock kernel.
import trl.kernels.chunked_logprob

if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
    trl.kernels.chunked_logprob._MM_OUT_DTYPE = False

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET_REPO = "MrA-AI/mra-reasoning-mm-en"
OUTPUT_REPO = "MrA-AI/MrA-v2-1.5B-pilot"
OUTPUT_DIR = "out/mra-v2-1.5b-pilot-sft"


def to_prompt_completion(example):
    """Split a {"messages": [...]} record into prompt/completion columns.

    Plan §2.4 requires completion-only loss (loss on the response only).
    TRL's assistant_only_loss cannot provide it here: it needs
    {% generation %} markers in the chat template, and Qwen2.5's stock
    template has none. In prompt/completion form TRL instead builds a
    completion_mask during tokenization, and SFTConfig
    (completion_only_loss=True) folds that mask into the labels
    (prompt tokens -> -100), so only response tokens contribute to the loss.
    """
    messages = example["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-token", default=None,
                    help="HF write token for the MrA-AI org (optional: only used to push the adapter to the Hub)")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--per-device-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8,
                    help="Effective batch = per-device-bs x grad-accum (approved recipe: 4 x 8 = 32)")
    ap.add_argument("--output-dir", default=OUTPUT_DIR,
                    help="Checkpoint/output folder (point at a mounted Drive folder in Colab)")
    ap.add_argument("--limit", type=int, default=0, help="Debug: cap training rows (0 = all)")
    ap.add_argument("--save-steps", type=int, default=250,
                    help="Checkpoint every N steps (all checkpoints are kept; training spans several Colab sessions)")
    ap.add_argument("--resume", action="store_true",
                    help="Resume from the latest checkpoint in --output-dir (sessions 2+)")
    args = ap.parse_args()

    ds = load_dataset(DATASET_REPO, data_files="sft_75k.jsonl", split="train")
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    ds = ds.map(to_prompt_completion, remove_columns=ds.column_names,
                desc="Splitting messages into prompt/completion")
    print(f"Dataset rows: {len(ds)}")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,  # bf16 compute (proven live recipe); the T4/CC 7.5 kernel issue is fixed by the chunked-logprob patch at the top of this file — do NOT "fix" it with fp16 (crashed at the first optimizer step)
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
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # 3% of total steps (transformers >= 5 removed warmup_ratio)
        logging_steps=10,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=None,
        bf16=True,
        fp16=False,
        max_length=args.max_seq_len,
        packing=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_32bit",
        completion_only_loss=True,
        report_to=[],
        push_to_hub=bool(args.hf_token),
        hub_model_id=OUTPUT_REPO,
        hub_token=args.hf_token,
    )

    print("Effective config (plan §2.4): "
          f"epochs={cfg.num_train_epochs}, lr={cfg.learning_rate}, "
          f"max_length={cfg.max_length}, "
          f"effective_batch={cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps} "
          f"({cfg.per_device_train_batch_size} x {cfg.gradient_accumulation_steps}), "
          f"gradient_checkpointing={cfg.gradient_checkpointing}, "
          f"optim={cfg.optim}, completion_only_loss={cfg.completion_only_loss}, "
          f"save_steps={cfg.save_steps}, resume={args.resume}")

    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, peft_config=peft_cfg)
    if args.resume:
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    if args.hf_token:
        trainer.push_to_hub()
        tokenizer.push_to_hub(OUTPUT_REPO, token=args.hf_token)
        print(f"Done. Adapter pushed to https://huggingface.co/{OUTPUT_REPO}")
    else:
        print(f"Done. No --hf-token given, Hub push skipped; "
              f"adapter checkpoints are saved in {args.output_dir}")


if __name__ == "__main__":
    main()
