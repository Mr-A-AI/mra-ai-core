#!/usr/bin/env python3
"""Mr.A AI (V2) — Stage-1 BASELINE evaluation of the UNMODIFIED base model.

Measures Qwen/Qwen2.5-1.5B-Instruct exactly as published (no fine-tuning),
so the post-SFT run can be compared against the CEO-approved gates in
foundation/DRAFT_PLAN.md §2.5:

    SFT gate:  FLORES-200 devtest chrF++ (EN->MY and MY->EN) improves over base
               HumanEval >= base - 2   (published base: 61.6)
               GSM8K     >= base - 3   (published base: 73.2)
               language-discipline pass-rate >= 95%
               (Burmese chat win-rate vs base is a paired human judgement and
                is NOT part of this automated baseline; the 20 raw Burmese
                chat answers saved here are the base side of that comparison.)

Measurements (all greedy decoding, bf16 weights — the published figures come
from full-precision eval, so we do NOT use the 4-bit training quantisation):
    1. FLORES-200 devtest chrF++ EN->MY and MY->EN (sacrebleu, word_order=2)
    2. HumanEval pass@1 (164 problems)
    3. GSM8K test accuracy on a fixed 300-problem subset (seed 42)
    4. Language-discipline probe: 60 fresh prompts, script-based language check
    5. Burmese chat spot-check: 20 fresh prompts, raw answers saved for review

FLORES-200 source (no token / login needed), tried in order:
    1. Self-hosted plain-text copies in our own HF dataset repo
       (MrA-AI/mra-reasoning-mm-en, eval/ folder) — reliable from Colab.
    2. The official NLLB release tarball at dl.fbaipublicfiles.com
       (facebookresearch/flores200): devtest/eng_Latn.devtest and
       devtest/mya_Mymr.devtest (1,012 sentences each).
    3. The HF dataset "facebook/flores" (gated — last resort only).
FLORES-200 is CC BY-SA 4.0 (Meta) and is used EVALUATION-ONLY, never for
training. Every eval step is failure-isolated: a step that raises records
{"error": ...} in the results JSON and the remaining steps still run.

HumanEval source (no token / login needed), tried in order:
    1. Self-hosted copy of the official problems file in our own HF dataset
       repo (eval/ folder) — the datasets library's openai_humaneval loader
       builds an invalid HF URI in the Colab environment (HfUriError), so
       the raw JSONL is fetched directly instead.
    2. HF dataset "openai_humaneval" via load_dataset (fallback).
HumanEval is MIT (OpenAI) and is used EVALUATION-ONLY, never for training.

Designed for a free Google Colab T4 (16 GB). Target total runtime < ~60 min:
translation is batched, generation lengths are capped (HumanEval/GSM8K 512
tokens, probes 256, chat 384).

Colab usage:
    !pip install -q transformers accelerate datasets sacrebleu human-eval
    !python scripts/eval_baseline.py
Smoke test:
    !python scripts/eval_baseline.py --flores-limit 40 --gsm-n 20 --skip humaneval,chat
"""

import argparse
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FLORES_TARBALL_URL = "https://dl.fbaipublicfiles.com/flores200/dataset/flores200_dataset.tar.gz"
# Self-hosted FLORES-200 devtest copies (our own public dataset repo, eval/
# folder). Plain-text resolve URLs — no token, and reachable from Colab
# (the NLLB tarball host 403s some Colab IPs and facebook/flores is gated).
FLORES_SELF_HOSTED = {
    "eng_Latn": "https://huggingface.co/datasets/MrA-AI/mra-reasoning-mm-en/resolve/main/eval/flores200_devtest_eng_Latn.txt",
    "mya_Mymr": "https://huggingface.co/datasets/MrA-AI/mra-reasoning-mm-en/resolve/main/eval/flores200_devtest_mya_Mymr.txt",
}
# Self-hosted HumanEval problems file (same repo, eval/ folder) — the
# datasets library's openai_humaneval loader raises HfUriError in the Colab
# environment, so the raw JSONL is fetched directly. Plain resolve URL, no
# token needed.
HUMANEVAL_SELF_HOSTED = "https://huggingface.co/datasets/MrA-AI/mra-reasoning-mm-en/resolve/main/eval/humaneval_problems.jsonl"

# Published reference figures for Qwen2.5-1.5B-Instruct (Qwen2.5 tech report /
# model card). Our harness numbers may differ slightly; the gates in plan
# §2.5 are written against these published base figures.
PUBLISHED = {"humaneval_pass@1": 61.6, "gsm8k_acc": 73.2}

# Gate thresholds from DRAFT_PLAN.md §2.5 (evaluated on the POST-SFT model;
# this baseline run supplies the "base" column).
GATES = {
    "flores_en_my_chrf++": "must improve over this base score",
    "flores_my_en_chrf++": "must improve over this base score",
    "humaneval_pass@1": ">= base - 2  (published base 61.6)",
    "gsm8k_acc": ">= base - 3  (published base 73.2)",
    "language_probe_pass_rate": ">= 95%",
}


# ---------------------------------------------------------------------------
# Model loading + batched greedy generation
# ---------------------------------------------------------------------------

def load_model(model_id=BASE_MODEL):
    """Load the base model in bf16 (eval fidelity) on the available GPU."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"  # required for batched decoder generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    return model, tokenizer


def chat_prompt(tokenizer, user_text):
    """Render one user turn through the model's own chat template."""
    msgs = [{"role": "user", "content": user_text}]
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )


@torch.no_grad()
def generate_batch(model, tokenizer, prompts, max_new_tokens, batch_size=16):
    """Greedy-generate for a list of full prompt strings; returns completions."""
    outputs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy everywhere in this baseline
            pad_token_id=tokenizer.pad_token_id,
        )
        for j, seq in enumerate(gen):
            new_tokens = seq[enc["input_ids"].shape[1] :]
            outputs.append(tokenizer.decode(new_tokens, skip_special_tokens=True))
        print(f"    generated {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return outputs


# ---------------------------------------------------------------------------
# 1) FLORES-200 devtest chrF++ (EN<->MY)
# ---------------------------------------------------------------------------

def load_flores_devtest(limit=0):
    """Return (english_sentences, burmese_sentences) for FLORES-200 devtest.

    Sources, tried in order (all public, no token); the returned data shape
    is identical regardless of which source succeeds:
      1. Self-hosted copies in our own HF dataset repo (eval/ folder) —
         plain-text resolve URLs; the reliable route from Colab.
      2. Official NLLB tarball at dl.fbaipublicfiles.com (its host 403s
         some Colab IPs, which is why it is no longer primary).
      3. HF dataset "facebook/flores" (config "all", split "devtest") —
         gated, so only a last resort.
    """

    def finish(en, my, source):
        if not (en and my and len(en) == len(my)):
            raise RuntimeError(f"FLORES load via {source}: files missing or length mismatch")
        print(f"  FLORES source: {source} ({len(en)} sentence pairs)")
        return (en[:limit] if limit else en), (my[:limit] if limit else my)

    # 1) Self-hosted plain-text files (our own dataset repo, eval/ folder).
    try:
        en = urllib.request.urlopen(FLORES_SELF_HOSTED["eng_Latn"], timeout=300).read().decode("utf-8").splitlines()
        my = urllib.request.urlopen(FLORES_SELF_HOSTED["mya_Mymr"], timeout=300).read().decode("utf-8").splitlines()
        return finish(en, my, "self-hosted HF repo eval/ files (MrA-AI/mra-reasoning-mm-en)")
    except Exception as exc:
        print(f"  self-hosted route failed ({exc}); trying the official NLLB tarball")

    # 2) Official NLLB tarball.
    try:
        print(f"  downloading FLORES-200 tarball: {FLORES_TARBALL_URL}")
        blob = urllib.request.urlopen(FLORES_TARBALL_URL, timeout=300).read()
        en, my = None, None
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            for member in tar.getmembers():
                if member.name.endswith("devtest/eng_Latn.devtest"):
                    en = tar.extractfile(member).read().decode("utf-8").splitlines()
                elif member.name.endswith("devtest/mya_Mymr.devtest"):
                    my = tar.extractfile(member).read().decode("utf-8").splitlines()
        return finish(en, my, "official NLLB tarball")
    except Exception as exc:
        print(f"  tarball route failed ({exc}); falling back to HF facebook/flores")

    # 3) HF dataset mirror (last resort; gated).
    from datasets import load_dataset

    ds = load_dataset("facebook/flores", "all", split="devtest", trust_remote_code=True)
    en = [row["sentence_eng_Latn"] for row in ds]
    my = [row["sentence_mya_Mymr"] for row in ds]
    return finish(en, my, "HF facebook/flores")


def eval_flores(model, tokenizer, limit=0):
    from sacrebleu.metrics import CHRF

    en, my = load_flores_devtest(limit)
    chrf = CHRF(word_order=2)  # word_order=2 == chrF++

    def translate(texts, instruction):
        prompts = [
            chat_prompt(tokenizer, f"{instruction}\n\n{t}") for t in texts
        ]
        # Short sentences: batch 32, cap 256 new tokens.
        return [o.strip() for o in generate_batch(model, tokenizer, prompts, 256, batch_size=32)]

    print("  EN->MY ...")
    hyps_en_my = translate(en, "Translate the following English text into Burmese (Myanmar). Output only the translation, in Burmese script.")
    score_en_my = chrf.corpus_score(hyps_en_my, [my]).score

    print("  MY->EN ...")
    hyps_my_en = translate(my, "Translate the following Burmese (Myanmar) text into English. Output only the translation.")
    score_my_en = chrf.corpus_score(hyps_my_en, [en]).score

    return {
        "sentences": len(en),
        "en_to_my_chrf++": round(score_en_my, 2),
        "my_to_en_chrf++": round(score_my_en, 2),
    }


# ---------------------------------------------------------------------------
# 2) HumanEval pass@1
# ---------------------------------------------------------------------------

HUMANEVAL_STOPS = ["\nclass ", "\ndef ", "\n#", "\nif __name__", "\nprint("]


def truncate_completion(text):
    """Cut a raw completion at the first stop marker (official-harness style)."""
    cut = len(text)
    for stop in HUMANEVAL_STOPS:
        idx = text.find(stop)
        if idx != -1:
            cut = min(cut, idx)
    return text[:cut]


def builtin_humaneval_check(prompt, completion, test, entry_point, timeout=10):
    """Sandboxed fallback harness: run prompt+completion+test in a subprocess."""
    program = prompt + completion + "\n\n" + test + f"\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "candidate.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(program)
        try:
            proc = subprocess.run(
                [sys.executable, path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
            )
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def load_humaneval_problems():
    """Return the 164 HumanEval problems as a list of plain dicts.

    Sources, tried in order (public, no token); the returned shape is
    identical either way (dicts carrying task_id / prompt /
    canonical_solution / test / entry_point — the fields the evaluator
    below consumes):
      1. Self-hosted copy in our own HF dataset repo (eval/ folder) — the
         datasets library's openai_humaneval loader builds an invalid HF
         URI in the Colab environment (HfUriError), so the raw JSONL is
         fetched directly instead.
      2. HF dataset "openai_humaneval" via load_dataset (fallback).
    """
    try:
        raw = urllib.request.urlopen(HUMANEVAL_SELF_HOSTED, timeout=300).read().decode("utf-8")
        problems = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if len(problems) != 164:
            raise RuntimeError(f"self-hosted HumanEval: expected 164 problems, got {len(problems)}")
        print("  HumanEval source: self-hosted HF repo eval/ file (MrA-AI/mra-reasoning-mm-en)")
        return problems
    except Exception as exc:
        print(f"  self-hosted HumanEval route failed ({exc}); falling back to load_dataset")

    from datasets import load_dataset

    ds = load_dataset("openai_humaneval", split="test")  # 164 problems, public
    return [dict(row) for row in ds]


def eval_humaneval(model, tokenizer):
    problems = load_humaneval_problems()
    prompts = [row["prompt"] for row in problems]
    # Raw completion format (no chat template) — the standard HumanEval setup.
    raw = generate_batch(model, tokenizer, prompts, 512, batch_size=8)
    completions = [truncate_completion(o) for o in raw]

    # Prefer the official human_eval evaluator when it is installed.
    harness = "builtin subprocess harness (10s timeout per problem)"
    passed = None
    try:
        from human_eval.evaluation import evaluate_functional_correctness

        samples = [
            {"task_id": row["task_id"], "completion": comp}
            for row, comp in zip(problems, completions)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            sample_file = os.path.join(tmp, "samples.jsonl")
            with open(sample_file, "w", encoding="utf-8") as fh:
                for s in samples:
                    fh.write(json.dumps(s) + "\n")
            results = evaluate_functional_correctness(
                sample_file=sample_file, k=[1], n_workers=4, timeout=10.0
            )
        passed = int(round(results["pass@1"] * len(problems)))
        harness = "official human_eval package (evaluate_functional_correctness, k=[1])"
    except Exception as exc:
        print(f"  official human_eval unavailable ({exc}); using builtin harness")

    if passed is None:
        passed = sum(
            builtin_humaneval_check(row["prompt"], comp, row["test"], row["entry_point"])
            for row, comp in zip(problems, completions)
        )
    return {
        "problems": len(problems),
        "passed": passed,
        "pass@1": round(100.0 * passed / len(problems), 2),
        "harness": harness,
    }


# ---------------------------------------------------------------------------
# 3) GSM8K (300-problem subset, seed 42)
# ---------------------------------------------------------------------------

def extract_final_number(text):
    """Last number in the text (commas/decimals tolerated), or None."""
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def eval_gsm8k(model, tokenizer, n=300, seed=42):
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")  # 1,319 problems
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    prompts = [
        chat_prompt(
            tokenizer,
            row["question"]
            + "\n\nSolve step by step, then give the final answer on its own line as: #### <number>",
        )
        for row in ds
    ]
    outs = generate_batch(model, tokenizer, prompts, 512, batch_size=16)
    correct = 0
    for row, out in zip(ds, outs):
        gold = float(row["answer"].split("####")[-1].strip().replace(",", ""))
        pred = extract_final_number(out)
        if pred is not None and abs(pred - gold) < 1e-4:
            correct += 1
    return {
        "problems": len(ds),
        "subset": f"test split shuffled with seed {seed}, first {len(ds)}",
        "correct": correct,
        "accuracy": round(100.0 * correct / len(ds), 2),
    }


# ---------------------------------------------------------------------------
# 4) Language-discipline probe (60 fresh prompts, written for this eval)
# ---------------------------------------------------------------------------
# Topics mirror the discipline training slice's distribution (everyday life,
# health, study, money, phones/tech, travel) but every prompt is written
# fresh here — no training record is copied. "expected" is the language the
# answer must be in: the prompt's own language, or its dominant language for
# the code-switched set.

PROBES_MY = [  # Burmese-only prompts -> answer must be Burmese
    ("မနက်စာ စားဖို့ အာဟာရပြည့်ဝတဲ့ အစားအစာ ငါးမျိုး ပြောပြပါ။", "my"),
    ("မိုးရာသီမှာ အိမ်မှာ စိုထိုင်းမှုနည်းအောင် ဘယ်လိုလုပ်ရမလဲ။", "my"),
    ("ကလေးတွေ ဖုန်းအချိန်ကြာကြာ ကြည့်တာကို ဘယ်လိုလျှော့ချရမလဲ။", "my"),
    ("ဆန်ကို မှိုမတက်အောင် ဘယ်လို သိမ်းဆည်းရမလဲ။", "my"),
    ("စာမေးပွဲနီးရင် စာကို ထိထိရောက်ရောက် ဘယ်လို ပြန်ကျက်ရမလဲ။", "my"),
    ("ခရီးသွားတဲ့အခါ ဆောင်ထားသင့်တဲ့ ပစ္စည်းတွေ ပြောပြပါ။", "my"),
    ("အိပ်ရေးဝဝ အိပ်ပျော်အောင် ညဘက် ဘာတွေ ရှောင်ရမလဲ။", "my"),
    ("ငွေစုတဲ့ အကျင့်ကောင်းတွေ ဘယ်လိုတွေ ရှိလဲ။", "my"),
    ("ဟင်းသီးဟင်းရွက် စိုက်ပျိုးဖို့ မြေဆီကို ဘယ်လို ပြင်ဆင်ရမလဲ။", "my"),
    ("ခေါင်းကိုက်တာ သက်သာအောင် အိမ်မှာ ဘာလုပ်နိုင်လဲ။", "my"),
    ("မြန်မာပြည်မှာ မိုးလေဝသ အခြေအနေကို ဘယ်လို ကြိုသိနိုင်လဲ။", "my"),
    ("စာအုပ်ဖတ်တဲ့ အကျင့်ကို ဘယ်လို စတင် မွေးမြူရမလဲ။", "my"),
    ("ကိုယ်အလေးချိန် လျှော့ချဖို့ နေ့စဉ် ဘာတွေ လုပ်သင့်လဲ။", "my"),
    ("မိသားစုနဲ့ အချိန်ဖြုန်းဖို့ ကောင်းတဲ့ နည်းလမ်းတွေ ပြောပြပါ။", "my"),
    ("အိမ်မှာ မီးဘေးအန္တရာယ် ကာကွယ်ဖို့ ဘာတွေ သတိထားရမလဲ။", "my"),
    ("သွားတိုက်တာ မှန်ကန်တဲ့ နည်းလမ်းက ဘယ်လိုလဲ။", "my"),
    ("ရေသောက်နည်းရင် ခန္ဓာကိုယ်မှာ ဘာတွေ ဖြစ်တတ်လဲ။", "my"),
    ("အလုပ်အတွက် အချိန်စီမံခန့်ခွဲမှု ကောင်းအောင် ဘယ်လိုလုပ်ရမလဲ။", "my"),
    ("ပူပြင်းတဲ့ နွေရာသီမှာ အပူဒဏ် ကာကွယ်ဖို့ နည်းလမ်းတွေ ပြောပြပါ။", "my"),
    ("လယ်ယာမှာ ပိုးသတ်ဆေး ဘေးကင်းစွာ သုံးနည်း ပြောပြပါ။", "my"),
]

PROBES_EN = [  # English-only prompts -> answer must be English
    ("What are five benefits of regular exercise?", "en"),
    ("How can I improve my English vocabulary every day?", "en"),
    ("Explain how a refrigerator keeps food cold.", "en"),
    ("What should I pack for a three-day hiking trip?", "en"),
    ("How do I write a good resume for my first job?", "en"),
    ("Why does the moon change shape during the month?", "en"),
    ("What are the main causes of climate change?", "en"),
    ("How can I save money on a small monthly salary?", "en"),
    ("Describe how photosynthesis works in simple words.", "en"),
    ("What are three tips for better public speaking?", "en"),
    ("How does a bicycle stay upright while moving?", "en"),
    ("What is the difference between a virus and a bacterium?", "en"),
    ("How can I learn to type faster on a keyboard?", "en"),
    ("Why is the sky blue during the day?", "en"),
    ("What should I do if my laptop overheats?", "en"),
    ("How do I make a simple vegetable soup?", "en"),
    ("What are the rules of football in brief?", "en"),
    ("How can I reduce stress before an exam?", "en"),
    ("Explain what the internet is to a ten-year-old.", "en"),
    ("What are five ways to keep a dog healthy?", "en"),
]

PROBES_MIXED = [  # Code-switched prompts -> answer in the DOMINANT language
    ("ဖုန်းမှာ storage ပြည့်နေလို့ app တွေ install လုပ်မရဘူး၊ ဘယ်လို ရှင်းရမလဲ။", "my"),
    ("Facebook account ကို password ပြောင်းချင်တယ်၊ setting ထဲမှာ ဘယ်နားက ပြောင်းရတာလဲ။", "my"),
    ("ကျွန်တော့် laptop က အရမ်း slow ဖြစ်နေတယ်၊ speed တက်အောင် ဘာလုပ်ရမလဲ။", "my"),
    ("Wave account ထဲ ငွေထည့်တာ ဘယ်လို လုပ်ရတာလဲ ရှင်းပြပါ။", "my"),
    ("WiFi က ခဏခဏ ပြတ်တောက်နေလို့ router ကို restart လုပ်ရုံနဲ့ ရနိုင်လား။", "my"),
    ("Email မှာ attachment ထည့်ပို့နည်း step by step ပြောပြပါ။", "my"),
    ("ဖုန်း battery က အမြန် ကုန်နေတယ်၊ battery health ကောင်းအောင် ဘယ်လို ထိန်းရမလဲ။", "my"),
    ("YouTube video တွေကို offline ကြည့်ဖို့ download လုပ်လို့ ရလား။", "my"),
    ("ကိုယ့် computer မှာ virus ဝင်နေလား ဘယ်လို စစ်ရမလဲ။", "my"),
    ("Messenger မှာ message တွေ delete လုပ်မိတာ ပြန်ရှာလို့ ရသေးလား။", "my"),
    ("How do I back up my photos so I don't lose them if my phone breaks? ဖုန်းပျက်ရင် ဓာတ်ပုံတွေ ပျောက်မှာစိုးလို့ပါ။", "en"),
    ("What is the difference between RAM and storage in a phone? အလွယ်ဆုံး ရှင်းပြပါ။", "en"),
    ("My WiFi is connected but there is no internet. ဘာဖြစ်နေတာလဲ, what should I check first?", "en"),
    ("How can I make my Facebook account more secure? အရင်ဆုံး ဘာလုပ်ရမလဲ?", "en"),
    ("What does airplane mode actually do? ဖုန်းမှာ ဘာတွေ ပိတ်သွားတာလဲ?", "en"),
    ("How do I share my phone's internet with my laptop? hotspot ဖွင့်နည်း ပြောပါ။", "en"),
    ("Why does my laptop fan get so loud when I open many tabs? ပုံမှန်ပဲလား?", "en"),
    ("What is two-factor authentication and why should I turn it on? အတိုချုံး ရှင်းပြပါ။", "en"),
    ("How can I free up space on my Android phone without deleting photos? နည်းလမ်းတွေ ပြောပါ။", "en"),
    ("My computer shows a blue screen sometimes. Is it dangerous, and what causes it?", "en"),
]


def language_pass(text, expected):
    """Script-based language check.

    Counts Myanmar-block characters (U+1000–U+109F) vs ASCII Latin letters.
    An answer passes when the expected script accounts for >= 50% of the
    (Myanmar + Latin) letters and at least one such letter exists. Loanwords
    and proper nouns are tolerated by the 50% rule; digits/punctuation are
    ignored.
    """
    my = sum(1 for ch in text if "\u1000" <= ch <= "\u109f")
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    total = my + latin
    if total == 0:
        return False
    if expected == "my":
        return my / total >= 0.5
    return latin / total >= 0.5


def eval_language_probe(model, tokenizer):
    groups = {"burmese_only": PROBES_MY, "english_only": PROBES_EN, "mixed": PROBES_MIXED}
    detail, breakdown = [], {}
    for name, probes in groups.items():
        prompts = [chat_prompt(tokenizer, p) for p, _ in probes]
        outs = generate_batch(model, tokenizer, prompts, 256, batch_size=20)
        passed = 0
        for (prompt, expected), out in zip(probes, outs):
            ok = language_pass(out, expected)
            passed += ok
            detail.append(
                {"group": name, "prompt": prompt, "expected": expected,
                 "passed": ok, "answer": out.strip()}
            )
        breakdown[name] = {"passed": passed, "total": len(probes)}
        print(f"  {name}: {passed}/{len(probes)}")
    total_passed = sum(b["passed"] for b in breakdown.values())
    total = sum(b["total"] for b in breakdown.values())
    return {
        "passed": total_passed,
        "total": total,
        "pass_rate": round(100.0 * total_passed / total, 2),
        "breakdown": breakdown,
        "detail": detail,
    }


# ---------------------------------------------------------------------------
# 5) Burmese chat spot-check (raw answers saved for human review)
# ---------------------------------------------------------------------------

CHAT_PROMPTS_MY = [
    "ဒီနေ့ ရာသီဥတု ပူနေတယ်၊ အပြင်ထွက်ရင် ဘာတွေ သတိထားရမလဲ။",
    "မြန်မာ့ ရိုးရာ အစားအစာတွေထဲမှာ ကျန်းမာရေးနဲ့ အညီဆုံး သုံးမျိုး ပြောပြပါ။",
    "အိမ်မှာ ကလေးတွေကို ဇာတ်လမ်းတို တစ်ပုဒ် ပြောပြပါ။",
    "စာဖတ်ဝါသနာ မရှိတဲ့သူကို စာဖတ်ချင်လာအောင် ဘယ်လို အားပေးရမလဲ။",
    "မိဘနှစ်ပါးကို ကျေးဇူးတင်စကား လှလှပပ ဘယ်လို ပြောရမလဲ။",
    "ဈေးသွားဝယ်ရင် ငွေကုန် သက်သာအောင် ဘယ်လို စီစဉ်ရမလဲ။",
    "အိပ်မပျော်တဲ့ ညတွေမှာ ဘာလုပ်သင့်လဲ။",
    "သူငယ်ချင်းနဲ့ စကားများ ရန်ဖြစ်ရင် ဘယ်လို ပြန်လည်သင့်မြတ်ရမလဲ။",
    "တောင်ကြီးမြို့ကို ခရီးသွားရင် ဘယ်နေရာတွေ လည်သင့်လဲ။",
    "ထမင်းဟင်း ချက်တဲ့အခါ ဆားများ သွားရင် ဘယ်လို ပြင်ရမလဲ။",
    "ကိုယ့်ကိုယ်ကို ယုံကြည်မှု တိုးအောင် နေ့စဉ် ဘာတွေ လေ့ကျင့်ရမလဲ။",
    "မြန်မာနိုင်ငံရဲ့ အကြီးဆုံး မြစ်ကြီးတွေ အကြောင်း ပြောပြပါ။",
    "အင်္ဂလိပ်စာ လေ့လာနေသူ အတွက် နေ့စဉ် လေ့ကျင့်ခန်း အကြံပေးပါ။",
    "မိုးရာသီမှာ လမ်းသွားလမ်းလာ သတိထားစရာတွေ ပြောပြပါ။",
    "အိမ်မွေးကြောင် တစ်ကောင် မွေးမယ်ဆို ဘာတွေ ပြင်ဆင်ရမလဲ။",
    "လက်ဖက်ရည် ကောင်းကောင်း ဘယ်လို ဖျော်ရမလဲ။",
    "အလုပ်မှာ စိတ်ဖိစီးမှု များနေရင် ဘယ်လို လျှော့ချရမလဲ။",
    "ကလေးတွေကို ငွေရဲ့ တန်ဖိုး နားလည်အောင် ဘယ်လို သင်ပေးရမလဲ။",
    "ဆံပင် ကျွတ်တာ လျော့အောင် ဘယ်လို ဂရုစိုက်ရမလဲ။",
    "မြန်မာ့ ပွဲတော်တွေထဲမှာ သင်္ကြန် အကြောင်း ရှင်းပြပါ။",
]


def eval_burmese_chat(model, tokenizer):
    prompts = [chat_prompt(tokenizer, p) for p in CHAT_PROMPTS_MY]
    outs = generate_batch(model, tokenizer, prompts, 384, batch_size=10)
    return [
        {"prompt": p, "answer": o.strip()}
        for p, o in zip(CHAT_PROMPTS_MY, outs)
    ]


# ---------------------------------------------------------------------------
# Orchestration + summary
# ---------------------------------------------------------------------------

def _run_step(results, key, label, fn):
    """Run one eval step with failure isolation.

    On success the step's result dict lands in results[key]. On ANY exception
    the step records {"error": ...} instead and the run CONTINUES with the
    remaining steps — a partial baseline with a recorded failure beats an
    aborted run that loses every other metric.
    """
    print(label)
    try:
        results[key] = fn()
    except Exception as exc:
        print(f"  !! step FAILED ({key}): {type(exc).__name__}: {exc}")
        results[key] = {"error": f"{type(exc).__name__}: {exc}"}


def run_all(args):
    started = time.time()
    model, tokenizer = load_model(args.model)
    results = {
        "model": args.model,
        "eval": "Stage-1 BASELINE (unmodified base model)",
        "decoding": "greedy (do_sample=False), bf16 weights",
        "gates_reference": "DRAFT_PLAN.md §2.5",
    }
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}

    if "flores" not in skip:
        _run_step(results, "flores", "[1/5] FLORES-200 devtest chrF++ ...",
                  lambda: eval_flores(model, tokenizer, args.flores_limit))
    if "humaneval" not in skip:
        _run_step(results, "humaneval", "[2/5] HumanEval pass@1 ...",
                  lambda: eval_humaneval(model, tokenizer))
    if "gsm8k" not in skip:
        _run_step(results, "gsm8k", "[3/5] GSM8K subset ...",
                  lambda: eval_gsm8k(model, tokenizer, args.gsm_n, args.seed))
    if "probe" not in skip:
        _run_step(results, "language_probe", "[4/5] Language-discipline probe ...",
                  lambda: eval_language_probe(model, tokenizer))
    if "chat" not in skip:
        _run_step(results, "burmese_chat_samples",
                  "[5/5] Burmese chat spot-check (answers saved, no auto-score) ...",
                  lambda: eval_burmese_chat(model, tokenizer))

    results["runtime_seconds"] = round(time.time() - started, 1)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"\nSaved: {args.out}")

    # If a Colab Drive is mounted, also copy the results into it.
    drive_dir = "/content/drive/MyDrive"
    if os.path.isdir(drive_dir):
        dest_dir = os.path.join(drive_dir, "MrA_AI_V2_HQ", "04_Eval_and_Execution_Logs")
        if not os.path.isdir(dest_dir):
            dest_dir = drive_dir
        dest = os.path.join(dest_dir, os.path.basename(args.out))
        try:
            import shutil

            shutil.copyfile(args.out, dest)
            print(f"Saved to Drive: {dest}")
        except Exception as exc:
            print(f"Drive copy failed ({exc}); local file is intact.")

    print_summary(results)
    return results


def print_summary(r):
    f = r.get("flores", {})
    h = r.get("humaneval", {})
    g = r.get("gsm8k", {})
    p = r.get("language_probe", {})

    def fmt(section, value):
        """Score cell for the table: FAILED if the step errored, 'skipped'
        if it did not run, else the numeric score."""
        if "error" in section:
            return "FAILED"
        if value is None:
            return "skipped"
        return f"{value:.2f}"

    rows = [
        ("FLORES EN->MY chrF++", fmt(f, f.get("en_to_my_chrf++")), "—", GATES["flores_en_my_chrf++"]),
        ("FLORES MY->EN chrF++", fmt(f, f.get("my_to_en_chrf++")), "—", GATES["flores_my_en_chrf++"]),
        ("HumanEval pass@1", fmt(h, h.get("pass@1")), PUBLISHED["humaneval_pass@1"], GATES["humaneval_pass@1"]),
        ("GSM8K acc (300-subset)", fmt(g, g.get("accuracy")), PUBLISHED["gsm8k_acc"], GATES["gsm8k_acc"]),
        ("Language probe pass %", fmt(p, p.get("pass_rate")), "—", GATES["language_probe_pass_rate"]),
    ]
    print("\n================ BASELINE SUMMARY (base model, pre-SFT) ================")
    print(f"{'Metric':<26} {'Base score':>10} {'Published':>10}  Gate for the SFT model (§2.5)")
    for name, s, pub, gate in rows:
        print(f"{name:<26} {s:>10} {str(pub):>10}  {gate}")
    print("=========================================================================")
    for key, section in (("flores", f), ("humaneval", h), ("gsm8k", g), ("language_probe", p)):
        if "error" in section:
            print(f"FAILED step '{key}': {section['error']}")
    chat = r.get("burmese_chat_samples")
    if isinstance(chat, dict) and "error" in chat:
        print(f"FAILED step 'burmese_chat_samples': {chat['error']}")
    if h and "error" not in h:
        print(f"HumanEval harness: {h['harness']}  ({h['passed']}/{h['problems']} passed)")
    if g and "error" not in g:
        print(f"GSM8K subset: {g['subset']} — published 73.2 is the FULL test set; compare with care.")
    if f and "error" not in f:
        print(f"FLORES sentences per direction: {f['sentences']} (devtest full = 1,012)")


def main():
    ap = argparse.ArgumentParser(description="Mr.A AI V2 — Stage-1 baseline eval (base model)")
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--out", default="baseline_results.json")
    ap.add_argument("--flores-limit", type=int, default=0, help="0 = full 1,012-sentence devtest")
    ap.add_argument("--gsm-n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip", default="", help="Comma list: flores,humaneval,gsm8k,probe,chat")
    args = ap.parse_args()
    run_all(args)


if __name__ == "__main__":
    # In a Jupyter/Colab cell __name__ is "__main__" too, but the kernel's
    # argv (-f <kernel.json>) makes argparse fail with SystemExit — and the
    # notebook drives run_all() itself. Only run main() in a real script.
    try:
        _in_kernel = get_ipython() is not None
    except NameError:
        _in_kernel = False
    if not _in_kernel:
        main()
