#!/usr/bin/env python
"""
src/upload_hf.py: Push the grafted tokenizer and a trained model to HF Hub.

The HF token is read from the HF_TOKEN env var, falling back to a Kaggle Secret
named HF_TOKEN, so the same script works locally and inside a Kaggle notebook.

Usage
-----
    # tokenizer + a LoRA adapter / SFT checkpoint
    python src/upload_hf.py --repo alyanmemon/qwen2.5-0.5b-urdu-en \
        --tokenizer data/tokenizer --model outputs/sft_from_cpt

    # merged full weights
    python src/upload_hf.py --repo alyanmemon/qwen2.5-0.5b-urdu-en \
        --model outputs/merged
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

DEFAULT_REPO = "alyanmemon/qwen2.5-0.5b-urdu-en"

MODEL_CARD = """---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B
language:
- ur
- en
tags:
- urdu
- bilingual
- continual-pretraining
- supervised-finetuning
---

# Qwen2.5-0.5B Urdu-English

Qwen2.5-0.5B adapted into a bilingual Urdu-English instruction assistant via
**Continual Pre-Training (CPT)** on a grafted Urdu tokenizer followed by
**Supervised Fine-Tuning (SFT)** on a curated bilingual instruction set.

- **Base model:** `Qwen/Qwen2.5-0.5B`
- **Tokenizer:** Qwen tokenizer grafted with 10,000 Urdu BPE merges (final vocab 161,665;
  embeddings resized 151,936 -> 161,665)
- **Pipeline:** CPT on Urdu + English replay, then SFT on bilingual instructions
- **Released weights:** the CPT-then-SFT arm

## Training recipe

### Stage 1: Continual Pre-Training (CPT)

| Setting | Value |
|---|---|
| Data | Urdu Wikipedia / Wikisource / VOA + English replay (wikitext-103) |
| Mixture | each step samples Urdu at ratio r and English at (1 - r); the released checkpoint uses r = 0.5 |
| Sequence length | 1024 |
| Effective batch | 16 (batch size 1 x grad accum 16) |
| Learning rate | 2e-4 with warmup and weight decay |
| Precision | fp16 |
| Token budget | 8,000,000 tokens per run, about 488 optimizer steps |
| Seed | 42 |
| Hardware | single Nvidia T4 |

### Stage 2: Supervised Fine-Tuning (SFT)

| Setting | Value |
|---|---|
| Data | Traversaal Alif Urdu instructions + tatsu-lab/alpaca English instructions (58,800 examples) |
| Format | ChatML with a system prompt injected at train time; response-only loss masking |
| Initialization | the 50% Urdu CPT checkpoint |
| Learning rate | 1e-4 |
| Epochs | 1 |
| Effective batch | 16 (batch size 1 x grad accum 16) |
| Max length | 1024 |
| Steps | 3,675 optimizer steps (full fine-tune, no LoRA) |
| Seed | 42 |

## Urdu-ratio ablation (CPT)

Perplexity and bits-per-character on held-out Urdu and English, measured with the
grafted tokenizer (vocab 161,665).

| Urdu ratio | Urdu PPL | Urdu BPC | English PPL | English BPC |
|---|---|---|---|---|
| 0%  | 83,200.23 | 5.572 | 15.95 | 0.919 |
| 10% | 50.17 | 1.926 | 16.11 | 0.922 |
| 20% | 35.00 | 1.749 | 16.37 | 0.928 |
| 30% | 29.49 | 1.664 | 16.91 | 0.939 |
| 50% | 24.06 | 1.564 | 17.89 | 0.957 |

Urdu perplexity improves by about 3,400x from 0% to 50% (83,200 to 24) while English
perplexity rises only about 12% (15.95 to 17.89), because the English replay buffer
limits catastrophic forgetting. The 50% Urdu checkpoint (best Urdu, acceptable
English) was carried forward as the initialization for SFT.

## Evaluation

The CPT-then-SFT arm and a direct-SFT baseline each generated responses to 65
bilingual prompts. An LLM judge (Qwen4-35B-A3B, served under the alias
Qwen4-Coding-P2) scored every response from 1 to 5 on correctness, fluency,
instruction following, and overall. Mean scores:

| Group | CPT+SFT overall | Direct SFT overall |
|---|---|---|
| all | 1.37 | 1.28 |
| translation | 1.39 | 1.14 |
| urdu | 1.20 | 1.10 |
| english | 1.64 | 1.56 |
| qa | 1.16 | 1.16 |
| summarization | 1.50 | 1.50 |
| general | 2.00 | 2.17 |

The CPT-then-SFT arm wins on the overall score (1.37 vs 1.28), with the largest gap
on translation (1.39 vs 1.14), which is expected since CPT exposed the model to Urdu
text before instruction tuning. Absolute scores are low because of the 0.5B capacity
ceiling; the reliable signal is the relative CPT-over-base advantage.

## Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "alyanmemon/qwen2.5-0.5b-urdu-en"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", torch_dtype="auto")

messages = [
    {"role": "system", "content": "You are a helpful bilingual assistant that answers in the language of the question."},
    {"role": "user", "content": "پاکستان کا دارالحکومت کون سا ہے؟"},
]
encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
input_ids = encoded if isinstance(encoded, torch.Tensor) else encoded["input_ids"]
input_ids = input_ids.to(model.device)

with torch.no_grad():
    out = model.generate(input_ids, max_new_tokens=128, do_sample=False)
print(tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True))
```

## Interactive demo

A Streamlit chat demo ships with the project repository:
https://github.com/AlyanTheCodingLegend/urdu-english-llm-project

Run it locally with `streamlit run demo/app.py`. It answers in the language of the
question and exposes controls for max new tokens, temperature, top-p, and repetition
penalty.

## Limitations

- At 0.5B parameters, long free-form generation drifts into repetition after a fluent
  opening; capping length and applying a repetition penalty gives the most usable outputs.
- English forgetting is reduced but not eliminated (about 12% perplexity rise at a 50%
  Urdu mix despite the replay buffer).
- Grafted-tokenizer perplexities are not directly comparable to original-tokenizer
  baselines; bits-per-character is reported alongside perplexity for a fairer view.

## Data and license

Derived from `Qwen/Qwen2.5-0.5B` (Apache 2.0). Urdu instruction data: Traversaal Alif.
English instructions: tatsu-lab/alpaca. English replay: wikitext-103. Urdu pretraining
text: Urdu Wikipedia, Wikisource, and VOA.
"""


def get_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:  # Kaggle notebook secret
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--tokenizer", default=None, help="tokenizer dir to upload")
    ap.add_argument("--model", default=None, help="model/adapter dir to upload")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--model-card", action="store_true", help="write a README model card")
    ap.add_argument("--commit-message", default="Upload Urdu-English Qwen2.5-0.5B")
    args = ap.parse_args()

    from huggingface_hub import HfApi
    token = get_token()
    if not token:
        raise SystemExit("HF_TOKEN not found (set env var or Kaggle secret)")
    api = HfApi(token=token)
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)

    if args.model_card:
        api.upload_file(path_or_fileobj=MODEL_CARD.encode("utf-8"), path_in_repo="README.md",
                        repo_id=args.repo, repo_type="model", commit_message="Add model card")
        print("wrote model card README.md")

    if args.tokenizer:
        api.upload_folder(folder_path=args.tokenizer, path_in_repo=".", repo_id=args.repo,
                          repo_type="model", commit_message="Upload grafted tokenizer")
        print(f"uploaded tokenizer <- {args.tokenizer}")

    if args.model:
        api.upload_folder(folder_path=args.model, path_in_repo=".", repo_id=args.repo,
                          repo_type="model", commit_message=args.commit_message)
        print(f"uploaded model <- {args.model}")

    print(f"\ndone -> https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()