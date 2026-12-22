#!/usr/bin/env python
"""
src/upload_hf.py — Push the grafted tokenizer and a trained model to HF Hub.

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
license: other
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

# Qwen2.5-0.5B Urdu–English

Qwen2.5-0.5B adapted into a bilingual Urdu–English instruction assistant via
**Continual Pre-Training (CPT)** on a grafted Urdu tokenizer followed by
**Supervised Fine-Tuning (SFT)** on a curated bilingual instruction set.

- **Base model:** `Qwen/Qwen2.5-0.5B`
- **Tokenizer:** Qwen tokenizer grafted with 10,000 Urdu BPE merges (vocab 151,643 → 161,643)
- **CPT:** Urdu Wikipedia / Wikisource / VOA + English replay (wikitext-103)
- **SFT:** Traversaal Alif Urdu instructions + tatsu-lab/alpaca English instructions

> TODO(teammate): fill in the final training recipe, ablation results, and demo link.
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