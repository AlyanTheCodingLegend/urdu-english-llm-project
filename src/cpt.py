#!/usr/bin/env python
"""
src/cpt.py — Continual Pre-Training of Qwen2.5-0.5B on the mixed Urdu/English corpus.

Design notes (the non-obvious decisions)
----------------------------------------
1. fp16, not bf16.  Kaggle's T4 is Turing (sm_75); bf16 needs Ampere (sm_80).
   So we run torch.cuda.amp in fp16 with a GradScaler. Trainer's fp16=True does
   exactly this (model stays fp32, autocast does fp16 compute).

2. The grafted embeddings MUST train.  graft_tokenizer.py added ~10k Urdu tokens
   whose embedding rows are freshly initialized. With tie_word_embeddings=True the
   lm_head shares those rows, so they are the only place the model can learn the
   new vocabulary. Full fine-tune trains them for free. If you switch to --lora,
   you MUST pass modules_to_save for embed_tokens/lm_head or the new tokens stay
   random forever.

3. Two independent token streams (urdu / english), mixed by sampling ratio at
   train time.  This is what makes the Urdu-proportion ablation cheap: one
   tokenization pass serves every ratio, we just change --urdu-ratio.

4. Fixed-length windows drawn from memory-mapped streams (nanoGPT style).  Each
   sample is a random offset window of seq_len tokens; the sampling plan is
   precomputed from a seed so runs are reproducible and shufflable.

Usage
-----
    # full fine-tune (default), 1 epoch over a 40M-token budget at 75% urdu
    python src/cpt.py --urdu-ratio 0.75 --token-budget 40e6 --seq-len 1024 \
        --out outputs/cpt_urdu75

    # LoRA variant (must still train the new embeddings)
    python src/cpt.py --lora --urdu-ratio 0.75 --token-budget 40e6 --out outputs/cpt_lora
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
class TokenStream:
    """Memory-mapped flat uint32 token array."""

    def __init__(self, path: Path):
        self.path = path
        self.data = np.memmap(path, dtype=np.uint32, mode="r")

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def window(self, offset: int, seq_len: int) -> np.ndarray:
        return np.asarray(self.data[offset:offset + seq_len], dtype=np.int64)


class MixedCPTDataset(Dataset):
    """Samples fixed-length windows from the urdu/english streams at a fixed ratio.

    The sampling plan (which stream, which offset, for every sample) is computed
    once from a seed, so the run is reproducible and the DataLoader can shuffle it.
    """

    def __init__(self, urdu: TokenStream, english: TokenStream | None,
                 urdu_ratio: float, seq_len: int, n_samples: int, seed: int):
        self.urdu = urdu
        self.english = english
        self.seq_len = seq_len
        self.n_samples = n_samples

        if english is None or urdu_ratio >= 1.0:
            streams = [urdu]
            weights = [1.0]
        elif urdu_ratio <= 0.0:
            streams = [english]
            weights = [1.0]
        else:
            streams = [urdu, english]
            weights = [urdu_ratio, 1.0 - urdu_ratio]
        self.streams = streams

        rng = np.random.default_rng(seed)
        # which stream each sample comes from
        pick = rng.choice(len(streams), size=n_samples, p=np.array(weights) / sum(weights))
        # a random in-range offset per sample, per stream
        self.stream_idx = pick
        self.offsets = np.zeros(n_samples, dtype=np.int64)
        for si, stream in enumerate(streams):
            mask = pick == si
            n = int(mask.sum())
            if n:
                hi = max(1, len(stream) - seq_len)
                self.offsets[mask] = rng.integers(0, hi, size=n)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        stream = self.streams[self.stream_idx[idx]]
        ids = torch.from_numpy(stream.window(int(self.offsets[idx]), self.seq_len))
        return {
            "input_ids": ids,
            "labels": ids.clone(),          # causal LM shifts internally
            "attention_mask": torch.ones_like(ids),
        }


def collate(features):
    return {
        "input_ids": torch.stack([f["input_ids"] for f in features]),
        "labels": torch.stack([f["labels"] for f in features]),
        "attention_mask": torch.stack([f["attention_mask"] for f in features]),
    }


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def load_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok_dir = str(REPO_ROOT / args.tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="sdpa")

    n_before = model.get_input_embeddings().weight.shape[0]
    model.resize_token_embeddings(len(tokenizer))
    n_after = model.get_input_embeddings().weight.shape[0]
    print(f"resized embeddings {n_before} -> {n_after} "
          f"(+{n_after - n_before} rows for grafted urdu tokens)")

    if args.lora:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            # critical: train the new embedding rows, not just the adapters
            modules_to_save=["embed_tokens", "lm_head"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
    return model, tokenizer


# ---------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------
class CsvLogger:
    """Append every Trainer log dict to a CSV so the report can plot loss curves."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.header_written = False

    def __call__(self, logs):
        import csv
        flat = {k: v for k, v in logs.items() if isinstance(v, (int, float))}
        if not flat:
            return
        write_header = not self.header_written
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(flat.keys()))
            if write_header:
                w.writeheader()
            w.writerow(flat)
        self.header_written = True


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--tokenizer", default="data/tokenizer")
    ap.add_argument("--tokens-dir", default="data/tokens")
    ap.add_argument("--urdu-ratio", type=float, default=0.75,
                    help="fraction of sampled sequences drawn from the urdu stream")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--token-budget", type=float, default=40e6,
                    help="total tokens to train on; steps are derived from this")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--grad-ckpt", action="store_true", default=True)
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run to validate the code path (few steps, small budget)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    tok_dir = Path(args.tokens_dir)
    urdu = TokenStream(tok_dir / "urdu_train.bin")
    english = TokenStream(tok_dir / "english_train.bin") if (tok_dir / "english_train.bin").exists() else None

    seq_len = args.seq_len
    # steps account for gradient accumulation and (DDP) world size
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if args.smoke:
        n_samples, steps = 64, 20
        args.batch_size, args.grad_accum = 2, 1
    else:
        n_samples = int(args.token_budget // seq_len)
        steps = max(1, n_samples // (args.batch_size * args.grad_accum * world))

    dataset = MixedCPTDataset(urdu, english, args.urdu_ratio, seq_len, n_samples, args.seed)
    print(f"dataset: {n_samples:,} samples x {seq_len} tokens = {n_samples*seq_len/1e6:.1f}M tokens")
    print(f"urdu_ratio={args.urdu_ratio} -> {steps:,} optimizer steps "
          f"(batch {args.batch_size} x accum {args.grad_accum} x world {world})")

    model, tokenizer = load_model(args)
    model.config.use_cache = not args.grad_ckpt
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()

    from transformers import Trainer, TrainingArguments
    from transformers import get_cosine_schedule_with_warmup

    training_args = TrainingArguments(
        output_dir=str(out),
        max_steps=steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(steps * args.warmup_ratio)),
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,   # explicit grad clipping (fp16 stability)
        fp16=torch.cuda.is_available(),   # T4 has no bf16
        bf16=False,
        gradient_checkpointing=args.grad_ckpt,
        logging_steps=max(1, steps // 50),
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collate,
        processing_class=tokenizer,
    )

    t0 = time.time()
    print(f"starting training for {steps} steps ...")
    trainer.train()
    elapsed = time.time() - t0

    # save model + tokenizer + metadata
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    meta = {
        "steps": steps,
        "tokens_trained": n_samples * seq_len,
        "urdu_ratio": args.urdu_ratio,
        "seq_len": seq_len,
        "lr": args.lr,
        "lora": args.lora,
        "wall_clock_seconds": round(elapsed, 1),
        "vocab_size": len(tokenizer),
    }
    (out / "cpt_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done in {elapsed/60:.1f} min -> {out}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()