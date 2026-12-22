#!/usr/bin/env python
"""
src/sft.py — Supervised Fine-Tuning with ChatML and response-only loss masking.

Design notes
------------
1. Loss masking.  In instruction tuning we want the model to learn to *produce*
   the response, not to memorize the instruction. So labels are -100 (ignored)
   on every prompt token and the real token id only on the assistant response.
   The prompt/response boundary sits right after the <|im_start|>assistant
   special token, so BPE cannot merge across it and the split is exact.

2. Model init is flexible.  --model-init can be the CPT checkpoint (the normal
   CPT->SFT arm) or the raw base model (the direct-SFT ablation arm). If the
   init's embedding matrix is smaller than the tokenizer (e.g. base Qwen with
   the grafted tokenizer), embeddings are resized so the new rows can train.

3. fp16 on T4 (no bf16), same reasoning as cpt.py.

Usage
-----
    # CPT -> SFT  (the main arm)
    python src/sft.py --model-init outputs/cpt_urdu75 --tokenizer data/tokenizer \
        --sft-data data/sft/sft_train.jsonl --out outputs/sft_from_cpt

    # direct SFT on the base model (ablation arm)
    python src/sft.py --model-init Qwen/Qwen2.5-0.5B --tokenizer data/tokenizer \
        --sft-data data/sft/sft_train.jsonl --out outputs/sft_from_base
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
IGNORE = -100


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------
class SFTDataset(torch.utils.data.Dataset):
    """Pre-tokenizes every example once (the set is small) and stores
    input_ids / labels / attention_mask with prompt tokens masked out."""

    def __init__(self, path: Path, tokenizer, system_prompt: str | None, max_len: int):
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.max_len = max_len
        self.examples = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))
        self._tokenize_all()

    def _tokenize_all(self):
        tok = self.tokenizer
        self.data = []
        for ex in self.examples:
            messages = ex["messages"]
            if self.system_prompt:
                messages = [{"role": "system", "content": self.system_prompt}] + messages

            # full sequence (prompt + assistant response)
            full_text = tok.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=False)
            # prompt only, ending at the assistant-start token
            prompt_text = tok.apply_chat_template(messages[:-1], tokenize=False,
                                                  add_generation_prompt=True)

            full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
            prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]

            # sanity: the prompt must be an exact prefix of the full sequence
            assert full_ids[:len(prompt_ids)] == prompt_ids, "chat-template boundary misaligned"

            labels = [IGNORE] * len(prompt_ids) + full_ids[len(prompt_ids):]
            if len(full_ids) > self.max_len:
                full_ids = full_ids[:self.max_len]
                labels = labels[:self.max_len]

            self.data.append({
                "input_ids": full_ids,
                "labels": labels,
                "attention_mask": [1] * len(full_ids),
            })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        d = self.data[idx]
        return {k: torch.tensor(v, dtype=torch.long) for k, v in d.items()}


def sft_collate(features):
    """Pad to the longest sequence in the batch; pad labels/attention too."""
    max_len = max(f["input_ids"].size(0) for f in features)
    input_ids, labels, attn = [], [], []
    for f in features:
        n = f["input_ids"].size(0)
        pad = max_len - n
        input_ids.append(torch.cat([f["input_ids"], torch.full((pad,), tok_pad, dtype=torch.long)]))
        labels.append(torch.cat([f["labels"], torch.full((pad,), IGNORE, dtype=torch.long)]))
        attn.append(torch.cat([f["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
    return {"input_ids": torch.stack(input_ids), "labels": torch.stack(labels),
            "attention_mask": torch.stack(attn)}


tok_pad = 0  # set in main once the tokenizer is loaded


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def load_model(init: str, tokenizer, lora: bool, lora_r: int, lora_alpha: int,
               need_embedding_train: bool):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(init, dtype=torch.float32)

    n_before = model.get_input_embeddings().weight.shape[0]
    if n_before < len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))
        print(f"resized embeddings {n_before} -> {len(tokenizer)}")

    if lora:
        from peft import LoraConfig, get_peft_model
        mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05,
                         target_modules=mods, task_type="CAUSAL_LM",
                         # if the embeddings were just resized (base + grafted tok),
                         # the new rows must be trainable
                         modules_to_save=(["embed_tokens", "lm_head"] if need_embedding_train else None))
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
    return model


# ---------------------------------------------------------------------------
def main():
    global tok_pad
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-init", required=True,
                    help="CPT checkpoint dir, or 'Qwen/Qwen2.5-0.5B' for the direct-SFT arm")
    ap.add_argument("--tokenizer", default=str(REPO_ROOT / "data" / "tokenizer"))
    ap.add_argument("--sft-data", default=str(REPO_ROOT / "data" / "sft" / "sft_train.jsonl"))
    ap.add_argument("--system-prompt", default="You are a helpful bilingual assistant that answers in the language of the question.")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    from transformers import AutoTokenizer, Trainer, TrainingArguments
    from transformers import get_cosine_schedule_with_warmup  # noqa: F401

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tok_pad = tokenizer.pad_token_id

    dataset = SFTDataset(Path(args.sft_data), tokenizer, args.system_prompt, args.max_len)
    print(f"SFT examples: {len(dataset):,}")

    # does the init need its (new) embedding rows trained? base+grafted tokenizer -> yes
    from transformers import AutoModelForCausalLM
    probe = AutoModelForCausalLM.from_pretrained(args.model_init, dtype=torch.float32)
    need_emb = probe.get_input_embeddings().weight.shape[0] < len(tokenizer)
    del probe

    model = load_model(args.model_init, tokenizer, args.lora, args.lora_r, args.lora_alpha, need_emb)

    n_samples = len(dataset)
    epochs = args.epochs
    if args.smoke:
        epochs, args.batch_size, args.grad_accum = 1, 2, 1
        n_samples = min(n_samples, 64)
    world = 1
    steps = max(1, int(n_samples * epochs / (args.batch_size * args.grad_accum * world)))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    training_args = TrainingArguments(
        output_dir=str(out),
        max_steps=steps,
        num_train_epochs=epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(steps * 0.03)),
        weight_decay=0.0,
        max_grad_norm=1.0,   # explicit grad clipping (fp16 stability)
        fp16=torch.cuda.is_available(),
        bf16=False,
        logging_steps=max(1, steps // 40),
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
    )

    trainer = Trainer(model=model, args=training_args, train_dataset=dataset,
                      data_collator=sft_collate, processing_class=tokenizer)
    trainer.train()

    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    meta = {"steps": steps, "examples": n_samples, "epochs": epochs, "lr": args.lr,
            "lora": args.lora, "model_init": args.model_init, "vocab_size": len(tokenizer)}
    (out / "sft_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done -> {out}\n{json.dumps(meta, indent=2)}")


if __name__ == "__main__":
    main()