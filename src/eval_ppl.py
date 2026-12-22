#!/usr/bin/env python
"""
src/eval_ppl.py — Perplexity / bits-per-character on held-out Urdu and English text.

Why two metrics
---------------
PPL = exp(mean per-token cross-entropy). It depends on how many tokens the
tokenizer produces, so comparing the base model (Qwen's 151k vocab) against a
CPT model (grafted 161k vocab) with raw PPL is apples-to-oranges: the grafted
tokenizer emits ~2x fewer tokens for the same Urdu text, which mechanically
changes the per-token loss.

bits-per-character (BPC) normalizes by characters instead of tokens, so it is
tokenizer-independent and IS comparable across the base model and every CPT arm.
We report both; use BPC for the base-vs-CPT and ablation comparisons.

Within the ablation (all arms share the grafted tokenizer) raw PPL is also
directly comparable, since the tokenization is identical across arms.

Method
------
Encode the whole eval text, split into non-overlapping blocks of --block-size
tokens, run a forward pass per block, and accumulate the negative log-likelihood
of the next-token targets. Block boundaries cost one unpredicted token each; at
block_size=1024 that is ~0.1% of tokens for these eval sets, and it is identical
across every model compared, so it cancels out of all relative conclusions.

Usage
-----
    python src/eval_ppl.py \
        --models base=Qwen/Qwen2.5-0.5B cpt75=outputs/cpt_urdu75 \
        --urdu-eval Assignment1_UrduBPE/val.txt \
        --english-eval data/eval/english_test.txt \
        --out results/ppl.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
LN2 = math.log(2)


def resolve_model(spec: str):
    """Parse 'name=ref' or 'name' into (name, ref)."""
    if "=" in spec:
        name, ref = spec.split("=", 1)
    else:
        name, ref = spec, spec
    return name, ref


def load_model_and_tokenizer(ref: str, tokenizer_override: str | None, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ref_path = Path(ref)
    is_local = ref_path.exists()

    # tokenizer: prefer the one saved next to the checkpoint, else the override
    tok_src = None
    if is_local and (ref_path / "tokenizer_config.json").exists():
        tok_src = str(ref_path)
    elif tokenizer_override:
        tok_src = tokenizer_override
    elif not is_local:
        tok_src = ref  # HF hub id carries its own tokenizer

    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    adapter_cfg = is_local and (ref_path / "adapter_config.json").exists()
    if adapter_cfg:
        from peft import PeftModel
        base_ref = json.loads((ref_path / "adapter_config.json").read_text())
        base_model = AutoModelForCausalLM.from_pretrained(
            base_ref.get("base_model_name_or_path", "Qwen/Qwen2.5-0.5B"),
            dtype=torch.float32)
        model = PeftModel.from_pretrained(base_model, str(ref_path))
    else:
        model = AutoModelForCausalLM.from_pretrained(
            ref if not is_local else str(ref_path), dtype=torch.float32)

    model = model.to(device).eval()
    return model, tokenizer


@torch.no_grad()
def evaluate_ppl(model, tokenizer, text: str, block_size: int, device: str) -> dict:
    enc = tokenizer.encode(text, add_special_tokens=False)
    ids = enc.ids if hasattr(enc, "ids") else list(enc)
    n_chars = len(text)
    total_nll = 0.0
    total_tokens = 0

    for i in range(0, len(ids), block_size):
        block = ids[i:i + block_size]
        if len(block) < 2:
            continue
        inp = torch.tensor([block], dtype=torch.long, device=device)
        logits = model(inp).logits.float()                 # [1, L, V]
        log_probs = F.log_softmax(logits, dim=-1)
        targets = inp[0, 1:]                              # predict tokens 1..L-1
        gathered = log_probs[0, :-1].gather(1, targets.unsqueeze(1)).squeeze(1)
        total_nll += (-gathered).sum().item()
        total_tokens += targets.numel()

    if total_tokens == 0:
        return {"ppl": float("nan"), "bpc": float("nan"), "tokens": 0, "chars": n_chars}
    mean_nll = total_nll / total_tokens
    return {
        "ppl": round(math.exp(mean_nll), 4),
        "bpc": round(total_nll / (n_chars * LN2), 4),
        "mean_nll": round(mean_nll, 4),
        "tokens": total_tokens,
        "chars": n_chars,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="name=ref pairs, e.g. base=Qwen/Qwen2.5-0.5B cpt75=outputs/cpt_urdu75")
    ap.add_argument("--urdu-eval", default=str(REPO_ROOT / "Assignment1_UrduBPE" / "val.txt"))
    ap.add_argument("--english-eval", default=str(REPO_ROOT / "data" / "eval" / "english_test.txt"))
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer override for checkpoints that lack one (e.g. LoRA adapters)")
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "ppl.json"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    urdu_text = Path(args.urdu_eval).read_text(encoding="utf-8")
    english_text = Path(args.english_eval).read_text(encoding="utf-8")

    results = {}
    for spec in args.models:
        name, ref = resolve_model(spec)
        print(f"\n=== {name}  ({ref}) ===", flush=True)
        model, tokenizer = load_model_and_tokenizer(ref, args.tokenizer, device)
        print(f"  vocab={len(tokenizer):,}")
        u = evaluate_ppl(model, tokenizer, urdu_text, args.block_size, device)
        print(f"  urdu    PPL={u['ppl']:>9}  BPC={u['bpc']}")
        e = evaluate_ppl(model, tokenizer, english_text, args.block_size, device)
        print(f"  english PPL={e['ppl']:>9}  BPC={e['bpc']}")
        results[name] = {"ref": ref, "vocab": len(tokenizer), "urdu": u, "english": e}
        del model
        torch.cuda.empty_cache() if device == "cuda" else None

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nwrote {out}")

    # compact comparison table
    print(f"\n{'model':16s} {'urdu PPL':>10s} {'urdu BPC':>10s} {'eng PPL':>9s} {'eng BPC':>9s}")
    for name, r in results.items():
        print(f"{name:16s} {r['urdu']['ppl']:>10} {r['urdu']['bpc']:>10} "
              f"{r['english']['ppl']:>9} {r['english']['bpc']:>9}")


if __name__ == "__main__":
    main()