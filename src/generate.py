#!/usr/bin/env python
"""
src/generate.py — Generate model responses for the bilingual eval prompts.

Loads a model (any checkpoint: base, CPT, or SFT), runs greedy decoding with a
repetition penalty over data/eval/eval_prompts.json, and writes the responses next
to each prompt so the judge (eval_llm.py) can score them. The repetition penalty
(default 1.2) plus no_repeat_ngram_size (default 3) break the degenerate token
loops that plain greedy decoding produces on this small model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="checkpoint dir or HF repo id")
    ap.add_argument("--tokenizer", default=None, help="defaults to --model")
    ap.add_argument("--eval-prompts", default=str(REPO_ROOT / "data" / "eval" / "eval_prompts.json"))
    ap.add_argument("--system-prompt",
                    default="You are a helpful bilingual assistant that answers in the language of the question.")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--repetition-penalty", type=float, default=1.2,
                    help="penalize repeated tokens to break degenerate loops (1.0 = off)")
    ap.add_argument("--no-repeat-ngram-size", type=int, default=3,
                    help="forbid repeating any n-gram of this size (0 = off)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok_path = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(tok_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(args.device)
    model.eval()

    prompts = json.loads(Path(args.eval_prompts).read_text(encoding="utf-8"))
    results = []
    for item in prompts:
        messages = [{"role": "system", "content": args.system_prompt},
                    {"role": "user", "content": item["prompt"]}]
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(input_text, return_tensors="pt").to(args.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, pad_token_id=tokenizer.pad_token_id,
                                 repetition_penalty=args.repetition_penalty,
                                 no_repeat_ngram_size=args.no_repeat_ngram_size)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        results.append({**item, "model_response": response})
        print(f"[{item['id']:>2}/{len(prompts)}] {item['task']}/{item['lang']}: {response[:70]}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(results)} responses -> {args.out}")


if __name__ == "__main__":
    main()