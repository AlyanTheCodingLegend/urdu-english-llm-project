#!/usr/bin/env python
"""
src/eval_llm.py — LLM-as-a-Judge scoring of generated responses.

Scores each response on correctness / fluency / instruction_following (1-5)
plus an overall score, then aggregates by task and language.

The judge is pluggable:
  * OpenAI-compatible API (default): --judge-base-url / --judge-model /
    --judge-api-key  (works with OpenAI, HF router, vLLM, Ollama, Together, ...)
  * local model: --judge-local <model-id>  (loads it and generates the grades)

Usage
-----
    # our judge: Qwen4-Coding-P2 is an alias; the underlying model is Qwen4-35B-A3B
    python src/eval_llm.py --responses outputs/responses_cpt.json \
        --judge-base-url http://100.73.182.25:8080 --judge-model Qwen4-Coding-P2 \
        --judge-max-tokens 1024 --out outputs/judge_cpt.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

JUDGE_PROMPT = """You are an expert evaluator of Urdu and English language-model outputs. Grade the assistant's response.

Task: {task}
Language: {lang}
User prompt:
{prompt}

Reference answer (may be absent):
{reference}

Assistant response:
{response}

Rate each dimension from 1 (worst) to 5 (best):
- correctness: factual / semantic correctness of the response
- fluency: grammatical, natural language in the target language
- instruction_following: does it actually address what the user asked?

Reply with ONLY a JSON object, no other text:
{{"correctness": <int>, "fluency": <int>, "instruction_following": <int>, "overall": <int>, "comment": "<one short sentence>"}}"""


def parse_score(text: str) -> dict:
    """Extract the JSON object from the judge's reply (tolerates extra prose)."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {"correctness": 0, "fluency": 0, "instruction_following": 0,
                "overall": 0, "comment": "unparseable", "raw": text}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"correctness": 0, "fluency": 0, "instruction_following": 0,
                "overall": 0, "comment": "unparseable", "raw": text}


def normalize_base_url(url: str) -> str:
    """Accept 'host:port' or 'host:port/v1'; return a full base URL."""
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    url = url.rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    return url


def make_api_judge(base_url: str, model: str, api_key: str | None, max_tokens: int):
    import requests
    url = normalize_base_url(base_url) + "/chat/completions"

    def judge(prompt: str) -> str:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body = {"model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": max_tokens}
        r = requests.post(url, headers=headers, json=body, timeout=180)
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        # reasoning models emit thinking in "reasoning_content" and the final
        # answer in "content"; prefer content, fall back if it is empty.
        content = msg.get("content")
        if not content:
            content = msg.get("reasoning_content") or ""
        return content

    return judge


def make_local_judge(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    set_seed(42)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    model.eval()

    def judge(prompt: str) -> str:
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    return judge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True, help="json from generate.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge-base-url", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--judge-api-key", default=os.environ.get("JUDGE_API_KEY"))
    ap.add_argument("--judge-local", default=None, help="local judge model id")
    ap.add_argument("--judge-max-tokens", type=int, default=1024,
                    help="max tokens for the judge (reasoning models need headroom)")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between API calls")
    args = ap.parse_args()

    if args.judge_local:
        judge = make_local_judge(args.judge_local)
    elif args.judge_base_url and args.judge_model:
        judge = make_api_judge(args.judge_base_url, args.judge_model,
                               args.judge_api_key, args.judge_max_tokens)
    else:
        raise SystemExit("provide --judge-local or (--judge-base-url and --judge-model)")

    responses = json.loads(Path(args.responses).read_text(encoding="utf-8"))
    scored = []
    for i, item in enumerate(responses):
        prompt = JUDGE_PROMPT.format(
            task=item["task"], lang=item["lang"], prompt=item["prompt"],
            reference=(item.get("reference") or "(none)"),
            response=item.get("model_response", ""))
        try:
            raw = judge(prompt)
        except Exception as e:  # keep going on transient API errors
            raw = f"ERROR: {e}"
        score = parse_score(raw)
        scored.append({**item, "judge": score})
        print(f"[{i+1}/{len(responses)}] {item['task']}/{item['lang']} "
              f"overall={score.get('overall')} {score.get('comment','')[:50]}")
        if args.sleep:
            time.sleep(args.sleep)

    # aggregate
    agg = defaultdict(lambda: defaultdict(list))
    for s in scored:
        for k in ("correctness", "fluency", "instruction_following", "overall"):
            v = s["judge"].get(k, 0)
            if v:
                agg["all"][k].append(v)
                agg[f"{s['task']}"][k].append(v)
                agg[f"{s['lang']}"][k].append(v)

    summary = {k: {m: round(sum(v)/len(v), 2) for m, v in d.items()}
               for k, d in agg.items()}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"scores": scored, "summary": summary},
                                         indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== judge summary (mean 1-5) ===")
    print(json.dumps(summary, indent=2))
    print(f"wrote -> {args.out}")


if __name__ == "__main__":
    main()