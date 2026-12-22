#!/usr/bin/env python
"""
tools/run_judging.py — Stage & run the LLM-as-a-judge comparison.

Scores the responses produced by src/generate.py (notebook 03) with the
Qwen4-Coding-P2 OpenAI-compatible endpoint, for both arms of experiment (b):
  * CPT -> SFT   (responses_cpt.json)
  * direct SFT   (responses_base.json)
then writes a side-by-side comparison (mean 1-5 by task / language).

This runs LOCALLY: the judge endpoint is a Tailscale/CGNAT address that Kaggle
cannot reach, so judging happens on this machine after downloading the two
response files from notebook 03's output.

Usage
-----
  # both arms (the real comparison):
  python tools/run_judging.py --cpt outputs/responses_cpt.json \
                              --base outputs/responses_base.json

  # single arm (smoke test / partial):
  python tools/run_judging.py --cpt outputs/responses_cpt.json

The judge endpoint + model are pre-configured for Qwen4-Coding-P2; override with
--judge-base-url / --judge-model / --judge-api-key if needed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EVAL_LLM = REPO / "src" / "eval_llm.py"

# ── staged judge config (judge served on the user's Tailscale endpoint) ───────
# "Qwen4-Coding-P2" is only the model alias registered on that endpoint; the
# underlying judge model is Qwen4-35B-A3B (35B-param mixture-of-experts, ~3B
# active). Keep DEFAULT_MODEL as the alias string since that is what the API
# endpoint expects in the request body.
DEFAULT_BASE_URL = "http://100.73.182.25:8080"
DEFAULT_MODEL = "Qwen4-Coding-P2"  # alias; underlying model = Qwen4-35B-A3B
DEFAULT_MAX_TOKENS = "1024"  # reasoning model: thinking lands in reasoning_content

METRICS = ("overall", "correctness", "fluency", "instruction_following")


def judge_arm(responses: Path, out: Path, base_url: str, model: str,
              api_key: str | None, max_tokens: str, sleep: float, python: str) -> dict:
    """Run src/eval_llm.py on one responses file; return its summary dict."""
    cmd = [python, str(EVAL_LLM),
           "--responses", str(responses), "--out", str(out),
           "--judge-base-url", base_url, "--judge-model", model,
           "--judge-max-tokens", str(max_tokens)]
    if api_key:
        cmd += ["--judge-api-key", api_key]
    if sleep:
        cmd += ["--sleep", str(sleep)]
    print(f"\n=== judging {responses.name} -> {out.name} ===")
    print("cmd:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return json.loads(Path(out).read_text(encoding="utf-8"))["summary"]


def compare(sum_cpt: dict, sum_base: dict, out: Path) -> None:
    groups = sorted(set(sum_cpt) | set(sum_base))
    table = {g: {"cpt": sum_cpt.get(g, {}), "base": sum_base.get(g, {})} for g in groups}
    Path(out).write_text(json.dumps(table, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== JUDGE COMPARISON (mean 1-5):  CPT->SFT  vs  direct SFT ===")
    hdr = f"{'group':<16} {'metric':<22} {'CPT':>6} {'BASE':>6} {'delta':>8}"
    print(hdr)
    print("-" * len(hdr))
    for g in groups:
        c, b = table[g]["cpt"], table[g]["base"]
        for m in METRICS:
            cv, bv = c.get(m), b.get(m)
            if cv is None and bv is None:
                continue
            cv, bv = cv or 0.0, bv or 0.0
            print(f"{g:<16} {m:<22} {cv:6.2f} {bv:6.2f} {cv - bv:+8.2f}")
    print(f"\nwrote comparison -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpt", default=None, help="responses_cpt.json (CPT->SFT arm)")
    ap.add_argument("--base", default=None, help="responses_base.json (direct SFT arm)")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--judge-base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--judge-model", default=DEFAULT_MODEL)
    ap.add_argument("--judge-api-key", default=None,
                    help="defaults to none (endpoint is unauth); or set JUDGE_API_KEY env")
    ap.add_argument("--judge-max-tokens", default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between judge calls")
    ap.add_argument("--python", default=sys.executable, help="interpreter for eval_llm.py")
    args = ap.parse_args()

    if not args.cpt and not args.base:
        raise SystemExit("provide --cpt and/or --base (responses JSON from generate.py)")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summaries = {}

    if args.cpt:
        summaries["cpt"] = judge_arm(Path(args.cpt), out / "judge_cpt.json",
                                     args.judge_base_url, args.judge_model,
                                     args.judge_api_key, args.judge_max_tokens,
                                     args.sleep, args.python)
    if args.base:
        summaries["base"] = judge_arm(Path(args.base), out / "judge_base.json",
                                      args.judge_base_url, args.judge_model,
                                      args.judge_api_key, args.judge_max_tokens,
                                      args.sleep, args.python)

    if len(summaries) == 2:
        compare(summaries["cpt"], summaries["base"], out / "judge_comparison.json")
    else:
        print("\n(judged one arm; pass both --cpt and --base for the comparison)")


if __name__ == "__main__":
    main()