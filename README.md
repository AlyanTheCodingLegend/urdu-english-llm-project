# Urdu–English Bilingual LLM — CS 417 Semester Project

Adapts **`Qwen/Qwen2.5-0.5B`** into a bilingual **Urdu–English instruction-following
assistant** via **Continual Pre-Training (CPT)** on a grafted Urdu tokenizer, then
**Supervised Fine-Tuning (SFT)** on a balanced bilingual instruction set, followed by the
required ablations and publication of the model to Hugging Face.

**Model:** https://huggingface.co/alyanmemon/qwen2.5-0.5b-urdu-en

## Deliverables

| # | Deliverable | Status | Location |
|---|-------------|--------|----------|
| 1 | Clean, reproducible code repo + executed notebooks | done | `src/`, `notebooks/`, `tools/` |
| 2 | Published model weights on Hugging Face | done (public) | `alyanmemon/qwen2.5-0.5b-urdu-en` |
| 3 | Technical report (plain text) | done | `TECHNICAL_REPORT.txt` |
| 4 | Streamlit bilingual chat demo | done | `demo/app.py` |

## Pipeline

```
Assignment-1 Urdu BPE merges
        |
        v
 src/graft_tokenizer.py    fold 10k Urdu merges into Qwen tokenizer   (151,643 -> 161,665)
        |
        v
 src/preprocess.py         tokenize Urdu + English corpora -> flat uint32 streams
        |
        v
 src/cpt.py                mixed-ratio Continual Pre-Training          (ablation over Urdu %)
        |
        v
 src/build_sft_data.py     urdu-instruct + alpaca -> bilingual SFT jsonl
 src/sft.py                SFT with ChatML + response-only loss masking
        |
        v
 src/eval_ppl.py           Urdu & English perplexity / bits-per-char
 src/build_eval_prompts.py + src/generate.py + src/eval_llm.py         LLM-as-a-Judge
        |
        v
 src/upload_hf.py          push tokenizer + model -> HF Hub
 demo/app.py               Streamlit bilingual chat UI
```

The notebooks in `notebooks/` were executed on Kaggle (dual Nvidia T4) and include their
real outputs.

## Key results

### Urdu-data-proportion ablation (CPT, grafted vocab 161,665)

| Urdu ratio | Urdu PPL | Urdu BPC | English PPL | English BPC |
|-----------:|---------:|---------:|------------:|------------:|
| 0 %  | 83,200.23 | 5.572  | 15.9546 | 0.9193 |
| 10 % |      50.17 | 1.9258 | 16.1061 | 0.9224 |
| 20 % |      35.00 | 1.7486 | 16.3685 | 0.9278 |
| 30 % |      29.49 | 1.6644 | 16.9059 | 0.9385 |
| 50 % |      24.06 | 1.5644 | 17.8898 | 0.9573 |

Urdu perplexity improves about 3,400x from 0% to 50% while English perplexity degrades only
about 12%, so the English replay buffer keeps catastrophic forgetting modest. Full numbers
and hyperparameters are in `results/ablation_summary.json` and `TECHNICAL_REPORT.txt`.

### CPT-then-SFT vs direct SFT (LLM-as-a-Judge, 65 bilingual prompts)

Mean scores on a 1 to 5 scale (final short-cap generation). The CPT-then-SFT arm wins on
the overall score and on every aggregate metric, with the largest gap on translation.

| Group        | CPT overall | Base overall |
|--------------|------------:|-------------:|
| all          | **1.37**    | 1.28         |
| translation  | **1.39**    | 1.14         |
| urdu         | **1.20**    | 1.10         |
| english      | **1.64**    | 1.56         |
| qa           | 1.16        | 1.16         |
| summarization| 1.50        | 1.50         |
| general      | 2.00        | **2.17**     |

Per-prompt scores and the generated responses are in `results/`.

## Repo layout

```
src/                       pipeline scripts (graft, preprocess, cpt, sft, eval, upload)
notebooks/                 executed Kaggle notebooks 01-05 (with real outputs)
demo/                      Streamlit bilingual chat app (app.py, requirements.txt)
results/                   ablation summary, judge comparison, sample responses
data/tokenizer/            grafted tokenizer + graft_report.json
data/sft/                  sft_stats.json (+ built jsonl, gitignored)
data/eval/                 eval_prompts.json (+ english_test.txt, gitignored)
Assignment1_UrduBPE/       Assignment-1 Urdu BPE tokenizer (source of the merges)
tools/                     LLM-judge orchestration (run_judging.py)
experiments/               tokenizer-graft feasibility scripts
TECHNICAL_REPORT.txt       full technical write-up (plain text)
```

Heavy, regenerable artifacts (`data/tokens/`, the large corpora, the built SFT jsonl) are
listed in `.gitignore`; each can be rebuilt from `src/`.

## Design decisions

- **Graft, don't retrain.** Folding the 10k Urdu merges into Qwen's tokenizer keeps all
  English tokens and the pretrained weight alignment, and measured **1.985x better Urdu
  compression** (0.6527 -> 0.3288 tok/char). Gains flatten past ~10k merges.
- **Separate Urdu / English token streams** so the mixture ablation is just a change of
  `--urdu-ratio`, with no re-tokenization.
- **English replay buffer** (wikitext-103) limits forgetting; 20-50% English keeps the
  English PPL rise to about 12% even at a 50% Urdu mix.
- **fp16, not bf16** — T4 is Turing (sm_75), no bf16. A single GPU is pinned to avoid an
  `nn.DataParallel` fallback that was ~2.6x slower.
- **Report PPL and bits-per-character** — PPL is tokenizer-dependent (base 151k vs grafted
  161k vocab); BPC is the fair cross-model metric.
- **Response-only loss masking in SFT** — labels are `-100` on prompt tokens so the model
  learns to produce the answer, not memorize the instruction.
- **Grafted embedding rows are trainable** (`tie_word_embeddings=True`) so the new vocabulary
  can actually be learned.

## Reproduce

Notebooks run on Kaggle in this order (each consumes the previous one's saved output):

```
01_setup_and_data     graft tokenizer, build token streams, SFT data, eval prompts
02_cpt_ablation       five-ratio CPT ablation + perplexity evaluation
03_sft_and_eval       two SFT arms (CPT->SFT and direct SFT) + response generation
04_upload_hf          publish the model to Hugging Face
05_regen_responses    regenerate responses with the final decoding settings
```

Local judging uses an OpenAI-compatible judge endpoint (Kaggle cannot reach it):

```bash
python tools/run_judging.py --cpt results/responses_short_cpt.json \
  --base results/responses_short_base.json --out-dir results/ \
  --judge-base-url http://100.73.182.25:8080 --judge-model Qwen4-Coding-P2 \
  --judge-max-tokens 1024
```

`Qwen4-Coding-P2` is only the model alias registered on that endpoint; the
underlying judge model is Qwen4-35B-A3B (a 35B-parameter mixture-of-experts,
about 3B active parameters).

## Demo

```bash
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

The app loads `alyanmemon/qwen2.5-0.5b-urdu-en` from the Hub, answers in the language of the
question, and uses a GPU when available (otherwise CPU).

> Windows note: set `PYTHONIOENCODING=utf-8` (or the scripts reconfigure stdout) so Urdu text
> prints without cp1252 errors.