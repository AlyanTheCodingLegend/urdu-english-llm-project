#!/usr/bin/env python
"""
src/build_eval_prompts.py — Assemble the curated bilingual evaluation set.

The brief requires "a curated set of 50+ bilingual prompts (covering QA,
summarization, and translation)". This builds that set:

  qa           sampled from the Alif test split (held out from SFT training)
  translation  curated Urdu<->English sentence pairs (with references)
  summarization curated short passages + a summarize instruction
  general      a few open instruction-following prompts

Output: data/eval/eval_prompts.json
Each item: {"id", "task", "lang", "prompt", "reference"(optional), "source_text"(optional)}

The reference / source_text fields let the judge do reference-aware scoring where
available; for tasks without a gold reference the judge scores quality directly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------
# curated translation pairs (Urdu <-> English)
# --------------------------------------------------------------------------
TRANSLATION = [
    # (urdu, english)
    ("آج موسم بہت خوبصورت ہے اور سورج چمک رہا ہے۔",
     "The weather is very beautiful today and the sun is shining."),
    ("میں ہر صبح چھ بجے اٹھتا ہوں اور ورزش کرتا ہوں۔",
     "I wake up at six every morning and exercise."),
    ("پاکستان کی معیشت زراعت پر بہت منحصر ہے۔",
     "Pakistan's economy is highly dependent on agriculture."),
    ("کتابیں پڑھنا علم کا خزانہ ہے۔",
     "Reading books is the treasure of knowledge."),
    ("وہ کل اسکول نہیں گیا کیونکہ وہ بیمار تھا۔",
     "He did not go to school yesterday because he was sick."),
    ("ہمارے ملک میں تہواروں کی بہت زیادہ اہمیت ہے۔",
     "In our country, festivals are very important."),
    (" Artificial intelligence کا استعمال ہر شعبے میں بڑھ رہا ہے۔",
     "The use of artificial intelligence is increasing in every field."),
    ("دریاؤں کا صاف رہنا ہمارے لیے ضروری ہے۔",
     "It is essential for us that the rivers remain clean."),
    ("مجھے آج شام کو اپنے دوستوں سے ملنا ہے۔",
     "I have to meet my friends this evening."),
    ("پانی پیना صحت کے لیے بہت ضروری ہے۔",
     "Drinking water is very important for health."),
    ("کرکٹ پاکستان کا قومی کھیل ہے۔",
     "Cricket is the national sport of Pakistan."),
    ("میں کل کے امتحان کے لیے تیار ہورہا ہوں۔",
     "I am preparing for tomorrow's exam."),
    ("علم حاصل کرنا ہر انسان کا حق ہے۔",
     "Acquiring knowledge is the right of every human."),
    ("ہمیں اپنے ماحول کو صاف اور سبز رکھنا چاہیے۔",
     "We should keep our environment clean and green."),
]

# --------------------------------------------------------------------------
# curated summarization passages (lang, passage, instruction)
# --------------------------------------------------------------------------
SUMMARIZATION = [
    ("urdu",
     "پاکستان ایک بڑا زرعی ملک ہے۔ یہاں کی اکثریت کسان ہے اور گندم، چاول، کپاس اور گنا "
     "ملک کی معیشت کے اہم ستون ہیں۔ حکومت زرعی اصلاحات اور جدید طریقوں کے استعمال پر "
     "زور دے رہی ہے تاکہ پیداوار بڑھائی جا سکے۔ تاہم آب و ہوا کی تبدیلی اور پانی کی "
     "کمی جیسی مسائل کسانوں کے سامنے بڑی چیلنجز ہیں۔",
     "اس متن کا مختصر خلاصہ لکھیں۔"),
    ("urdu",
     "مصنوعی ذہانت یعنی artificial intelligence آج کی ٹیکنالوجی کا سب سے تیز رفتار شعبہ ہے۔ "
     "اس سے طب، تعلیم، کاروبار اور ٹرانسپورٹ جیسے میدانوں میں انقلابی تبدیلیاں آ رہی ہیں۔ "
     "کچھ ماہرین اس کے فوائد پر زور دیتے ہیں جبکہ دیگر اخلاقی خدشات کا بھی ذکر کرتے ہیں۔",
     "دی گئی معلومات کو دو جملوں میں خلاصہ کریں۔"),
    ("english",
     "Renewable energy sources such as solar and wind power are rapidly becoming cheaper "
     "than fossil fuels. Many countries have set ambitious targets to reduce carbon "
     "emissions and shift to clean energy. However, the intermittent nature of solar and "
     "wind power means that better energy storage solutions are still needed.",
     "Summarize the passage in one sentence."),
    ("english",
     "The Internet of Things connects everyday devices to the internet, allowing them to "
     "send and receive data. From smart home appliances to industrial sensors, IoT is "
     "transforming how we interact with technology. While it offers convenience and "
     "efficiency, it also raises important privacy and security concerns.",
     "Summarize this text in two sentences."),
    ("urdu",
     "تعلیم کسی بھی قوم کی ترقی کی بنیاد ہے۔ جب ایک معاشرے میں ہر بچے کو اچھی تعلیم "
     "ملتی ہے تو معاشرہ ترقی کرتا ہے۔ تعلیم سے لوگوں میں شعور آتا ہے اور وہ اپنے "
     "حقوق کے بارے میں باخبر رہتے ہیں۔",
     "اس متن کا خلاصہ ایک جملے میں لکھیں۔"),
    ("english",
     "Climate change is one of the greatest challenges facing the world today. Rising "
     "global temperatures are causing melting glaciers, extreme weather, and rising sea "
     "levels. Scientists agree that reducing greenhouse gas emissions is essential to "
     "limit the worst effects of global warming.",
     "Summarize this passage in one sentence."),
]

# --------------------------------------------------------------------------
# general instruction-following prompts
# --------------------------------------------------------------------------
GENERAL = [
    ("urdu", "پاکستان کے بارے میں پانچ دلچسپ حقائق بتائیں۔"),
    ("urdu", "ایک بچے کو سائنس کی طرف کیسے راغب کیا جا سکتا ہے؟ مختصر جواب دیں۔"),
    ("urdu", "صحت مند غذا کے بارے میں تین مشورے دیں۔"),
    ("english", "Explain the theory of evolution in simple terms."),
    ("english", "What are the benefits of learning a second language? Give three points."),
    ("english", "Write a short paragraph about the importance of time management."),
]

# english QA prompts (Alif is Urdu-only, so these are curated)
ENGLISH_QA = [
    "What is the capital of Pakistan?",
    "Name two primary colors.",
    "Why is the sky blue?",
    "What is photosynthesis?",
    "Who wrote the national anthem of Pakistan?",
]


def sample_urdu_qa(n: int, seed: int = 42):
    from datasets import load_dataset
    ds = load_dataset("large-traversaal/urdu-instruct", split="test")
    qa = [r for r in ds if r.get("category") == "qa"]
    import random
    random.Random(seed).shuffle(qa)
    return qa[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdu-qa-count", type=int, default=20)
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "eval" / "eval_prompts.json"))
    args = ap.parse_args()

    items = []
    pid = 0

    # Urdu QA from the held-out Alif test split
    for r in sample_urdu_qa(args.urdu_qa_count):
        pid += 1
        items.append({"id": pid, "task": "qa", "lang": "urdu",
                      "prompt": r["instruction"].strip(),
                      "reference": r["output"].strip(), "source": "alif_test"})

    # English QA (curated)
    for q in ENGLISH_QA:
        pid += 1
        items.append({"id": pid, "task": "qa", "lang": "english", "prompt": q,
                      "source": "curated"})

    # translation (both directions, with references)
    for ur, en in TRANSLATION:
        pid += 1
        items.append({"id": pid, "task": "translation", "lang": "urdu",
                      "prompt": f"Translate this sentence to English: '{ur}'",
                      "reference": en, "source": "curated"})
        pid += 1
        items.append({"id": pid, "task": "translation", "lang": "english",
                      "prompt": f"Translate this sentence to Urdu: '{en}'",
                      "reference": ur, "source": "curated"})

    # summarization
    for lang, passage, instr in SUMMARIZATION:
        pid += 1
        items.append({"id": pid, "task": "summarization", "lang": lang,
                      "prompt": f"{passage}\n\n{instr}",
                      "source_text": passage, "source": "curated"})

    # general
    for lang, prompt in GENERAL:
        pid += 1
        items.append({"id": pid, "task": "general", "lang": lang, "prompt": prompt,
                      "source": "curated"})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    from collections import Counter
    print(f"wrote {len(items)} prompts -> {out}")
    print("by task:", dict(Counter(i["task"] for i in items)))
    print("by lang:", dict(Counter(i["lang"] for i in items)))


if __name__ == "__main__":
    main()