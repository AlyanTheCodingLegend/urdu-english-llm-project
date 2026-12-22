"""
extract_wikipedia.py
reads the urdu wikipedia dump (xml.bz2) and strips the wiki markup myself (no wikiextractor).
output goes to raw/wikipedia.jsonl

    python extract_wikipedia.py --dump data/downloads/urwiki-latest-pages-articles.xml.bz2 --out raw/wikipedia.jsonl
"""
import argparse
import bz2
import json
import os
import re
import xml.etree.ElementTree as ET

from tqdm import tqdm

# patterns for stripping markup
RE_COMMENT = re.compile(r"<!--.*?-->", re.S)
RE_REF = re.compile(r"<ref[^>]*?/>|<ref[^>]*?>.*?</ref>", re.S)
RE_TAGS = re.compile(r"</?[a-zA-Z][^>]*>")
RE_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")          # innermost template, i loop until none left
RE_TABLE = re.compile(r"\{\|.*?\|\}", re.S)
RE_FILE = re.compile(r"\[\[(?:File|Image|فائل|تصویر|زمرہ|Category|زمرہ)[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", re.I)
RE_LINK_PIPE = re.compile(r"\[\[[^\]|]*\|([^\]]*)\]\]")
RE_LINK = re.compile(r"\[\[([^\]]*)\]\]")
RE_EXT_LINK = re.compile(r"\[https?://[^\s\]]+\s*([^\]]*)\]")
RE_URL = re.compile(r"https?://\S+")
RE_BOLD = re.compile(r"'{2,5}")
RE_HEADING = re.compile(r"^=+\s*(.*?)\s*=+\s*$", re.M)
RE_LIST = re.compile(r"^[*#:;]+\s*", re.M)
RE_ENTITY = re.compile(r"&(nbsp|amp|lt|gt|quot);")
ENT = {"nbsp": " ", "amp": "&", "lt": "<", "gt": ">", "quot": '"'}


def clean_wikitext(t):
    t = RE_COMMENT.sub("", t)
    t = RE_REF.sub("", t)
    t = RE_TABLE.sub("", t)
    for _ in range(10):                       # nested templates
        new = RE_TEMPLATE.sub("", t)
        if new == t:
            break
        t = new
    t = RE_FILE.sub("", t)
    t = RE_LINK_PIPE.sub(r"\1", t)
    t = RE_LINK.sub(r"\1", t)
    t = RE_EXT_LINK.sub(r"\1", t)
    t = RE_TAGS.sub("", t)
    t = RE_URL.sub("", t)
    t = RE_BOLD.sub("", t)
    t = RE_HEADING.sub(r"\1", t)
    t = RE_LIST.sub("", t)
    t = RE_ENTITY.sub(lambda m: ENT[m.group(1)], t)
    return t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", default="raw/wikipedia.jsonl")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    n = 0
    with bz2.open(args.dump, "rb") as f, open(args.out, "w", encoding="utf-8") as fout:
        root = None
        for event, elem in tqdm(ET.iterparse(f, events=("start", "end")), desc="reading dump"):
            if root is None:
                root = elem                   # first element = <mediawiki>, kept so it can be cleared below
                continue
            if event == "end" and elem.tag.endswith("}page"):
                ns = elem.find("./{*}ns")
                redirect = elem.find("./{*}redirect")
                title = elem.findtext("./{*}title") or ""
                text = elem.findtext("./{*}revision/{*}text") or ""
                # only normal articles (namespace 0) and not redirects
                if ns is not None and ns.text == "0" and redirect is None and text:
                    clean = clean_wikitext(text)
                    if clean:
                        fout.write(json.dumps({"source": "urdu_wikipedia", "url": "https://ur.wikipedia.org/wiki/" + title.replace(" ", "_"),
                                               "text": clean}, ensure_ascii=False) + "\n")
                        n += 1
                elem.clear()
                root.clear()                  # drop the finished <page> elements, otherwise memory keeps growing
    print(f"wrote {n:,} articles to {args.out}")


if __name__ == "__main__":
    main()
