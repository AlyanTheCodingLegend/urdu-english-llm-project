# Urdu BPE Tokenizer from Scratch (CS 417, Assignment 1)

**Team**

| Name | CMS ID |
|---|---|
| Alyan Ahmed Memon | 469355 |
| Saqib Mehdi | 462682 |
| Abdul Basit | 462779 |

CS 417: Large Language Models, Spring 2026, School of Electrical Engineering and Computer Science, NUST.

Python 3.10+ needed.  `pip install regex numpy tqdm requests beautifulsoup4 tiktoken`
(tiktoken is only used in `analyze_tokenizer.py` for comparison, never in the tokenizer itself.)

## Files
| file | what it does |
|---|---|
| normalize.py | my Unicode normalizer |
| bpe.py | `BPETokenizer` (reference trainer, fast trainer, encode, decode, save/load) |
| train_tokenizer.py | trains to 50,000 tokens, saves tokenizer.json, logs time + machine |
| encode_corpus.py | train.txt / val.txt -> train.bin / val.bin (uint16) |
| test_bpe.py | checks: reference == fast merges, lossless, pre-tokenizer, special token |
| collect_mediawiki.py, scrape_news.py | my own collection (MediaWiki API + polite news scraping) with evidence logs in logs/ |
| extract_wikipedia.py, to_jsonl.py | convert downloaded corpora (Wikipedia dump, CC-100) to raw/*.jsonl |
| build_corpus.py | clean, dedupe, split -> train.txt / val.txt / test.txt + stats for the data card |
| analyze_tokenizer.py | tables for Part C |
| DATA_CARD.md | sources, licences, cleaning numbers, gaps and biases |

## Large files (shared drive)
`train.txt`, `val.txt`, `test.txt`, `train.bin` and `val.bin` are too large for the archive and are here:
https://drive.google.com/drive/folders/1Zfy37adT0wW_wiPNzKcQHKzPQ4B6g-hr?usp=sharing

## Exact commands to rebuild the tokenizer from train.txt
```
python test_bpe.py
python train_tokenizer.py --train train.txt --vocab-size 50000 --out tokenizer.json
python encode_corpus.py --tokenizer tokenizer.json --inputs train.txt val.txt
python analyze_tokenizer.py --tokenizer tokenizer.json --test test.txt --inputs hand_inputs.json
```

## 1 MB sample check (reference vs fast must give the same merges)
```
python train_tokenizer.py --train train.txt --max-bytes 1000000 --vocab-size 557 --reference --out sample_ref.json
python train_tokenizer.py --train train.txt --max-bytes 1000000 --vocab-size 557 --out sample_fast.json
python -c "import json;print(json.load(open('sample_ref.json'))['merges']==json.load(open('sample_fast.json'))['merges'])"
python test_bpe.py train.txt        # same check + the other tests on a real sample
```
(The reference trainer recounts everything after every merge, so keep the sample vocab small, a few hundred merges.)

## Rebuilding the corpus (order)
```
# published corpora (downloads go to data/downloads/)
curl -L -o data/downloads/urwiki-latest-pages-articles.xml.bz2 https://dumps.wikimedia.org/urwiki/latest/urwiki-latest-pages-articles.xml.bz2
curl -L -o data/downloads/ur.txt.xz https://data.statmt.org/cc-100/ur.txt.xz
python extract_wikipedia.py --dump data/downloads/urwiki-latest-pages-articles.xml.bz2 --out raw/wikipedia.jsonl
python to_jsonl.py --input data/downloads/ur.txt.xz --source cc100 --mode blank --max-mb 250 --out raw/cc100.jsonl

# my own collection (logs/ holds the evidence)
python collect_mediawiki.py --api https://ur.wikisource.org/w/api.php --name urdu_wikisource
python scrape_news.py --name voa_urdu --sitemap https://www.urduvoa.com/sitemap.xml --sitemap-contains sitemap_445_ \
    --url-contains /a/ --selector "div#article-content" --max-mb 40 --workers 5   # i stopped it at about 20 MB, it resumes if re-run

# clean, deduplicate, split
python build_corpus.py --raw raw --out . --seed 42
```
On Git Bash for Windows put `MSYS_NO_PATHCONV=1` in front of the `scrape_news.py` command, otherwise `/a/` is rewritten into a path.
Both collection scripts take an optional `--contact you@example.com` that is appended to the User-Agent.
