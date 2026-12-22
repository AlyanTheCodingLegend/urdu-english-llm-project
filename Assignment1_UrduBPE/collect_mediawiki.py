"""
collect_mediawiki.py  (my OWN collection through an API, part of the 50 MB requirement)
uses the MediaWiki API of a wiki (default: urdu wikisource = literature) and downloads the pages.
every request is logged in logs/<name>_requests.log as evidence (url, time, bytes).

how it gets the text: generator=allpages + prop=revisions gives the WIKITEXT of 50 pages per request
(prop=extracts returns full text for only ONE page per request, so it is not usable for bulk), then the
markup is stripped with clean_wikitext() from extract_wikipedia.py (my own regex cleaner, no wikiextractor).
the run is resumable: pages already in raw/<name>.jsonl are skipped, so re-running never duplicates.

    python collect_mediawiki.py --api https://ur.wikisource.org/w/api.php --name urdu_wikisource
    (you can also run it for https://ur.wikibooks.org/w/api.php etc.)

licence: wikimedia text is CC BY-SA 4.0 (+ GFDL), see the wiki footer / https://foundation.wikimedia.org/wiki/Terms_of_Use
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

import requests

from extract_wikipedia import clean_wikitext

UA_BASE = "NUST-CS417-assignment-bot/1.0 (student project, educational use, low request rate)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="https://ur.wikisource.org/w/api.php")
    ap.add_argument("--name", default="urdu_wikisource")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between requests, be polite")
    ap.add_argument("--max-mb", type=float, default=200)
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--contact", default=os.environ.get("SCRAPER_CONTACT", ""),
                    help="optional contact (email/url) appended to the User-Agent")
    args = ap.parse_args()
    headers = {"User-Agent": UA_BASE + (f" contact: {args.contact}" if args.contact else "")}

    os.makedirs("raw", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    out_path = f"raw/{args.name}.jsonl"
    log_path = f"logs/{args.name}_requests.log"
    base = args.api.replace("/w/api.php", "")

    done, total_bytes = set(), 0
    if os.path.exists(out_path):                      # resume: never write a page twice
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                done.add(rec["url"])
                total_bytes += len(rec["text"].encode("utf-8"))

    params = {
        "action": "query", "format": "json", "formatversion": 2,
        "generator": "allpages", "gapnamespace": 0, "gapfilterredir": "nonredirects", "gaplimit": 50,
        "prop": "revisions", "rvprop": "content", "rvslots": "main",
    }
    n_docs = 0
    state_path = f"logs/{args.name}_continue.json"     # where the api left off, so a re-run resumes there
    cont = json.load(open(state_path)) if os.path.exists(state_path) else {}
    with open(out_path, "a", encoding="utf-8") as fout, open(log_path, "a", encoding="utf-8") as flog:
        while total_bytes < args.max_mb * 1e6:
            for attempt in range(8):                     # 429 / 5xx: wait (Retry-After if given) and try again
                r = requests.get(args.api, params={**params, **cont}, headers=headers, timeout=60)
                if r.status_code == 429 or r.status_code >= 500:
                    wait = float(r.headers.get("Retry-After", 0) or 0) or min(300, 10 * 2 ** attempt)
                    flog.write(f"{datetime.now(timezone.utc).isoformat()}\tHTTP{r.status_code}_RETRY_IN_{wait:.0f}s\t{r.url}\t0\n")
                    flog.flush()
                    time.sleep(wait)
                    continue
                break
            r.raise_for_status()
            data = r.json()
            flog.write(f"{datetime.now(timezone.utc).isoformat()}\t{r.url}\t{len(r.content)}\n")
            for page in data.get("query", {}).get("pages", []):
                url = base + "/wiki/" + page["title"].replace(" ", "_")
                if url in done:
                    continue
                revs = page.get("revisions") or []
                wikitext = revs[0]["slots"]["main"].get("content", "") if revs else ""
                text = clean_wikitext(wikitext)
                if len(text) < args.min_chars:
                    continue
                fout.write(json.dumps({"source": args.name, "url": url, "text": text}, ensure_ascii=False) + "\n")
                done.add(url)
                total_bytes += len(text.encode("utf-8"))
                n_docs += 1
            fout.flush()
            print(f"\r{n_docs} new docs, {total_bytes / 1e6:.1f} MB total", end="", flush=True)
            if "continue" not in data:
                if os.path.exists(state_path):
                    os.remove(state_path)
                break
            cont = data["continue"]
            with open(state_path, "w") as sf:
                json.dump(cont, sf)
            time.sleep(args.delay)
    print(f"\ndone: {n_docs} new docs, {total_bytes / 1e6:.1f} MB total -> {out_path}")


if __name__ == "__main__":
    main()
