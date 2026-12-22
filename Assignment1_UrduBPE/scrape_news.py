"""
scrape_news.py  (my OWN collection by scraping, part of the 50 MB requirement)
polite sitemap crawler for a urdu news site (i used VOA Urdu, see DATA_CARD.md):
  - checks robots.txt before every url (urllib.robotparser) and skips what is disallowed
  - honours Crawl-delay if the site sets one, otherwise waits --delay seconds per worker
  - handles .xml.gz sitemaps and nested sitemap indexes
  - saves the text of every article page in raw/<name>.jsonl (resumable)
  - logs every url with time, status and size in logs/<name>_scrape.log (this is the evidence)
before running it on a site, read the site's terms of use and skip sites that forbid scraping.
VOA's copyright statement says text produced by VOA itself is in the public domain, and its robots.txt allows the /a/ article pages.

    python scrape_news.py --name voa_urdu --sitemap https://www.urduvoa.com/sitemap.xml \
        --sitemap-contains sitemap_445_ --url-contains /a/ --selector "div#article-content" --max-mb 40 --workers 5
"""
import argparse
import gzip
import json
import os
import random
import re
import time
import urllib.robotparser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

UA_BASE = "NUST-CS417-assignment-bot/1.0 (student project, educational use, low request rate)"


def get(url, headers):
    r = requests.get(url, headers=headers, timeout=30)
    r.raise_for_status()
    return r


def fetch_xml(url, headers):
    data = get(url, headers).content
    if url.endswith(".gz") or data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return data.decode("utf-8", errors="replace")


def sitemap_urls(url, headers, sitemap_contains="", depth=0):
    """walk a sitemap (and nested sitemap indexes). nested sitemaps are only followed if their url
    contains --sitemap-contains. yields page urls"""
    xml = fetch_xml(url, headers)
    locs = [m.strip() for m in re.findall(r"<loc>\s*(.*?)\s*</loc>", xml, re.S)]
    if "<sitemapindex" in xml and depth < 3:
        for loc in locs:
            if sitemap_contains and sitemap_contains not in loc:
                continue
            yield from sitemap_urls(loc, headers, sitemap_contains, depth + 1)
    else:
        yield from locs


def extract_text(html, selector):
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript", "figure"]):
        t.decompose()
    root = soup.select_one(selector) if selector else None
    scope = root if root is not None else soup
    # take <p> tags, that skips most menus / buttons. short ones are dropped.
    paras = [p.get_text(" ", strip=True) for p in scope.find_all("p")]
    paras = [p for p in paras if len(p) > 40]
    return "\n".join(paras)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--sitemap", required=True)
    ap.add_argument("--sitemap-contains", default="", help="only follow nested sitemaps whose url has this part")
    ap.add_argument("--url-contains", default="", help="only fetch page urls with this part")
    ap.add_argument("--selector", default="", help="css selector of the article body (falls back to whole page)")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds each worker waits after a request")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-mb", type=float, default=80)
    ap.add_argument("--seed", type=int, default=0, help="urls are shuffled with this seed so all years are sampled")
    ap.add_argument("--contact", default=os.environ.get("SCRAPER_CONTACT", ""),
                    help="optional contact (email/url) appended to the User-Agent")
    args = ap.parse_args()

    ua = UA_BASE + (f" contact: {args.contact}" if args.contact else "")
    headers = {"User-Agent": ua}
    os.makedirs("raw", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    root = "{0.scheme}://{0.netloc}".format(urlparse(args.sitemap))
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(root + "/robots.txt")
    rp.read()
    delay = max(args.delay, float(rp.crawl_delay(ua) or 0))

    out_path = f"raw/{args.name}.jsonl"
    log_path = f"logs/{args.name}_scrape.log"
    done, total = set(), 0
    if os.path.exists(out_path):                      # resume support
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                done.add(rec["url"])
                total += len(rec["text"].encode("utf-8"))

    if not rp.can_fetch(ua, args.sitemap):
        raise SystemExit("robots.txt disallows the sitemap")
    urls = [u for u in dict.fromkeys(sitemap_urls(args.sitemap, headers, args.sitemap_contains))   # dict = dedupe, keeps order
            if (not args.url_contains or args.url_contains in u) and u not in done]
    random.Random(args.seed).shuffle(urls)
    print(f"{len(urls):,} candidate urls, already have {total / 1e6:.1f} MB, delay {delay}s x {args.workers} workers")

    def work(url):
        ts = datetime.now(timezone.utc).isoformat()
        if not rp.can_fetch(ua, url):
            return ts, url, "SKIPPED_ROBOTS", ""
        try:
            html = get(url, headers).text
            status = "OK"
            text = extract_text(html, args.selector)
        except Exception as e:
            status, text = f"ERROR {type(e).__name__}", ""
        time.sleep(delay)
        return ts, url, status, text

    with open(out_path, "a", encoding="utf-8") as fout, open(log_path, "a", encoding="utf-8") as flog, \
            ThreadPoolExecutor(args.workers) as pool:
        chunk = args.workers * 10
        for i in range(0, len(urls), chunk):
            if total >= args.max_mb * 1e6:
                break
            for ts, url, status, text in pool.map(work, urls[i:i + chunk]):
                size = len(text.encode("utf-8"))
                flog.write(f"{ts}\t{status}\t{url}\t{size}\n")
                if status == "OK" and size > 300:
                    fout.write(json.dumps({"source": args.name, "url": url, "text": text}, ensure_ascii=False) + "\n")
                    total += size
            fout.flush()
            flog.flush()
            print(f"\r{total / 1e6:.1f} MB", end="", flush=True)
    print(f"\ndone: {total / 1e6:.1f} MB -> {out_path}")


if __name__ == "__main__":
    main()
