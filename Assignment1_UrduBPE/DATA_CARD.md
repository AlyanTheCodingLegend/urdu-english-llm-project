# DATA CARD: Urdu corpus for the BPE tokenizer (CS 417, Assignment 1)

Numbers come from `build_corpus.py` (`data_card_tables.md`, `corpus_stats.json`). All text was collected on 2026-10-11 and stays inside the course (not republished).

## Sources
| Source (genre) | URL | Licence / terms | Collected | Raw | Cleaned |
|---|---|---|---|---|---|
| Urdu Wikipedia dump, 703,963 articles (encyclopedia) | https://dumps.wikimedia.org/urwiki/latest/ | CC BY-SA 4.0 + GFDL | 2026-10-11, published dump | 684.6 MB | 214.5 MB (thinned) |
| CC-100 Urdu, first 300 MB (web: news, blogs, forums) | https://data.statmt.org/cc-100/ | "No claims of intellectual property" on the preparation; text under Common Crawl terms of use | 2026-10-11, published corpus | 300.0 MB | 286.0 MB |
| Urdu Wikisource (literature) | https://ur.wikisource.org/w/api.php | CC BY-SA 4.0 + GFDL; many works public domain | 2026-10-11, **by me via API**, 278 requests (`logs/urdu_wikisource_requests.log`) | 44.7 MB | 44.3 MB |
| VOA Urdu, 5,503 articles (news) | https://www.urduvoa.com/ | VOA's own text is public domain (https://www.voanews.com/p/5338.html); robots.txt allows `/a/` | 2026-10-11, **by me, scraping**, 7,985 OK requests, 5 timeouts, 0 robots skips (`logs/voa_urdu_scrape.log`) | 19.9 MB | 19.7 MB |

My own collection is 64.6 MB raw (requirement: 50 MB). robots.txt was checked before every URL, nothing behind a login or paywall, no personal data, 1 s delay per worker (2 to 5 workers) for VOA and 2 s between API calls with back-off on HTTP 429.

## Corpus totals
**564.5 MB, 311,038 documents, 67,545,483 words, 1,411,358 unique words** (whitespace-separated). Split by document with seed 42: train 552.6 MB / 304,833 docs, val 6.4 MB / 3,037 docs, test 5.6 MB / 3,168 docs. Each document ends with `<|endoftext|>`; no document is in two splits.

## Cleaning steps and how much each removed
| Step | Size after (MB) | Removed (MB) |
|---|---|---|
| raw text after extraction (838,241 docs) | 1049.2 | - |
| 1. Unicode normalisation (`normalize.py`) | 1045.5 | 3.8 |
| 2. non-Urdu line filter (< 50% of a line's letters are Arabic-script) | 1026.5 | 19.0 |
| 3. random thinning of Wikipedia to 250 MB (438,786 docs; it was 60% of the data) | 613.9 | 412.6 |
| 4. boilerplate lines (found in >= 20 documents) | 574.6 | 39.2 |
| 5. short documents (< 20 words, 88,182 docs) | 564.8 | 9.8 |
| 6. exact duplicate documents (235 docs, MD5) | 564.5 | 0.3 |

Extraction: wiki markup stripped with my own regexes, VOA keeps only `<p>` text of the article body. Normalisation: NFC, Arabic yeh/alef maksura to U+06CC, Arabic kaf to U+06A9, Arabic heh to U+06C1 (U+06BE kept), tatweel, ZWJ, direction marks, BOM and control characters removed, digits to ASCII, whitespace collapsed; ZWNJ is kept (Urdu uses it on purpose) apart from repeats and ZWNJs next to spaces. The language filter works per line, so English words inside Urdu sentences survive (Latin is 1.4% of letters). Boilerplate is mostly web menus and share buttons in CC-100.

## Known gaps and biases
- **Source mix:** CC-100 is 51% of the final text (noisy, news-heavy, old snapshots, taken from the start of the file, not a random sample), Wikipedia 38%, Wikisource 8%, VOA 3.5%.
- **Genres:** encyclopedia and news dominate. Little dialogue, social media, recent fiction or poetry (Wikisource poetry is mostly classical or religious). Roman Urdu is absent on purpose (mostly-Latin lines are filtered).
- **Wikipedia:** many short or translated stubs (median raw article 372 bytes); topics skew to places, people and dates; the thinning is random, so which articles survive is arbitrary.
- **VOA** is translated international news; **Wikisource** has older spelling and much Qur'anic text with heavy diacritics. Pakistani Urdu is covered far better than Indian Urdu.
- **Leftover noise:** under 0.5% of documents still contain wiki-markup remnants (`[[`, `{{`, `<ref`) or raw URLs.
- **Near duplicates** are not removed (only exact duplicates and repeated lines), so near-copies can sit in different splits.
- **Licences:** Wikimedia text is share-alike and CC-100 gives no rights on the underlying web text, hence no redistribution outside the course.
