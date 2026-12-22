| Step | Size after step (MB) | Removed in this step (MB) |
|---|---|---|
| raw text (after extraction) | 1049.2 | - |
| Unicode normalisation | 1045.5 | 3.8 |
| non-Urdu line filter (ratio < 0.5) | 1026.5 | 19.0 |
| random thinning of over-represented sources (urdu_wikipedia=250 MB; 438,786 docs) | 613.9 | 412.6 |
| boilerplate lines (in >= 20 docs) | 574.6 | 39.2 |
| short documents (< 20 words, 88,182 docs) | 564.8 | 9.8 |
| exact duplicate documents (235 docs) | 564.5 | 0.3 |

| Source | Raw MB | Cleaned MB | Docs |
|---|---|---|---|
| cc100 | 300.0 | 286.0 | 101,132 |
| urdu_wikisource | 44.7 | 44.3 | 10,896 |
| voa_urdu | 19.9 | 19.7 | 5,369 |
| urdu_wikipedia | 684.6 | 214.5 | 193,641 |

Totals: 564.5 MB, 311,038 documents, 67,545,483 words, 1,411,358 unique words

| Split | Docs | MB | Words |
|---|---|---|---|
| train | 304,833 | 552.6 | 66,117,623 |
| val | 3,037 | 6.4 | 763,643 |
| test | 3,168 | 5.6 | 664,217 |
