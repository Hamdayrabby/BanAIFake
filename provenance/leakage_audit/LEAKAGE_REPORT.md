# Cross-label contamination audit — `All60Kdataset.csv`

Run 2026-09-02. Scripts: `check_leakage.py` (stage 1, exact) and
`check_leakage_near.py` (stage 2, TF-IDF cosine).

Everything this audit produced lives in `leakage_audit/`; the two input CSVs stay
in the repo root and both scripts resolve them from the parent directory, so they
run unchanged from either location.

## Verdict

**Your ~2k estimate was right in kind and low in degree: 3,210 of the 12,903
human-fake articles (24.88%) are duplicates of articles sitting in the real
pool.** 1,987 are byte-identical; the remaining 1,223 differ only by a stripped
byline or dateline and were invisible to exact hashing.

## Corpus shape (measured, not assumed)

| | rows |
|---|---|
| `All60Kdataset.csv` total | 61,581 (not 60,000) |
| `Label=1` (real) | 48,678 |
| `Label=0` (fake) | 12,903 |
| rows with unusable Content | 5 |

`categorized_human_fake_12k_4domain.csv` **is** the `Label=0` block, confirmed
rather than assumed: 12,900 of its 12,903 `Unnamed: 0` values resolve to a row
in the 60k index, and the content matches byte-for-byte at that index in
**12,900 of 12,900** cases, 0 mismatches. (The 3 unresolved are the near-empty
rows.) So `Unnamed: 0` is a trustworthy stable key back into the 60k file.

## Stage 1 — exact duplication

Content normalised two ways: whitespace-collapsed, and again with all
punctuation/markdown stripped (so a re-typed comma still collides).

| | exact | punctuation-stripped |
|---|---|---|
| distinct texts | 57,870 | 57,731 |
| duplicate groups | 3,305 | 3,370 |
| **cross-label groups** | **1,973** | **1,984** |
| cross-label rows | 3,954 | 3,984 |

Group composition is almost entirely one-to-one: 1,971 groups are exactly
`{fake: 1, real: 1}`, 10 are `{fake: 1, real: 2}`, 3 are `{fake: 2, real: 2}`.
Distinct rows implicated: **1,987 fake, 1,997 real.**

Headlines are duplicated far more widely — 3,076 cross-label groups / 6,389
rows — but that is expected and mostly legitimate: a real report and a fake
about the same event can share a headline. Headline collision alone is not
evidence of duplication.

## Stage 2 — near-duplication (TF-IDF cosine, your notebook's `NEAR_DUP_THR = 0.85`)

12,897 fake × 48,663 real, `min_df=2, max_df=0.05, sublinear_tf`. Dropping
corpus-wide stopwords puts the similarity on the rare terms — names, places,
figures — which both sharpens the signal and keeps the product computable.

| cosine ≥ | fake rows | already exact | new |
|---|---|---|---|
| 0.95 | 2,982 | 1,986 | 996 |
| 0.90 | 3,168 | 1,986 | 1,182 |
| **0.85** | **3,221** | 1,986 | **1,235** |
| 0.80 | 3,241 | 1,986 | 1,255 |

Max-cosine-against-real over all 12,897 fake rows: mean 0.455, p50 0.295,
**p75 0.842, p90 1.000**. The top quartile of the fake pool is essentially a
copy of something in the real pool.

### Verification of the 1,235 near-only hits

Cosine on a rare-term vocabulary can inflate, so every one of the 3,221 pairs
was re-scored with **token Jaccard on full text**:

| token Jaccard | n | % of 12,903 | reading |
|---|---|---|---|
| ≥ 0.95 | 3,034 | 23.51% | identical article |
| 0.90–0.95 | 146 | 1.13% | byline/dateline differs only |
| 0.75–0.90 | 30 | 0.23% | lightly edited |
| < 0.75 | 11 | 0.09% | same event, different article — **not** a duplicate |
| **≥ 0.75 (true duplicates)** | **3,210** | **24.88%** | |

Only 11 false positives out of 3,221. Typical near-only pair — the fake copy is
the real copy with the byline removed:

```
cos=1.000  J=0.991   fake#58849 (1368 ch)  vs  real#778 (1385 ch)
  F: প্রতিবন্ধী কোটা বহাল রাখতে হবে। বুধবার জাতীয় সংসদ ভবনে ...
  R: সংসদ প্রতিবেদক : প্রতিবন্ধী কোটা বহাল রাখতে হবে। বুধবার জাতীয় সংসদ ভবনে ...
```

The single genuine false positive class, kept out of the drop list:

```
cos=0.948  J=0.648   fake#61266 vs real#1514
  F-HL: গাজীপুরে জোড়া খুন: মাদ্রাসার পরিচালক রিমান্ডে
  R-HL: গাজীপুরে মাদ্রাসায় জোড়া খুনের ঘটনায় মামলা      <- follow-up, not a dupe
```

## Which label is wrong?

Two independent signals say the **fake** label is the wrong one — these are real
articles that leaked *into* the fake pool, not fakes that leaked into real:

1. **Content.** The duplicated articles are ordinary wire copy carrying no
   fabricated claim: "truck kills BGB member in Sitakunda", "Rashid Khan
   explains late bowling change", "Ashura procession under tight security",
   "tomorrow's EPL fixtures". The near-only matches differ from their real twin
   only by a removed byline (`অর্থনৈতিক প্রতিবেদক :`, `ময়মনসিংহ:`), i.e. the
   fake-pool copy is a reprocessed scrape of the real article.
2. **Number density.** Real reporting is number-dense; rumour prose is not.

   | | mean distinct numbers | median | ≥2 numbers |
   |---|---|---|---|
   | contaminated (n=3,210) | 5.86 | 4 | 77.8% |
   | clean fake (n=9,693) | 3.10 | 1 | 48.4% |

Either way one of the two labels is wrong, so the pair has to go regardless of
which story is true.

## Second leakage vector: duplication *within* a pool

Even with cross-label pairs removed, identical text repeats inside each class,
which straddles any random train/test split and gets memorised:

| | groups | rows | redundant |
|---|---|---|---|
| fake–fake | 1,176 | 2,809 | **1,633** |
| real–real | 210 | 422 | 212 |

## Effect on usable data

Removal is applied in two steps — drop the contaminated pair, then deduplicate
what remains:

| pool | usable | after pair-drop | after dedup |
|---|---|---|---|
| real | 48,676 | 45,492 | **45,283** |
| human-fake | 12,900 | 9,690 | **8,057** |

Drop lists: 3,210 fake indices, 3,184 real indices (fewer, because 10 groups
pair one fake against two real rows).

**A balanced 3-way experiment is therefore capped at 8,057 per class (24,171
rows), not 12,903.** The upside: the generation run shrinks from 12,903 to
8,057 calls per model×style — a 37.6% cost cut.

Discarding the real twin as well as the fake one is free in practice: the
experiment is capped at 8,057 per class by the fake pool regardless, so the real
class gets downsampled to that figure anyway. Paying 3,184 real articles to
avoid having to defend a label-direction argument in review is a good trade.

Dropping the contaminated rows does **not** distort the length distribution you
spent the length-matching work on:

| fake pool | n | mean | median | p90 | max |
|---|---|---|---|---|---|
| before | 12,903 | 1,762 | 1,436 | 3,149 | 21,718 |
| dropped | 3,210 | 1,742 | 1,346 | 3,176 | 19,735 |
| after | 9,693 | 1,769 | 1,470 | 3,143 | 21,718 |

Category contamination is near-uniform (13.9%–20.2% across the 10 main
categories; Finance shows 27.8% but n=18), so the category mix survives too.

Two-sample KS against the cleaned real pool's lengths, which is what the
length-targeting strategy anchors on:

| source pool | n | KS vs real | p |
|---|---|---|---|
| raw fake | 12,900 | 0.0297 | 3.8e-08 |
| clean fake | 8,057 | 0.0474 | 8.5e-14 |
| eligible (len ≥ 200) | 7,977 | 0.0538 | 1.6e-17 |

Cleaning roughly doubles the KS distance, from 0.0297 to 0.0538. Reported for
honesty rather than concern: 0.054 is still a close match (the p-values are
small only because n is large), and the length strategy targets
`src_len × U(0.90,1.10)` **per article**, so it inherits whatever distribution
the source pool has rather than depending on pool-level agreement.

## Two things this breaks in the current generation pipeline

**1. The dry-run sample is 42% contaminated — worse than the 24.88% base rate.**
`load_sample()` filters on `min_numbers=2`, and contaminated rows are exactly
the number-dense ones:

| sampler pool | n | contaminated |
|---|---|---|
| all 12k rows | 12,903 | 24.9% |
| `len>=200` | 12,813 | 25.0% |
| `len>=200 and >=2 numbers` | 7,182 | **34.8%** |
| `<2 numbers` | 5,712 | 12.5% |

Stratification then pushes the realised sample to **42/100**. So nearly half of
the AI-fake articles generated so far were restyled from text that also lives in
the real class — the worst possible case for a real-vs-AI-fake detector, since
the AI-fake row and a "real" row share every entity, date and figure.

**2. `source_idx` is a row position, not a stable key.**
`generate_dryrun.py:281` sets `original_idx=i` from `enumerate(csv.DictReader(...))`
over the 12k file. It is *not* `Unnamed: 0`. The moment 3,210 rows are dropped,
every position shifts and any previously written CSV silently misaligns with the
source. This also masked the contamination on first check: comparing
`original_idx` (0–12,902) against 60k-basis indices (48,678–61,636) gave a
spurious 0% overlap.

## Recommended remediation

All five points are now implemented in `generate_dryrun.py` except (4), which
runs after generation:

1. **Done.** `load_sample()` reads `Unnamed: 0` as `source_idx` and keeps
   `enumerate()` position as a separate `source_row_pos` field.
2. **Done.** Sampling is restricted to `clean_fake_idx.json` by default; the
   eligible pool is 7,977 (8,057 audited minus 80 under 200 chars).
   `--allow-contaminated` restores the old behaviour for ablation.
3. **Done (data side).** `leakage_drop_real_idx.json` holds the 3,184 real rows
   that are the other half of each pair.
4. **Pending.** Re-run stage 2 after generation, fake-vs-AI and real-vs-AI, to
   catch near-copies the model produces. `guards.py` already flags
   `near_copy = jaccard_vs_src > 0.70` per row, but only against that row's own
   source, not against the whole corpus.
5. **Split by `source_idx`, never by row.** One source article yields several
   AI-fake rows (model × style); those must not straddle the split.

Verified after patching: a 100-article sample is 0% contaminated, every
`source_idx` resolves byte-for-byte to the right article in
`All60Kdataset.csv`, the sample is reproducible under `SEED`, and a JSONL
written under the old position basis is now refused on `--resume` instead of
silently pairing the wrong articles. (`leakage_audit/generate_dryrun.py` reads
`clean_fake_idx.json` from this folder by default; override with `--clean-list`.)

## Artifacts written (all in this folder)

| file | contents |
|---|---|
| `leakage_report.json` | stage-1 counts, label composition, examples |
| `leakage_cross_label.json` | 1,984 exact cross-label groups with row indices |
| `leakage_near_report.json` | stage-2 thresholds and percentiles |
| `leakage_near_pairs.csv` | 3,221 pairs at cosine ≥ 0.85 |
| `leakage_verified_pairs.csv` | same, with token Jaccard — the auditable list |
| `leakage_drop_fake_idx.json` | 3,210 fake indices to drop |
| `leakage_drop_real_idx.json` | matching real indices to drop |
| `clean_fake_idx.json` | **8,057 usable human-fake indices, 60k basis** |

## Limits of this audit

Near-duplicate search ran fake→real only, which is the direction that matters
for the label. Real→real near-duplication was checked for exact matches only
(212 redundant rows), so the real pool may hold further near-copies that would
inflate a real-vs-anything score; that needs its own 48,663² pass if the real
class is ever used undownsampled.
