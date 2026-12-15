# Data Integrity Audit and Deduplication of the Bangla Fake-News Corpus

*Paper-ready methodology. Every figure here is reproducible from the scripts named
in §7; the diagnostic working notes are in `LEAKAGE_REPORT.md`.*

---

## 1. Motivation

Our three-way task asks a classifier to separate authentic Bangla news
(`real`), human-authored fabrications (`human-fake`), and LLM-restyled
fabrications (`AI-fake`). The `AI-fake` class is produced by style transfer over
`human-fake` source articles, so the integrity of the source pool propagates
directly into the generated class.

Before training we audited the source corpus for **cross-label duplication** —
the same article present under two different labels. This check is not
housekeeping; three distinct failure modes follow from it, and the first two are
unrecoverable by any downstream modelling choice.

**(i) Contradictory supervision.** A text appearing as both `real` and
`human-fake` supplies two mutually exclusive targets for one input. The model
cannot fit both, so a portion of the loss is irreducible and the reported ceiling
is not a property of the task.

**(ii) Transitive leakage into the generated class.** This is the severe case and
is specific to our design. If source article *x* carries the `human-fake` label
but an identical copy *x′* also carries the `real` label, then restyling *x* into
an `AI-fake` row *y* produces a training example that shares **every named
entity, date, quantity and event** with a `real` example. A `real`-vs-`AI-fake`
classifier can then reach high accuracy by memorising topical content, while
learning nothing about the writing-style distinction the experiment was designed
to isolate. The resulting score is not merely inflated — it measures the wrong
construct.

**(iii) Split contamination.** A duplicated article assigned independently to
train and test converts a generalisation measurement into a memorisation
measurement.

Failure mode (ii) is why the audit was run before generation rather than after:
no post-hoc filter on the generated data can undo a source pool whose articles
are already present in the contrasting class.

## 2. Corpus under audit

`All60Kdataset.csv` contains **61,581 rows** (the "60K" name is approximate),
with columns `Unnamed: 0` (a persisted row index), `Headline`, `Content`, and
`Label`.

| | rows |
|---|---|
| `Label = 1` (real) | 48,678 |
| `Label = 0` (human-fake) | 12,903 |
| `Content` unusable (< 20 informative characters) | 5 |

The derived file `categorized_human_fake_12k_4domain.csv` (12,903 rows, adding
`Category` and `Meta_Domain`) was **verified rather than assumed** to be the
`Label = 0` block: 12,900 of its 12,903 `Unnamed: 0` values resolve to a row of
`All60Kdataset.csv`, and `Content` matches byte-for-byte at that index in
**12,900 of 12,900** resolvable cases, with zero mismatches. The three
unresolved rows are those with unusable content. `Unnamed: 0` is therefore a
sound join key between the two files, a point we return to in §6.

## 3. Detection methodology

Duplication was detected in three stages of increasing tolerance, each stage
verified by the next. Let *T* be an article's `Content`.

### 3.1 Stage 1 — exact duplication under two normalisations

Two normalisation maps were applied:

- **ν_ws** — Unicode NFC, collapse all whitespace runs to a single space, trim.
- **ν_strict** — Unicode NFC, then delete every character outside
  `[0-9০-৯ঀ-৿A-Za-z]`, then casefold. This removes all punctuation, quotation
  style, markdown and spacing, so an article that was re-typed with different
  punctuation still collides.

Articles were grouped by `BLAKE2b-128(ν(T))`. A group is **cross-label** if its
members carry more than one distinct `Label`.

| | ν_ws | ν_strict |
|---|---|---|
| distinct texts | 57,870 | 57,731 |
| duplicate groups | 3,305 | 3,370 |
| **cross-label groups** | **1,973** | **1,984** |
| rows in cross-label groups | 3,954 | 3,984 |

Under ν_strict the cross-label groups are almost entirely one-to-one: 1,971 are
exactly `{fake: 1, real: 1}`, 10 are `{fake: 1, real: 2}`, and 3 are
`{fake: 2, real: 2}`. Distinct rows implicated: **1,987 human-fake and 1,997
real.**

Headlines were grouped the same way and yielded far more cross-label collisions
(3,076 groups, 6,389 rows), but headline collision was **not** treated as
evidence of duplication: a genuine report and a fabrication about the same event
legitimately share a headline. This is recorded to document that the looser
signal was considered and rejected.

### 3.2 Stage 2 — near-duplication by TF-IDF cosine

Exact hashing is defeated by any edit, including removal of a byline. Since
BanglaBERT consumes at most 512 wordpieces, an article that differs from its twin
only by a leading `অর্থনৈতিক প্রতিবেদক :` is, for modelling purposes, the same
article. We therefore embedded all usable articles (`len(Content) ≥ 50`;
*n* = 61,560) in a TF-IDF space and scored every human-fake article against every
real one:

- vectoriser: word unigrams, `min_df = 2`, **`max_df = 0.05`**, sublinear term
  frequency, L2-normalised (resulting vocabulary 19,818 terms; 1,601,441
  non-zeros);
- similarity: cosine, computed as a sparse product of the 12,897 × *V*
  human-fake matrix with the *V* × 48,663 real matrix, in blocks of 400 rows;
- statistic retained per human-fake article: the maximum cosine against any real
  article, and the arg-max.

The aggressive `max_df` cut is deliberate. Removing terms present in more than 5%
of the corpus discards function words, so similarity is carried by rare terms —
personal names, place names, figures — which is precisely the content whose
sharing constitutes leakage. It also keeps the 12,897 × 48,663 product sparse
enough to compute exactly, with no approximate-nearest-neighbour step and hence
no recall loss. Eight human-fake articles retained no features after the cut and
score 0.

| max cosine ≥ | human-fake rows | already exact (§3.1) | newly found |
|---|---|---|---|
| 0.95 | 2,982 | 1,986 | 996 |
| 0.90 | 3,168 | 1,986 | 1,182 |
| **0.85** | **3,221** | 1,986 | **1,235** |
| 0.80 | 3,241 | 1,986 | 1,255 |
| 0.70 | 3,262 | 1,986 | 1,276 |

The threshold 0.85 was fixed *a priori*, inherited from the project's earlier
audit notebook, not tuned to the result. The table shows the count is in any case
insensitive to it: moving from 0.95 to 0.70 changes the total by 9.4%, because
the underlying distribution is strongly bimodal. Over all 12,897 human-fake
articles the maximum cosine against the real pool has mean 0.455, median 0.295,
but **p75 = 0.842 and p90 = 1.000** — the upper quartile of the human-fake pool
is essentially a copy of something in the real pool, and the rest is unrelated.

### 3.3 Stage 3 — verification by token Jaccard

Cosine over a deliberately rare-term vocabulary can overstate similarity, so
every one of the 3,221 candidate pairs was independently re-scored on full text
with token Jaccard,

  J(A, B) = |tok(A) ∩ tok(B)| / |tok(A) ∪ tok(B)|,  tok(·) = `[ঀ-৿A-Za-z0-9]+`,

which uses no learned weighting and no vocabulary restriction:

| token Jaccard | pairs | % of 12,903 | interpretation |
|---|---|---|---|
| ≥ 0.95 | 3,034 | 23.51% | identical article |
| 0.90 – 0.95 | 146 | 1.13% | differs by byline/dateline only |
| 0.75 – 0.90 | 30 | 0.23% | lightly edited |
| < 0.75 | 11 | 0.09% | same event, different article — *not* a duplicate |
| **≥ 0.75 (retained as duplicates)** | **3,210** | **24.88%** | |

Only 11 of 3,221 candidates (0.34%) were false positives, all of the same kind:
follow-up reports on a shared event, e.g. *"case filed over Gazipur madrasa
double murder"* against *"madrasa director remanded in Gazipur double murder"*
(cosine 0.948, J = 0.648). These were excluded from removal.

**The audit's headline figure is therefore 3,210 human-fake articles, 24.88% of
the pool, duplicated in the real pool** — of which 1,987 are exact and 1,223 were
recoverable only by the near-duplicate stage.

### 3.4 Which label is erroneous?

Duplication alone shows one of two labels is wrong without saying which. Two
independent lines of evidence indicate the **`human-fake` label** is the
erroneous one, i.e. these are authentic articles that leaked into the fabricated
pool:

1. **Editorial character.** The duplicated articles contain no fabricated claim.
   They are routine wire copy — a border-guard officer killed by a truck in
   Sitakunda, a cricketer explaining a bowling change, Ashura procession
   security, the following day's football fixtures. In the near-duplicate pairs
   the human-fake copy is systematically the real copy *minus* its byline
   (`অর্থনৈতিক প্রতিবেদক :`, `সংসদ প্রতিবেদক :`, `ময়মনসিংহ:`), consistent with
   the fabricated pool having been assembled by re-scraping.

2. **Numeric density.** Factual reporting is dense in dates, ages, counts and
   times; rumour and commentary prose is not.

   | subset | mean distinct numerals | median | share with ≥ 2 |
   |---|---|---|---|
   | duplicated (*n* = 3,210) | 5.86 | 4 | 77.8% |
   | remaining human-fake (*n* = 9,693) | 3.10 | 1 | 48.4% |

We nevertheless treat the direction as *undetermined* for removal purposes (§4),
because the argument is inferential and the cost of not relying on it is nil
(§5).

### 3.5 Within-class duplication

The same ν_strict grouping was applied within each label, since a duplicate that
does not cross labels still contaminates a random train/test split:

| | groups | rows | redundant rows |
|---|---|---|---|
| human-fake ∩ human-fake | 1,176 | 2,809 | **1,633** |
| real ∩ real | 210 | 422 | **212** |

## 4. Removal procedure

Removal proceeds in two ordered steps, both keyed on `Unnamed: 0`:

1. **Pair removal.** For every verified duplicate pair (J ≥ 0.75), remove *both*
   members — the human-fake row and its real twin. Drop lists: 3,210 human-fake
   indices, 3,184 real indices (fewer than 3,210 because ten groups pair one
   human-fake row against two real rows).
2. **Within-class deduplication.** Of the remaining rows, retain the first
   occurrence of each ν_strict hash within each label.

Both copies are discarded rather than relabelling the pair according to §3.4.
The conservative choice costs nothing here: the balanced experiment is capped at
8,057 rows per class by the human-fake pool regardless (§5), so the real class is
downsampled to that figure in any case. Discarding 3,184 real articles is
therefore free, and it removes the need to defend a label-direction inference.

## 5. Effect on the dataset

| pool | usable | after pair removal | after deduplication |
|---|---|---|---|
| real | 48,676 | 45,492 | **45,283** |
| human-fake | 12,900 | 9,690 | **8,057** |

**A balanced three-way experiment is capped at 8,057 examples per class (24,171
total), not 12,903.** Generation cost falls proportionally: 8,057 rather than
12,903 API calls per model × style combination, a 37.6% reduction.

Removal is close to non-selective on the attributes that matter to our design.

**Length.** The removed and retained subsets are nearly indistinguishable:

| human-fake pool | *n* | mean | median | p90 | max |
|---|---|---|---|---|---|
| before removal | 12,903 | 1,762 | 1,436 | 3,149 | 21,718 |
| removed | 3,210 | 1,742 | 1,346 | 3,176 | 19,735 |
| after removal | 9,693 | 1,769 | 1,470 | 3,143 | 21,718 |

**Category.** Contamination is near-uniform across the ten principal categories,
13.9% (Entertainment) to 20.2% (International), so the category mix is preserved.
Finance shows 27.8% but on *n* = 18.

**Distributional fidelity to the real pool.** Because our generation targets
`target = max(400, src_len × U(0.90, 1.10))` per article, the `AI-fake` length
distribution inherits the source pool's. Two-sample Kolmogorov–Smirnov against
the cleaned real pool:

| source pool | *n* | KS | *p* |
|---|---|---|---|
| raw human-fake | 12,900 | 0.0297 | 3.8 × 10⁻⁸ |
| cleaned human-fake | 8,057 | 0.0474 | 8.5 × 10⁻¹⁴ |
| cleaned, eligible (len ≥ 200) | 7,977 | 0.0538 | 1.6 × 10⁻¹⁷ |

Cleaning approximately doubles the KS distance, 0.0297 → 0.0538. We report this
rather than omit it. The absolute divergence remains small — the *p*-values are
tiny because *n* is large, not because the distributions are far apart — and the
per-article length anchoring means the generation procedure is unaffected: it
inherits whatever distribution the source pool has rather than depending on
pool-level agreement.

## 6. Two implementation hazards the audit exposed

Both are worth recording because each produced a *silently wrong* result rather
than an error, and both are generic to corpora distributed as index-bearing CSVs.

**Row position is not a stable identity.** Our generation script originally
recorded the source of each generated article as its `enumerate()` position in
the human-fake CSV rather than its `Unnamed: 0` value. Position is invalidated by
any filtering: once 4,846 rows are removed, every later position shifts, and a
generated file written before removal silently pairs each `AI-fake` row with the
wrong source. The two index bases also differ in range — positions span
0–12,902, `Unnamed: 0` spans 48,678–61,636 — so comparing them reports **0%
contamination**, which is how the problem initially escaped notice. The script
now records `source_idx` (from `Unnamed: 0`), `source_row_pos`, and a constant
`source_idx_basis` column that makes the key's meaning explicit; a resume against
a file written under the old basis is refused rather than trusted.

**Content-based sampling filters can be correlated with contamination.** Our
stratified sampler prefers source articles containing at least two distinct
numerals, to give the claim-preservation check something to measure. By §3.4 that
is exactly the property distinguishing the contaminated rows, so the filter
concentrates them:

| sampler pool | *n* | contaminated |
|---|---|---|
| all human-fake rows | 12,903 | 24.9% |
| `len ≥ 200` | 12,813 | 25.0% |
| `len ≥ 200` and ≥ 2 distinct numerals | 7,182 | **34.8%** |
| < 2 distinct numerals | 5,712 | 12.5% |

Category × length stratification raised the realised figure further: a
100-article sample drawn before cleaning was **42% contaminated**, against a
24.88% base rate. A sampling filter defined on content can therefore amplify a
corpus defect well beyond its prevalence — the audit must precede the sampler,
not sanity-check it afterwards.

## 7. Reproducibility

```bash
python leakage_audit/check_leakage.py        # stage 1: exact, both normalisations
python leakage_audit/check_leakage_near.py   # stage 2: TF-IDF cosine + stage 3 verification
```

Both scripts read the two CSVs from the repo root (parent of `leakage_audit/`)
and write their artifacts into `leakage_audit/`. Deterministic; no random seed
is involved at any stage. Runtime is a few minutes
on one CPU, dominated by the 304 MB CSV scan.

| artifact | contents |
|---|---|
| `leakage_report.json` | stage-1 counts, group composition, examples |
| `leakage_cross_label.json` | 1,984 exact cross-label groups with row indices |
| `leakage_near_report.json` | stage-2 thresholds and percentiles |
| `leakage_near_pairs.csv` | 3,221 candidate pairs at cosine ≥ 0.85 |
| `leakage_verified_pairs.csv` | the same pairs with token Jaccard — the auditable list |
| `leakage_drop_fake_idx.json` | 3,210 human-fake indices removed |
| `leakage_drop_real_idx.json` | 3,184 real indices removed |
| `clean_fake_idx.json` | **8,057 retained human-fake indices** |

All indices are on the `Unnamed: 0` basis and remain valid under any subsequent
filtering.

## 8. Limitations

1. Near-duplicate search ran human-fake → real only, that being the direction
   that determines label validity. The real pool was screened for exact
   duplicates only (212 redundant rows removed). A real → real near-duplicate
   pass would require a 48,663² comparison and is only necessary if the real
   class is ever used without downsampling.
2. The near-duplicate threshold is a similarity criterion, not a semantic one.
   Eleven same-event follow-ups were identified and excluded by manual review of
   the J < 0.75 band; pairs above 0.75 were not individually inspected, though
   the stratified sample we did inspect (12 pairs across four cosine bands)
   contained no further false positives.
3. §3.4's attribution of the error to the `human-fake` label is inferential. No
   removal decision depends on it (§4).
4. The audit establishes that duplicates exist and removes them. It does not
   establish that the remaining 8,057 `human-fake` articles are correctly
   labelled; verifying fabrication claims individually is outside its scope.

## 9. Suggested text for the paper

> **Data integrity.** Before generation we audited the source corpus for
> cross-label duplication. Articles were grouped by BLAKE2b hash under two
> normalisations (whitespace-collapsed, and punctuation-stripped and casefolded),
> which identified 1,984 groups containing both a `real` and a `human-fake`
> member. Because exact hashing is defeated by minor edits such as byline
> removal, we additionally scored all 12,897 human-fake articles against all
> 48,663 real articles by TF-IDF cosine (word unigrams, `min_df` = 2,
> `max_df` = 0.05, sublinear TF), retaining pairs above 0.85 and verifying each
> with token Jaccard on full text. Of 3,221 candidates, 3,210 (24.88% of the
> human-fake pool) exceeded J = 0.75 and were confirmed as duplicates; the
> remaining 11 were same-event follow-up reports and were retained. Both members
> of each confirmed pair were removed, followed by within-class deduplication
> (1,633 redundant human-fake rows, 212 real), yielding 8,057 human-fake and
> 45,283 real articles. All experiments are reported on this cleaned corpus and
> are balanced at 8,057 examples per class. Splits are stratified by source
> article identity rather than by row, since each source yields several `AI-fake`
> variants across generating models and style prompts.

*Audit performed 2026-09-02.*
