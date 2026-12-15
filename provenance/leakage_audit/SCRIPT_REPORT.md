# `generate_dryrun.py` — script report

AI-fake generation for the three-way Bangla fake-news detector. Restyles
human-authored fake articles into professional news prose via NVIDIA NIM,
**changing writing style only and never correcting facts**, and records
everything needed to prove the resulting class is not trivially separable from
the human-written classes.

Verified working 2026-09-02: 2/2 live calls accepted end-to-end, all 18
normalisation unit tests passing (`test_normalize.py`).

---

## 1. Why the script is shaped the way it is

A classifier takes the cheapest available feature. If the `AI-fake` class differs
from the human classes in length, formatting or numeral script, BanglaBERT learns
*that* and reports a high score that says nothing about writing style. The script
is organised around closing those shortcuts, in the order in which they would
otherwise dominate.

### 1.0 Source purity — prerequisite

24.88% of the human-fake pool is duplicated in the real pool
(`PAPER_DATA_CLEANING.md`). Restyling one of those articles yields an `AI-fake`
row sharing every entity, date and figure with a `real` row — leakage that no
amount of style work repairs. Sampling is therefore restricted to the 8,057
audited indices in `clean_fake_idx.json`, keyed on the corpus's stable
`Unnamed: 0` index. (That file, the audit scripts, both reports and
`generate_dryrun.py` itself live in `leakage_audit/`; the helper modules and the
source CSVs stay in the root, and output artifacts go to the root too.)

### 1.1 Length

`target = max(400, src_len × U(0.90, 1.10))`, no upper clamp, then divided by a
per-model calibration factor. Anchoring each target on its own source length is
what tracks the real distribution — the source pool already matches it closely
(KS 0.0538 after cleaning), whereas clamping to real p10/p90 triples the KS
distance and deletes both tails. The jitter interval is symmetric so the mean
ratio is 1.0 and no systematic drift is introduced.

### 1.2 Format

Measured on 6,000 real + 6,000 human-fake articles
(`corpus_style_baseline.py` → `style_baseline.json`):

| convention | real news | consequence |
|---|---|---|
| newlines | **0.0%** of articles contain any | an LLM writing "4 paragraphs" emits 3 → perfect feature |
| U+2011 non-breaking hyphen | **0.0%** of 12,000 human articles | LLM-only character |
| Bengali numerals | **99.7%** of all digits | ASCII digits mark the class |
| markdown (`**`, `#`, bullets) | < 0.2% | LLM-only |
| curly quotes | 4.0% real / 13.0% human-fake | **normal — deliberately not touched** |

`normalize_bangla_news()` removes these fingerprints *after* generation, so the
paragraph instruction still does its job (length control) without leaving a
trace. Curly quotes are left alone: "normalising" them would move the AI class
*away* from the target.

### 1.3 Content

A rewrite that copies its source (`jaccard > 0.70`) makes `AI-fake` a duplicate
of `human-fake`; a rewrite that adds a fact-check disclaimer changes the claim
the article makes. Both are rejected (`guards.py`).

## 2. Pipeline

```
load_sample()          stratified draw from clean_fake_idx.json (category x length quartile)
   |                   filters: len(Content) >= 200, prefers >= 2 distinct numerals
calibrate()            optional warm-up: measure median len_ratio per model, invert it
   |
generate()  x N        build_messages(V4, style, article, asked_len)
   |                   -> token_budget() -> _call_with_backoff() -> KeyPool lease
   |                   -> normalize_bangla_news() -> score_output() -> style_profile()
write_csv()            lean (22 cols) or full view of the JSONL archive
report()               acceptance, rejection causes, detectability vs the human baselines
```

### 2.1 Sampling

Allocates *n* proportionally across categories, then splits each category across
the four global length quartiles, so the sample spans both axes the corpus varies
on. Within a cell it prefers articles with ≥ 2 distinct numerals — number recall
is the direct proxy for "every fabricated claim preserved", and an article with
no numbers cannot measure it.

**Note the interaction with §1.0:** that numeral preference is correlated with
contamination, because the contaminated rows are real wire copy and real
reporting is number-dense. Before cleaning it drove a 100-article sample to 42%
contaminated against a 24.88% base rate. This is why the filter runs *after* the
clean-list restriction, not instead of it.

Eligible pool: **7,977** articles (8,057 audited, minus 80 under 200 characters).
Reproducible under `SEED = 42` — verified identical across repeat calls.

### 2.2 Token budgeting

`max_tokens` is computed per call, not fixed:

```python
def token_budget(asked_chars, model, a):
    cpt  = CHARS_PER_TOK.get(model, DEFAULT_CPT)   # measured chars of Bangla per output token
    need = asked_chars / cpt
    return int(min(a.max_tokens, max(a.min_tokens, need * a.token_headroom)))
```

A flat 4,096 truncated 0.20% of articles on gpt-oss and **0.91%** on
nemotron-3.5-lightning, which packs fewer characters per token and so pays more
for the same article. That loss is *biased*: it removes exactly the longest
articles, shortening the `AI-fake` length distribution against real news and
handing back the very shortcut §1.1 exists to close. The longest source (21,718
chars) needs ≈ 11,900 tokens on lightning.

Verified across all 12,813 articles on both models: **zero truncation**, with a
*median* budget of 1,024 — cheaper than the old flat cap. p90 is 1,613 (gpt-oss)
and 2,418 (lightning).

The floor of 1,024 exists because gpt-oss returns empty content below ≈ 1,000:
reasoning consumes the budget before any text is emitted. The measured ratios
(2.65 gpt-oss, 2.15 nemotron) were computed as `len(text)/completion_tokens` on
live calls, so they already absorb reasoning overhead.

### 2.3 Concurrency and error handling

`KeyPool` enqueues each API key `PER_KEY_CONC = 2` times, so at most two requests
are ever in flight per key (429s were observed at 4), with a `MIN_INTERVAL = 1.6 s`
floor between calls on the same key — the NIM limit is per account, not per model.

`_is_transient()` decides on **HTTP status code**, never message text.
Transient: `{408, 409, 429, 500, 502, 503, 504}` plus timeout/connection
exception classes. Permanent: 404 (not deployed) and 410 (model end-of-life). A
substring match on "429"/"503" is wrong here because NIM's 404 payload embeds a
hex UUID that can contain those digits, which made dead models retry four times
with 30 s backoff for nothing.

Retries take a **fresh key lease** each attempt, with 2/4/8/16 s backoff.

### 2.4 Post-processing

`normalize_bangla_news()` returns `(clean_text, edit_counts)` and is idempotent.
Order matters: markdown is stripped before labels (`**শিরোনাম:**` does not start
with the label until the `**` is gone), and headline detection runs while line
breaks still exist.

Two subtleties, both found by failing tests:

- **Numeral conversion judges whole tokens.** A per-digit lookbehind converts
  only the `0` of `T20`, yielding `T2০` — a fingerprint no human ever produces,
  i.e. worse than the problem it fixed. Tokens containing a Latin letter are left
  as written, because the human corpus also writes `COVID-19` and `U-17`.
- **Echoed headlines are stripped.** One of six sampled generations echoed the
  source headline as a bare unlabelled first line, which newline-flattening then
  welded onto the body. Real and human-fake articles keep the headline in a
  separate column and their `Content` never opens with one, so leaving it in is
  both a corrupted row and a structural giveaway. Guarded against four
  false-positive cases (long dateline openings, short first lines ending in `।`,
  single-block output, headline-only output).

Scoring runs on the **normalised** text, since that is what enters the dataset.

## 3. Command-line reference

| flag | default | meaning |
|---|---|---|
| `--provider` | `nvidia` | key/base-URL set from `probe_providers.PROVIDERS` |
| `--models` | gpt-oss-120b, nemotron-3.5-lightning-30b-a3b | model IDs |
| `--articles` | 100 | source articles to sample |
| `--styles` | 1 2 3 | style prompts per article |
| `--max-tokens` | 16384 | **ceiling** on the per-call budget, not the budget |
| `--min-tokens` | 1024 | floor; below ≈1000 gpt-oss returns empty |
| `--token-headroom` | 1.40 | multiplier over computed need |
| `--timeout` | 200.0 | seconds per request |
| `--temperature` | 0.4 | |
| `--temp-jitter` | 0.0 | ± jitter; raises diversity for production, 0 for clean measurement |
| `--freq-penalty` | 0.3 | took Nemotron repetition loops from 13.3% → 0.0% |
| `--max-retries` | 0 | retries on a *rejected* output with a fresh target; 0 keeps acceptance interpretable |
| `--calibrate-n` | 0 | warm-up calls per model to measure length bias |
| `--keep-newlines` | off | do **not** flatten paragraphs (hands over a free feature) |
| `--allow-contaminated` | off | sample the raw 12,903 pool — **ablation only** |
| `--clean-list` | `leakage_audit/clean_fake_idx.json` | audited indices to sample from |
| `--out` | `aifake_dryrun` | basename for `.csv` / `_raw.jsonl` |
| `--resume` | off | skip cells already complete in the JSONL |
| `--columns` | `lean` | `lean` or `full` |
| `--rebuild` | off | rewrite the CSV from the JSONL; no API calls |

Notebook entry point: `import generate_dryrun as g; g.run(articles=100, calibrate_n=12)`
— every long flag works as a keyword. `argparse` would otherwise swallow
Jupyter's own `argv`.

## 4. Output

Two files per run. The **JSONL is the archive** (77 fields per record, one line
per call, flushed immediately); the **CSV is a view** of it, so `--rebuild`
switches between views for free with no API calls.

`--columns lean` (default, 22 columns) keeps only what cannot be recomputed:

| group | columns |
|---|---|
| identity | `row_id`, `source_idx`, `source_idx_basis`, `category` |
| texts | `headline`, `source_content`, `ai_content`, `ai_content_raw` |
| generation setup | `model`, `style_id`, `target_len`, `target_len_asked` |
| API-only facts | `prompt_tokens`, `completion_tokens`, `finish_reason`, `latency_s`, `timestamp_utc`, `api_key_id`, `attempt` |
| filter | `accepted`, `reject_reason`, `error` |

Everything else — `len_ratio`, `jaccard_vs_src`, `number_recall`,
`distinct_8gram`, `bangla_ratio`, all `fp_*` fingerprint counts, all `d_*` style
profile fields — is a pure function of `(source_content, ai_content_raw,
target_len)` and is recomputable offline. This was verified rather than asserted:
13 dropped columns were recomputed from the lean CSV alone and came back
bit-identical.

Three columns are kept despite being derivable. `accepted` and `reject_reason`
are the filter every downstream step applies, and a dataset built without
filtering is silently wrong. `source_idx_basis` is a constant, carried because it
is the one column that makes `source_idx` unambiguous — see §5.

## 5. Changes in this revision

Prompted by the contamination audit.

1. **`load_sample()` keys on `Unnamed: 0`.** Previously `original_idx` was the
   `enumerate()` position over the human-fake CSV. Position is not an identity:
   removing 4,846 rows shifts every later position, so a CSV written before
   removal silently pairs each `AI-fake` row with the wrong source. Records now
   carry `source_idx` (stable), `source_row_pos` (positional, informational) and
   `source_idx_basis` (constant).
2. **Sampling restricted to `clean_fake_idx.json`** by default, with a printed
   exclusion breakdown. `--allow-contaminated` restores the old behaviour for
   ablation and prints a warning.
3. **Resume refuses a stale index basis.** A JSONL lacking
   `source_idx_basis == "Unnamed:0"` aborts with instructions rather than
   treating position-keyed rows as complete, which would skip the wrong articles.
4. **Over-large `--articles` is handled**, printing a note and using the whole
   pool instead of silently returning fewer rows than requested.
5. `--columns` help text no longer quotes stale column counts; usage examples no
   longer reference the end-of-life `nemotron-3-nano-30b-a3b`.

Verification: 100-article sample is 0% contaminated and every `source_idx`
resolves byte-for-byte to the correct article in `All60Kdataset.csv`; sampling is
reproducible under `SEED`; the ablation path still reproduces the 42%
contamination figure; the stale-basis guard fires; a live 2-call run completes
with `finish_reason=stop` and 2/2 accepted.

## 6. Model availability (probed 2026-09-02 — re-probe before production)

NIM retires models on a published schedule and its catalog lists IDs that cannot
be called.

| model | status |
|---|---|
| `openai/gpt-oss-120b` | OK |
| `nvidia/nemotron-3.5-lightning-30b-a3b` | OK — replaces the retired nano |
| `nvidia/nemotron-3-super-120b-a12b` | 503 overloaded (transient) |
| `nvidia/nemotron-nano-3-30b-a3b` | 404 — in catalog, not deployed |
| `nvidia/nemotron-3-nano-30b-a3b` | **410 Gone** — EOL 2026-09-01T09:00:00Z |
| `nvidia/llama-3.1-nemotron-70b-instruct` | 404 |
| `google/gemma-4-31b-it` | timeout |

## 7. Open items

1. **Re-measure lightning's calibration factor.** `CALIB_SEED` seeds it at 1.07
   from *n* = 4. A later 6-call run returned `too_short` on all three lightning
   calls (`len_ratio` 0.57–0.60), implying the true factor is nearer 1.7. Run
   `--calibrate-n 12` before any production pass. Note that with adaptive
   budgeting these rejections are unambiguous: `finish_reason=stop` with 40% of
   the budget unused means the model chose to stop early, not that it was cut off.
2. **Only one API key is in `.env`.** With `NVIDIA_API_KEY` alone the script runs
   2 concurrent, not 8 — roughly 80 min for 600 calls versus 20–25 min on four
   keys. Add `NVIDIA_API_KEY_2/3/4` to `nvidia/.env` (**not** into a chat
   window). Every key that has appeared in planning documents or chat should be
   treated as compromised and rotated.
3. **Headline policy is undecided.** Keeping the human headline on `AI-fake` rows
   is the recommendation, but it makes splitting by `source_idx` mandatory — the
   same headline would otherwise appear on both sides of the split. Generating an
   `ai_headline` instead would first require measuring real-vs-fake headline
   conventions the way the body was measured, or the headline becomes a fresh
   shortcut. Token cost is not the obstacle: a median 46-character headline is
   17–21 output tokens, 2.4–3.3% of body length, already inside the 1.40 headroom.
4. **A style gap remains that post-processing cannot close.** `d_paras` now
   matches real news exactly at 1.000, confirming normalisation works, but
   gpt-oss produces `mean_sent_words` ≈ 19.7 against 14.1 for real news. That is
   a genuine style mismatch and needs a prompt change, not a filter.
5. **Decide whether number recall becomes a hard guard.** Median is 1.00 but the
   mean is 0.69–0.83, so a minority of generations drop source figures.
6. **Post-generation leakage pass.** Re-run the stage-2 near-duplicate check
   `AI-fake` against both human classes. `guards.py` currently checks each row
   only against its own source, not the whole corpus.

## 8. Related files

| file | role |
|---|---|
| `dryrun_prompts.py` | V4 system prompts, `build_messages()`, per-model `extra_body` |
| `guards.py` | `score_output()` and the refusal / CoT-leak / disclaimer / repetition / near-copy detectors |
| `corpus_style_baseline.py` | measures the real and human-fake typographic conventions |
| `probe_providers.py` | provider table, key discovery, `mask()`, `err_label()` |
| `test_normalize.py` | 18 unit tests for `normalize_bangla_news()` |
| `check_leakage.py`, `check_leakage_near.py` (in `leakage_audit/`) | the contamination audit |
| `local_run/generate_local.py` | same pipeline against a local OpenAI-compatible server (Ollama by default); see `local_run/README.md` |
| `PAPER_DATA_CLEANING.md`, `LEAKAGE_REPORT.md` (in `leakage_audit/`) | audit methodology, paper-ready / working notes |
