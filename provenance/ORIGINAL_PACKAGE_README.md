# AI-Fake Bangla News Dataset — Research Package (6 generators)

**Generators:** `gemma-4-26b-a4b-it` (Google AI Studio) · `DeepSeek-V4-Flash` (DeepInfra API) ·
`Qwen3.8-27B` (DeepInfra API) · `openai/gpt-oss-20b` (NVIDIA NIM) ·
`ministral-8b-latest` (Mistral API) · `gemini-3.5-flash-lite` (Google AI Studio)
**Assembled:** 2026-10-17
**Purpose:** the AI-fake class of a 3-way Bangla news dataset (real / human-fake / AI-fake)
for Bangla fake-news detection research (M.Sc. thesis, HSTU).

## Read this first

| if you are… | open |
|---|---|
| a teammate loading the data | `data/outputs/<model>/aifake_accepted_only.csv` — the AI-fake class, ready to use |
| a supervisor / reviewer / co-author | **`REPORT.md`** — full process, prompts, results, limitations, per-model notes (§5.5) |
| checking the prompts specifically | `PROMPTS.md` (verbatim, machine-extracted from the shipped code) |
| reproducing or auditing | `REPORT.md` §7 + `analysis/` scripts + `code/` |

## Key facts

- Input: **8,057** audited human-fake Bangla articles (after removing 3,210/12,903 rows that
  duplicated real-labeled articles — see `leakage_audit/LEAKAGE_REPORT.md`).
- Six generators, each over the same pool: 8,057 articles × 3 styles ≈ **24,171 cells**;
  combined **118,501 accepted AI-fake articles** (per-model acceptance 72.2 %–87.2 %).
- Every model used the **identical prompts (V5), styles, guards and length targeting** — the model
  is the only variable between packs.
- 8,054 of 8,057 articles have ≥1 accepted rewrite; **6,548 have accepted rewrites in all six
  models** (the strictly paired core for cross-generator comparisons).

## Folder map

```
REPORT.md        full research report (gpt-oss reference run in detail + §5.5 all six models;
                 Appendix A/B = verbatim prompts & guards)
PROMPTS.md       prompt/guard appendix, standalone
data/            shared inputs: All60K master corpus, audited 8,057 pool + whitelist, nohtml variant
data/outputs/    one folder per generator:
                   aifake_all_rows.csv      every cell — accepted AND rejected, with reject_reason
                   aifake_accepted_only.csv the accepted AI-fake class (the training view)
leakage_audit/   contamination audit: report, cleaning methodology, drop lists, verified pairs
reports/         corpus audit reports + length statistics
code/            the pipeline as run (reference copy; sibling packs used identical settings via
                 provider-specific wrappers)
analysis/        statistics scripts + computed numbers (report_stats.json, model_summary.json)
MANIFEST.sha256  integrity check for every file:  sha256sum -c MANIFEST.sha256
```

## Rules when using the data

1. **Match rows to source articles by `source_idx`** (the stable `Unnamed: 0` key from the master
   corpus) — never by row position.
2. **Split train/test by `source_idx`** so all rewrites of one article stay on one side.
3. Single-model experiments: use that model's `aifake_accepted_only.csv`. Multi-model designs:
   use the 6,548-article paired core (REPORT.md §5.5) or document your own sampling.
4. Before merging with any other source, apply the **same post-hoc filters** to every model's
   output (REPORT.md §8.5).
5. Don't change prompts/guards/length formulas for production passes — comparability is the whole
   design ("model is the only variable").

## Provenance & safety

- All figures in the report re-derive from the shipped CSVs (`analysis/compute_report_stats.py`,
  `analysis/add_model_outputs.py`; results in `analysis/report_stats.json`, `model_summary.json`);
  Appendices A/B are machine-generated from the shipped code.
- **No API keys are included in this package.** Keys live only in local `.env` files; rotate any
  key that has ever been shared in plain text.
- Pre-training action items are listed in REPORT.md §8 (sentence-length shortcut, scrape residue,
  uniform cross-model filtering).
