# Provenance

Documents and audit outputs from the research package this release was built from. They are kept as written;
the corrections below apply.

| Path | What it is |
|---|---|
| `GENERATION_REPORT.md` | Full generation report: prompt development, length control, guards, results per model |
| `GENERATION_SETTINGS.md` | Temperature, frequency penalty, length calibration, token budget and reasoning settings per model |
| `PROMPTS.md` | Exact prompts and quality checks, machine-extracted from the code |
| `ORIGINAL_PACKAGE_README.md`, `ORIGINAL_PACKAGE_MANIFEST.sha256` | README and checksums of the original package |
| `leakage_audit/` | Cross-label duplicate audit: report, paper-ready method, verified pairs, drop lists, clean index |
| `corpus_audit/` | Corpus audit reports and length statistics |
| `generation_stats/` | Per-model statistics computed from the original CSVs |
| `split_stats.json` | Cluster and split counts |

## Corrections

1. **Length floor.** `leakage_audit/PAPER_DATA_CLEANING.md` §5 gives `target = max(400, …)`. The 400 floor was
   removed on 2026-09-18, before the production run. The generator used `max(60, …)` (see `GENERATION_REPORT.md` §4.4).
2. **Provider for Qwen and DeepSeek.** All shipped Qwen3.8-27B and DeepSeek-V4-Flash rows were accessed
   and generated through the DeepInfra API. No Kaggle-hosted output is in this release.
3. **Counts.** The tables in `GENERATION_REPORT.md` use the original acceptance verdicts (118,501 accepted).
   This release applies two checks to all models the same way; see the top-level README (118,158 accepted).
4. **Script status.** `leakage_audit/SCRIPT_REPORT.md` describes an earlier dry-run script (`generate_dryrun.py`),
   not the production generator.
