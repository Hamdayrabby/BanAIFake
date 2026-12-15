# Changelog

## 1.0.2 (2026-12-13)

File layout changes. No text or label values changed.
- Rejected generations moved out of the model files. `data/ai_fake/<model>.parquet` now holds only the
  118,158 accepted rewrites; the 26,858 rejected rows of all six models are in `data/ai_fake_rejected.csv`
  with the same columns, including `reject_reason`. In 1.0.1 both were in the model files.
- Removed the automatic topic labels (`category` and `meta_domain` in `human_fake.parquet`, `category` in the
  AI-fake files). They were unvalidated and mostly *Miscellaneous*. The splits are unchanged.
- `data/dataset_stats.json` adds the rejected count.
- Creators listed in the final order: Hamday Rabby Hossain; Mrinal Basak Shuvo; Mahmudul Hasan; Masud Ibn Afjal; Emran Ali.

## 1.0.1

Documentation corrections. No data values changed.
- The claim-preservation check was done by two independent annotators who are not authors and who gave
  written informed consent for their anonymised answers to be published. Version 1.0.0 wrongly described
  them as co-authors. Disputed answers were decided by a co-author who did not annotate (1.0.0 said a
  co-first author). Corrected in `README.md`, `DATA_DICTIONARY.md`, `annotation/paired_summary.json` and
  `code/annotation/make_annotation_release.py`.
- `README.md` now lists all five creators, in the same order as the Zenodo record, and gives the dataset
  citation.

## 1.0.0 (2026-12-05)

First public release.

Changes from the internal research package (`full_report_ai_fake_6models`, 2026-10-17, checksums in
`provenance/ORIGINAL_PACKAGE_MANIFEST.sha256`):
- Converted CSV to Parquet (4.1 GB to 0.6 GB). AI text is unchanged.
- Applied the cut-off and foreign-script checks to all six models (`accepted`). Accepted rows went from
  118,501 to 118,158; the original verdict is kept in `accepted_original`.
- Added train/val/test splits grouped by near-duplicate cluster, plus `cluster_id`.
- Added `content_clean` (scraping leftovers removed) and `*_nfc` (Unicode-normalised) text columns.
- Added `no_sentence_punct`, `residue_stripped`, `in_paired_core`, `jaccard_vs_source`, `number_recall`, `len_ratio`.
- Released the full cleaned real pool (45,288 rows) with an `in_balanced` flag.
- Added the per-model generation settings (`provenance/GENERATION_SETTINGS.md`).
- Added the claim-preservation check of 300 accepted rewrites (`annotation/`).
- Removed columns that duplicate other files or are empty: `source_content`, the duplicate `headline`,
  `api_key_id`, `error`, `chars_per_token`, `tokens_per_sec`, `reasoning_chars`, `hidden_reasoning`, and
  the pack-level `truncated` and `script_mixed` flags (replaced by the uniform ones).
