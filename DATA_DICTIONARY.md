# Data dictionary

Text columns are UTF-8. `*_nfc` columns are the same text in Unicode NFC, which makes the two stored forms of
`য়`, `ড়` and `ঢ়` identical. Joining characters (ZWJ/ZWNJ) are kept.

## Shared columns

| Column | Type | Meaning |
|---|---|---|
| `split` | str | `train` / `val` / `test` (70/15/15), assigned by near-duplicate cluster |
| `cluster_id` | str | Articles with TF-IDF cosine ≥ 0.85 share a cluster (`HF…` for human-fake, `R…` for real). A cluster is always in one split. |
| `no_sentence_punct` | bool | The text has no `।`, `!` or `?` |
| `residue_stripped` | bool | Scraping leftovers were removed, so `content_clean` differs from `content_original` |

## `data/real.parquet`: 45,288 rows

| Column | Type | Meaning |
|---|---|---|
| `real_idx` | int | Row key in BanFakeNews-2.0 (`Unnamed: 0` column of the source file) |
| `headline` | str | Headline as in the source |
| `content_original` | str | Article text as in the source, with outer whitespace trimmed |
| `content_clean` | str | `content_original` with scraping leftovers removed. **Recommended.** |
| `content_clean_nfc` | str | `content_clean` in NFC |
| `in_balanced` | bool | One of the 8,057 rows sampled to match the human-fake class split by split |
| `char_len_clean` | int | Characters in `content_clean` |

45,288 is the cleaned real pool, after removing cross-label duplicates and within-class exact duplicates.
It has 5 more rows than the audit's 45,283. The audit compared texts after Unicode normalisation, which merges
3 more duplicate pairs, and it also dropped 2 rows with fewer than 20 characters of text. Filter on
`char_len_clean` to drop very short rows.

## `data/human_fake.parquet`: 8,057 rows

| Column | Type | Meaning |
|---|---|---|
| `source_idx` | int | Row key in BanFakeNews-2.0, and the join key to AI-fake rows |
| `headline` | str | Headline as in the source |
| `content_original` | str | Text as given to the generators |
| `content_clean` | str | Scraping leftovers removed. **Recommended.** |
| `content_clean_nfc` | str | `content_clean` in NFC |
| `char_len_clean` | int | Characters in `content_clean` |

## `data/ai_fake/<model>.parquet`: one row per accepted (source article, style) cell

118,158 rows in the six files. Every row is accepted, so `accepted` is always true and `reject_reason` is `ok`;
the columns are kept so that these files and `ai_fake_rejected.csv` share one layout.

| Column | Type | Meaning |
|---|---|---|
| `row_uid` | str | Globally unique key, `<model_folder>:<row_id>` |
| `row_id` | int | Row number within the model's generation run |
| `model_folder` | str | Short model name (the file name) |
| `model_id` | str | Model ID sent to the API |
| `provider` | str | How the model was accessed |
| `source_idx` | int | The human-fake article that was rewritten (join to `human_fake.parquet`) |
| `style_id` / `style_name` | int / str | 1 `hard_news_wire`, 2 `detailed_feature`, 4 `breaking_multiparagraph` |
| `target_len` | int | Target length in characters: source length × U(0.90, 1.10), at least 60 |
| `target_len_asked` | int | Length requested after the per-model and per-style correction |
| `short_source` | bool | Source under 100 characters |
| `ai_content` | str | The generated article after output clean-up (markdown, labels, line breaks and ASCII digits removed). **Use this.** |
| `ai_content_nfc` | str | `ai_content` in NFC |
| `ai_content_raw` | str | The model's output before clean-up |
| `char_len` | int | Characters in `ai_content` |
| `len_ratio` | float | `char_len / target_len` |
| `jaccard_vs_source` | float | Token overlap with the source (0–1). Above 0.70 counts as a near-copy and is rejected. |
| `number_recall` | float | Share of the source's numbers kept in the rewrite (empty if the source has none) |
| `finish_reason` | str | From the API: `stop`, or `length` (cut off) |
| `prompt_tokens` / `completion_tokens` | int | From the API |
| `latency_s` | float | Seconds for the call |
| `timestamp_utc` | str | When the call finished |
| `attempt` | int | 1 = first attempt; 2 = regenerated in a refill pass (59 gpt-oss rows) |
| `accepted_original` | bool | Verdict at generation time |
| `reject_reason_original` | str | Reason at generation time (`ok` if accepted) |
| `truncated_uniform` | bool | `finish_reason == "length"`, checked for all models |
| `script_mixed_uniform` | bool | Foreign-script letters not found in the source make up more than 0.5% of letters, checked for all models |
| `accepted` | bool | `accepted_original` and neither uniform flag. **Recommended label.** |
| `reject_reason` | str | `ok`, or the reason (the uniform reasons override `ok`) |
| `in_paired_core` | bool | The source article has an accepted rewrite from all six models |

## `data/ai_fake_rejected.csv`: 26,858 rows

The rejected generations of all six models, with exactly the columns above (`accepted` is always false).
UTF-8, comma-separated, with a header; text fields that contain line breaks are quoted. Read it with
`pd.read_csv(path, keep_default_na=False, na_values={"number_recall": [""]})` so that empty outputs stay empty
strings. Use it to study failures, not as training data.

**Reject reasons:**
- `too_short` / `too_long`: outside ±30% of `target_len`;
- `disclaimer_added`: fact-check wording the source didn't have;
- `near_copy_of_source`: copied too much of the source;
- `refusal`: the model declined;
- `cot_leak`: English reasoning text appeared in the output;
- `repetition_loop`: degenerate repetition;
- `empty`: no usable output;
- `script_mixed`: foreign-script characters;
- `truncated`: cut off mid-generation.

Exact thresholds are in `code/generation/guards.py`.

## `annotation/`: claim-preservation check (300 accepted rewrites)

Annotators appear only as `P1` and `P2`. Answers: `h_claims_kept` is yes / partly / no; the other three are yes / no.

| File | One row per | Columns |
|---|---|---|
| `paired_annotations_long.csv` | item × annotator (600 rows) | `item_id`, `annotator`, `h_claims_kept`, `h_facts_added`, `h_meaning_changed`, `h_disclaimer` |
| `paired_annotations_items.csv` | item (300 rows) | `item_id`, `row_uid` (joins to `data/ai_fake/`), `model_folder`, `style_id`, `source_idx` (joins to `data/human_fake.parquet`), each question's `_P1`, `_P2` and `_final` answers, `adjudicated_questions` |
| `adjudication.csv` | disputed answer (76 rows) | `item_id`, `question`, `P1`, `P2`, `final` (decided by a co-author who did not annotate) |
| `paired_summary.json` | — | Agreement (Krippendorff's α, percent agreement), final counts and proportions, claims kept by generator, adjudication method |
| `GUIDELINES_FOR_ANNOTATORS.md` | — | Instructions as given to the annotators |

Questions: `h_claims_kept` asks whether all claims of the source are kept; `h_facts_added` whether a fact not in
the source was added; `h_meaning_changed` whether a name, number, date, place or speaker changed;
`h_disclaimer` whether the rewrite questions or corrects the claim.
