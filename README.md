# BanAIFake: A Bangla News Dataset of Real, Human-Written Fake and LLM-Rewritten Fake Articles from Six Generators

**Version:** 1.0.2 · **Licence:** CC BY 4.0 · **DOI:** [10.5281/zenodo.25157151](https://doi.org/10.5281/zenodo.25157151)
**Creators:** Hamday Rabby Hossain; Mrinal Basak Shuvo; Mahmudul Hasan; Masud Ibn Afjal; Emran Ali
(affiliations and ORCIDs are on the Zenodo record)
**Contact:** hamdayrabby385@gmail.com

## What this is

A three-class Bangla news dataset for detecting fake news and machine-generated text:

| Class | Rows | Source |
|---|---|---|
| Real news | 45,288 (8,057 flagged as a balanced subset) | BanFakeNews-2.0, after a leakage audit |
| Human-written fake news | 8,057 | BanFakeNews-2.0, after a leakage audit |
| AI-rewritten fake news | 118,158 accepted rewrites (the 26,858 rejected generations are in a separate file) | each human-fake article rewritten by 6 LLMs in 3 news styles |
| Claim-preservation check | 300 accepted rewrites, each compared with its source by 2 annotators | `annotation/` |

Each AI-fake article is a **style rewrite** of a human-written fake article. The models were told to keep every
name, number and claim, and to change only the writing. So the AI-fake class carries the same misinformation as
its source, written by a machine.

## Source data and the leakage audit

The real and human-fake articles come from **BanFakeNews-2.0** (Shibu et al., 2025; Mendeley Data, DOI
[10.17632/kjh887ct4j.1](https://doi.org/10.17632/kjh887ct4j.1), CC BY 4.0), with 48,678 real and 12,903 fake articles.
Before generation, an audit found **3,210 fake-labelled articles (24.9%) that duplicate real articles**:
1,987 identical, and 1,223 identical except for a removed byline. Both copies of each pair were removed, followed by
within-class duplicates. That left 45,283 real and 8,057 human-fake articles (45,288 real rows here; see the
data dictionary). Full method: `provenance/leakage_audit/PAPER_DATA_CLEANING.md`.

## The six generators

All six used the same prompt (V5), the same three styles, the same length targeting and the same quality checks.
Sampling settings differ slightly by model; see `provenance/GENERATION_SETTINGS.md`.

| Folder | Model ID | Rows | Accepted (original) | Accepted | % | Source articles | Accepted train / val / test |
|---|---|---|---|---|---|---|---|
| gpt-oss-20b | openai/gpt-oss-20b | 24,171 | 20,036 | 20,015 | 82.8 | 7,784 | 13,978 / 2,999 / 3,038 |
| mistral-ministral-8b | ministral-8b-latest | 24,171 | 18,587 | 18,567 | 76.8 | 7,286 | 13,006 / 2,738 / 2,823 |
| qwen38-27b | Qwen3.8-27B | 24,171 | 20,449 | 20,427 | 84.5 | 7,820 | 14,268 / 3,084 / 3,075 |
| deepseek-v4-flash | DeepSeek-V4-Flash | 24,171 | 20,916 | 20,784 | 86.0 | 7,810 | 14,600 / 3,066 / 3,118 |
| gemma-4-26b | gemma-4-26b-a4b-it | 24,171 | 21,069 | 21,004 | 86.9 | 7,753 | 14,691 / 3,142 / 3,171 |
| gemini-35-flash-lite | gemini-3.5-flash-lite | 24,161 | 17,444 | 17,361 | 71.9 | 7,616 | 12,202 / 2,566 / 2,593 |
| **Total** | | **145,016** | **118,501** | **118,158** | 81.5 | | |

Generated 2026-09-19 to 2026-10-16, at temperature 0.4. **Styles:** 1 = hard-news wire, 2 = detailed feature,
4 = breaking news in short paragraphs (style 3 was retired before the production run).
**6,527 source articles** have an accepted rewrite from all six models (`in_paired_core`), which supports
paired comparisons between models. Prompts: `provenance/PROMPTS.md`.

**Accepted (original) vs accepted:** two checks, for cut-off output and foreign-script characters, were added
part-way through generation, so two models never got them. In this release they're applied to all six models
the same way. `accepted` is the recommended label; `accepted_original` keeps the verdict as generated.

## Files

The folders are packed as two zips: `BanAIFake_data.zip` (the `data/` and `annotation/` folders) and
`BanAIFake_code_and_provenance.zip` (`code/` and `provenance/`). Unzip them next to this README to get:

```
data/
  real.parquet                  45,288 real articles
  human_fake.parquet             8,057 human-written fake articles
  ai_fake/<model>.parquet       accepted rewrites, 17,361-21,004 rows per model (118,158 in all)
  ai_fake_rejected.csv          the 26,858 rejected generations of all six models, with the reason
  dataset_stats.json            counts behind the tables above
annotation/                     claim-preservation check: answers, adjudication, item results, guidelines
provenance/                     generation report and settings, prompts, leakage audit, corpus audits, original checksums
code/                           generation pipeline, leakage audit, statistics, splits, release builder and classical baselines (`code/baselines/`)
DATA_DICTIONARY.md              every column of every file
```

## Quick start

```python
import pandas as pd
real = pd.read_parquet("data/real.parquet")
hf = pd.read_parquet("data/human_fake.parquet")
ai = pd.read_parquet("data/ai_fake/gpt-oss-20b.parquet")   # the AI-fake class (accepted rows only)
train = ai[ai.split == "train"]                        # splits already assigned
src = ai.merge(hf, on="source_idx", suffixes=("", "_source"))  # rewrite + its source article
rej = pd.read_csv("data/ai_fake_rejected.csv", keep_default_na=False,
                  na_values={"number_recall": [""]})    # rejected generations, for analysis only
```

To reproduce the *Data in Brief* Section 4.9 / Table 6 classical baselines on the unzipped Zenodo `data/` files:

```bash
pip install -r code/baselines/requirements.txt
python code/baselines/run_dib_baselines.py --data-dir data --output-dir results/baselines
```

See [code/baselines/README.md](code/baselines/README.md) for details.

## Use it correctly

1. **Use the given splits** (`split`: 70/15/15). They're grouped by near-duplicate cluster (`cluster_id`), so
   similar articles never fall into both train and test. Every AI rewrite follows its source article's split.
   Splitting by row instead leaks information. (Human-fake clusters were stratified by an automatically assigned
   topic label when the splits were made; that label is not released, see `code/release/make_splits.py`.)
2. **Normalise encoding before training.** The classes differ in invisible Unicode encoding: for example, `য়`
   is one character or two depending on the source. A detector can learn that instead of style. Use the `*_nfc`
   columns, or apply Unicode NFC to every class.
3. **Use the `content_clean` columns** for the human classes. They have scraping leftovers removed (HTML,
   share buttons, the fact-checking site's name), which would otherwise give away the label.
4. **Know the flags:**
   - `no_sentence_punct` marks 1,437 human-fake articles (17.8%) with no sentence punctuation, against 0.4%
     of real articles. That's a shortcut a model could learn.
   - `short_source` marks very short sources.
5. **For balanced three-class experiments,** use `real.in_balanced` (8,057 rows, split to match human-fake).
   For the AI class, take one accepted rewrite per source article, or sample to 8,057.
6. **Don't train on `ai_fake_rejected.csv`.** It holds failed generations (wrong length, refusals, added
   disclaimers, near-copies, foreign script, cut-off output) and is released for analysing those failures.

## Claim-preservation check

Two annotators compared 300 accepted rewrites from the test split with their source articles: 50 per
generator, styles balanced, 300–3,000 characters, sentence punctuation present, no story repeated. They were
independent annotators who are not authors and did not build the dataset, and they worked independently from `annotation/GUIDELINES_FOR_ANNOTATORS.md`.

| Question | Krippendorff's α | Final result (n = 300) |
|---|---|---|
| All claims of the source kept? | 0.754 (ordinal) | yes 114 (38.0%), partly 186 (62.0%), no 0 |
| Facts added? | 0.774 | yes 36 (12.0%) |
| Name, number, date or speaker changed? | 0.802 | yes 36 (12.0%) |
| Claim questioned or corrected? | 0.787 | yes 28 (9.3%) |

The annotators disagreed on 76 answers across 39 items. A co-author who did not annotate read both
texts for each disputed item and decided the final value. All decisions are in `annotation/adjudication.csv`.

By generator, the share keeping every claim ranges from 22% (Gemma-4-26B) to 58% (Ministral-8B).
In short: accepted rewrites keep the main claim but often drop secondary details. Read the AI-fake
class as stylistic rewrites with some loss of detail, not as exact paraphrases. The annotation guidelines also
describe a blind reading task; its data is reserved for a separate study and is not part of this release.

## Known limitations

- **DeepSeek and Qwen were accessed through the DeepInfra API**, so the model behind those outputs is as reported
  by the provider and was not independently verified. 31 Gemma rows were also regenerated through DeepInfra
  (`model_id` `google/gemma-4-26B-A4B-it`).
- **Gemini has 10 missing cells:** 6 never attempted (2 articles × 3 styles) and 4 with empty output. They were
  blocked by Google's automatic content filtering; one block is recorded explicitly as `RECITATION`. The same 2
  articles also failed for Gemma on Google's endpoint and were regenerated through DeepInfra.
- **The rewrites are detectable by simple word counts.** They carry fingerprints such as standardised
  spelling and phrases suggested by the prompt. This is a property of the data, not an error.
- **Claims are kept well but not perfectly** (mean `number_recall` 0.74 over accepted rows). Filter on it if you
  need strict claim preservation.
- **Only duplicates were removed in the audit.** The remaining human-fake labels weren't re-checked individually.
- `provenance/leakage_audit/PAPER_DATA_CLEANING.md` §5 gives the length target as `max(400, …)`. That floor was
  removed on 2026-09-18 before production, and the generator used `max(60, …)`.

## Ethics and responsible use

The fake articles contain real misinformation, and the AI-fake class is machine-written misinformation.
Use them **only for research on detection and analysis**. Don't republish individual fake articles as news.
Real articles name public figures, as published news does. The only human input was the claim-preservation
check, done by two independent annotators who gave written informed consent for their anonymised answers to
be published. They appear only as P1 and P2, and no personal data about them is released.

## Citation

Please cite this dataset and BanFakeNews-2.0:

> Hossain, H. R., Shuvo, M. B., Hasan, M., Afjal, M. I., & Ali, E. (2026). BanAIFake: A Bangla News Dataset of Real, Human-Written Fake and
> LLM-Rewritten Fake Articles from Six Generators (Version 1.0.2) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25157151
>
> Shibu, H. M., Datta, S., Miah, M. S., Sami, N., Chowdhury, M. S., & Islam, M. S. (2025). From Scarcity to
> Capability: Empowering Fake News Detection in Low-Resource Languages with LLMs. In *Proceedings of the First
> Workshop on Natural Language Processing for Indo-Aryan and Dravidian Languages (IndoNLP)*, pp. 100–107,
> Abu Dhabi, UAE. Association for Computational Linguistics. https://aclanthology.org/2025.indonlp-1.12/
>
> Shibu, H. M. (2024). BanFakeNews-2.0 [Data set]. Mendeley Data, V1. https://doi.org/10.17632/kjh887ct4j.1
