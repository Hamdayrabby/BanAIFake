# Classical Baselines (Data in Brief Section 4.9 / Table 6)

`run_dib_baselines.py` reproduces the 3-class classical baseline suite from **Section 4.9 / Table 6** of the BanAIFake *Data in Brief* descriptor on the Zenodo `v1.0.2` Parquet release (`DOI: 10.5281/zenodo.25157151`).

## Setup

1. Download and unzip `BanAIFake_data.zip` from Zenodo into `data/` at the repository root so that:
   - `data/real.parquet`
   - `data/human_fake.parquet`
   - `data/ai_fake/*.parquet` (all 6 generator Parquet files)
   exist.
2. Install dependencies:
   ```bash
   pip install -r code/baselines/requirements.txt
   ```

## Run

```bash
python code/baselines/run_dib_baselines.py --data-dir data --output-dir results/baselines
```

### What the script does

1. **Text & Splits:** Concatenates `headline + " " + content_clean` for `real.parquet` (`in_balanced == True`) and `human_fake.parquet`, uses `ai_content` for `ai_fake/*.parquet`, and preserves the released cluster-grouped `split` assignments (`train` / `val` / `test`).
2. **Post-Cleaning Duplicate Exclusion:** Drops the 8 validation/test human-fake `source_idx` (`50797, 50808, 50847, 50935, 51136, 53670, 54160, 56438`) and all of their AI rewrites, leaving **8,049** articles per class (**16,923** train / **3,612** val / **3,612** test).
3. **Accepted Non-Truncated AI Sampling:** Filters to `accepted == True`, `finish_reason != "length"`, and `truncated_uniform == False`, then samples equally across all 6 generators (`--seed 42`).
4. **Models & Metrics:**
   - `Surface-7 + LogisticRegression` (Unicode NFC)
   - Combined Word `(1, 2)` (`max_features=25000`) + Char `(3, 5)` (`max_features=25000`) TF-IDF (`min_df=2`, `sublinear_tf=True`) with `MultinomialNB`, `ComplementNB`, `LogisticRegression`, `SGDClassifier`, `LinearSVC`, and `RidgeClassifier` under Unicode NFC
   - Unnormalised `Raw` `LinearSVC` ablation
   - Reports Accuracy, Macro-F1 with 1,000-resample bootstrap 95% CIs, source-weighted Macro-F1, and micro-averaged ROC-AUC.

Optional flags:
- `--eval-split val` to evaluate on the validation split instead of `test`
- `--include-binary` to also run the binary `Human-Fake vs AI-Fake` and `Real vs AI-Fake` suites
