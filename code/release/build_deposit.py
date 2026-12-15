"""Build the data files of the Zenodo deposit from the verified research package and the splits.

  python build_deposit.py <package_dir> <splits_dir> <deposit_dir>

<package_dir> is the unpacked full_report_ai_fake_6models (checked against its MANIFEST.sha256).
Writes <deposit_dir>/data/{real,human_fake}.parquet, data/ai_fake/<model>.parquet (accepted rows),
data/ai_fake_rejected.csv (rejected rows of all six models) and data/dataset_stats.json.
Nothing is regenerated: AI text is exactly as shipped, with extra columns. The automatic topic labels
(Category / Meta_Domain) are not released (v1.0.2).

Uniform filters: the foreign-script and cut-off checks were added to the pipeline part-way, so
gpt-oss-20b and ministral-8b never got them. Here one definition is applied to all six models:
  truncated_uniform     finish_reason == "length"
  script_mixed_uniform  foreign-script letters not present in the source > 0.5% of all letters
  accepted              accepted_original and neither flag
"""
import json, os, re, sys, unicodedata
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from residue_cleaner import clean  # noqa: E402

PKG, SPLITS, DEP = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.join(PKG, "code"))
from guards import jaccard, number_recall  # noqa: E402

MODELS = {  # folder -> (provider as documented in the package, style of access)
    "gpt-oss-20b": "NVIDIA NIM hosted API",
    "mistral-ministral-8b": "Mistral API",
    "qwen38-27b": "DeepInfra API",
    "deepseek-v4-flash": "DeepInfra API",
    "gemma-4-26b": "Google AI Studio; 31 cells regenerated via DeepInfra",
    "gemini-35-flash-lite": "Google AI Studio",
}
STYLE_NAME = {1: "hard_news_wire", 2: "detailed_feature", 4: "breaking_multiparagraph"}
FOREIGN = re.compile("[Ѐ-ӿ֐-ۿऀ-ॣ०-ॿ਀-ൿ฀-໿"
                     "぀-ヿ㐀-鿿가-힯]")
LETTER = re.compile(r"[^\W\d_]")
PUNCT = re.compile("[।!?]")
os.makedirs(os.path.join(DEP, "data", "ai_fake"), exist_ok=True)


def nfc(s):
    return unicodedata.normalize("NFC", s)


def script_mixed(text, src):
    extra = [c for c in FOREIGN.findall(text) if c not in src]
    return len(extra) / max(len(LETTER.findall(text)), 1) > 0.005


def as_bool(s):
    return s.astype(str).str.lower().isin(["true", "1"])


def write_csv(df, rel):
    path = os.path.join(DEP, "data", rel)
    df.to_csv(path, index=False, encoding="utf-8")
    back = pd.read_csv(path, keep_default_na=False, na_values={"number_recall": [""]})
    assert back.shape == df.shape and back.columns.tolist() == df.columns.tolist()
    for c in df.columns:
        a, b = df[c], back[c]
        if pd.api.types.is_bool_dtype(a) or pd.api.types.is_numeric_dtype(a):
            assert np.allclose(a.astype(float).values, b.astype(float).values, equal_nan=True, rtol=0, atol=0), c
        else:
            assert (a.fillna("").astype(str).values == b.astype(str).values).all(), c
    print(f"wrote {rel}: {df.shape[0]:,} rows x {df.shape[1]} cols, {os.path.getsize(path) / 1e6:.1f} MB", flush=True)


def write(df, rel):
    path = os.path.join(DEP, "data", rel)
    df.to_parquet(path, index=False, compression="zstd")
    back = pd.read_parquet(path)
    assert back.shape == df.shape and back.columns.tolist() == df.columns.tolist()
    print(f"wrote {rel}: {df.shape[0]:,} rows x {df.shape[1]} cols, {os.path.getsize(path) / 1e6:.1f} MB", flush=True)


stats = {}

# --- human-fake ---------------------------------------------------------------------------
hs = pd.read_csv(os.path.join(SPLITS, "human_fake_split.csv"))
hf = pd.read_csv(os.path.join(PKG, "data", "input_human_fake_clean_8057.csv"))
assert (hf["Unnamed: 0"].values == hs.source_idx.values).all()
hf_content = hf.Content.fillna("").astype(str)
hf_clean = hf_content.map(clean)
shipped = pd.read_csv(os.path.join(SPLITS, "human_fake_clean_8057_residue_stripped.csv")).Content.fillna("").astype(str)
assert (hf_clean.values == shipped.values).all(), "cleaner differs from the one used for the splits"
human_fake = pd.DataFrame({
    "source_idx": hs.source_idx.values,
    "headline": hf.Headline.fillna("").astype(str).values,
    "content_original": hf_content.values,
    "content_clean": hf_clean.values,
    "content_clean_nfc": hf_clean.map(nfc).values,
    "split": hs.split.values,
    "cluster_id": hs.cluster_id.values,
    "no_sentence_punct": hs.no_sentence_punct.values,
    "residue_stripped": hs.residue_stripped.values,
    "char_len_clean": hf_clean.str.len().values,
})
write(human_fake, "human_fake.parquet")
split_of = dict(zip(human_fake.source_idx, human_fake.split))
cluster_of = dict(zip(human_fake.source_idx, human_fake.cluster_id))
src_text = dict(zip(human_fake.source_idx, human_fake.content_original))

# --- real ---------------------------------------------------------------------------------
rs = pd.read_csv(os.path.join(SPLITS, "real_split.csv"))
corpus = pd.read_csv(os.path.join(PKG, "data", "All60Kdataset.csv"), usecols=[0, 1, 2, 3])
corpus.columns = ["idx", "Headline", "Content", "Label"]
corpus = corpus.set_index("idx")
assert (corpus.loc[rs.idx, "Label"] == 1).all()
r_content = corpus.loc[rs.idx, "Content"].fillna("").astype(str).str.strip().values
r_clean = pd.Series(r_content).map(clean)
bal = pd.read_csv(os.path.join(SPLITS, "real_balanced_8057_residue_stripped.csv"))
check = dict(zip(rs.idx, r_clean))
assert all(check[i] == (t if isinstance(t, str) else "") for i, t in zip(bal.idx, bal.Content))
real = pd.DataFrame({
    "real_idx": rs.idx.values,
    "headline": corpus.loc[rs.idx, "Headline"].fillna("").astype(str).values,
    "content_original": r_content,
    "content_clean": r_clean.values,
    "content_clean_nfc": r_clean.map(nfc).values,
    "split": rs.split.values,
    "cluster_id": rs.cluster_id.values,
    "in_balanced": rs.in_balanced.values,
    "no_sentence_punct": ~pd.Series(r_content).str.contains(PUNCT).values,
    "residue_stripped": (r_clean.values != r_content),
    "char_len_clean": r_clean.str.len().values,
})
write(real, "real.parquet")
stats["real"] = {"rows": len(real), "balanced": int(real.in_balanced.sum()),
                 "residue_stripped": int(real.residue_stripped.sum()), "no_sentence_punct": int(real.no_sentence_punct.sum())}
stats["human_fake"] = {"rows": len(human_fake), "residue_stripped": int(human_fake.residue_stripped.sum()),
                       "no_sentence_punct": int(human_fake.no_sentence_punct.sum())}

# --- AI-fake ------------------------------------------------------------------------------
frames = {}
for folder, provider in MODELS.items():
    d = pd.read_csv(os.path.join(PKG, "data", "outputs", folder, "aifake_all_rows.csv"))
    assert d.row_id.is_unique and not d.duplicated(["source_idx", "style_id"]).any()
    # 24 Gemini rows spell the key "Unnamed: 0"; the source-text check below confirms the mapping
    assert d.source_idx_basis.isin(["Unnamed:0", "Unnamed: 0"]).all()
    text = d.ai_content.fillna("").astype(str)
    src = d.source_idx.map(src_text)
    # the generator stripped outer whitespace before sending; otherwise the texts must be identical
    assert src.notna().all() and (d.source_content.fillna("").astype(str).str.strip().values == src.str.strip().values).all()
    acc0 = as_bool(d.accepted)
    trunc = (d.finish_reason == "length").values
    mixed = np.array([script_mixed(t, s) for t, s in zip(text, src)])
    acc = acc0.values & ~trunc & ~mixed
    reason = d.reject_reason.astype(str).values.copy()
    reason[acc0.values & trunc] = "truncated"
    reason[acc0.values & ~trunc & mixed] = "script_mixed"
    out = pd.DataFrame({
        "row_uid": folder + ":" + d.row_id.astype(str),
        "row_id": d.row_id.values,
        "model_folder": folder,
        "model_id": d.model.values,
        "provider": provider,
        "source_idx": d.source_idx.values,
        "style_id": d.style_id.values,
        "style_name": d.style_id.map(STYLE_NAME).values,
        "split": d.source_idx.map(split_of).values,
        "cluster_id": d.source_idx.map(cluster_of).values,
        "target_len": d.target_len.values,
        "target_len_asked": d.target_len_asked.values,
        "short_source": d.short_source.values,
        "ai_content": text.values,
        "ai_content_nfc": text.map(nfc).values,
        "ai_content_raw": d.ai_content_raw.fillna("").astype(str).values,
        "char_len": text.str.len().values,
        "len_ratio": (text.str.len() / d.target_len).round(4).values,
        "jaccard_vs_source": [round(jaccard(s, t), 4) for s, t in zip(src, text)],
        "number_recall": [None if (x := number_recall(s, t)) is None else round(x, 4) for s, t in zip(src, text)],
        "finish_reason": d.finish_reason.values,
        "prompt_tokens": d.prompt_tokens.values,
        "completion_tokens": d.completion_tokens.values,
        "latency_s": d.latency_s.values,
        "timestamp_utc": d.timestamp_utc.values,
        "attempt": d.attempt.values,
        "accepted_original": acc0.values,
        "reject_reason_original": d.reject_reason.values,
        "truncated_uniform": trunc,
        "script_mixed_uniform": mixed,
        "accepted": acc,
        "reject_reason": np.where(acc, "ok", reason),
    })
    assert out.split.notna().all()
    frames[folder] = out
    s = {"rows": len(out), "accepted_original": int(acc0.sum()), "accepted": int(acc.sum()),
         "newly_rejected_truncated": int((acc0.values & trunc).sum()),
         "newly_rejected_script_mixed": int((acc0.values & ~trunc & mixed).sum()),
         "reject_reasons": out.reject_reason.value_counts().to_dict(),
         "model_ids": out.model_id.value_counts().to_dict()}
    if "script_mixed" in d:
        pack = as_bool(d.script_mixed).values
        s["script_mixed_agreement_with_pack_flag"] = round(float((pack == mixed).mean()), 4)
    stats[folder] = s
    print(folder, json.dumps({k: v for k, v in s.items() if k != "reject_reasons"}), flush=True)

core = set.intersection(*(set(f.source_idx[f.accepted]) for f in frames.values()))
rejected = []
for folder, out in frames.items():
    out["in_paired_core"] = out.source_idx.isin(core)
    write(out[out.accepted].reset_index(drop=True), f"ai_fake/{folder}.parquet")
    rejected.append(out[~out.accepted])
rejected = pd.concat(rejected, ignore_index=True)
write_csv(rejected, "ai_fake_rejected.csv")
stats["ai_fake_total"] = {"rows": sum(len(f) for f in frames.values()),
                          "accepted_original": sum(int(f.accepted_original.sum()) for f in frames.values()),
                          "accepted": sum(int(f.accepted.sum()) for f in frames.values()),
                          "rejected": len(rejected),
                          "paired_core_sources": len(core)}
json.dump(stats, open(os.path.join(DEP, "data", "dataset_stats.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(stats["ai_fake_total"]), flush=True)
