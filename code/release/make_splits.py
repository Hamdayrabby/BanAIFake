"""Cluster-grouped train/val/test splits + scrape-residue-stripped text for the 3-way dataset.

Grouping: articles are linked when their TF-IDF cosine is >= 0.85 (same vectoriser as
leakage_audit/check_leakage_near.py). This is a superset of the verified near-duplicates
(cos >= 0.85 AND token Jaccard >= 0.75): it also keeps same-story rewrites together.
Linked articles form a cluster; a whole cluster goes to one split.
  - human-fake: clusters within the 8,057 clean pool, plus links found through AI rewrites
    (an AI row of source A with cos >= 0.85 to human-fake B joins A and B)
  - real: clusters within the 45,283 clean real pool
  - AI-fake rows inherit the split of their source article (source_idx)
Splits: 70 / 15 / 15 by cluster, stratified by Category for human-fake, seed 42.

Usage: python -I make_splits.py <package_root> <out_dir>
"""
import json, os, re, sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

PKG, OUT = sys.argv[1], sys.argv[2]
SEED, COS_THR, J_THR, BLOCK = 42, 0.85, 0.75, 2000
MODELS = ["gpt-oss-20b", "mistral-ministral-8b", "qwen38-27b",
          "deepseek-v4-flash", "gemma-4-26b", "gemini-35-flash-lite"]
TOK = re.compile(r"[ঀ-৿A-Za-z0-9]+")

# --- residue cleaner: patterns from code/clean_scrape_residue.py, with three changes ---
#  1. ZWNJ/ZWJ (U+200C/D) are kept: they are correct Bangla orthography (র‍্যাব), and the
#     AI text, which is not cleaned, keeps them too.
#  2. A row with no residue hit is returned untouched, so whitespace and orphan-punctuation
#     tidying (which would strip byline colons like "সংসদ প্রতিবেদক :") only runs where
#     residue was actually cut.
#  3. share_widget / source_brand match when glued to other letters ("TimeShareTweet"),
#     and a truncated "<img ..." tag with no closing ">" is removed.
PATTERNS = [
    ("html_comment",  re.compile(r"<!--.*?-->", re.S)),
    ("html_tag",      re.compile(r"<[^<>]{0,500}?>", re.S)),
    ("img_truncated", re.compile(r"<img\b[^ঀ-৿]{0,500}", re.I)),
    ("css_run",       re.compile(r"(?:[a-zA-Z-]+\s*:\s*[^;{}\n]{0,40};\s*){2,}")),
    ("attr_pair",     re.compile(r'\b[a-zA-Z-]{2,15}\s*=\s*"[^"]{0,300}"')),
    ("attr_bare",     re.compile(r'\b(?:src|alt|width|height|class|id|style|decoding|loading|srcset|sizes|title)\s*=\s*\S{0,200}')),
    ("orphan_close",  re.compile(r'"?\s*/?>|</\s*[a-zA-Z]{1,12}\s*>')),
    ("url",           re.compile(r"https?://\S+|www\.[^\s,;]+")),
    ("cms_path",      re.compile(r"\b(?:wp-content|wp-image|wp-includes|wp-admin)[\w/\-.]*", re.I)),
    ("image_file",    re.compile(r"\S{0,80}\.(?:jpe?g|png|gif|webp|svg|bmp)\b", re.I)),
    ("share_widget",  re.compile(r"sharetweet|share\s*tweet|tweetshare|facebooktwitter|whatsapptelegram", re.I)),
    ("source_brand",  re.compile(r"jachai(?:\.org)?", re.I)),
    ("adsense_js",    re.compile(r"\(?\s*adsbygoogle[^)]{0,120}\)?\s*(?:\.push\s*\(\s*\{\s*\}\s*\))?\s*;?", re.I)),
    ("js_window",     re.compile(r"\bwindow\.[A-Za-z_$][\w$]*\b")),
    ("follow_footer", re.compile(r"\(?\s*(?:আগে সব খবর[^।\n]{0,120}।?\s*)?ফলো করুন আমাদের.{0,250}?পেজ\s*\)?")),
    ("trailing_tags", re.compile(r"(?:\s+[A-Z][a-z]{2,15}){2,8}\s*$")),
    ("entity",        re.compile(r"&(?:nbsp|amp|lt|gt|quot|#\d{1,5}|zwnj|zwj);")),
    ("zero_width",    re.compile(r"[﻿​‎‏‪-‮⁠]")),
]
_WS = re.compile(r"[ \t ]{2,}")
_NL = re.compile(r"\s*\n\s*")
_ORPHAN_PUNCT = re.compile(r'(?:^|\s)[;:"\'>/]+(?=\s|$)')
RESIDUE = re.compile(
    r"wp-content|wp-image|<img|<span|<div|src=|alt=|decoding=|width=|height=|"
    r"class=|https?://|www\.|\.jpg|\.png|sharetweet|jachai|attachment-", re.I)


def clean(text):
    t = text or ""
    hits = 0
    for _, rx in PATTERNS:
        t, n = rx.subn(" ", t)
        hits += n
    if not hits:
        return text or ""
    t = _ORPHAN_PUNCT.sub(" ", t)
    t = _NL.sub("\n", t)
    t = _WS.sub(" ", t)
    return t.strip()


def jacc(a, b):
    A, B = set(TOK.findall(a)), set(TOK.findall(b))
    return len(A & B) / len(A | B) if A | B else 0.0


def links_within(M):
    """Pairs (i, j), i < j, of rows of M with cosine >= COS_THR."""
    MT = M.T.tocsr()
    I, J = [], []
    for b in range(0, M.shape[0], BLOCK):
        S = (M[b:b + BLOCK] @ MT).toarray()
        r, c = np.where(S >= COS_THR)
        keep = c > r + b
        I.append(r[keep] + b); J.append(c[keep])
    return np.concatenate(I), np.concatenate(J)


def clusters(n, I, J):
    A = sp.coo_matrix((np.ones(len(I)), (I, J)), shape=(n, n))
    return connected_components(A, directed=False)[1]


def assign_splits(groups, y):
    """70/15/15 by group: 20 stratified group folds -> 14 train, 3 val, 3 test."""
    split = np.empty(len(groups), dtype=object)
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    for k, (_, te) in enumerate(folds.split(np.zeros(len(groups)), y, groups)):
        split[te] = "train" if k < 14 else ("val" if k < 17 else "test")
    return split


os.makedirs(OUT, exist_ok=True)
stats = {}

# --- corpus + vectoriser --------------------------------------------------------------
corpus = pd.read_csv(os.path.join(PKG, "data", "All60Kdataset.csv"), usecols=[0, 1, 2, 3])
corpus.columns = ["idx", "Headline", "Content", "Label"]
corpus["Content"] = corpus.Content.fillna("").astype(str).str.strip()
vec_rows = corpus[corpus.Content.str.len() >= 50]
vec = TfidfVectorizer(min_df=2, max_df=0.05, sublinear_tf=True, dtype=np.float32)
vec.fit(vec_rows.Content)
print("vocab", len(vec.vocabulary_), flush=True)

# --- human-fake -----------------------------------------------------------------------
hf = pd.read_csv(os.path.join(PKG, "data", "input_human_fake_clean_8057.csv"))
hf["Content"] = hf.Content.fillna("").astype(str)
pos = {int(v): i for i, v in enumerate(hf["Unnamed: 0"])}
F = sp.csr_matrix(vec.transform(hf.Content))
I, J = links_within(F)
n_verified = sum(jacc(hf.Content[i], hf.Content[j]) >= J_THR for i, j in zip(I, J))

# extra links through AI rewrites (AI row of source A close to another human-fake B)
FT = F.T.tocsr()
xi, xj, ai_frames = [], [], []
for m in MODELS:
    df = pd.read_csv(os.path.join(PKG, "data", "outputs", m, "aifake_accepted_only.csv"),
                     usecols=["row_id", "source_idx", "style_id", "ai_content", "accepted"])
    df = df[df.accepted.astype(str).str.lower().isin(["true", "1"])].reset_index(drop=True)
    A = sp.csr_matrix(vec.transform(df.ai_content.fillna("").astype(str)))
    src = df.source_idx.map(lambda s: pos.get(int(s), -1)).values
    for b in range(0, A.shape[0], BLOCK):
        S = (A[b:b + BLOCK] @ FT).toarray()
        r, c = np.where(S >= COS_THR)
        s = src[b:b + BLOCK][r]
        keep = (s >= 0) & (s != c)
        xi.append(s[keep]); xj.append(c[keep])
    df.insert(0, "model", m)
    ai_frames.append(df.drop(columns=["ai_content", "accepted"]))
xi, xj = np.concatenate(xi), np.concatenate(xj)
hf_cluster = clusters(len(hf), np.concatenate([I, xi]), np.concatenate([J, xj]))
hf["cluster_id"] = ["HF%05d" % c for c in hf_cluster]
hf["split"] = assign_splits(hf_cluster, hf.Category.fillna("NA").values)

hf_clean_text = hf.Content.map(clean)
punct = hf.Content.str.contains("[।!?]")
stats["human_fake"] = {
    "n": len(hf), "pairs_cos_ge_0.85": int(len(I)), "of_which_verified_J_ge_0.75": int(n_verified),
    "extra_links_via_ai_rewrites": int(len(set(zip(xi.tolist(), xj.tolist())))),
    "clusters": int(len(set(hf_cluster))),
    "articles_in_multi_member_clusters": int((hf.cluster_id.map(hf.cluster_id.value_counts()) > 1).sum()),
    "largest_cluster": int(hf.cluster_id.value_counts().max()),
    "split_counts": hf.split.value_counts().to_dict(),
    "residue_rows_before": int(hf.Content.str.contains(RESIDUE).sum()),
    "residue_rows_after": int(hf_clean_text.str.contains(RESIDUE).sum()),
    "rows_changed_by_cleaning": int((hf_clean_text != hf.Content).sum()),
    "no_sentence_punct": int((~punct).sum()),
}
print("human_fake", json.dumps(stats["human_fake"]), flush=True)

hf_out = hf[["Unnamed: 0", "Category", "Meta_Domain", "cluster_id", "split"]].rename(columns={"Unnamed: 0": "source_idx"})
hf_out["no_sentence_punct"] = ~punct
hf_out["residue_stripped"] = hf_clean_text != hf.Content
hf_out.to_csv(os.path.join(OUT, "human_fake_split.csv"), index=False, encoding="utf-8")
hf_clean = hf.drop(columns=["cluster_id", "split"]).copy()
hf_clean["Content"] = hf_clean_text
hf_clean.to_csv(os.path.join(OUT, "human_fake_clean_8057_residue_stripped.csv"), index=False, encoding="utf-8")

# --- AI-fake: inherit the source's split ---------------------------------------------
ai = pd.concat(ai_frames, ignore_index=True)
ai = ai.merge(hf_out[["source_idx", "cluster_id", "split"]], on="source_idx", how="left")
n_models = ai.groupby("source_idx").model.nunique()
ai["in_paired_core"] = ai.source_idx.map(n_models).eq(len(MODELS))
ai.to_csv(os.path.join(OUT, "ai_fake_split.csv"), index=False, encoding="utf-8")
stats["ai_fake"] = {"n": len(ai), "unmatched_source": int(ai.split.isna().sum()),
                    "paired_core_articles": int((n_models == len(MODELS)).sum()),
                    "split_counts_by_model": {m: g.split.value_counts().to_dict() for m, g in ai.groupby("model")}}
print("ai_fake", json.dumps(stats["ai_fake"]), flush=True)

# --- real -----------------------------------------------------------------------------
drop_real = {int(i) for i in json.load(open(os.path.join(PKG, "leakage_audit", "leakage_drop_real_idx.json")))}
real = corpus[(corpus.Label == 1) & ~corpus.idx.isin(drop_real)]
# the audit's within-class dedup: keep the first copy of each punctuation-stripped text
key = real.Content.map(lambda t: re.sub(r"[^0-9০-৯ঀ-৿A-Za-z]", "", t).casefold())
real = real[~key.duplicated()].reset_index(drop=True)
R = sp.csr_matrix(vec.transform(real.Content))
rI, rJ = links_within(R)
r_cluster = clusters(len(real), rI, rJ)
real["cluster_id"] = ["R%05d" % c for c in r_cluster]
real["split"] = assign_splits(r_cluster, np.zeros(len(real), dtype=int))

# balanced subset: as many real rows per split as human-fake has, sampled at random within each split
rng = np.random.default_rng(SEED)
real["in_balanced"] = False
for s, need in hf_out.split.value_counts().items():
    cand = real.index[(real.split == s) & (real.Content.str.len() >= 50)]
    real.loc[rng.choice(cand, size=need, replace=False), "in_balanced"] = True
stats["real"] = {
    "n": len(real), "pairs_cos_ge_0.85": int(len(rI)), "clusters": int(len(set(r_cluster))),
    "articles_in_multi_member_clusters": int((real.cluster_id.map(real.cluster_id.value_counts()) > 1).sum()),
    "largest_cluster": int(real.cluster_id.value_counts().max()),
    "split_counts": real.split.value_counts().to_dict(),
    "balanced_counts": real[real.in_balanced].split.value_counts().to_dict(),
}
real[["idx", "cluster_id", "split", "in_balanced"]].to_csv(os.path.join(OUT, "real_split.csv"), index=False, encoding="utf-8")
bal = real[real.in_balanced][["idx", "Headline", "Content", "split"]].copy()
bal_clean = bal.Content.map(clean)
stats["real"]["balanced_residue_rows_before"] = int(bal.Content.str.contains(RESIDUE).sum())
stats["real"]["balanced_residue_rows_after"] = int(bal_clean.str.contains(RESIDUE).sum())
bal["Content"] = bal_clean
bal.to_csv(os.path.join(OUT, "real_balanced_8057_residue_stripped.csv"), index=False, encoding="utf-8")
print("real", json.dumps(stats["real"]), flush=True)

# --- integrity checks -----------------------------------------------------------------
assert hf_out.groupby("cluster_id").split.nunique().max() == 1
assert real.groupby("cluster_id").split.nunique().max() == 1
assert ai.groupby("source_idx").split.nunique().max() == 1
assert stats["ai_fake"]["unmatched_source"] == 0
json.dump(stats, open(os.path.join(OUT, "split_stats.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("all checks passed", flush=True)
