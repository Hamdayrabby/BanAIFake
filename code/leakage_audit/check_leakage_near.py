#!/usr/bin/env python3
"""
Stage 2: NEAR-duplicate leakage between the fake (Label=0) and real (Label=1)
pools of All60Kdataset.csv.

Stage 1 found 1,987 byte-identical crossovers. Exact hashing misses the article
that was re-typed, re-punctuated, or had a sentence added -- which is still
leakage for BanglaBERT, because 512 wordpieces of a 0.9-similar article carry
the same entities and numbers.

Method matches the notebook's own audit: TF-IDF cosine, NEAR_DUP_THR = 0.85.
max_df=0.05 drops corpus-wide stopwords so the similarity is carried by the
rare terms (names, places, figures) -- that both sharpens the signal and keeps
the 12,903 x 48,678 product sparse enough to compute.

Writes leakage_near_report.json + leakage_near_pairs.csv.
"""
import csv, json, os, sys
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

csv.field_size_limit(2 ** 31 - 1)
HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)

def _data(name):
    """Input CSVs live in the repo root (this file was moved into leakage_audit/)."""
    for base in (PARENT, HERE):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return p
    return os.path.join(PARENT, name)

REAL_CSV = _data("All60Kdataset.csv")
THRESHOLDS = [0.95, 0.90, 0.85, 0.80, 0.70, 0.60]
CHUNK = 400


def rows():
    """(own_index, label, content) for every usable row."""
    with open(REAL_CSV, encoding="utf-8", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            c = (r.get("Content") or "").strip()
            if len(c) >= 50:
                yield (r.get("") or "").strip(), (r.get("Label") or "").strip(), c


def main():
    print("loading index/labels ...", flush=True)
    meta = [(i, l) for i, l, _ in rows()]
    n = len(meta)
    labels = np.array([l for _, l in meta])
    idxs = [i for i, _ in meta]
    fake_pos = np.where(labels == "0")[0]
    real_pos = np.where(labels == "1")[0]
    print(f"  usable rows={n:,}  fake={len(fake_pos):,}  real={len(real_pos):,}")

    print("fitting TF-IDF (max_df=0.05, min_df=2) ...", flush=True)
    vec = TfidfVectorizer(min_df=2, max_df=0.05, sublinear_tf=True, dtype=np.float32)
    X = vec.fit_transform(c for _, _, c in rows())
    X = sp.csr_matrix(X)
    print(f"  matrix {X.shape}  nnz={X.nnz:,}  vocab={len(vec.vocabulary_):,}")

    F = X[fake_pos]
    R = X[real_pos].T.tocsc()
    empties = int(np.asarray((F.getnnz(axis=1) == 0)).sum())
    if empties:
        print(f"  note: {empties} fake rows have no surviving features (max_df cut)")

    best = np.zeros(len(fake_pos), dtype=np.float32)
    bestj = np.full(len(fake_pos), -1, dtype=np.int64)
    print("scoring fake x real ...", flush=True)
    for s in range(0, len(fake_pos), CHUNK):
        e = min(s + CHUNK, len(fake_pos))
        S = (F[s:e] @ R).tocsr()
        if S.nnz:
            m = np.asarray(S.max(axis=1).todense()).ravel()
            am = np.asarray(S.argmax(axis=1)).ravel()
            best[s:e] = m
            bestj[s:e] = am
        print(f"  {e:,}/{len(fake_pos):,}", end="\r", flush=True)
    print()

    # exact crossovers from stage 1, to separate "new" from "already known"
    exact = set()
    p = os.path.join(HERE, "leakage_exclude_idx.json")
    if os.path.exists(p):
        exact = set(json.load(open(p))["fake_idx"])

    fake_idx = [idxs[i] for i in fake_pos]
    real_idx = [idxs[i] for i in real_pos]

    print("\n%-8s %8s %8s %8s" % ("cosine>=", "fake rows", "of which", "NEW"))
    print("%-8s %8s %8s %8s" % ("", "", "exact", "(near only)"))
    print("-" * 36)
    out = {}
    for t in THRESHOLDS:
        hit = np.where(best >= t)[0]
        ex = sum(1 for i in hit if fake_idx[i] in exact)
        out[str(t)] = {"fake_rows": int(len(hit)), "already_exact": int(ex),
                       "new": int(len(hit) - ex),
                       "pct_of_12903": round(100 * len(hit) / len(fake_pos), 2)}
        print("%-8s %8d %8d %8d" % (t, len(hit), ex, len(hit) - ex))

    qs = [50, 75, 90, 95, 99]
    print("\nmax-cosine-vs-real distribution over all %d fake rows:" % len(fake_pos))
    print("  mean %.3f   " % best.mean() +
          "  ".join(f"p{q} {np.percentile(best, q):.3f}" for q in qs) +
          f"  max {best.max():.3f}")

    # write the pair list at the notebook's own threshold
    thr = 0.85
    hit = np.where(best >= thr)[0]
    with open(os.path.join(HERE, "leakage_near_pairs.csv"), "w",
              encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fake_idx", "real_idx", "cosine", "was_exact_dup"])
        for i in sorted(hit, key=lambda i: -best[i]):
            w.writerow([fake_idx[i], real_idx[bestj[i]] if bestj[i] >= 0 else "",
                        round(float(best[i]), 4), int(fake_idx[i] in exact)])
    print(f"\nwrote leakage_near_pairs.csv ({len(hit):,} pairs at cosine>={thr})")

    json.dump({"n_fake": len(fake_pos), "n_real": len(real_pos),
               "vocab": len(vec.vocabulary_), "thresholds": out,
               "mean_max_cos": round(float(best.mean()), 4),
               "percentiles": {f"p{q}": round(float(np.percentile(best, q)), 4) for q in qs}},
              open(os.path.join(HERE, "leakage_near_report.json"), "w"), indent=1)
    print("wrote leakage_near_report.json")


if __name__ == "__main__":
    main()
