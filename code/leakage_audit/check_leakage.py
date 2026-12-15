#!/usr/bin/env python3
"""
Cross-label contamination audit for All60Kdataset.csv.

The claim under test: ~2,000 human-fake articles also sit in the ~48k real pool.
If true it breaks three things at once:
  1. real-vs-human-fake       -> identical text carries both labels
  2. real-vs-AI-fake          -> the SOURCE of an AI-fake row is in the real class,
                                 so entities/numbers/dates are shared across labels
  3. any train/test split     -> the duplicate straddles the split

Stage 1 (this file): exact + normalised-exact + headline duplication, and whether
the 12k file's `Unnamed: 0` really indexes back into the 60k.
Near-duplicate (cosine/MinHash) is stage 2 -- see check_leakage_near.py.

Writes leakage_report.json.
"""
import csv, hashlib, json, os, re, sys, unicodedata
from collections import Counter, defaultdict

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
FAKE_CSV = _data("categorized_human_fake_12k_4domain.csv")

_WS = re.compile(r"\s+")
# keep only letters+digits: kills every whitespace / punctuation / markdown
# difference, so "same article, retyped punctuation" still collides
_KEEP = re.compile(r"[^0-9০-৯ঀ-৿A-Za-z]+")


def norm_soft(t):
    return _WS.sub(" ", t or "").strip()


def norm_hard(t):
    t = unicodedata.normalize("NFC", t or "")
    return _KEEP.sub("", t).lower()


def h16(s):
    return hashlib.blake2b(s.encode("utf-8"), digest_size=16).hexdigest()


def main():
    print("PASS 1: hashing All60Kdataset.csv ...", flush=True)
    labels = Counter()
    soft = defaultdict(list)       # soft hash  -> [(idx, label)]
    hard = defaultdict(list)       # hard hash  -> [(idx, label)]
    hl = defaultdict(list)         # headline   -> [(idx, label)]
    idx2hard = {}                  # own index col -> hard hash
    idx2label = {}
    n = 0
    empty = 0
    with open(REAL_CSV, encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            n += 1
            own = (row.get("") or "").strip()
            lab = (row.get("Label") or "").strip()
            c = row.get("Content") or ""
            head = row.get("Headline") or ""
            labels[lab] += 1
            ns, nh = norm_soft(c), norm_hard(c)
            if len(nh) < 20:
                empty += 1
                continue
            hs, hh = h16(ns), h16(nh)
            soft[hs].append((own, lab))
            hard[hh].append((own, lab))
            if len(norm_hard(head)) >= 8:
                hl[h16(norm_hard(head))].append((own, lab))
            idx2hard[own] = hh
            idx2label[own] = lab
            if n % 10000 == 0:
                print(f"  {n:,}", flush=True)
    print(f"  rows={n:,}  unusable_content={empty:,}")
    print(f"  Label counts: {dict(labels)}")

    def dup_stats(d, name):
        groups = {k: v for k, v in d.items() if len(v) > 1}
        rows_in_dups = sum(len(v) for v in groups.values())
        cross = {k: v for k, v in groups.items()
                 if len({lab for _, lab in v}) > 1}
        cross_rows = sum(len(v) for v in cross.values())
        print(f"\n[{name}]")
        print(f"  distinct texts          : {len(d):,}")
        print(f"  duplicate groups        : {len(groups):,}")
        print(f"  rows inside dup groups  : {rows_in_dups:,}")
        print(f"  redundant rows (rows-groups): {rows_in_dups - len(groups):,}")
        print(f"  CROSS-LABEL groups      : {len(cross):,}")
        print(f"  CROSS-LABEL rows        : {cross_rows:,}")
        return {"distinct": len(d), "dup_groups": len(groups),
                "rows_in_dups": rows_in_dups,
                "redundant": rows_in_dups - len(groups),
                "cross_groups": len(cross), "cross_rows": cross_rows}, cross

    s_stat, s_cross = dup_stats(soft, "EXACT content (whitespace-normalised)")
    h_stat, h_cross = dup_stats(hard, "HARD-normalised content (punctuation-stripped)")
    l_stat, l_cross = dup_stats(hl, "HEADLINE")

    # per-label breakdown of the cross-label content groups
    print("\n[cross-label content groups: label composition]")
    comp = Counter()
    for k, v in h_cross.items():
        comp[tuple(sorted(Counter(lab for _, lab in v).items()))] += 1
    for pat, cnt in comp.most_common(12):
        print(f"  {cnt:6,}  {dict(pat)}")

    # ---------------------------------------------------------------
    # PASS 2: does the 12k file index back into the 60k, and do its
    # articles appear under the OTHER label?
    # ---------------------------------------------------------------
    print("\nPASS 2: cross-checking categorized_human_fake_12k_4domain.csv ...", flush=True)
    fk = 0
    idx_present = idx_match = idx_mismatch = 0
    fake_hard = {}
    hits = Counter()      # what labels does this fake's text carry inside the 60k
    dup_examples = []
    fake_label_col = Counter()
    with open(FAKE_CSV, encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            fk += 1
            own = (row.get("Unnamed: 0") or "").strip()
            c = row.get("Content") or ""
            fake_label_col[(row.get("Label") or "").strip()] += 1
            nh = norm_hard(c)
            if len(nh) < 20:
                continue
            hh = h16(nh)
            fake_hard[hh] = own
            if own in idx2hard:
                idx_present += 1
                if idx2hard[own] == hh:
                    idx_match += 1
                else:
                    idx_mismatch += 1
            found = hard.get(hh, [])
            labset = tuple(sorted({lab for _, lab in found}))
            hits[labset] += 1
            if len(labset) > 1 and len(dup_examples) < 8:
                dup_examples.append({"fake_idx": own,
                                     "rows_in_60k": found[:6],
                                     "content_head": c[:140]})
    print(f"  fake rows={fk:,}   Label col: {dict(fake_label_col)}")
    print(f"  Unnamed:0 found in 60k index : {idx_present:,}/{fk:,}")
    print(f"    content matches at that index : {idx_match:,}")
    print(f"    content DIFFERS at that index : {idx_mismatch:,}")
    print("\n  label sets each fake article's text carries inside the 60k:")
    for labset, cnt in hits.most_common(10):
        print(f"    {cnt:7,}  {labset}")

    report = {
        "n_60k": n, "labels_60k": dict(labels), "unusable": empty,
        "exact": s_stat, "hard": h_stat, "headline": l_stat,
        "n_12k": fk, "labels_12k": dict(fake_label_col),
        "idx_present": idx_present, "idx_match": idx_match,
        "idx_mismatch": idx_mismatch,
        "fake_text_label_sets": {str(k): v for k, v in hits.items()},
        "examples": dup_examples,
    }
    with open(os.path.join(HERE, "leakage_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("\nwrote leakage_report.json")

    # dump the cross-label index pairs so they can be excluded later
    pairs = []
    for k, v in h_cross.items():
        pairs.append({"hash": k, "rows": v})
    with open(os.path.join(HERE, "leakage_cross_label.json"), "w", encoding="utf-8") as f:
        json.dump(pairs, f, ensure_ascii=False, indent=1)
    print(f"wrote leakage_cross_label.json ({len(pairs):,} groups)")


if __name__ == "__main__":
    main()
