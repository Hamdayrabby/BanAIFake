#!/usr/bin/env python3
"""
Measure the typographic / structural conventions of the REAL and HUMAN-FAKE pools.

Purpose: any convention the human corpus follows but an LLM does not becomes a free
shortcut feature for BanglaBERT ("ASCII digits -> AI"). We need to know the corpus
baseline before we can tell whether generated text blends in or stands out.

Writes style_baseline.json.
"""
import csv, json, os, re, sys
from collections import Counter

csv.field_size_limit(2**31 - 1)
HERE = os.path.dirname(os.path.abspath(__file__))
REAL_CSV = os.path.join(HERE, "All60Kdataset.csv")
FAKE_CSV = os.path.join(HERE, "categorized_human_fake_12k_4domain.csv")
DEFAULT_LIMIT = 6000

BN_DIGIT = re.compile(r"[০-৯]")
AS_DIGIT = re.compile(r"[0-9]")
BN_CHAR = re.compile(r"[ঀ-৿]")
LATIN = re.compile(r"[A-Za-z]")
WORD = re.compile(r"[ঀ-৿A-Za-z0-9০-৯]+")

# characters an LLM reaches for that a Bangla newsroom typically does not
SUSPECT = {
    "em_dash": "—", "en_dash": "–", "nb_hyphen": "‑",
    "fig_dash": "‒", "hyphen": "-", "horiz_bar": "―",
    "lsquo": "‘", "rsquo": "’", "ldquo": "“", "rdquo": "”",
    "straight_dquote": '"', "straight_squote": "'",
    "ellipsis_char": "…", "bullet": "•", "nbsp": " ",
    "zwnj": "‌", "zwj": "‍", "danda": "।",
}
MD_PATTERNS = {
    "md_bold": re.compile(r"\*\*"),
    "md_heading": re.compile(r"(?m)^#{1,6}\s"),
    "md_bullet": re.compile(r"(?m)^\s*[-*•]\s"),
    "md_numlist": re.compile(r"(?m)^\s*\d+[.)]\s"),
    "md_rule": re.compile(r"(?m)^\s*(?:---+|\*\*\*+)\s*$"),
    "label_colon": re.compile(r"(?m)^\s*(?:শিরোনাম|Headline|Title|Body|Article)\s*:"),
}


def profile(text):
    t = text or ""
    words = WORD.findall(t)
    paras = [p for p in re.split(r"\n\s*\n", t) if p.strip()]
    if not paras:
        paras = [p for p in t.split("\n") if p.strip()]
    sents = [s for s in re.split(r"[।!?\n]+", t) if s.strip()]
    bn, la = len(BN_CHAR.findall(t)), len(LATIN.findall(t))
    bd, ad = len(BN_DIGIT.findall(t)), len(AS_DIGIT.findall(t))
    d = {
        "chars": len(t),
        "words": len(words),
        "paras": len(paras),
        "sents": len(sents),
        "mean_para_chars": (len(t) / len(paras)) if paras else 0.0,
        "mean_sent_words": (len(words) / len(sents)) if sents else 0.0,
        "mean_word_chars": (sum(len(w) for w in words) / len(words)) if words else 0.0,
        "type_token_ratio": (len(set(words)) / len(words)) if words else 0.0,
        "bangla_ratio": (bn / (bn + la)) if (bn + la) else 0.0,
        "bn_digits": bd,
        "ascii_digits": ad,
        # of all digits present, what share are written in Bengali numerals
        "bn_digit_share": (bd / (bd + ad)) if (bd + ad) else None,
        "double_newline": t.count("\n\n"),
        "single_newline": t.count("\n"),
    }
    for k, ch in SUSPECT.items():
        d["ch_" + k] = t.count(ch)
    for k, rx in MD_PATTERNS.items():
        d[k] = len(rx.findall(t))
    return d


def scan(path, want_label, limit, label_col="Label"):
    out = []
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            if len(out) >= limit:
                break
            lab = (row.get(label_col) or "").strip()
            if want_label is not None and lab != want_label:
                continue
            c = (row.get("Content") or "").strip()
            if len(c) >= 200:
                out.append(profile(c))
    return out


def agg(rows):
    if not rows:
        return {}
    keys = rows[0].keys()
    o = {"n": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows if r[k] is not None]
        if not vals:
            continue
        vals.sort()
        o[k] = {
            "mean": round(sum(vals) / len(vals), 4),
            "median": round(vals[len(vals) // 2], 4),
            # share of ARTICLES containing the feature at all — the number that
            # matters for a shortcut feature, not the raw count
            "pct_present": round(100 * sum(1 for v in vals if v) / len(vals), 2),
        }
    return o


SHOW = ["chars", "words", "paras", "sents", "mean_para_chars", "mean_sent_words",
        "mean_word_chars", "type_token_ratio", "bangla_ratio", "bn_digit_share",
        "double_newline", "single_newline",
        "ch_em_dash", "ch_en_dash", "ch_nb_hyphen", "ch_hyphen", "ch_ldquo",
        "ch_rdquo", "ch_straight_dquote", "ch_ellipsis_char", "ch_bullet",
        "ch_nbsp", "ch_zwnj", "ch_danda",
        "md_bold", "md_heading", "md_bullet", "md_numlist", "label_colon"]


def main():
    # argv is read here, not at import time: generate_aifake.py imports profile()
    # and its own CLI flags would otherwise be parsed as the limit
    LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LIMIT
    print("scanning label values in the real corpus ...")
    labels = Counter()
    with open(REAL_CSV, encoding="utf-8", errors="replace", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            labels[(row.get("Label") or "").strip()] += 1
            if i > 80000:
                break
    print("  Label counts:", dict(labels))
    real_label = max(labels, key=lambda k: labels[k]) if labels else None

    print(f"profiling REAL (Label={real_label!r}, limit {LIMIT}) ...")
    real = scan(REAL_CSV, real_label, LIMIT)
    print(f"  n={len(real)}")
    print(f"profiling HUMAN-FAKE (limit {LIMIT}) ...")
    fake = scan(FAKE_CSV, None, LIMIT)
    print(f"  n={len(fake)}")

    res = {"real_label_used": real_label, "real": agg(real), "human_fake": agg(fake)}
    with open(os.path.join(HERE, "style_baseline.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    print("\n%-22s %14s %14s" % ("feature", "REAL", "HUMAN-FAKE"))
    print("-" * 54)
    for k in SHOW:
        a, b = res["real"].get(k), res["human_fake"].get(k)
        if not a:
            continue
        print("%-22s %7.3f/%5.1f%% %7.3f/%5.1f%%" % (
            k, a["mean"], a["pct_present"], (b or {}).get("mean", 0), (b or {}).get("pct_present", 0)))
    print("\n(shown as mean / %% of articles containing it)")
    print("wrote style_baseline.json")


# guarded: generate_aifake.py imports profile() from here, and an unguarded body
# would re-scan 12,000 articles out of a 304 MB CSV on every import
if __name__ == "__main__":
    main()
