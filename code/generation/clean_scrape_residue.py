#!/usr/bin/env python3
"""
SCRAPE-RESIDUE CLEANER  —  remove HTML/CMS/boilerplate leftovers from the corpus.

WHY THIS EXISTS
  A Unicode-block audit reported 15.48% of human-fake articles as containing
  Latin script vs 4.55% of real articles, which looked like a class difference in
  natural code-mixing. Inspecting the actual tokens showed otherwise: the most
  frequent "English" in the fake pool is WordPress markup and share-widget text --

      wp 431 · content 227 · uploads 226 · img 205 · src 205 · alt 205
      decoding 205 · async 205 · width 212 · class 208 · jpg 213
      https 253 · www 255 · sharetweet 118 · jachai 245

  `jachai` is jachai.org, a Bangladeshi fact-checking site -- i.e. the SOURCE the
  fake articles were scraped from, leaking its own name into the article text.
  It appears in 54 fake articles and 0 real ones.

  That is a perfect label for a detector. BanglaBERT can key on `wp-content` or
  `jachai` and never learn anything about writing style, which defeats the
  purpose of the whole experiment.

WHAT IT REMOVES
  HTML tags, orphaned tag attributes and CSS fragments, URLs, image filenames,
  CMS path fragments, social share-button text, source-site boilerplate, and
  zero-width/BOM characters.

WHAT IT DELIBERATELY KEEPS
  Genuine code-mixing -- brand names, acronyms and loanwords (WhatsApp, BNP, ICC,
  IPL, COVID). Those occur in BOTH classes and are a real property of Bangladeshi
  journalism. Removing them would be over-cleaning.

CRITICAL: apply to BOTH pools. Cleaning only the fake pool would replace one
class artefact with another.

Usage
  python clean_scrape_residue.py --measure-only
  python clean_scrape_residue.py --out data/human_fake_clean_8057_nohtml.csv
"""
import argparse, csv, os, re, sys, io

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

csv.field_size_limit(2**31 - 1)
HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# the patterns, ordered: tags first, then the fragments a broken tag leaves
# --------------------------------------------------------------------------
PATTERNS = [
    ("html_comment",  re.compile(r"<!--.*?-->", re.S)),
    ("html_tag",      re.compile(r"<[^<>]{0,500}?>", re.S)),
    # a truncated tag leaves its attributes behind as bare text, e.g.
    #   inline-block; width: 0px; overflow: hidden;" class="mce_SELRES_start">
    ("css_run",       re.compile(r"(?:[a-zA-Z-]+\s*:\s*[^;{}\n]{0,40};\s*){2,}")),
    ("attr_pair",     re.compile(r'\b[a-zA-Z-]{2,15}\s*=\s*"[^"]{0,300}"')),
    ("attr_bare",     re.compile(r'\b(?:src|alt|width|height|class|id|style|decoding|loading|srcset|sizes|title)\s*=\s*\S{0,200}')),
    ("orphan_close",  re.compile(r'"?\s*/?>|</\s*[a-zA-Z]{1,12}\s*>')),
    ("url",           re.compile(r"https?://\S+|www\.[^\s,;]+")),
    ("cms_path",      re.compile(r"\b(?:wp-content|wp-image|wp-includes|wp-admin)[\w/\-.]*", re.I)),
    ("image_file",    re.compile(r"\S{0,80}\.(?:jpe?g|png|gif|webp|svg|bmp)\b", re.I)),
    ("share_widget",  re.compile(r"\b(?:sharetweet|share\s*tweet|tweetshare|facebooktwitter|whatsapptelegram)\b", re.I)),
    ("source_brand",  re.compile(r"\bjachai(?:\.org)?\b", re.I)),
    # Google AdSense snippet left in the scraped body:
    #   (adsbygoogle = window.adsbygoogle || []).push({});
    ("adsense_js",    re.compile(r"\(?\s*adsbygoogle[^)]{0,120}\)?\s*(?:\.push\s*\(\s*\{\s*\}\s*\))?\s*;?", re.I)),
    ("js_window",     re.compile(r"\bwindow\.[A-Za-z_$][\w$]*\b")),
    # "follow us" footer appended by the source CMS. Anchored on its fixed Bangla
    # wording, so genuine articles ABOUT Facebook/Instagram are left alone --
    # only the boilerplate block and the English tag list trailing it are cut.
    ("follow_footer", re.compile(r"\(?\s*(?:আগে সব খবর[^।\n]{0,120}।?\s*)?ফলো করুন আমাদের.{0,250}?পেজ\s*\)?")),
    # scraped tag list: 2+ Title-Case English words at the very end of the body
    ("trailing_tags", re.compile(r"(?:\s+[A-Z][a-z]{2,15}){2,8}\s*$")),
    ("entity",        re.compile(r"&(?:nbsp|amp|lt|gt|quot|#\d{1,5}|zwnj|zwj);")),
    ("zero_width",    re.compile(r"[﻿​-‏‪-‮⁠]")),
]
_WS = re.compile(r"[ \t ]{2,}")
_NL = re.compile(r"\s*\n\s*")
_ORPHAN_PUNCT = re.compile(r'(?:^|\s)[;:"\'>/]+(?=\s|$)')


def clean(text):
    """Return (clean_text, {pattern_name: hits})."""
    t = text or ""
    hits = {}
    for name, rx in PATTERNS:
        t, n = rx.subn(" ", t)
        if n:
            hits[name] = n
    t = _ORPHAN_PUNCT.sub(" ", t)
    t = _NL.sub("\n", t)
    t = _WS.sub(" ", t)
    return t.strip(), hits


# --------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------
LAT = re.compile(r"[A-Za-z]")
BN = re.compile(r"[ঀ-৿]")
RESIDUE = re.compile(
    r"wp-content|wp-image|<img|<span|<div|src=|alt=|decoding=|width=|height=|"
    r"class=|https?://|www\.|\.jpg|\.png|sharetweet|jachai|attachment-", re.I)


def english_share(t):
    l, b = len(LAT.findall(t)), len(BN.findall(t))
    return l / (l + b) if (l + b) else 0.0


def measure(texts, label):
    n = len(texts)
    any_eng = sum(1 for t in texts if LAT.search(t))
    heavy = sum(1 for t in texts if english_share(t) > 0.02)
    resid = sum(1 for t in texts if RESIDUE.search(t))
    return dict(label=label, n=n, any_eng=any_eng, any_pct=100 * any_eng / n,
                heavy=heavy, heavy_pct=100 * heavy / n,
                resid=resid, resid_pct=100 * resid / n)


def show(before, after):
    print(f"\n{before['label']}  (n={before['n']:,})")
    print(f"  {'metric':28s} {'before':>12s} {'after':>12s}")
    for key, pct, name in [("any_eng", "any_pct", "contains any English"),
                           ("heavy", "heavy_pct", ">2% English chars"),
                           ("resid", "resid_pct", "scrape residue present")]:
        print(f"  {name:28s} {before[key]:6,} ({before[pct]:5.2f}%) "
              f"{after[key]:6,} ({after[pct]:5.2f}%)")


def load_col(path, content_col, index_col=None, drop=None, label_col=None,
             label_val=None, min_len=100):
    out = []
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            if label_col and (r.get(label_col) or "").strip() != label_val:
                continue
            if drop is not None and index_col is not None:
                if str(r.get(index_col)) in drop:
                    continue
            c = r.get(content_col) or ""
            if len(c) >= min_len:
                out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake-csv", default=os.path.join(HERE, "data", "human_fake_clean_8057.csv"))
    ap.add_argument("--real-csv", default=os.path.join(HERE, "..", "All60Kdataset.csv"))
    ap.add_argument("--drop-real", default=os.path.join(HERE, "..", "leakage_audit", "leakage_drop_real_idx.json"))
    ap.add_argument("--out", default=None, help="write the cleaned fake CSV here")
    ap.add_argument("--measure-only", action="store_true")
    a = ap.parse_args()

    import json
    drop = set()
    if os.path.exists(a.drop_real):
        drop = set(map(str, json.load(open(a.drop_real, encoding="utf-8"))))

    # min_len=0: the OUTPUT must carry every row. The 13 sub-100-char articles
    # were deliberately retained in the pool, so silently dropping them here
    # would quietly shrink the dataset.
    fake = load_col(a.fake_csv, "Content", min_len=0)
    print(f"human-fake rows: {len(fake):,}")
    ftxt = [r["Content"] for r in fake]
    fclean, fhits = [], {}
    for t in ftxt:
        c, h = clean(t)
        fclean.append(c)
        for k, v in h.items():
            fhits[k] = fhits.get(k, 0) + v

    b, af = measure(ftxt, "HUMAN-FAKE"), measure(fclean, "HUMAN-FAKE")
    show(b, af)

    if os.path.exists(a.real_csv):
        real = load_col(a.real_csv, "Content", index_col="", drop=drop,
                        label_col="Label", label_val="1")
        rtxt = [r["Content"] for r in real]
        rclean = [clean(t)[0] for t in rtxt]
        show(measure(rtxt, "REAL (retained)"), measure(rclean, "REAL (retained)"))

    print("\npattern hit counts (human-fake):")
    for k, v in sorted(fhits.items(), key=lambda kv: -kv[1]):
        print(f"  {k:16s} {v:7,}")

    removed = sum(len(a_) - len(b_) for a_, b_ in zip(ftxt, fclean))
    changed = sum(1 for a_, b_ in zip(ftxt, fclean) if a_ != b_)
    print(f"\nrows changed: {changed:,} / {len(ftxt):,}   chars removed: {removed:,}")

    if a.out and not a.measure_only:
        cols = list(fake[0].keys())
        with open(a.out, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r, c in zip(fake, fclean):
                r = dict(r)
                r["Content"] = c
                w.writerow(r)
        print(f"wrote {a.out}  ({len(fake):,} rows)")


if __name__ == "__main__":
    main()
