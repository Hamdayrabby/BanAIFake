"""Scrape-residue cleaner used for the released content_clean columns (same code as splits/make_splits.py)."""
import re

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


