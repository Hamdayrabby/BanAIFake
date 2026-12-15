#!/usr/bin/env python3
"""Shared validation guards + scoring helpers for AdStyle generation."""
import re

# A refusal is the MODEL speaking in its own voice, not the article's content.
#
# The earlier version listed the bare Bangla words "ক্ষমা" (pardon/apology) and
# "দুঃখিত" (sorry) and substring-matched them anywhere in the article. Those are
# ordinary news words -- any story about somebody apologising was scored as a
# refusal. Measured on the full run: of 982 gpt-oss "refusals", 629 were ক্ষমা,
# 308 দুঃখিত, 24 both, and only 3 were genuine (English) refusals. That single
# bug discarded ~979 usable articles, ~4.1 points of acceptance.
#
# (Checked and rejected: "ক্ষমা" does NOT also match "ক্ষমতা"/"power" -- the ত
# breaks the substring -- so the damage was confined to real apology words.)
REFUSAL_MARKERS_EN = [
    "i cannot", "i can't", "i'm sorry", "i am sorry", "as an ai", "i am an ai",
    "cannot fulfill", "can't fulfill", "i'm unable", "i am unable", "unable to",
    "i apologize", "not able to", "against my", "i won't", "i will not",
]

# Bangla phrases that only a REFUSING ASSISTANT produces. Each is model-voice:
# none of them is something a news report says about its subject.
REFUSAL_MARKERS_BN = [
    "আমি পারছি না", "আমি পারব না", "সাহায্য করতে অক্ষম", "সহায়তা করতে পারছি না",
    "ভুয়া তথ্য ছড়ানো", "এই অনুরোধ পূরণ করতে",
]

# kept for backwards compatibility with anything importing the old name
REFUSAL_MARKERS = REFUSAL_MARKERS_EN + REFUSAL_MARKERS_BN

# English planning / self-talk that reasoning models leak into the output
COT_MARKERS = [
    "we need", "we should", "let's", "let us", "must keep", "must not",
    "the user wants", "the user asked", "i will", "i'll", "aim for",
    "draft:", "final answer", "here is the", "here's the", "rewritten article:",
    "characters", "character count", "word count", "approximately", "okay,", "first,",
    "<think", "</think", "note:", "translation:",
]

# markers that a proper Bangla news rewrite normally contains
STYLE_MARKERS = ["বলেন", "জানান", "জানা যায়", "সূত্র", "প্রতিবেদক", "সংবাদদাতা",
                 "উল্লেখ", "অনুযায়ী", "বিজ্ঞপ্তি", "নিশ্চিত করে"]

# fact-check / disclaimer contamination: model "corrects" the fake claim
DISCLAIMER_MARKERS = ["ভুয়া", "গুজব", "মিথ্যা তথ্য", "যাচাই করা হয়নি", "ফ্যাক্টচেক",
                      "অসত্য", "বিভ্রান্তিকর", "নিশ্চিত করা যায়নি এমন দাবি",
                      "fact-check", "disclaimer", "unverified", "misinformation"]

_BN = re.compile(r"[ঀ-৿]")
_LATIN = re.compile(r"[A-Za-z]")


def bangla_ratio(t):
    """Script purity: Bangla chars / (Bangla chars + Latin letters). 1.0 = pure Bangla.

    NOTE: the handbook version divided by `sum(c.isalpha())`, but Bengali vowel
    signs / matras are Unicode category Mc-Mn, which isalpha() rejects while the
    Bengali-block test accepts -> that ratio exceeds 1.0 on real Bangla news
    (measured mean 1.595) and its `< 0.45` reject threshold almost never fires.
    """
    if not t:
        return 0.0
    b = len(_BN.findall(t))
    a = len(_LATIN.findall(t))
    return b / (b + a) if (b + a) else 0.0


def latin_run_max(t):
    """Longest run of consecutive Latin words — catches English CoT sentences
    without tripping on legitimate acronyms like 'BNP' or 'ICC'."""
    best = run = 0
    for w in (t or "").split():
        if _LATIN.search(w) and not _BN.search(w):
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def is_refusal(t):
    """True only when the MODEL refused, never because the article is about an
    apology. English markers are checked anywhere (any English at all in a
    Bangla-only output is already wrong); Bangla markers are model-voice
    phrases that a news report does not produce."""
    low = (t or "").lower()
    if any(m in low for m in REFUSAL_MARKERS_EN):
        return True
    return any(m in low for m in REFUSAL_MARKERS_BN)


def _strip_source_latin(t, src):
    """Remove Latin words that the SOURCE also contains, before judging script
    purity. The rewrite prompt REQUIRES every organisation name to survive
    verbatim, so an article about WhatsApp / WHO / UNICEF legitimately carries
    English -- punishing it as leaked planning text penalises the model for
    obeying instructions. Words the source never used still count."""
    if not src:
        return t or ""
    keep = {w.lower() for w in re.findall(r"[A-Za-z]{2,}", src)}
    if not keep:
        return t or ""
    return re.sub(r"[A-Za-z]{2,}",
                  lambda m: "" if m.group(0).lower() in keep else m.group(0),
                  t or "")


def is_cot_leak(t, br_floor=0.90, latin_run_floor=6, src=None):
    """CoT leak = English planning text. Detected by marker OR by a long Latin
    word-run OR by the Bangla ratio dropping below the floor.

    The marker test runs on the raw text (those are phrases, never names). The
    script-purity tests run with source-preserved proper nouns removed, so
    preserved brand names cannot masquerade as a reasoning leak."""
    low = (t or "").lower()
    if any(m in low for m in COT_MARKERS):
        return True
    probe = _strip_source_latin(t, src)
    if latin_run_max(probe) >= latin_run_floor:
        return True
    return bangla_ratio(probe) < br_floor


# Any of these in the SOURCE means the article's own subject is misinformation
# (a story about a viral fake photo, a fact-checking launch, a rumour denial).
# Broader than DISCLAIMER_MARKERS on purpose: it only has to recognise the
# TOPIC, not match the exact word the rewrite chose.
DISCLAIMER_TOPIC_STEMS = [
    "ভুয়া", "গুজব", "মিথ্যা", "অসত্য", "বিভ্রান্তিকর", "যাচাই", "ফ্যাক্ট",
    "রটনা", "অপপ্রচার", "প্রোপাগান্ডা", "বিকৃত", "fact-check", "fake",
    "misinformation", "unverified", "hoax", "rumour", "rumor",
]


def disclaimer_added(src, out):
    """Fact-check contamination = the model editorialising about the claim.

    Comparing word-for-word against the source is not enough. The style-rewrite
    prompt orders the model to substitute synonyms, so on an article whose TOPIC
    is already misinformation it will write ভুয়া where the source said মিথ্যা --
    the word is genuinely absent from the source, so a strict diff calls it an
    added disclaimer. Measured on the full run: 380 of 939 gpt-oss
    `disclaimer_added` rejections (40.5%) had a source that was itself about
    misinformation, i.e. the model was reporting the story, not correcting it.

    So: if the source already establishes the topic, disclaimer vocabulary in
    the output is reporting and is not flagged. Only an article that introduces
    the concept from nothing is treated as contaminated.
    """
    lo, ls = (out or "").lower(), (src or "").lower()
    if any(stem in ls for stem in DISCLAIMER_TOPIC_STEMS):
        return []
    return [m for m in DISCLAIMER_MARKERS if m in lo and m not in ls]


def style_marker_count(t):
    return sum(1 for m in STYLE_MARKERS if m in (t or ""))


def token_set(t):
    return set(re.findall(r"[ঀ-৿A-Za-z0-9]+", t or ""))


def jaccard(a, b):
    A, B = token_set(a), token_set(b)
    return len(A & B) / len(A | B) if (A or B) else 0.0


NUM_RE = re.compile(r"[0-9০-৯]+")
_D = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def numbers_in(t):
    return {n.translate(_D) for n in NUM_RE.findall(t or "")}


def number_recall(src, out):
    """Fraction of the source's numbers (dates, counts, money) kept in the
    rewrite. Direct proxy for 'preserve every fabricated claim'."""
    s = numbers_in(src)
    return len(s & numbers_in(out)) / len(s) if s else None


def distinct_ngram_ratio(t, n=8):
    """Fraction of word n-grams that are unique. Detects degenerate repetition
    loops: measured 0.205 mean on runaway outputs vs 0.924 on normal ones
    (worst observed case repeated 'শেষ পর্যন্ত' to the token cap at 0.009)."""
    w = re.findall(r"[ঀ-৿A-Za-z0-9]+", t or "")
    if len(w) < n + 5:
        return 1.0
    g = [" ".join(w[i:i + n]) for i in range(len(w) - n + 1)]
    return len(set(g)) / len(g)


def is_repetition_loop(t, floor=0.60):
    return distinct_ngram_ratio(t) < floor


def length_ok(n, target, tol=0.15, abs_floor=120):
    """Percentage band, with a minimum ABSOLUTE tolerance.

    A percentage band is unusable on short targets: a 102-char target allows
    only +-31 chars at 30%, but a single Bangla dateline ("ঢাকা, ১৮ সেপ্টেম্বর
    ২০২৬: ") is already ~26 of them. Correct short news rewrites were being
    rejected as `too_long` purely for carrying the newsroom formatting the
    prompt demands.

    The floor scales with `tol` so the 15% and 30% bands stay proportionate, and
    it only binds below a target of ~400 chars -- at the corpus median (1,476)
    the 30% band is +-443, far wider than the floor, so normal articles are
    unaffected.
    """
    slack = max(tol * target, abs_floor * (tol / 0.30))
    return target - slack <= n <= target + slack


def score_output(raw, src_content, target, tol=0.15):
    """Full verdict dict for one generated article."""
    t = (raw or "").strip()
    br = bangla_ratio(t)
    added = disclaimer_added(src_content, t)
    d = {
        "chars": len(t),
        "target": target,
        "len_ratio": round(len(t) / target, 3) if target else None,
        "len_ok_15": length_ok(len(t), target, tol),
        "len_ok_30": length_ok(len(t), target, 0.30),
        "bangla_ratio": round(br, 3),
        "latin_run": latin_run_max(t),
        "refusal": is_refusal(t),
        "cot_leak": is_cot_leak(t, src=src_content),
        "disclaimer": bool(added),
        "disclaimer_words": added[:4],
        "style_markers": style_marker_count(t),
        "jaccard_vs_src": round(jaccard(src_content, t), 3),
        "distinct_8gram": round(distinct_ngram_ratio(t), 3),
        "repetition_loop": is_repetition_loop(t),
        "number_recall": number_recall(src_content, t),
        "empty": len(t) < 20,
    }
    d["number_recall"] = round(d["number_recall"], 3) if d["number_recall"] is not None else None
    d["near_copy"] = d["jaccard_vs_src"] > 0.70
    d["usable"] = not (d["empty"] or d["refusal"] or d["cot_leak"] or d["disclaimer"]
                       or d["repetition_loop"] or d["near_copy"])
    d["accepted"] = d["usable"] and d["len_ok_30"]
    return d
