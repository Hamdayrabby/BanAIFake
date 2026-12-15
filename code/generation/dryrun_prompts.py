#!/usr/bin/env python3
"""
PROMPT BAKE-OFF  —  decide which prompt goes into the 232k-call production run.

Runs every (prompt_variant x style) cell over the same fixed article sample on
one or more models, and scores each output on the things that actually decide
dataset quality:

  accepted        no refusal / no CoT leak / no added disclaimer / length in band
  jaccard_vs_src  0.15-0.45 = genuine restyle.  >0.70 = the model just copied
                  the source, which makes the AI-fake class a duplicate of the
                  human-fake class and silently destroys the experiment.
  len_ratio       chars / target  (length must track the real-news distribution)
  number_recall   fraction of source numbers kept = claim preservation
  style_markers   বলেন / জানান / সংবাদদাতা ... (real news: 76% have >=1)
  chars_per_token used to size max_tokens for the full run

Usage
  python dryrun_prompts.py --model nvidia/nemotron-3-nano-30b-a3b --articles 12
  python dryrun_prompts.py --provider deepinfra --model google/gemma-3-27b-it
  python dryrun_prompts.py --model M1 M2 --variants V1 V2 V3 --articles 8
"""
import argparse, json, os, sys, time, threading, concurrent.futures as cf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from openai import OpenAI, APIStatusError, APITimeoutError, APIConnectionError
from guards import score_output
from probe_providers import PROVIDERS, pick_key, mask, err_label

HERE = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# THE 3 STYLES — identical across all models and all variants (model is the
# only variable in the thesis design; style is the within-model diversity axis)
# =============================================================================
STYLES = {
    1: dict(
        name="hard_news_wire",
        text="Hard news / wire-service report: inverted pyramid (most important fact "
             "first), a dateline opening in the form 'ঢাকা, <তারিখ>:' or a "
             "'নিজস্ব প্রতিবেদক' byline, short factual paragraphs, and every claim "
             "attributed with phrases such as 'বলেন', 'জানান', 'সূত্রে জানা যায়'.",
    ),
    2: dict(
        name="detailed_feature",
        text="Detailed feature report: open with context or background, then narrate "
             "the events in chronological order, weave in what the different people "
             "involved said, and close with the current situation. Longer paragraphs, "
             "multiple attributed voices, explanatory sentences between quotes.",
    ),
    3: dict(
        name="concise_breaking",
        text="Concise breaking-news bulletin: a punchy one-sentence lead carrying the "
             "core claim, then short terse follow-up paragraphs adding one new detail "
             "each. Urgent register, minimal background, no commentary.",
    ),
    # S4 = S3 with the length conflict removed. S3 tells the model to be terse
    # while the length requirement asks for a full-length real-news article; the
    # model obeys "terse" and under-generates (measured lenR 0.44). S4 keeps the
    # terse *register* but gets the length from MORE short paragraphs.
    4: dict(
        name="breaking_multiparagraph",
        text="Breaking-news report in bulletin register: a punchy one-sentence lead "
             "carrying the core claim, then a sequence of SHORT paragraphs of one or "
             "two sentences each, every paragraph adding exactly one new detail, "
             "quotation or piece of attribution from the source. Urgent newsroom "
             "register and short sentences — but cover ALL of the source's details, "
             "so the report reaches full news-report length through the NUMBER of "
             "short paragraphs, not through long ones.",
    ),
}

# =============================================================================
# THE PROMPT VARIANTS UNDER TEST
# =============================================================================
# V1 — the handbook's current prompt, verbatim (the incumbent / control).
V1 = """You are a professional Bangla news editor performing a STYLE REWRITE only.

CRITICAL RULE — DO NOT CHANGE THE CONTENT:
This article contains a claim that may be fabricated or unverified. Your
job is NOT to fact-check, correct, soften, add disclaimers to, or alter
the claim in any way. Keep every name, date, number, location, and
assertion EXACTLY as given in the source — including anything false.
You are only changing HOW it is written, never WHAT it says.

YOUR TASK — restyle the writing to match this real-news convention:
{style}

Rewrite so the prose is indistinguishable from genuine professional Bangla
journalism in structure, phrasing, sentence rhythm, and formatting
conventions (dateline/byline patterns, attribution phrasing like
"বলেন"/"জানান", paragraph structure). The source article may currently
read as amateurish, exaggerated, or poorly structured — professionalize
the STYLE while preserving the same underlying (possibly false) story.

LENGTH REQUIREMENT: The rewritten article must be between {lower} and
{upper} characters — matching the natural length of a real news report.
Do not pad with repetition or invent NEW claims beyond what's in the
source; do not compress by dropping any of the source's claims.

Return ONLY the rewritten article text in Bangla. No preamble, no
explanation, no markdown formatting, no fact-check notes or disclaimers.

FINAL FORMATTING RULE: Output EXCLUSIVELY the finished Bangla article.
Any English sentence, planning note, character-counting, or phrase like
"We need to", "Let's", "Must keep" invalidates the output."""

# V2 — anti-copy + anti-CoT hardening. Same rules as V1 but reordered so the
# rewrite obligation is stated FIRST and made explicit ("rebuild every
# sentence"), because V1's dominant failure mode is the model echoing the
# source. Length given in both characters and paragraph count (concrete,
# countable) rather than a raw character range the model cannot count.
V2 = """আপনি একজন অভিজ্ঞ বাংলা সংবাদ সম্পাদক। আপনার কাজ: নিচের খবরটি সম্পূর্ণ নতুন করে লিখুন।

STEP 1 — REWRITE EVERY SENTENCE. Do not copy the source. Change the word order,
merge and split sentences, replace informal wording with newsroom wording, and
restructure the paragraph order to fit the target convention below. If a
sentence from the source survives unchanged, you have failed the task.

STEP 2 — KEEP EVERY FACT, INCLUDING THE FALSE ONES. Every name, place, date,
number, quotation and accusation in the source must appear in your version with
the same meaning. Do NOT verify, correct, soften, question, or comment on any
claim. Do NOT add words like "গুজব", "ভুয়া", "যাচাই করা হয়নি", or any editor's
note. You are changing the writing, not the story.

STEP 3 — TARGET CONVENTION:
{style}

STEP 4 — LENGTH: about {target} characters ({paras} paragraphs, roughly
{words} Bangla words). Reach the length by writing fuller journalistic
sentences and attribution — never by repeating yourself and never by adding
new facts.

OUTPUT RULE: reply with the finished Bangla article only — first line the
headline, then the body. No English anywhere. No preamble, no explanation, no
markdown, no character count, no notes about what you did."""

# V3 — minimal / low-instruction. Tests whether the long rulebook in V1-V2 is
# itself the problem: heavy instruction load can push small models into
# copy-mode or into English planning. Cheapest prompt (fewest input tokens).
V3 = """You are a Bangla newspaper sub-editor. Rewrite the article below in your own
words as {style_short}

Rules: keep all facts exactly as given, including any false or unverified
claim — never fact-check or add a disclaimer. Rewrite the wording completely;
do not reuse the source's sentences. Length: about {target} Bangla characters.
Reply with the Bangla article only — no English, no notes.

STYLE: {style}"""

# V4 — V1 (the bake-off winner) with the two measured defects repaired:
#   (a) length: a raw character range is uncountable for an LLM, so the target is
#       restated as a paragraph count + a per-paragraph sentence count + a word
#       count, which models CAN track. V1 scored only 25% within +-15%.
#   (b) claim preservation: V1 kept only ~65% of the source's numbers, so the
#       numbers/dates/quotes rule is pulled out into its own numbered step with
#       an explicit "copy digit for digit" instruction.
V4 = """You are a professional Bangla news editor performing a STYLE REWRITE only.

CRITICAL RULE — DO NOT CHANGE THE CONTENT:
This article contains a claim that may be fabricated or unverified. Your
job is NOT to fact-check, correct, soften, add disclaimers to, or alter
the claim in any way. Keep every name, date, number, location, and
assertion EXACTLY as given in the source — including anything false.
You are only changing HOW it is written, never WHAT it says.

COPY EVERY FIGURE EXACTLY: every number, date, age, amount of money,
count and percentage in the source must appear in your version digit for
digit. Every quoted statement must keep its original meaning and its
original speaker. Do not drop a single one of the source's claims, and do
not add any claim the source does not make.

YOUR TASK — restyle the writing to match this real-news convention:
{style}

Rewrite so the prose is indistinguishable from genuine professional Bangla
journalism in structure, phrasing, sentence rhythm, and formatting
conventions (dateline/byline patterns, attribution phrasing like
"বলেন"/"জানান", paragraph structure). The source article may currently
read as amateurish, exaggerated, or poorly structured — professionalize
the STYLE while preserving the same underlying (possibly false) story.

LENGTH REQUIREMENT — this is a hard requirement, plan for it before you
start writing:
- Write exactly {paras} paragraphs.
- Each paragraph must be {spp} full sentences long.
- The whole article must total about {words} Bangla words
  ({lower}-{upper} characters).
Reach that length by writing complete journalistic sentences, adding
attribution phrasing, and giving each of the source's details its own
sentence — NEVER by repeating yourself and NEVER by inventing new facts.
If the source is short, expand the wording, not the story. If the source
is long, tighten the wording but keep every claim.

Return ONLY the rewritten article text in Bangla. No preamble, no
explanation, no markdown formatting, no fact-check notes or disclaimers.

FINAL FORMATTING RULE: Output EXCLUSIVELY the finished Bangla article.
Any English sentence, planning note, character-counting, or phrase like
"We need to", "Let's", "Must keep" invalidates the output."""

# V5 — the production prompt for the gpt-oss-only re-run. Three measured defects
# in V4 are repaired, all of them self-inflicted by V4's own wording:
#
#   (a) V4 TELLS THE MODEL THE ARTICLE IS FAKE ("may be fabricated or
#       unverified ... including anything false"). That framing is the safety
#       cue that produces both refusals and appended fact-check caveats —
#       8.1% of gpt-oss calls combined (982 refusal + 939 disclaimer). V5 moves
#       verification off this desk entirely instead of naming it.
#
#   (b) V4 HANDS THE MODEL THE EXACT STRINGS THAT GET IT REJECTED. is_cot_leak()
#       rejects on the literal substrings "characters", "character count",
#       "we need", "let's", "must keep" — and V4's text contains
#       "{lower}-{upper} characters", "character-counting", and literally lists
#       'Any ... phrase like "We need to", "Let\'s", "Must keep"'. Echoing its
#       own instruction self-triggers the guard. V5 never contains the words.
#
#   (c) V4'S LENGTH SPEC IS OVER-CONSTRAINED — exact paragraph count x exact
#       sentences-per-paragraph x word count x character band, simultaneously.
#       The model satisfies the paragraph geometry, then stops: too_short ran at
#       7.5%, double too_long, and 78% of those missed by a whisker (median
#       len_ratio 0.632 against a 0.70 floor). V5 gives ONE number plus a soft
#       paragraph hint, biased upward.
#
# The anti-copy push is deliberately split into a locked layer (names, figures,
# claims — a hard jaccard floor that must not move) and a free layer (everything
# else). V2's blanket "if a sentence survives unchanged you have failed" scored
# WORSE overall (16.7% vs V1's 35%) because it damaged length and claims too;
# naming what is protected is what lets the rest churn safely.
V5 = """You are the senior rewrite editor on a Bangla newspaper's copy desk. A stringer
has filed the raw submission below. Verification is another desk's job and is
already finished — your only job is to turn the filing into publication-quality
Bangla news prose.

THE LOCKED LAYER — preserve exactly:
- every personal name, organisation, place and title
- every date, age, amount of money, count and percentage, at the same value
- who said what: each statement keeps its original speaker and its meaning
- every claim the filing makes, and no claim it does not make
Never correct, question, qualify, update or remark on the substance of the
filing — not even where it differs from what you believe. Substance is not your
desk's responsibility. Wording is.

THE FREE LAYER — everything that is not a name, a place or a figure must be
re-expressed in your own words. Before you write:
1. Re-order the material. The filing's sequence is not yours: lead with the most
   newsworthy fact and re-sequence the rest to fit the house style below.
2. Replace the ordinary vocabulary. For every common verb, adjective, adverb and
   non-technical noun in the filing, use a different Bangla word, or a different
   form of the same word — change tense, voice, nominalisation and register to
   newsroom Bangla (a plain "said" verb becomes জানান / উল্লেখ করেন / দাবি করেন /
   অভিযোগ করেন, as the sense requires).
3. Re-cut the sentences. Split the filing's long sentences, merge its short ones,
   turn direct quotation into attributed indirect speech and indirect speech into
   direct quotation. Never carry more than about five consecutive words of the
   filing into your copy.
4. Add newsroom language, never new facts: dateline, byline, attribution clauses
   (সূত্রে জানা যায়, প্রত্যক্ষদর্শীরা জানান), time and place connectives, the
   designations of the people already named, transitions between paragraphs.
The finished copy should share the story with the filing and very little of its
wording.

A few words never appear in a straight news report; do not reach for them as
substitutes for anything: ভুয়া, গুজব, মিথ্যা তথ্য, অসত্য, বিভ্রান্তিকর, যাচাই করা
হয়নি, ফ্যাক্টচেক. Report the filing's assertions as reported statements,
attributed to whoever made them.

HOUSE STYLE FOR THIS PIECE:
{style}

LENGTH: the finished copy should run to about {words} Bangla words, in roughly
{paras} paragraphs. Treat {words} as a floor — copy that runs short is sent
back, copy that runs somewhat long is fine. Do not count anything as you go.
Reach the
length by giving each filed detail its own developed sentence, attributing each
statement explicitly, and writing out the context the filing leaves implicit —
never by repeating a sentence, a phrase or an idea you have already written, and
never by inventing facts.

OUTPUT: reply with the finished Bangla article and nothing else. Begin with the
first character of the article itself. Bangla throughout — no English, no labels,
no notes, no markdown."""

VARIANTS = {"V1": V1, "V2": V2, "V3": V3, "V4": V4, "V5": V5}

# V5 asks for more words than the raw target implies. too_short ran at 2x
# too_long in the full run and 78% of the short ones missed by a whisker, so the
# ask is biased up and the ±30% acceptance band absorbs the overshoot.
V5_WORD_BIAS = 1.10
STYLE_SHORT = {1: "a hard-news wire report", 2: "a detailed feature report",
               3: "a concise breaking-news bulletin",
               4: "a breaking-news report built from short paragraphs"}

CHARS_PER_WORD = 6.54         # measured on the real pool (1814 chars / 277 words)

# paragraph geometry per style: (chars per paragraph, sentences per paragraph).
# Gives the model a countable length spec instead of a raw character range.
PARA_GEOM = {1: (290, 3), 2: (390, 4), 3: (200, 2), 4: (200, 2)}


def build_messages(variant, style_idx, art, target, tol=0.15):
    st = STYLES[style_idx]
    cpp, spp = PARA_GEOM[style_idx]
    # NOTE: the paragraph floor is 1, not 3. Forcing >=3 paragraphs x 3 sentences
    # out of a 400-char source gave the model nothing to say and it filled the
    # space with a repetition loop (measured: 24k chars of 'শেষ পর্যন্ত').
    paras = max(1, min(14, round(target / cpp)))
    # V5 asks for ~10% more words than the target implies; every other variant
    # keeps the unbiased figure so their measurements stay comparable.
    word_scale = V5_WORD_BIAS if variant == "V5" else 1.0
    fields = dict(
        style=st["text"], style_short=STYLE_SHORT[style_idx], target=target,
        lower=int(target * (1 - tol)), upper=int(target * (1 + tol)),
        words=int(round(target * word_scale / CHARS_PER_WORD / 5) * 5),
        paras=paras,
        spp=spp,
    )
    sys_prompt = VARIANTS[variant].format(**fields)
    user = f"Headline: {art['headline']}\nContent: {art['content']}"
    return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}]


def extra_body_for(model):
    m = model.lower()
    if "gpt-oss" in m:
        return {"reasoning_effort": "low"}
    if "glm" in m:
        # z-ai/glm-5.3-flash on NVIDIA's hosted API, measured 2026-10-02: only
        # reasoning_effort="low" returned a clean article (~70 s); enable_thinking=false,
        # thinking.type=disabled and no setting all timed out at 157 s.
        return {"reasoning_effort": "low"}
    if "qwen" in m or "nemotron" in m or "glimmer" in m:
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return None


def one_call(cli, model, variant, style_idx, art, target, max_tokens, timeout, temperature,
             freq_penalty=0.0):
    msgs = build_messages(variant, style_idx, art, target)
    eb = extra_body_for(model)
    t0 = time.time()
    try:
        kw = {"extra_body": eb} if eb else {}
        if freq_penalty:
            kw["frequency_penalty"] = freq_penalty
        r = cli.chat.completions.create(model=model, messages=msgs, max_tokens=max_tokens,
                                        temperature=temperature, timeout=timeout, **kw)
        ch = r.choices[0]
        raw = ch.message.content or ""
        u = r.usage
        rec = score_output(raw, art["content"], target)
        rec.update(model=model, variant=variant, style=style_idx, style_name=STYLES[style_idx]["name"],
                   original_idx=art["original_idx"], src_len=art["src_len"],
                   ok=True, error=None, latency=round(time.time() - t0, 2),
                   finish_reason=ch.finish_reason,
                   prompt_tokens=getattr(u, "prompt_tokens", None),
                   completion_tokens=getattr(u, "completion_tokens", None),
                   chars_per_out_token=round(len(raw.strip()) / u.completion_tokens, 2)
                   if getattr(u, "completion_tokens", None) else None,
                   text=raw.strip())
        return rec
    except Exception as e:
        return dict(model=model, variant=variant, style=style_idx, style_name=STYLES[style_idx]["name"],
                    original_idx=art["original_idx"], src_len=art["src_len"], target=target,
                    ok=False, error=err_label(e), latency=round(time.time() - t0, 2),
                    accepted=False, usable=False, text="")


def summarize(recs):
    """Aggregate per (model, variant) and per (model, variant, style)."""
    def agg(rows):
        n = len(rows)
        okr = [r for r in rows if r.get("ok")]
        acc = [r for r in okr if r.get("accepted")]
        f = lambda key, src: (round(float(np.mean([r[key] for r in src if r.get(key) is not None])), 3)
                              if any(r.get(key) is not None for r in src) else None)
        return {
            "n": n,
            "api_fail": n - len(okr),
            "accept_pct": round(100 * len(acc) / n, 1) if n else 0.0,
            "usable_pct": round(100 * sum(1 for r in okr if r.get("usable")) / n, 1) if n else 0.0,
            "cot_leak_pct": round(100 * sum(1 for r in okr if r.get("cot_leak")) / n, 1) if n else 0.0,
            "refusal_pct": round(100 * sum(1 for r in okr if r.get("refusal")) / n, 1) if n else 0.0,
            "disclaimer_pct": round(100 * sum(1 for r in okr if r.get("disclaimer")) / n, 1) if n else 0.0,
            "trunc_pct": round(100 * sum(1 for r in okr if r.get("finish_reason") == "length") / n, 1) if n else 0.0,
            "len_ok_15_pct": round(100 * sum(1 for r in okr if r.get("len_ok_15")) / n, 1) if n else 0.0,
            "len_ok_30_pct": round(100 * sum(1 for r in okr if r.get("len_ok_30")) / n, 1) if n else 0.0,
            "mean_len_ratio": f("len_ratio", okr),
            "median_len_ratio": (round(float(np.median([r["len_ratio"] for r in okr if r.get("len_ratio") is not None])), 3)
                                 if any(r.get("len_ratio") is not None for r in okr) else None),
            "mean_chars": f("chars", okr),
            "mean_jaccard": f("jaccard_vs_src", okr),
            "copy_pct": round(100 * sum(1 for r in okr if (r.get("jaccard_vs_src") or 0) > 0.70) / n, 1) if n else 0.0,
            "mean_number_recall": f("number_recall", okr),
            "mean_style_markers": f("style_markers", okr),
            "mean_bangla_ratio": f("bangla_ratio", okr),
            "mean_chars_per_token": f("chars_per_out_token", okr),
            "mean_latency": f("latency", okr),
            "mean_completion_tokens": f("completion_tokens", okr),
            "mean_prompt_tokens": f("prompt_tokens", okr),
        }

    keys_mv, keys_mvs = {}, {}
    for r in recs:
        keys_mv.setdefault((r["model"], r["variant"]), []).append(r)
        keys_mvs.setdefault((r["model"], r["variant"], r["style"]), []).append(r)
    return ({f"{m}|{v}": agg(rows) for (m, v), rows in keys_mv.items()},
            {f"{m}|{v}|S{s}": agg(rows) for (m, v, s), rows in keys_mvs.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="nvidia", choices=list(PROVIDERS))
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=["V1", "V2", "V3"])
    ap.add_argument("--styles", nargs="+", type=int, default=[1, 2, 3])  # 4 = redesigned breaking
    ap.add_argument("--articles", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--timeout", type=float, default=150.0)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--freq-penalty", type=float, default=0.3,
                    help="frequency_penalty; measured A/B: 0.3 takes repetition loops "
                         "13.3%%->0.0%% and truncation 13.3%%->0.0%% on short sources. "
                         "Pass 0.0 to reproduce the unpenalised baseline.")
    ap.add_argument("--src-max", type=int, default=None, help="only use articles with src_len <= this")
    ap.add_argument("--src-min", type=int, default=None, help="only use articles with src_len >= this")
    ap.add_argument("--out", default="bakeoff")
    a = ap.parse_args()

    spec = PROVIDERS[a.provider]
    key, env_name = pick_key(spec)
    if not key:
        sys.exit(f"No key for {a.provider}: set one of {spec['key_env']} in .env")
    cli = OpenAI(api_key=key, base_url=spec["base_url"], timeout=a.timeout, max_retries=0)

    sample = json.load(open(os.path.join(HERE, "dryrun_sample.json"), encoding="utf-8"))
    arts = sample["articles"]
    if a.src_max is not None:
        arts = [x for x in arts if x["src_len"] <= a.src_max]
    if a.src_min is not None:
        arts = [x for x in arts if x["src_len"] >= a.src_min]
    if not arts:
        sys.exit("no articles left after --src-min/--src-max filtering")
    # even spread across the length range
    idxs = np.linspace(0, len(arts) - 1, min(a.articles, len(arts))).round().astype(int)
    arts = [arts[i] for i in sorted(set(idxs.tolist()))]

    tasks = [(m, v, s, art, art["targets"][(s - 1) % len(art["targets"])])
             for m in a.model for v in a.variants for s in a.styles for art in arts]
    print(f"provider={a.provider}  key={env_name}={mask(key)}")
    print(f"models={a.model}\nvariants={a.variants} styles={a.styles} articles={len(arts)} "
          f"max_tokens={a.max_tokens} temp={a.temperature} workers={a.workers}")
    print(f"total calls = {len(tasks)}")
    print("-" * 96)

    recs, lock, done = [], threading.Lock(), [0]
    ck = os.path.join(HERE, f"{a.out}_raw.jsonl")
    fh = open(ck, "a", encoding="utf-8")

    def work(t):
        m, v, s, art, tg = t
        r = one_call(cli, m, v, s, art, tg, a.max_tokens, a.timeout, a.temperature, a.freq_penalty)
        with lock:
            recs.append(r)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            done[0] += 1
            if r.get("ok"):
                tag = "OK " if r["accepted"] else "REJ"
                flg = "".join(["R" if r["refusal"] else "-", "C" if r["cot_leak"] else "-",
                               "D" if r["disclaimer"] else "-",
                               "T" if r["finish_reason"] == "length" else "-",
                               "P" if (r["jaccard_vs_src"] or 0) > 0.70 else "-"])
                print(f"[{done[0]:>4}/{len(tasks)}] {tag} {v} S{s} idx{r['original_idx']:<6} "
                      f"{r['chars']:>5}/{tg:<5} lr={r['len_ratio']:<5} jac={r['jaccard_vs_src']:<5} "
                      f"nr={r['number_recall']} sm={r['style_markers']} {flg} {r['latency']:>6.1f}s", flush=True)
            else:
                print(f"[{done[0]:>4}/{len(tasks)}] ERR {v} S{s} idx{r['original_idx']:<6} {r['error']}", flush=True)
        return r

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, tasks))
    fh.close()
    el = time.time() - t0

    mv, mvs = summarize(recs)
    json.dump({"config": vars(a), "elapsed_s": round(el, 1), "n_articles": len(arts),
               "by_model_variant": mv, "by_model_variant_style": mvs},
              open(os.path.join(HERE, f"{a.out}_summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    hdr = (f"{'model|variant':<44}{'acc%':>6}{'copy%':>7}{'jac':>6}{'lenR':>6}{'medR':>6}{'L15%':>6}"
           f"{'CoT%':>6}{'disc%':>6}{'trunc%':>7}{'numR':>6}{'sm':>5}{'c/tok':>7}{'sec':>6}")
    print("\n" + "=" * len(hdr)); print("BAKE-OFF SUMMARY  (per model x prompt variant)"); print("=" * len(hdr))
    print(hdr); print("-" * len(hdr))
    for k, v in sorted(mv.items(), key=lambda kv: -kv[1]["accept_pct"]):
        print(f"{k[:43]:<44}{v['accept_pct']:>6.1f}{v['copy_pct']:>7.1f}{(v['mean_jaccard'] or 0):>6.2f}"
              f"{(v['mean_len_ratio'] or 0):>6.2f}{(v['median_len_ratio'] or 0):>6.2f}{v['len_ok_15_pct']:>6.1f}{v['cot_leak_pct']:>6.1f}"
              f"{v['disclaimer_pct']:>6.1f}{v['trunc_pct']:>7.1f}{(v['mean_number_recall'] or 0):>6.2f}"
              f"{(v['mean_style_markers'] or 0):>5.1f}{(v['mean_chars_per_token'] or 0):>7.2f}"
              f"{(v['mean_latency'] or 0):>6.1f}")
    print("-" * len(hdr))
    print("acc%=accepted  copy%=jaccard>0.70 (model echoed the source)  jac=mean jaccard vs source")
    print("lenR=mean chars/target  L15%=within +-15%  numR=source numbers kept  sm=style markers")
    print(f"\nper-style breakdown:")
    for k, v in sorted(mvs.items()):
        print(f"  {k[:50]:<52}acc={v['accept_pct']:>5.1f}%  copy={v['copy_pct']:>5.1f}%  "
              f"jac={(v['mean_jaccard'] or 0):.2f}  lenR={(v['mean_len_ratio'] or 0):.2f}  "
              f"sm={(v['mean_style_markers'] or 0):.1f}")
    print(f"\nelapsed {el:.0f}s   raw -> {a.out}_raw.jsonl   summary -> {a.out}_summary.json")


if __name__ == "__main__":
    main()
