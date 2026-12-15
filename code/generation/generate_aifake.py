#!/usr/bin/env python3
"""
AI-FAKE GENERATION DRY RUN  —  multi-key, multi-model, wide-column output.

Generates <N articles> x <3 styles> per model across up to 4 NVIDIA NIM keys in
parallel, and records every field needed to (a) audit claim preservation and
(b) prove the AI-fake class is not trivially separable from the human classes.

DESIGN GOAL: make the AI-fake class HARD for BanglaBERT.
  A detector will always take the cheapest available shortcut. If the AI class
  differs from the human classes in length, formatting, or numeral script, the
  model learns THAT instead of writing style and posts a meaningless high score.
  So this script attacks three shortcut families:

  0. SOURCE PURITY (already done for you)
              24.88% of the original human-fake pool was duplicated in the real
              pool. Restyling one of those produces an AI-fake row whose every
              entity, date and figure also appears under the "real" label, which
              is unrecoverable leakage no amount of style work fixes. Those rows
              were removed upstream: data/human_fake_clean_8057.csv is the
              audited pool, cross-checked against data/clean_fake_idx.json and
              keyed on the stable `Unnamed: 0` index rather
              than on row position.

  1. LENGTH   target = src_len * U(0.90,1.10) with no clamp (floor 60), then
              divided by a per-model calibration factor. Measured: the source
              pool already matches the real pool (KS 0.0298), so anchoring on
              the source is what tracks the real distribution. Clamping to real
              p10/p90 triples the KS distance and deletes both tails.

  2. FORMAT   measured on 6,000 real + 6,000 human-fake articles
              (corpus_style_baseline.py):
                - real news contains ZERO newlines (0.0% of articles)
                - U+2011 non-breaking hyphen: 0.0% of 12,000 human articles
                - Bengali numerals are 99.7% of all digits in real news
                - markdown (**, #, bullets): <0.2% of real news
              An LLM asked for "4 paragraphs" emits 3 newline pairs and hands
              the detector a perfect feature. normalize_bangla_news() removes
              these fingerprints AFTER generation, so the paragraph instruction
              still does its job (length control) without leaving a trace.

  3. CONTENT  a rewrite that copies the source (jaccard > 0.70) makes the
              AI-fake class a duplicate of the human-fake class; a rewrite that
              adds a fact-check disclaimer changes the claim. Both are rejected.

Usage
  Self-contained pack: scripts here, source pool in ./data/, results in ./outputs/.
  Needs NVIDIA_API_KEY (and optionally _2 _3 _4) in a .env file beside this script
  -- see .env.example and README.md. Call it from anywhere; all paths are absolute
  by the time they are used.

  python probe_providers.py --provider nvidia --stage ping   # check the keys first
  python generate_aifake.py --articles 2 --styles 1          # smoke test
  python generate_aifake.py --calibrate-n 12                 # measure length bias
  python generate_aifake.py --articles 8057 --resume         # the real pass
  python generate_aifake.py --out <name> --rebuild --columns full   # re-export, no API calls
"""
import argparse, csv, json, os, queue, re, sys, threading, time
import concurrent.futures as cf
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUTDIR = os.path.join(HERE, "outputs")
os.makedirs(OUTDIR, exist_ok=True)
# every module this needs ships in the same folder
sys.path.insert(0, HERE)
import numpy as np
from openai import OpenAI

from guards import score_output, numbers_in, jaccard
from dryrun_prompts import STYLES, build_messages, extra_body_for
from probe_providers import PROVIDERS, mask, err_label
from corpus_style_baseline import profile as style_profile

csv.field_size_limit(2**31 - 1)

def _data(name):
    """Everything this pack needs sits inside the pack: ./<name> or ./data/<name>."""
    for base in (HERE, DATA):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return p
    return os.path.join(DATA, name)

# The shipped source pool is ALREADY leakage-free: 8,057 human-fake articles that
# survived the cross-label contamination audit (the 3,210 articles that also exist
# under the "real" label were removed upstream). Column layout is unchanged, so
# `Unnamed: 0` still indexes back into the 60k corpus for the final merge.
FAKE_CSV = _data("human_fake_clean_8057.csv")
# The same 8,057 ids as a plain list. The CSV is already filtered to exactly
# these, so this acts as a checksum -- if the two ever disagree, the CSV was
# edited and the sampler will say so instead of silently using bad sources.
CLEAN_IDX_JSON = os.path.join(DATA, "clean_fake_idx.json")
# every record carries this so a resume can detect a JSONL written under the old
# row-position basis instead of silently pairing the wrong article
IDX_BASIS = "Unnamed:0"

# ---------------------------------------------------------------------------
# defaults
# ---------------------------------------------------------------------------
# Verified callable on NVIDIA_API_KEY, 2026-09-02. Re-probe before a production run:
# NIM retires models on a published schedule and the catalog lists IDs you cannot call.
#   openai/gpt-oss-20b                    OK
#   nvidia/nemotron-3.5-lightning-30b-a3b  OK  (replaces the EOL'd nano, see below)
#   nvidia/nemotron-3-super-120b-a12b      503 Service temporarily overloaded (transient)
#   nvidia/nemotron-nano-3-30b-a3b         404 listed in the catalog but not deployed
#   nvidia/nemotron-3-nano-30b-a3b         410 GONE -- end of life 2026-09-01T09:00:00Z
#   nvidia/llama-3.1-nemotron-70b-instruct 404      google/gemma-4-31b-it  timeout
# nemotron-3-super was DROPPED after the full run: ~19% of its accepted output
# was script-mixed (Devanagari/CJK bleed), it leaked chain-of-thought into 12.1%
# of calls, and 11% of its calls failed outright on NIM. gpt-oss-20b was clean
# (100% pure Bangla) at a higher acceptance rate, so it now runs alone.
DEFAULT_MODELS = ["openai/gpt-oss-20b"]
# Style 3 REPLACED BY Style 4. S3 orders the model to be "concise/terse" while
# the length rule asks for a full-length article; it obeys "terse" and
# under-writes. S3 alone produced 75% of all too_short rejections (16.9% of its
# own calls). S4 keeps the urgent register but reaches length through the NUMBER
# of short paragraphs.
STYLE_IDS      = [1, 2, 4]
VARIANT        = "V5"             # locked/free layer split; see dryrun_prompts.py
SEED           = 42
JIT_LO, JIT_HI = 0.90, 1.10       # symmetric -> mean 1.0, no drift vs the real pool
# Length target scales with the source instead of being floored at 400.
#
# The old 400-char floor asked a 26-char source for a 400-char article -- a 15x
# expansion the model can only fill by INVENTING a story, which breaks the
# style-transfer-only rule this whole pipeline exists to enforce. Short sources
# now get a proportionally short target, so nothing is fabricated to pad length.
# The floor that remains only stops a degenerate zero-length target.
MIN_TARGET     = 60
# Below this the source is a fragment (byline, sidebar link, scraping debris)
# rather than an article. Kept anyway -- set to 0 to disable -- but flagged in
# the run header so the count is visible, and recorded per row as `short_source`.
SHORT_SOURCE_CHARS = 100
PER_KEY_CONC   = 2                # 429 observed at 4 concurrent on one key
MIN_INTERVAL   = 1.6              # s between requests on the SAME key (~38 RPM ceiling)

# measured median chars/target per model -> ask for target/median so output lands on target
#
# gpt-oss re-measured under V5 (the 0.88 below was measured under V4 and is now
# WRONG in the opposite direction -- under V4 the full run came in at median lr
# 0.957 with too_short running 2x too_long, so 0.88 was over-correcting).
# V5 writes noticeably SHORTER than V4, so the factor inverts:
#     factor 1.000 -> median len_ratio 0.894  (n=23)
#     factor 1.119 -> median len_ratio 0.968  (n=24)
# The response is sublinear (slope ~0.62), so extrapolating to a ratio of 1.0
# gives ~1.17. Set slightly under that, at 1.15: too_short outnumbered too_long
# 2:1 historically, and the acceptance band is +-30%, so erring long is the
# cheaper mistake. Re-measure with --calibrate-n if the prompt changes again.
CALIB_SEED = {
    "openai/gpt-oss-20b":                 1.15,
    "nvidia/nemotron-3-super-120b-a12b":   1.00,  # dropped from the run; kept for --rebuild
    "meta/muse-glimmer-30b":               0.92,  # 20-call test at 1.00: median len_ratio 1.09 -> 1/1.09
}

ORG = {"nvidia": "NVIDIA", "openai": "OpenAI", "meta": "Meta", "google": "Google",
       "mistralai": "Mistral AI", "qwen": "Alibaba", "deepseek-ai": "DeepSeek",
       "microsoft": "Microsoft", "minimaxai": "MiniMax"}

# measured chars of finished Bangla per OUTPUT token, per model. For reasoning
# models this ratio already includes the hidden reasoning tokens, because it was
# computed as len(text)/completion_tokens on real calls -- so budgeting from it
# covers the reasoning overhead too.
CHARS_PER_TOK = {
    "openai/gpt-oss-20b":                   2.65,   # measured 2.58-2.72
    "nvidia/nemotron-3-super-120b-a12b":     2.45,   # nemotron family 2.10-2.22
    "meta/muse-glimmer-30b":                 1.02,   # 20-call test median; Bangla tokenizes ~1 char/token
}
DEFAULT_CPT = 2.10          # conservative: fewer chars/token -> larger budget


def token_budget(asked_chars, model, a):
    """Per-call max_tokens instead of one flat cap.

    A flat 4096 truncates 0.20% of articles on gpt-oss and 0.91% on nemotron
    (which packs fewer chars per token, so the same article costs it more).
    That loss is not random -- it removes exactly the longest articles, which
    shortens the AI-fake length distribution relative to real news and hands a
    detector the length shortcut this whole script exists to close.
    """
    cpt = CHARS_PER_TOK.get(model, DEFAULT_CPT)
    need = asked_chars / cpt
    return int(min(a.max_tokens, max(a.min_tokens, need * a.token_headroom)))


# ===========================================================================
# 1. FINGERPRINT NORMALISATION
# ===========================================================================
_MD_BOLD    = re.compile(r"\*\*|__")
_MD_HEAD    = re.compile(r"(?m)^\s*#{1,6}\s*")
_MD_BULLET  = re.compile(r"(?m)^\s*[-*•]\s+")
_MD_NUMLIST = re.compile(r"(?m)^\s*\d{1,2}[.)]\s+")   # 1-2 digits: a list marker, not a year
_MD_RULE    = re.compile(r"(?m)^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_LABEL      = re.compile(r"(?mi)^\s*(?:শিরোনাম|সংবাদ|প্রতিবেদন|Headline|Title|Article|Body|Output|Rewritten[^:\n]*)\s*:\s*")
_NB_HYPHEN  = re.compile("[‐‑]")           # 0.0% of 12,000 human articles
# Em/en dash: measured 0.065 per article in BOTH human classes, but 0.58 in
# ministral-8b output -- a 9x fingerprint sitting in 29% of its articles. A
# spaced dash is a clause separator and becomes a comma; an unspaced one is
# joining two words and becomes a plain hyphen.
_EM_DASH_SP = re.compile(r"\s*[—–]\s+")
_EM_DASH    = re.compile(r"[—–]")
_WS_RUN     = re.compile(r"[ \t   ]{2,}")
_NL_RUN     = re.compile(r"\s*\n\s*")
# Judge a whole alnum token (incl. internal hyphens) as a unit. A per-digit
# lookbehind converts only the '0' of 'T20' and yields 'T2০' -- a fingerprint no
# human ever produces, i.e. worse than the problem it was meant to fix.
_NUM_TOKEN  = re.compile(r"[A-Za-z0-9]+(?:[-‐‑–][A-Za-z0-9]+)*")
_HAS_LATIN  = re.compile(r"[A-Za-z]")
_BN_DIGITS  = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")

FP_KEYS = ["md_rule", "md_heading", "md_bullet", "md_numlist", "md_bold",
           "label_stripped", "headline_echoed", "nb_hyphen", "em_dash", "ascii_digits",
           "newlines_flattened"]


def _strip_leading_headline(t, headline, fx):
    """Drop a first line that is the article's headline rather than body prose.

    The prompt says 'return ONLY the rewritten article text', and 5 of 6 sampled
    generations obey. The 6th echoed the source headline as a bare first line --
    with no 'শিরোনাম:' label, so _LABEL never matched -- and newline-flattening
    then welded it onto the front of the body. Real and human-fake articles keep
    their headline in a separate column and their Content never opens with one,
    so leaving it in is a structural giveaway as well as a corrupted row.
    """
    lines = t.split("\n")
    i = next((k for k, l in enumerate(lines) if l.strip()), None)
    if i is None:
        return t
    first = lines[i].strip()
    if len(first) > 200:                      # a real body paragraph, not a headline
        return t
    rest = "\n".join(lines[i + 1:]).strip()
    if not rest:                              # it is the whole output; keep it
        return t
    echo = bool(headline) and jaccard(first, headline) > 0.60
    # an invented headline: short, no sentence-ending danda, and set off by a blank line
    nxt = lines[i + 1] if i + 1 < len(lines) else ""
    invented = len(first) < 100 and not first.endswith("।") and not nxt.strip()
    if echo or invented:
        fx["headline_echoed"] = fx.get("headline_echoed", 0) + 1
        return rest
    return t


def normalize_bangla_news(t, flatten=True, headline=None):
    """Remove LLM typographic fingerprints. Returns (clean_text, edit_counts).

    Pass `headline` so an echoed headline can be detected before newlines are
    flattened -- afterwards there are no line boundaries left to find it by.

    Curly quotes are deliberately NOT touched: real news uses them in 4.0% of
    articles and human-fake in 13.0%, so 'normalising' them would move the AI
    class further from the target rather than closer.
    """
    t = (t or "").strip()
    fx = {}

    def sub(rx, repl, key, s):
        s2, n = rx.subn(repl, s)
        if n:
            fx[key] = fx.get(key, 0) + n
        return s2

    # markdown FIRST: '**শিরোনাম:**' does not start with the label until the ** is gone
    t = sub(_MD_RULE,    "",  "md_rule",          t)
    t = sub(_MD_HEAD,    "",  "md_heading",       t)
    t = sub(_MD_BULLET,  "",  "md_bullet",        t)
    t = sub(_MD_NUMLIST, "",  "md_numlist",       t)
    t = sub(_MD_BOLD,    "",  "md_bold",          t)
    t = sub(_LABEL,      "",  "label_stripped",   t)
    t = sub(_NB_HYPHEN,  "-", "nb_hyphen",        t)
    t = sub(_EM_DASH_SP, ", ", "em_dash",         t)
    t = sub(_EM_DASH,    "-",  "em_dash",         t)

    # must run while line breaks still exist
    t = _strip_leading_headline(t, headline, fx)

    # ASCII -> Bengali numerals (real news: 99.7% of digits are Bengali).
    # Tokens containing a Latin letter are left as written: the human corpus also
    # writes 'COVID-19' and 'T20' in ASCII, so converting them would overshoot.
    def _d(m):
        tok = m.group(0)
        if _HAS_LATIN.search(tok):
            return tok
        fx["ascii_digits"] = fx.get("ascii_digits", 0) + len(tok)
        return tok.translate(_BN_DIGITS)
    t = _NUM_TOKEN.sub(_d, t)

    if flatten:
        # real news contains ZERO newlines; an LLM writing N paragraphs emits N-1
        n = len(_NL_RUN.findall(t))
        if n:
            fx["newlines_flattened"] = n
        t = _NL_RUN.sub(" ", t)

    t = _WS_RUN.sub(" ", t).strip()
    # emit every key every time so the CSV schema is stable across runs
    fx = {k: fx.get(k, 0) for k in FP_KEYS}
    fx["total_edits"] = sum(fx.values())
    return t, fx


# ===========================================================================
# 2. KEY POOL  —  N keys x PER_KEY_CONC slots, with a per-key rate floor
# ===========================================================================
class KeyPool:
    """Hands out (key_id, client) leases. Each key appears PER_KEY_CONC times, so
    at most that many requests are ever in flight on one key -- the NIM rate limit
    is per account, not per model, so this is the real concurrency ceiling."""

    def __init__(self, keys, base_url, timeout):
        self.q = queue.Queue()
        self.last = {}
        self.lock = threading.Lock()
        self.keys = keys
        for kid, key in keys:
            cli = OpenAI(api_key=key, base_url=base_url, timeout=timeout, max_retries=0)
            for _ in range(PER_KEY_CONC):
                self.q.put((kid, cli))
            self.last[kid] = 0.0

    def acquire(self):
        kid, cli = self.q.get()
        with self.lock:                       # enforce a floor between calls on this key
            wait = MIN_INTERVAL - (time.time() - self.last[kid])
            if wait > 0:
                time.sleep(wait)
            self.last[kid] = time.time()
        return kid, cli

    def release(self, kid, cli):
        self.q.put((kid, cli))


def collect_keys(spec):
    out = []
    for e in spec["key_env"]:
        v = os.environ.get(e)
        if v:
            out.append((e, v))
    return out


# ===========================================================================
# 3. SAMPLING  —  stratified by category x length so every cell is represented
# ===========================================================================
NUM_RE = re.compile(r"[0-9০-৯]+")


def load_clean_ids(path=CLEAN_IDX_JSON):
    """Audited human-fake indices, or None if the audit has not been run."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return {str(x).strip() for x in json.load(fh)}


def load_sample(n, seed=SEED, min_numbers=2, clean_only=True,
                clean_path=CLEAN_IDX_JSON):
    """Stratified sample of clean human-fake sources.

    Keyed on the CSV's own `Unnamed: 0` column, NOT on enumerate() position.
    Position is not a stable identity: the moment a contaminated row is dropped
    every later position shifts, so a CSV written before the drop silently pairs
    each AI-fake row with the wrong source. `Unnamed: 0` indexes back into
    All60Kdataset.csv and survives any filtering.

    clean_only also matters more than the 24.88% base rate suggests: the
    min_numbers filter below preferentially selects the contaminated rows,
    because those are real wire copy and real reporting is number-dense
    (mean 5.86 distinct numbers vs 3.10 in genuine fakes). Unfiltered, the
    realised sample came out 42% contaminated, not 25%.
    """
    keep = load_clean_ids(clean_path) if clean_only else None
    if clean_only and keep is None:
        sys.exit(f"{clean_path} not found. It ships with this pack as "
                 f"data/clean_fake_idx.json -- restore it, or pass "
                 f"--allow-contaminated to skip the whitelist check (the shipped "
                 f"CSV is already audited, so that is safe here but not upstream)")

    rows = []
    n_short = n_dirty = n_nokey = 0
    with open(FAKE_CSV, encoding="utf-8", errors="replace", newline="") as fh:
        for pos, r in enumerate(csv.DictReader(fh)):
            own = (r.get("Unnamed: 0") or "").strip()
            c = (r.get("Content") or "").strip()
            if not own.isdigit():
                n_nokey += 1
                continue
            if len(c) < SHORT_SOURCE_CHARS:
                n_short += 1          # counted and reported, but NOT excluded
            if keep is not None and own not in keep:
                n_dirty += 1
                continue
            rows.append(dict(
                source_idx=int(own), source_row_pos=pos,
                headline=(r.get("Headline") or "").strip(), content=c,
                category=(r.get("Category") or "NA").strip(),
                meta_domain=(r.get("Meta_Domain") or "NA").strip(),
                src_len=len(c), n_numbers=len(set(NUM_RE.findall(c))),
                short_source=len(c) < SHORT_SOURCE_CHARS))
    if not rows:
        sys.exit("no eligible source articles after filtering")
    print(f"  pool {len(rows)} eligible  (excluded: {n_dirty} contaminated, "
          f"{n_nokey} without a usable index)")
    if n_short:
        print(f"  note: {n_short} source(s) under {SHORT_SOURCE_CHARS} chars are "
              f"INCLUDED; their length target scales down to match, so nothing "
              f"is invented to pad them. Filter on `short_source` to drop them later.")
    if n > len(rows):
        print(f"  NOTE: asked for {n} but only {len(rows)} sources exist -> "
              f"using all {len(rows)}")

    rng = np.random.default_rng(seed)
    cats = sorted({r["category"] for r in rows})
    lens = np.array([r["src_len"] for r in rows])
    edges = np.percentile(lens, [0, 25, 50, 75, 100])

    # allocate n proportionally to category, then split each category across the
    # four global length quartiles -> the sample spans both axes the CSV varies on
    picked, cells = [], []
    for c in cats:
        share = sum(1 for r in rows if r["category"] == c) / len(rows)
        cells.append((c, max(1, int(round(n * share)))))
    for c, quota in cells:
        per_q = max(1, quota // 4)
        for b in range(4):
            lo, hi = edges[b], edges[b + 1]
            idx = [j for j, r in enumerate(rows)
                   if r["category"] == c and (lo <= r["src_len"] <= hi if b == 3
                                              else lo <= r["src_len"] < hi)]
            rich = [j for j in idx if rows[j]["n_numbers"] >= min_numbers]
            pool = rich if len(rich) >= per_q else idx
            if pool:
                picked += [int(k) for k in rng.choice(pool, size=min(per_q, len(pool)),
                                                      replace=False)]
    # top up / trim to exactly n
    picked = list(dict.fromkeys(picked))
    if len(picked) < n:
        rest = [j for j in range(len(rows)) if j not in set(picked)
                and rows[j]["n_numbers"] >= min_numbers]
        picked += [int(k) for k in rng.choice(rest, size=min(n - len(picked), len(rest)),
                                             replace=False)]
    # The top-up above only draws number-rich rows, so asking for the whole pool
    # silently fell short: --articles 8057 yielded 7958, never sampling the 99
    # clean sources with fewer than min_numbers distinct numbers. Fill from those
    # last. Deterministic (no rng draw) so the rng state -- and therefore every
    # other row's selection and target -- is identical to earlier runs.
    # Same fix as handover_mistral_run.
    if len(picked) < n:
        have = set(picked)
        picked += [j for j in range(len(rows)) if j not in have][:n - len(picked)]
    picked = picked[:n]

    sample = [rows[j] for j in picked]
    for r in sample:
        r["target"] = int(max(MIN_TARGET, round(r["src_len"] * rng.uniform(JIT_LO, JIT_HI))))
    sample.sort(key=lambda r: r["src_len"])
    return sample


# ===========================================================================
# 4. ONE GENERATION
# ===========================================================================
# 524/530 are Cloudflare: origin timeout / tunnel down (Kaggle provider)
TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504, 524, 530}
TRANSIENT_TYPES = ("timeout", "connection", "apiconnection")


def _is_transient(e):
    """Decide on the STATUS CODE, not the message text. NIM's 404 payload embeds a
    hex function UUID which can contain '429' or '503' as a substring, so a
    substring match retries permanently-dead models four times for nothing.
    410 Gone (model end-of-life) must never be retried either."""
    code = getattr(e, "status_code", None) or getattr(getattr(e, "response", None),
                                                      "status_code", None)
    if isinstance(code, int):
        return code in TRANSIENT_STATUS
    return any(m in type(e).__name__.lower() for m in TRANSIENT_TYPES)


API_TRIES = 10          # was 4. ~3.5 min of trying before a row is given up on.
CONSECUTIVE_FAIL_STOP = 20   # rows failing back to back before the run halts


def _backoff_delay(i):
    """2, 4, 8, 16, then a flat 30s ceiling."""
    return min(30.0, 2.0 * (2 ** i))


def _call_with_backoff(pool, model, msgs, a, kw, temp, max_tok, tries=API_TRIES):
    """Retry transient failures on a DIFFERENT key lease each time. NIM returns 503
    'Service temporarily overloaded' and 429 under load; without this a blip
    permanently loses that cell (recoverable only via --resume).

    Permanent failures (400/401/403/404/410) are re-raised on the FIRST attempt:
    retrying a dead model or a malformed request ten times just burns 3.5
    minutes per row for a result that cannot change."""
    last = None
    for i in range(tries):
        kid, cli = pool.acquire()
        try:
            r = cli.chat.completions.create(model=model, messages=msgs,
                                           max_tokens=max_tok, temperature=temp,
                                           timeout=a.timeout, **kw)
            return r, kid
        except Exception as e:
            last = e
            if not _is_transient(e) or i == tries - 1:
                raise
            time.sleep(_backoff_delay(i))
        finally:
            pool.release(kid, cli)
    raise last


# Per-style length correction, on top of the per-model calib factor.
# Measured under V5 at calib 1.15 (n=10/style): styles 1 and 2 land on a median
# len_ratio of 1.01, but style 4 comes in at 0.85 -- it is the bulletin register,
# built from many short paragraphs, and the model still stops early. Only style 4
# needs the nudge; a global bump would push 1 and 2 into too_long.
STYLE_LEN_MULT = {1: 1.00, 2: 1.00, 3: 1.00, 4: 1.20}


def generate(pool, model, style_id, art, target, calib, a, attempt=1):
    asked = max(MIN_TARGET,
                int(round(target * calib * STYLE_LEN_MULT.get(style_id, 1.0))))
    msgs = build_messages(VARIANT, style_id, art, asked)
    eb = extra_body_for(model)
    kw = {"extra_body": eb} if eb else {}
    if a.freq_penalty:
        kw["frequency_penalty"] = a.freq_penalty
    temp = a.temperature
    if a.temp_jitter:
        temp = round(min(1.0, max(0.05, temp + np.random.uniform(-a.temp_jitter, a.temp_jitter))), 3)

    t0 = time.time()
    kid = "?"
    max_tok = token_budget(asked, model, a)
    try:
        r, kid = _call_with_backoff(pool, model, msgs, a, kw, temp, max_tok)
        ch = r.choices[0]
        raw = (ch.message.content or "").strip()
        u = r.usage
        clean, fx = normalize_bangla_news(raw, flatten=not a.keep_newlines,
                                          headline=art["headline"])

        # score the NORMALISED text: that is what goes into the dataset
        sc = score_output(clean, art["content"], target)
        prof = style_profile(clean)
        miss = sorted(numbers_in(art["content"]) - numbers_in(clean))

        rec = dict(
            source_idx=art["source_idx"], source_row_pos=art["source_row_pos"],
            source_idx_basis=IDX_BASIS, category=art["category"],
            meta_domain=art["meta_domain"], headline=art["headline"],
            source_content=art["content"], source_len=art["src_len"],
            source_words=len(re.findall(r"\S+", art["content"])),
            source_numbers=art["n_numbers"],
            short_source=art.get("short_source", False),
            model=model, model_org=ORG.get(model.split("/")[0], model.split("/")[0]),
            prompt_variant=VARIANT, style_id=style_id, style_name=STYLES[style_id]["name"],
            target_len=target, target_len_asked=asked, calib_factor=round(calib, 4),
            temperature=temp, freq_penalty=a.freq_penalty, max_tokens=max_tok,
            api_key_id=kid, attempt=attempt,
            ai_content=clean, ai_content_raw=raw,
            ai_len=len(clean), ai_words=len(re.findall(r"\S+", clean)),
            prompt_tokens=getattr(u, "prompt_tokens", None),
            completion_tokens=getattr(u, "completion_tokens", None),
            total_tokens=getattr(u, "total_tokens", None),
            chars_per_token=round(len(clean) / u.completion_tokens, 3)
            if getattr(u, "completion_tokens", None) else None,
            tokens_per_sec=round(u.completion_tokens / (time.time() - t0), 2)
            if getattr(u, "completion_tokens", None) and (time.time() - t0) > 0 else None,
            latency_s=round(time.time() - t0, 2), finish_reason=ch.finish_reason,
            timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            numbers_missing="|".join(miss)[:200], ok=True, error=None,
        )
        rec.update({k: v for k, v in sc.items() if k not in ("chars", "target")})
        rec["disclaimer_words"] = "|".join(sc.get("disclaimer_words") or [])
        rec.update({"fp_" + k: v for k, v in fx.items()})
        rec.update({"d_" + k: v for k, v in prof.items()
                    if k in ("paras", "sents", "mean_sent_words", "mean_word_chars",
                             "type_token_ratio", "bn_digit_share", "single_newline",
                             "ch_em_dash", "ch_nb_hyphen", "md_bold")})
        rec["reject_reason"] = reject_reason(rec)
        return rec
    except Exception as e:
        return dict(source_idx=art["source_idx"], source_row_pos=art["source_row_pos"],
                    source_idx_basis=IDX_BASIS, category=art["category"],
                    meta_domain=art["meta_domain"], headline=art["headline"],
                    source_content=art["content"], source_len=art["src_len"],
                    model=model, model_org=ORG.get(model.split("/")[0], "?"),
                    prompt_variant=VARIANT, style_id=style_id,
                    style_name=STYLES[style_id]["name"], target_len=target,
                    target_len_asked=asked, api_key_id=kid, attempt=attempt,
                    ai_content="", ai_content_raw="", ai_len=0,
                    latency_s=round(time.time() - t0, 2),
                    timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    ok=False, error=err_label(e), accepted=False, usable=False,
                    reject_reason="api_" + err_label(e).replace(" ", "_"))
    # no finally/release here: the lease is acquired and released inside
    # _call_with_backoff, once per attempt


def reject_reason(r):
    """Single primary cause, so the CSV can be filtered on one column."""
    if not r.get("ok"):            return "api_error"
    if r.get("empty"):             return "empty"
    if r.get("refusal"):           return "refusal"
    if r.get("cot_leak"):          return "cot_leak"
    if r.get("disclaimer"):        return "disclaimer_added"
    if r.get("near_copy"):         return "near_copy_of_source"
    if r.get("repetition_loop"):   return "repetition_loop"
    if not r.get("len_ok_30"):
        return "too_short" if (r.get("len_ratio") or 0) < 1 else "too_long"
    return "ok"


# ===========================================================================
# 5. CALIBRATION WARM-UP
# ===========================================================================
def calibrate(pool, model, sample, a, n):
    """Measure this model's median chars/target on n articles, then invert it.
    Length bias is stable per model (gpt-oss writes ~14% long, Nemotron ~8% short),
    so one constant recovers ~15 points of in-band acceptance for free."""
    picks = sample[:: max(1, len(sample) // n)][:n]
    got = []
    with cf.ThreadPoolExecutor(max_workers=len(pool.keys) * PER_KEY_CONC) as ex:
        futs = [ex.submit(generate, pool, model, 1, art, art["target"], 1.0, a) for art in picks]
        for f in cf.as_completed(futs):
            r = f.result()
            if r.get("ok") and not r.get("repetition_loop") and r.get("len_ratio"):
                got.append(r["len_ratio"])
    if len(got) < max(3, n // 3):
        print(f"    calibration inconclusive ({len(got)} usable) -> using seed factor")
        return CALIB_SEED.get(model, 1.0), None
    med = float(np.median(got))
    factor = float(np.clip(1.0 / med, 0.70, 1.40))
    print(f"    median len_ratio {med:.3f} over {len(got)} calls -> calib {factor:.3f}")
    return factor, med


# ===========================================================================
# 6. MAIN
# ===========================================================================
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--provider", default="nvidia", choices=list(PROVIDERS))
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--articles", type=int, default=100)
    p.add_argument("--styles", type=int, nargs="+", default=STYLE_IDS)
    p.add_argument("--max-tokens", type=int, default=16384,
                   help="CEILING on the per-call budget, not the budget itself. The "
                        "actual max_tokens is computed per article from the target "
                        "length and the model's measured chars/token, and recorded in "
                        "the max_tokens column")
    p.add_argument("--min-tokens", type=int, default=1024,
                   help="floor. gpt-oss returns empty content below ~1000 because "
                        "reasoning consumes the budget before any text is emitted")
    p.add_argument("--token-headroom", type=float, default=1.40,
                   help="multiplier over the computed need; covers per-article "
                        "variance in chars/token and any headline the model adds")
    p.add_argument("--timeout", type=float, default=200.0)
    p.add_argument("--temperature", type=float, default=0.4)
    p.add_argument("--temp-jitter", type=float, default=0.0,
                   help="+-jitter on temperature; raises output diversity for the "
                        "production run, leave 0 for a clean measurement")
    p.add_argument("--freq-penalty", type=float, default=0.3,
                   help="0.3 took Nemotron repetition loops from 13.3%% to 0.0%%")
    p.add_argument("--max-retries", type=int, default=0,
                   help="retries on a REJECTED output with a fresh jitter target. "
                        "0 = pure measurement (acceptance stays interpretable)")
    p.add_argument("--calibrate-n", type=int, default=0,
                   help="warm-up calls per model to measure length bias (0 = use seeds)")
    p.add_argument("--keep-newlines", action="store_true",
                   help="do NOT flatten paragraphs. Real news has 0%% newlines, so "
                        "keeping them hands BanglaBERT a free feature")
    p.add_argument("--out", default="aifake_dryrun")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--refill-rejected", action="store_true",
                   help="with --resume: treat only ACCEPTED cells as done, so "
                        "guard-rejected cells are re-attempted. New attempts append; "
                        "the CSV keeps the last one per cell")
    p.add_argument("--conc", type=int, default=0,
                   help="requests in flight per key; 0 = provider default "
                        "(2 for NIM, 16 for kaggle -- match the server's max_num_seqs)")
    p.add_argument("--allow-contaminated", action="store_true",
                   help="skip the whitelist cross-check. The shipped CSV is already "
                        "the audited 8,057-row pool, so this changes nothing unless "
                        "you point --clean-list or the CSV somewhere else")
    p.add_argument("--clean-list", default=CLEAN_IDX_JSON,
                   help="JSON array of audited Unnamed:0 indices; the shipped CSV is "
                        "already filtered to exactly these, so it acts as a checksum")
    p.add_argument("--columns", choices=["lean", "full"], default="lean",
                   help="lean (default) = only the columns that cannot be recomputed "
                        "later. full = every field present in the JSONL. The JSONL "
                        "archive always holds every field either way, so --rebuild "
                        "switches views for free.")
    p.add_argument("--rebuild", action="store_true",
                   help="rewrite the CSV from the existing JSONL and re-print the "
                        "summary. Makes no API calls -- use it to switch --columns")
    a = p.parse_args(argv)

    if a.rebuild:
        jl = os.path.join(OUTDIR, a.out + "_raw.jsonl")
        cs = os.path.join(OUTDIR, a.out + ".csv")
        if not os.path.exists(jl):
            sys.exit(f"nothing to rebuild: {jl} not found")
        write_csv(cs, jl, a.columns)
        report(jl, 0.0, cs)
        return

    spec = PROVIDERS[a.provider]
    # self-hosted endpoints have no rate limit: the provider sets its own
    # concurrency and drops the per-key floor; --conc overrides either way
    global PER_KEY_CONC, MIN_INTERVAL
    PER_KEY_CONC = a.conc or spec.get("conc", PER_KEY_CONC)
    MIN_INTERVAL = spec.get("min_interval", MIN_INTERVAL)
    keys = collect_keys(spec)
    if not keys:
        sys.exit(f"no keys found for {a.provider}: set {'/'.join(spec['key_env'])} in .env")

    jsonl = os.path.join(OUTDIR, a.out + "_raw.jsonl")
    out_csv = os.path.join(OUTDIR, a.out + ".csv")
    # rows whose API call never succeeded are parked here, never in the CSV
    failed_jsonl = os.path.join(OUTDIR, a.out + "_failed.jsonl")

    done = set()
    if a.resume and os.path.exists(jsonl):
        stale = 0
        for line in open(jsonl, encoding="utf-8"):
            try:
                r = json.loads(line)
                if r.get("source_idx_basis") != IDX_BASIS:
                    stale += 1
                    continue
                if r.get("accepted" if a.refill_rejected else "ok"):
                    done.add((r["model"], r["style_id"], r["source_idx"]))
            except Exception:
                pass
        if stale:
            # source_idx used to be an enumerate() position. Treating those rows as
            # done would skip the wrong articles, so they are ignored rather than
            # trusted -- rename the old file if you want them kept for reference.
            sys.exit(f"{jsonl} holds {stale} rows written under the old row-position "
                     f"index basis, which is not comparable to '{IDX_BASIS}'.\n"
                     f"Move it aside (e.g. --out {os.path.basename(a.out)}_v2) "
                     f"and start a fresh run.")
        print(f"resume: {len(done)} completed cells already on disk")

    print(f"provider={a.provider}  keys={len(keys)} x {PER_KEY_CONC} concurrent "
          f"= {len(keys) * PER_KEY_CONC} in flight")
    for kid, k in keys:
        print(f"    {kid} = {mask(k)}")
    print(f"models={a.models}")
    print(f"articles={a.articles}  styles={a.styles}  variant={VARIANT}  "
          f"freq_penalty={a.freq_penalty}  max_tokens={a.max_tokens}")

    print("\nsampling ...")
    sample = load_sample(a.articles, clean_only=not a.allow_contaminated,
                         clean_path=a.clean_list)
    if a.allow_contaminated:
        print("  WARNING --allow-contaminated: sampling the unaudited pool. "
              "~25% of these sources also appear under the real label.")
    cat = {}
    for r in sample:
        cat[r["category"]] = cat.get(r["category"], 0) + 1
    print(f"  {len(sample)} articles  src_len {sample[0]['src_len']}..{sample[-1]['src_len']}  "
          f"mean {np.mean([r['src_len'] for r in sample]):.0f}")
    print("  categories: " + ", ".join(f"{k}={v}" for k, v in sorted(cat.items())))

    pool = KeyPool(keys, spec["base_url"], a.timeout)
    calib = {}
    for m in a.models:
        if a.calibrate_n:
            print(f"\ncalibrating {m} ({a.calibrate_n} calls) ...")
            calib[m], _ = calibrate(pool, m, sample, a, a.calibrate_n)
        else:
            calib[m] = CALIB_SEED.get(m, 1.0)
            print(f"  calib {m} = {calib[m]:.2f} (seed)")

    tasks = [(m, s, art) for m in a.models for s in a.styles for art in sample
             if (m, s, art["source_idx"]) not in done]
    print(f"\n{len(tasks)} calls to make\n" + "-" * 118)

    fh = open(jsonl, "a", encoding="utf-8")
    failed_fh = open(failed_jsonl, "a", encoding="utf-8")
    lock = threading.Lock()
    recs, n_done, n_failed = [], [0], [0]
    consec_fail = [0]          # consecutive API failures -> circuit breaker
    tripped = threading.Event()
    rng = np.random.default_rng(SEED + 1)
    t0 = time.time()

    def _fmt_hms(sec):
        sec = int(max(0, sec))
        return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"

    def work(m, s, art):
        if tripped.is_set():           # circuit breaker already open: stop working
            return
        target = art["target"]
        rec = None
        for att in range(1, a.max_retries + 2):
            rec = generate(pool, m, s, art, target, calib[m], a, attempt=att)
            if rec.get("accepted") or att > a.max_retries:
                break
            # fresh jitter target on retry: a new draw is a new chance at the band
            target = int(max(MIN_TARGET, round(art["src_len"] * rng.uniform(JIT_LO, JIT_HI))))
        with lock:
            n_done[0] += 1
            ok = bool(rec.get("ok"))

            # A row whose API call never succeeded carries no article. It is
            # QUARANTINED -- written to <out>_failed.jsonl, never to the main
            # JSONL -- so the dataset cannot contain a blank row by construction.
            # --resume already counts only ok:True rows as done, so a quarantined
            # cell is simply picked up again on the next run.
            if ok:
                consec_fail[0] = 0
                recs.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            else:
                n_failed[0] += 1
                consec_fail[0] += 1
                failed_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                failed_fh.flush()

            el = time.time() - t0
            rate = n_done[0] / el if el > 0 else 0.0
            eta = (len(tasks) - n_done[0]) / rate if rate > 0 else 0.0
            flag = "OK " if rec.get("accepted") else ("ERR" if not ok else "REJ")
            print(f"[{n_done[0]:5d}/{len(tasks)}] {flag} {m.split('/')[-1][:24]:24s} "
                  f"S{s} idx{rec['source_idx']:<6d} {rec.get('ai_len', 0):5d}/{rec['target_len']:<5d} "
                  f"lr={rec.get('len_ratio') or 0:<5.2f} jac={rec.get('jaccard_vs_src') or 0:<5.3f} "
                  f"nr={rec.get('number_recall') if rec.get('number_recall') is not None else '-':<5} "
                  f"tps={rec.get('tokens_per_sec') or 0:<6.1f} "
                  f"{rec.get('reject_reason', '?')[:20]:20s} "
                  f"{rec.get('latency_s', 0):5.1f}s [{rec.get('api_key_id', '?')[-1]}]")
            if n_done[0] % 10 == 0 or n_done[0] == len(tasks):
                print(f"{'':14s}elapsed {_fmt_hms(el)} | eta {_fmt_hms(eta)} | "
                      f"{rate * 60:.1f} rows/min | quarantined {n_failed[0]}")

            # Circuit breaker: one odd article failing is normal and gets parked.
            # CONSECUTIVE_FAIL_STOP rows failing back to back means the endpoint
            # is down, and grinding through 20k more rows would just quarantine
            # the entire dataset -- so stop cleanly and let a human look.
            if consec_fail[0] >= CONSECUTIVE_FAIL_STOP and not tripped.is_set():
                tripped.set()
                print("\n" + "!" * 80)
                print(f"CIRCUIT BREAKER: {consec_fail[0]} rows failed back to back "
                      f"after {API_TRIES} retries each.")
                print(f"last error: {rec.get('error')}")
                print("The API looks down rather than the articles being bad, so the "
                      "run is stopping\nbefore it quarantines everything. Nothing is "
                      "lost: re-launch the SAME command\nwith --resume and it picks up "
                      "exactly where it left off.")
                print("!" * 80 + "\n")

    with cf.ThreadPoolExecutor(max_workers=len(keys) * PER_KEY_CONC) as ex:
        list(ex.map(lambda t: work(*t), tasks))

    # Sweep: retry the quarantined rows once, now that whatever blipped has had
    # time to recover. Most transient failures clear on the second pass.
    if n_failed[0] and not tripped.is_set():
        retry_tasks = [(m, s, art) for (m, s, art) in tasks
                       if (m, s, art["source_idx"]) in {
                           (r["model"], r["style_id"], r["source_idx"]) for r in
                           (json.loads(l) for l in open(failed_jsonl, encoding="utf-8") if l.strip())
                       }]
        if retry_tasks:
            print(f"\nsweep: retrying {len(retry_tasks)} quarantined rows ...")
            failed_fh.close()
            open(failed_jsonl, "w").close()      # rewritten by the sweep
            failed_fh = open(failed_jsonl, "a", encoding="utf-8")
            n_failed[0] = 0
            with cf.ThreadPoolExecutor(max_workers=len(keys) * PER_KEY_CONC) as ex:
                list(ex.map(lambda t: work(*t), retry_tasks))

    fh.close()
    failed_fh.close()
    if n_failed[0]:
        print(f"\n{n_failed[0]} rows still unfinished -> {failed_jsonl}")
        print("  they are NOT in the CSV. Re-run the same command with --resume "
              "to finish them.")
    else:
        try:
            if os.path.exists(failed_jsonl) and os.path.getsize(failed_jsonl) == 0:
                os.remove(failed_jsonl)
        except OSError:
            pass

    write_csv(out_csv, jsonl, a.columns)
    report(jsonl, time.time() - t0, out_csv)
    if tripped.is_set():
        sys.exit(2)


# ===========================================================================
# 7. OUTPUT + REPORT
# ===========================================================================
COL_ORDER = [
    "row_id", "source_idx", "source_idx_basis", "source_row_pos",
    "category", "meta_domain", "headline",
    "source_content", "source_len", "source_words", "source_numbers",
    "short_source",
    "model", "model_org", "prompt_variant", "style_id", "style_name",
    "target_len", "target_len_asked", "calib_factor", "temperature",
    "freq_penalty", "max_tokens", "api_key_id", "attempt",
    "ai_content", "ai_len", "ai_words",
    "prompt_tokens", "completion_tokens", "total_tokens", "chars_per_token",
    "tokens_per_sec", "latency_s", "finish_reason", "timestamp_utc",
    "len_ratio", "len_ok_15", "len_ok_30", "bangla_ratio", "latin_run",
    "refusal", "cot_leak", "disclaimer", "disclaimer_words",
    "jaccard_vs_src", "near_copy", "distinct_8gram", "repetition_loop",
    "number_recall", "numbers_missing", "style_markers",
    "usable", "accepted", "reject_reason", "ok", "error",
    "ai_content_raw",
]

# The columns that CANNOT be reconstructed after the run. Everything omitted here
# is a pure function of (source_content, ai_content_raw, target_len) plus the
# source CSV joined on source_idx -- so it is recomputable offline, for free, with
# no API calls: see --rebuild.
#
#   irreplaceable: the two texts, the API's own token counts and finish_reason
#     (NIM does not expose its tokeniser, so completion_tokens cannot be derived),
#     the random target draw, wall-clock latency, and which key/attempt served it.
#   derived but kept anyway: accepted + reject_reason. These are the filter every
#     downstream step applies, and a dataset built without filtering is silently
#     wrong, so the two cheap booleans are worth carrying.
#   headline + source_content are also technically joinable on source_idx, but
#     they are the substance of a news dataset -- keeping them makes the file
#     self-contained, which matters when it is handed over or archived.
#   source_idx_basis is a constant, and carried anyway: it is the one column that
#     makes source_idx unambiguous. An earlier version keyed on row position, and
#     comparing the two bases silently reported 0% contamination when the true
#     figure was 42%.
LEAN_COLS = [
    "row_id", "source_idx", "source_idx_basis", "category",
    "headline", "source_content",
    "model", "style_id", "target_len", "target_len_asked", "short_source",
    "ai_content", "ai_content_raw",
    "prompt_tokens", "completion_tokens", "total_tokens",
    "chars_per_token", "tokens_per_sec", "finish_reason",
    "latency_s", "timestamp_utc", "api_key_id", "attempt",
    "accepted", "reject_reason", "error",
]


def write_csv(path, jsonl, mode="lean"):
    """Only finished rows reach the CSV.

    Two filters, both needed:
      ok/ai_content  -- a row whose API call failed carries no article. The old
                        build wrote those straight through, which is where the
                        2,682 blank rows in the first full run came from.
      de-duplication -- a cell that failed and was later completed on --resume
                        appears TWICE in the append-only JSONL. Keep the last
                        usable copy so a recovered cell does not also leave its
                        blank predecessor behind.
    """
    raw = [json.loads(l) for l in open(jsonl, encoding="utf-8") if l.strip()]
    kept, dropped = {}, 0
    for r in raw:
        if not r.get("ok") or not (r.get("ai_content") or "").strip():
            dropped += 1
            continue
        kept[(r.get("model"), r.get("style_id"), r.get("source_idx"))] = r
    rows = list(kept.values())
    if dropped:
        print(f"  skipped {dropped} unfinished/blank row(s) — not written to CSV")
    if len(raw) - dropped != len(rows):
        print(f"  collapsed {len(raw) - dropped - len(rows)} duplicate cell(s) "
              f"(same model/style/source retried)")
    if mode == "lean":
        cols = LEAN_COLS
    else:
        extra = sorted({k for r in rows for k in r if k not in COL_ORDER})
        cols = COL_ORDER + extra
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for i, r in enumerate(rows, 1):
            r["row_id"] = i
            w.writerow({c: r.get(c, "") for c in cols})
    print(f"\nwrote {path}  ({len(rows)} rows x {len(cols)} columns, {mode})")
    if mode == "lean":
        print("  every other field is in the JSONL; "
              f"`--out {os.path.basename(path)[:-4]} --rebuild --columns full` "
              "expands it with no API calls")


def report(jsonl, elapsed, out_csv):
    rows = [json.loads(l) for l in open(jsonl, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if r.get("ok")]
    print("\n" + "=" * 118)
    print("DRY-RUN SUMMARY")
    print("=" * 118)
    hdr = f"{'model':32s} {'S':>2} {'n':>4} {'acc%':>6} {'copy%':>6} {'lenR':>6} {'medR':>6} " \
          f"{'L30%':>6} {'numR':>6} {'sm':>5} {'c/tok':>6} {'fp/art':>7} {'s':>6}"
    print(hdr); print("-" * 118)

    def block(sub, label, sid=""):
        if not sub:
            return
        lr = sorted(r["len_ratio"] for r in sub if r.get("len_ratio"))
        nr = [r["number_recall"] for r in sub if r.get("number_recall") is not None]
        ct = [r["chars_per_token"] for r in sub if r.get("chars_per_token")]
        print(f"{label:32s} {sid:>2} {len(sub):4d} "
              f"{100*sum(1 for r in sub if r.get('accepted'))/len(sub):6.1f} "
              f"{100*sum(1 for r in sub if r.get('near_copy'))/len(sub):6.1f} "
              f"{np.mean(lr) if lr else 0:6.2f} {np.median(lr) if lr else 0:6.2f} "
              f"{100*sum(1 for r in sub if r.get('len_ok_30'))/len(sub):6.1f} "
              f"{np.mean(nr) if nr else 0:6.2f} "
              f"{np.mean([r.get('style_markers', 0) for r in sub]):5.1f} "
              f"{np.mean(ct) if ct else 0:6.2f} "
              f"{np.mean([r.get('fp_total_edits', 0) for r in sub]):7.1f} "
              f"{np.mean([r.get('latency_s', 0) for r in sub]):6.1f}")

    for m in sorted({r["model"] for r in ok}):
        block([r for r in ok if r["model"] == m], m.split("/")[-1][:32])
        for s in sorted({r["style_id"] for r in ok if r["model"] == m}):
            block([r for r in ok if r["model"] == m and r["style_id"] == s], "    style", str(s))

    print("\nrejection causes:")
    causes = {}
    for r in rows:
        causes[r.get("reject_reason", "?")] = causes.get(r.get("reject_reason", "?"), 0) + 1
    for k, v in sorted(causes.items(), key=lambda x: -x[1]):
        print(f"  {k:24s} {v:5d}  ({100*v/len(rows):.1f}%)")

    # ---- detectability: how far does the AI class sit from the human classes? --
    bp = _data("style_baseline.json")
    if os.path.exists(bp):
        base = json.load(open(bp, encoding="utf-8"))
        acc = [r for r in ok if r.get("accepted")]
        if acc:
            print(f"\ndetectability check on the {len(acc)} ACCEPTED rows")
            print("  a feature where AI differs from BOTH human classes is a shortcut")
            print("  BanglaBERT will take instead of learning style.")
            print("  [=] length-normalised, directly comparable.")
            print("  [~] raw per-article count -- confounded by article length, since the")
            print("      generated sample is not length-matched to the full corpus. Read the")
            print("      direction, not the magnitude.")
            print(f"\n  {'':1s} {'feature':22s} {'REAL':>9} {'H-FAKE':>9} {'AI':>9} {'vs REAL':>9}")
            # (column, normalised?) -- normalised features are the ones to act on
            MAP = [("paras", "d_paras", False), ("sents", "d_sents", False),
                   ("mean_sent_words", "d_mean_sent_words", True),
                   ("mean_word_chars", "d_mean_word_chars", True),
                   ("type_token_ratio", "d_type_token_ratio", True),
                   ("bn_digit_share", "d_bn_digit_share", True),
                   ("single_newline", "d_single_newline", False),
                   ("ch_em_dash", "d_ch_em_dash", False),
                   ("ch_nb_hyphen", "d_ch_nb_hyphen", False),
                   ("md_bold", "d_md_bold", False)]
            for feat, col, norm in MAP:
                vals = [r[col] for r in acc if r.get(col) is not None]
                if not vals:
                    continue
                ai = float(np.mean(vals))
                rv = base["real"].get(feat, {}).get("mean")
                hv = base["human_fake"].get(feat, {}).get("mean")
                if rv is None:
                    continue
                delta = "same" if abs(ai - rv) < 1e-9 else f"{ai - rv:+.3f}"
                print(f"  {'=' if norm else '~':1s} {feat:22s} {rv:9.3f} "
                      f"{hv if hv is not None else 0:9.3f} {ai:9.3f} {delta:>9}")
    else:
        print("\n(run corpus_style_baseline.py to enable the detectability check)")

    print(f"\nelapsed {elapsed/60:.1f} min   rows -> {out_csv}")
    print("measured calibration factors to fold into CALIB_SEED:")
    for m in sorted({r["model"] for r in ok}):
        lr = [r["len_ratio"] for r in ok if r["model"] == m and r.get("len_ratio")
              and not r.get("repetition_loop")]
        if lr:
            med = float(np.median(lr))
            cur = next((r["calib_factor"] for r in ok if r["model"] == m
                        and r.get("calib_factor")), 1.0)
            print(f"  {m:40s} median lr {med:.3f}  ->  {cur / med:.3f}")


def run(**kw):
    """Notebook entry point — argparse would swallow Jupyter's own argv.

        import generate_aifake as g
        g.run(articles=100, models=["openai/gpt-oss-20b",
                                    "nvidia/nemotron-3-super-120b-a12b"])

    Any long-form flag works as a keyword: articles, models, styles, out,
    resume, calibrate_n, max_retries, temp_jitter, keep_newlines, freq_penalty,
    allow_contaminated, clean_list.
    """
    argv = []
    for k, v in kw.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                argv.append(flag)
        elif isinstance(v, (list, tuple)):
            argv += [flag] + [str(x) for x in v]
        else:
            argv += [flag, str(v)]
    return main(argv)


if __name__ == "__main__":
    main()
