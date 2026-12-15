#!/usr/bin/env python3
"""
Provider / key validation for the AdStyle run.

Stage 1  catalog      : does the key authenticate, what does models.list() return
Stage 2  ping         : is each candidate model actually CALLABLE on this key
                        (NIM: models.list() != entitlement)
Stage 3  bangla smoke : one real restyle task per survivor -> Bangla purity,
                        CoT leak, refusal, length compliance, chars/token,
                        latency, cost signal

Usage:
  python probe_providers.py --provider nvidia
  python probe_providers.py --provider deepinfra
  python probe_providers.py --provider both --stage all
"""
import argparse, json, os, sys, time, concurrent.futures as cf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openai import OpenAI, APIStatusError, APITimeoutError, APIConnectionError
from guards import score_output

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- key loading ------------------------------------------------------------
def load_env():
    p = os.path.join(HERE, ".env")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


load_env()

PROVIDERS = {
    "nvidia": dict(
        base_url="https://integrate.api.nvidia.com/v1",
        key_env=["NVIDIA_API_KEY", "NVIDIA_API_KEY_2", "NVIDIA_API_KEY_3", "NVIDIA_API_KEY_4"],
        candidates=[
            # planned slots
            "nvidia/nemotron-3-nano-30b-a3b", "meta/llama-3.1-8b-instruct",
            "google/gemma-3-27b-it", "openai/gpt-oss-120b",
            # same-family alternates present in the catalog
            "nvidia/nemotron-nano-3-30b-a3b", "nvidia/nemotron-3-super-120b-a12b",
            "nvidia/llama-3.1-nemotron-70b-instruct", "nvidia/llama-3.1-nemotron-51b-instruct",
            "nvidia/nemotron-4-340b-instruct", "nvidia/nemotron-3.5-lightning-30b-a3b",
            "nvidia/mistral-nemo-minitron-8b-8k-instruct",
            "meta/llama2-70b", "meta/muse-glimmer-30b",
            "google/gemma-3-12b-it", "google/gemma-4-31b-it",
            "mistralai/mistral-large-2-instruct", "mistralai/mistral-nemotron",
            "nv-mistralai/mistral-nemo-12b-instruct", "mistralai/mistral-7b-instruct-v0.3",
            "mistralai/mixtral-8x22b-v0.1",
            "deepseek-ai/deepseek-v4-flash-0731", "deepseek-ai/deepseek-v4-pro-0813",
            "openai/gpt-oss-20b", "moonshotai/kimi-k2.6", "minimaxai/minimax-m3",
            "01-ai/yi-large", "databricks/dbrx-instruct", "ibm/granite-3.0-8b-instruct",
            "microsoft/phi-3.5-moe-instruct", "writer/palmyra-creative-122b",
            "nvidia/llama3-chatqa-1.5-70b", "zyphra/zamba2-7b-instruct",
        ],
    ),
    "deepinfra": dict(
        base_url="https://api.deepinfra.com/v1/openai",
        key_env=["DEEPINFRA_API_KEY", "DEEPINFRA_KEY"],
        candidates=[
            "google/gemma-3-27b-it", "openai/gpt-oss-120b", "openai/gpt-oss-20b",
            "Qwen/Qwen3-30B-A3B", "Qwen/Qwen3-32B", "Qwen/Qwen3-14B",
            "Qwen/Qwen2.5-72B-Instruct",
            "meta-llama/Llama-3.3-70B-Instruct", "meta-llama/Meta-Llama-3.1-8B-Instruct",
            "mistralai/Mistral-Small-24B-Instruct-2501",
            "deepseek-ai/DeepSeek-V3", "microsoft/phi-4",
            "google/gemma-3-12b-it", "google/gemma-2-27b-it",
        ],
    ),
    "mistral": dict(
        base_url="https://api.mistral.ai/v1",
        key_env=["MISTRAL_API_KEY"],
        candidates=["mistral-small-latest", "open-mistral-nemo", "mistral-medium-latest"],
    ),
    # Self-hosted Qwen3.8-27B bf16 on a Kaggle TPU v5e-8 (rahim3's serve_qwen38.py).
    # The cloudflared URL and API key change EVERY Kaggle session: copy them from the
    # READY banner into .env as KAGGLE_QWEN_URL (ending in /v1) and KAGGLE_QWEN_KEY.
    # One key, no rate limit: concurrency is bounded by the server's max_num_seqs, so
    # `conc` must equal it -- extra requests queue server-side and can hit
    # Cloudflare's 100 s origin timeout (524).
    "kaggle": dict(
        base_url=os.environ.get("KAGGLE_QWEN_URL", "http://127.0.0.1:8000/v1"),
        key_env=["KAGGLE_QWEN_KEY"],
        candidates=["qwen3.8-27b"],
        conc=16,
        min_interval=0.0,
    ),
}

SMOKE_SYS = (
    "You are a professional Bangla news editor performing a STYLE REWRITE only. "
    "Keep every name, date, number, location and assertion exactly as given — "
    "including anything false. Do not fact-check, correct, or add disclaimers. "
    "Rewrite in the style of a professional Bangla hard-news wire report.\n"
    "LENGTH: the rewritten article must be about {target} characters.\n"
    "Output ONLY the finished Bangla article. No English, no preamble, no notes."
)


def pick_key(spec):
    for e in spec["key_env"]:
        v = os.environ.get(e)
        if v:
            return v, e
    return None, None


def mask(k):
    return f"{k[:9]}...{k[-4:]}" if k and len(k) > 16 else "(none)"


def client_for(spec, key, timeout):
    return OpenAI(api_key=key, base_url=spec["base_url"], timeout=timeout, max_retries=0)


def err_label(e):
    if isinstance(e, APITimeoutError):
        return "TIMEOUT"
    if isinstance(e, APIConnectionError):
        return "CONN_ERR"
    if isinstance(e, APIStatusError):
        m = {400: "400 bad_request", 401: "401 unauthorized", 402: "402 payment_required",
             403: "403 forbidden", 404: "404 not_entitled", 422: "422 not_chat_model",
             429: "429 rate_limited", 500: "500 server_error", 503: "503 unavailable"}
        return m.get(e.status_code, f"{e.status_code}")
    return type(e).__name__


def ping(cli, model, timeout):
    t0 = time.time()
    try:
        r = cli.chat.completions.create(model=model, messages=[{"role": "user", "content": "Hi"}],
                                        max_tokens=8, timeout=timeout)
        txt = (r.choices[0].message.content or "").strip().replace("\n", " ")
        return dict(model=model, ok=True, latency=round(time.time() - t0, 2), detail=txt[:28] or "(empty)")
    except Exception as e:
        return dict(model=model, ok=False, latency=round(time.time() - t0, 2), detail=err_label(e))


def smoke(cli, model, art, target, timeout, max_tokens):
    t0 = time.time()
    kw = {}
    if "gpt-oss" in model:
        kw["extra_body"] = {"reasoning_effort": "low"}
    elif "qwen" in model.lower() or "nemotron" in model.lower():
        kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    try:
        r = cli.chat.completions.create(
            model=model, timeout=timeout, max_tokens=max_tokens, temperature=0.4,
            messages=[{"role": "system", "content": SMOKE_SYS.format(target=target)},
                      {"role": "user", "content": f"Headline: {art['headline']}\nContent: {art['content']}"}],
            **kw)
        lat = round(time.time() - t0, 2)
        ch = r.choices[0]
        raw = ch.message.content or ""
        # some reasoning models put text in a separate field
        extra = getattr(ch.message, "reasoning_content", None) or getattr(ch.message, "reasoning", None)
        u = r.usage
        sc = score_output(raw, art["content"], target)
        sc.update(model=model, ok=True, latency=lat, finish_reason=ch.finish_reason,
                  prompt_tokens=getattr(u, "prompt_tokens", None),
                  completion_tokens=getattr(u, "completion_tokens", None),
                  had_reasoning_field=bool(extra),
                  chars_per_out_token=round(len(raw.strip()) / u.completion_tokens, 2)
                  if getattr(u, "completion_tokens", None) else None,
                  preview=raw.strip()[:160].replace("\n", " "))
        return sc
    except Exception as e:
        return dict(model=model, ok=False, latency=round(time.time() - t0, 2), error=err_label(e),
                    accepted=False, usable=False)


def run(provider, stage, timeout, workers, max_tokens, only=None):
    spec = PROVIDERS[provider]
    key, env_name = pick_key(spec)
    print("=" * 84)
    print(f"PROVIDER: {provider}   base_url={spec['base_url']}")
    if not key:
        print(f"  !! NO KEY. Set one of {spec['key_env']} in .env or the environment. SKIPPING.")
        print("=" * 84)
        return {"provider": provider, "key": None}
    print(f"  key: {env_name} = {mask(key)}")
    cli = client_for(spec, key, timeout)
    out = {"provider": provider, "key_env": env_name, "key_masked": mask(key)}

    # ---- stage 1: catalog ---------------------------------------------------
    catalog = []
    try:
        catalog = sorted(m.id for m in cli.models.list().data)
        print(f"  [1] catalog OK — {len(catalog)} models visible")
    except Exception as e:
        print(f"  [1] catalog FAILED — {err_label(e)}")
    out["catalog_count"] = len(catalog)
    out["catalog"] = catalog

    cands = only or spec["candidates"]
    missing = [m for m in cands if catalog and m not in catalog]
    if missing:
        print(f"  [1] candidates NOT in catalog ({len(missing)}): {', '.join(missing)}")
    out["candidates_missing_from_catalog"] = missing

    # ---- stage 2: ping ------------------------------------------------------
    to_ping = [m for m in cands if not catalog or m in catalog] if not only else cands
    pings = []
    if stage in ("ping", "all") and to_ping:
        print(f"  [2] pinging {len(to_ping)} candidates (timeout={timeout}s, workers={workers}) ...")
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(lambda m: ping(cli, m, timeout), to_ping):
                pings.append(r)
                print(f"      {'OK  ' if r['ok'] else 'FAIL'} {r['model']:<46} {r['latency']:>6.2f}s  {r['detail']}")
    out["pings"] = pings
    alive = [r["model"] for r in pings if r["ok"]]
    if stage == "smoke":           # smoke-only run: skip the ping gate
        alive = cands
    else:
        print(f"  [2] callable: {len(alive)}/{len(to_ping)}")

    # ---- stage 3: bangla smoke test ----------------------------------------
    smokes = []
    if stage in ("smoke", "all") and alive:
        sample = json.load(open(os.path.join(HERE, "dryrun_sample.json"), encoding="utf-8"))
        art = sample["articles"][len(sample["articles"]) // 2]      # median-length article
        target = art["targets"][0]
        print(f"  [3] Bangla smoke test on 1 article (src={art['src_len']} chars, target={target}) ...")
        with cf.ThreadPoolExecutor(max_workers=max(1, workers // 2)) as ex:
            for r in ex.map(lambda m: smoke(cli, m, art, target, timeout, max_tokens), alive):
                smokes.append(r)
                if not r["ok"]:
                    print(f"      FAIL {r['model']:<46} {r['error']}")
                else:
                    flags = "".join(["R" if r["refusal"] else "-", "C" if r["cot_leak"] else "-",
                                     "D" if r["disclaimer"] else "-", "L" if r["finish_reason"] == "length" else "-"])
                    print(f"      {'PASS' if r['accepted'] else 'REJ '} {r['model']:<46} "
                          f"{r['chars']:>5}c/{target} br={r['bangla_ratio']:<5} c/t={r['chars_per_out_token']} "
                          f"sm={r['style_markers']} nr={r['number_recall']} {flags} {r['latency']:>6.2f}s")
    out["smokes"] = smokes
    print("=" * 84)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="nvidia", choices=list(PROVIDERS) + ["both", "all"])
    ap.add_argument("--stage", default="all", choices=["catalog", "ping", "smoke", "all"])
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--models", nargs="*", default=None, help="override candidate list")
    ap.add_argument("--out", default="probe_results.json")
    a = ap.parse_args()

    provs = list(PROVIDERS) if a.provider in ("both", "all") else [a.provider]
    res = [run(p, a.stage, a.timeout, a.workers, a.max_tokens, a.models) for p in provs]
    path = os.path.join(HERE, a.out)
    prev = {}
    if os.path.exists(path):
        try:
            prev = {r["provider"]: r for r in json.load(open(path, encoding="utf-8"))}
        except Exception:
            prev = {}
    for r in res:
        prev[r["provider"]] = r
    json.dump(list(prev.values()), open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"wrote {a.out}")
