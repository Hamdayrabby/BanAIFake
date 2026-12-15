"""Reproduce BanAIFake Data-in-Brief Section 4.9 / Table 6 classical baselines.

Runs on the Zenodo v1.0.2 Parquet release (`data/real.parquet`, `data/human_fake.parquet`,
`data/ai_fake/*.parquet`), unzipped from `BanAIFake_data.zip`:
  - Text field: `headline + " " + content_clean` for Real and Human-Fake; `ai_content` for AI-Fake.
  - Uses the released cluster-grouped `split` column (`train` / `val` / `test`).
  - Drops the 8 validation/test human-fake `source_idx` identified in the post-cleaning
    cross-split audit (`50797, 50808, 50847, 50935, 51136, 53670, 54160, 56438`) and
    all of their AI rewrites, leaving 8,049 articles per class (16,923 train / 3,612 val / 3,612 test).
  - Filters AI rows to accepted, non-truncated rewrites (`accepted == True`,
    `finish_reason != "length"`, `truncated_uniform == False`) and samples equally across
    the 6 generators (`SEED = 42`).
  - Evaluates Surface-7 + LogisticRegression and Word (1-2, 25k) + Char (3-5, 25k) TF-IDF
    (`min_df=2`, `sublinear_tf=True`) with MultinomialNB, ComplementNB, LogisticRegression,
    SGDClassifier, LinearSVC, and RidgeClassifier under Unicode NFC, plus an unnormalised
    Raw LinearSVC ablation, with 1,000-resample bootstrap 95% CIs and source-weighted Macro-F1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import unicodedata
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.special import softmax
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import LinearSVC

MODELS: list[str] = [
    "gpt-oss-20b",
    "mistral-ministral-8b",
    "qwen38-27b",
    "deepseek-v4-flash",
    "gemma-4-26b",
    "gemini-35-flash-lite",
]

MODEL_DISPLAY: dict[str, str] = {
    "gpt-oss-20b": "gpt-oss-20b",
    "mistral-ministral-8b": "Ministral-8B",
    "qwen38-27b": "Qwen3.8-27B",
    "deepseek-v4-flash": "DeepSeek-V4-Flash",
    "gemma-4-26b": "Gemma-4-26B",
    "gemini-35-flash-lite": "Gemini-3.5-Flash-Lite",
}

DROPPED_VAL_TEST_FAKE_IDS: frozenset[int] = frozenset({
    50797, 50808, 50847, 50935, 51136, 53670, 54160, 56438
})

TFIDF_ALGO_NAMES: list[str] = [
    "MultinomialNB",
    "ComplementNB",
    "LogisticRegression",
    "SGDClassifier",
    "LinearSVC",
    "RidgeClassifier",
]

_SENT_RE = re.compile(r"[।.!?]+")
_PUNCT = set("।.,!?;:'\"-—–()[]{}‘’“”")
_DIGITS = set("0123456789০১২৩৪৫৬৭৮৯")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce BanAIFake Sec 4.9 / Table 6 classical baselines from Zenodo v1.0.2 Parquet files."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Path to unzipped Zenodo `data/` directory containing real.parquet, human_fake.parquet, and ai_fake/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/baselines"),
        help="Directory where CSV/JSON evaluation outputs are written.",
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        default="test",
        choices=["val", "validation", "test"],
        help="Evaluation split (`test` for Table 6; `val` or `validation` for validation diagnostics).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--max-word-feats", type=int, default=25000, help="Word TF-IDF max_features (default: 25000).")
    parser.add_argument("--max-char-feats", type=int, default=25000, help="Char TF-IDF max_features (default: 25000).")
    parser.add_argument("--min-df", type=int, default=2, help="TF-IDF min_df (default: 2).")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Bootstrap resamples for 95%% CI (default: 1000).")
    parser.add_argument(
        "--keep-near-dupes",
        action="store_true",
        help="Do not drop the 8 val/test human-fake IDs and their rewrites (diagnostic only).",
    )
    parser.add_argument(
        "--include-binary",
        action="store_true",
        help="Also run binary Human-Fake vs AI-Fake and Real vs AI-Fake suites.",
    )
    return parser.parse_args()


def _normalize_split_col(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().replace({"validation": "val"})


def _text_hash(text: str) -> str:
    return hashlib.blake2b(str(text).encode("utf-8"), digest_size=16).hexdigest()


def load_v102_pools(data_dir: Path, drop_val_test_dupes: bool = True) -> dict[str, pd.DataFrame]:
    """Load real, human_fake, and accepted non-truncated ai_fake Parquet pools."""
    real_path = data_dir / "real.parquet"
    human_path = data_dir / "human_fake.parquet"
    ai_dir = data_dir / "ai_fake"

    for req in [real_path, human_path, ai_dir]:
        if not req.exists():
            raise FileNotFoundError(
                f"Missing {req}. Unzip `BanAIFake_data.zip` from Zenodo (DOI 10.5281/zenodo.25157151) "
                f"and pass `--data-dir <path/to/data>`."
            )

    real_df = pd.read_parquet(
        real_path,
        columns=["real_idx", "headline", "content_clean", "split", "in_balanced"],
    )
    real_df["split"] = _normalize_split_col(real_df["split"])
    real_df["text"] = (
        real_df["headline"].fillna("").astype(str).str.strip()
        + " "
        + real_df["content_clean"].fillna("").astype(str).str.strip()
    ).str.strip()
    real_df["source_idx"] = real_df["real_idx"].astype(int)
    real_bal = real_df[real_df["in_balanced"].astype(bool)].copy()

    human_df = pd.read_parquet(
        human_path,
        columns=["source_idx", "headline", "content_clean", "split"],
    )
    human_df["split"] = _normalize_split_col(human_df["split"])
    human_df["source_idx"] = human_df["source_idx"].astype(int)
    if drop_val_test_dupes:
        human_df = human_df[~human_df["source_idx"].isin(DROPPED_VAL_TEST_FAKE_IDS)].copy()
    human_df["text"] = (
        human_df["headline"].fillna("").astype(str).str.strip()
        + " "
        + human_df["content_clean"].fillna("").astype(str).str.strip()
    ).str.strip()

    ai_parts: list[pd.DataFrame] = []
    for model_name in MODELS:
        pq_path = ai_dir / f"{model_name}.parquet"
        if not pq_path.exists():
            raise FileNotFoundError(f"Missing AI-fake Parquet file: {pq_path}")
        df_m = pd.read_parquet(pq_path)
        df_m["split"] = _normalize_split_col(df_m["split"])
        df_m["source_idx"] = df_m["source_idx"].astype(int)
        if "model_folder" not in df_m.columns:
            df_m["model_folder"] = model_name

        mask = df_m["accepted"].astype(bool)
        if "finish_reason" in df_m.columns:
            mask &= df_m["finish_reason"].fillna("") != "length"
        if "truncated_uniform" in df_m.columns:
            mask &= ~df_m["truncated_uniform"].astype(bool)
        if drop_val_test_dupes:
            mask &= ~df_m["source_idx"].isin(DROPPED_VAL_TEST_FAKE_IDS)

        df_m = df_m[mask].copy()
        df_m["text"] = df_m["ai_content"].fillna("").astype(str).str.strip()
        df_m = df_m[df_m["text"].str.len() > 0].copy()
        df_m["model"] = df_m["model_folder"].astype(str)
        ai_parts.append(df_m[["source_idx", "split", "text", "model"]])

    ai_df = pd.concat(ai_parts, ignore_index=True)

    print(
        f"Loaded v1.0.2 pools | Real (all): {len(real_df):,} | Real (in_balanced): {len(real_bal):,} | "
        f"Human-Fake: {len(human_df):,} | AI-Fake (accepted, non-truncated): {len(ai_df):,}"
    )
    print("  AI rows per generator:", ai_df["model"].value_counts().reindex(MODELS).to_dict())
    return {"real_all": real_df, "real_balanced": real_bal, "human": human_df, "ai": ai_df}


def check_split_leakage(frames: dict[str, pd.DataFrame], label: str) -> None:
    """Verify zero cross-split source_idx/real_idx overlap and zero exact-text overlap."""
    splits = ("train", "val", "test")
    for cls_name, mask_fn in [
        ("real", lambda df: df["model"] == "real"),
        ("fake_or_ai", lambda df: df["model"] != "real"),
    ]:
        ids_by_split = {s: set(frames[s].loc[mask_fn(frames[s]), "source_idx"]) for s in splits}
        assert not (ids_by_split["train"] & ids_by_split["val"]), f"LEAKAGE ({cls_name}): train/val ID overlap in {label}"
        assert not (ids_by_split["train"] & ids_by_split["test"]), f"LEAKAGE ({cls_name}): train/test ID overlap in {label}"
        assert not (ids_by_split["val"] & ids_by_split["test"]), f"LEAKAGE ({cls_name}): val/test ID overlap in {label}"

    hashes_by_split = {s: set(frames[s]["text"].map(_text_hash)) for s in splits}
    assert not (hashes_by_split["train"] & hashes_by_split["val"]), f"LEAKAGE: train/val text overlap in {label}"
    assert not (hashes_by_split["train"] & hashes_by_split["test"]), f"LEAKAGE: train/test text overlap in {label}"
    assert not (hashes_by_split["val"] & hashes_by_split["test"]), f"LEAKAGE: val/test text overlap in {label}"
    print(f"  [Leakage PASS] {label}: 0 cross-split ID overlap, 0 cross-split exact-text overlap.")


def sample_balanced_ai(ai_df: pd.DataFrame, target_n: int, seed: int, label_id: int) -> pd.DataFrame:
    """Sample `target_n` accepted AI rows as equally as possible across the 6 generators."""
    base_k, rem = divmod(target_n, len(MODELS))
    parts: list[pd.DataFrame] = []
    for idx, model_name in enumerate(MODELS):
        k = base_k + (1 if idx < rem else 0)
        sub = ai_df[ai_df["model"] == model_name]
        if len(sub) < k:
            raise ValueError(f"Insufficient accepted rows for {model_name}: needed {k}, found {len(sub)}")
        parts.append(sub.sample(n=k, random_state=seed + idx)[["source_idx", "text", "model"]])
    return pd.concat(parts, ignore_index=True).assign(label=label_id)


def build_3class_frames(pools: dict[str, pd.DataFrame], seed: int = 42) -> dict[str, pd.DataFrame]:
    """Build balanced 3-class splits (8,049/class: 16,923 train / 3,612 val / 3,612 test)."""
    frames: dict[str, pd.DataFrame] = {}
    for offset, sn in enumerate(("train", "val", "test")):
        h = pools["human"][pools["human"]["split"] == sn][["source_idx", "text"]].assign(model="human_fake", label=1)
        r_pool = pools["real_balanced"][pools["real_balanced"]["split"] == sn][["source_idx", "text"]]
        if len(r_pool) < len(h):
            raise ValueError(f"Insufficient balanced real rows in {sn}: needed {len(h)}, found {len(r_pool)}")
        r = r_pool.sample(n=len(h), random_state=seed + 10 * offset).assign(model="real", label=0)
        ai_split = pools["ai"][pools["ai"]["split"] == sn]
        a = sample_balanced_ai(ai_split, len(h), seed + 300 + 100 * offset, label_id=2)
        frames[sn] = pd.concat([r, h, a], ignore_index=True)
    check_split_leakage(frames, "TaskA_3Class_v1.0.2")
    return frames


def build_fake_vs_ai_frames(pools: dict[str, pd.DataFrame], seed: int = 42) -> dict[str, pd.DataFrame]:
    """Build balanced binary Human-Fake vs Accepted AI-Fake splits."""
    frames: dict[str, pd.DataFrame] = {}
    for offset, sn in enumerate(("train", "val", "test")):
        h = pools["human"][pools["human"]["split"] == sn][["source_idx", "text"]].assign(model="human_fake", label=0)
        ai_split = pools["ai"][pools["ai"]["split"] == sn]
        a = sample_balanced_ai(ai_split, len(h), seed + 200 + 100 * offset, label_id=1)
        frames[sn] = pd.concat([h, a], ignore_index=True)
    check_split_leakage(frames, "TaskB_HumanFake_vs_AI_v1.0.2")
    return frames


def build_real_vs_ai_frames(pools: dict[str, pd.DataFrame], seed: int = 42) -> dict[str, pd.DataFrame]:
    """Build balanced binary Real vs Accepted AI-Fake splits (matched to real_balanced or up to AI capacity)."""
    frames: dict[str, pd.DataFrame] = {}
    for offset, sn in enumerate(("train", "val", "test")):
        r_pool = pools["real_all"][pools["real_all"]["split"] == sn][["source_idx", "text"]].assign(model="real", label=0)
        ai_split = pools["ai"][pools["ai"]["split"] == sn]
        max_ai_equal = min(int((ai_split["model"] == m).sum()) for m in MODELS) * len(MODELS)
        n_target = min(len(r_pool), max_ai_equal)
        r = r_pool.sample(n=n_target, random_state=seed + 20 * offset)
        a = sample_balanced_ai(ai_split, n_target, seed + 100 * offset, label_id=1)
        frames[sn] = pd.concat([r, a], ignore_index=True)
    check_split_leakage(frames, "TaskC_Real_vs_AI_v1.0.2")
    return frames


def normalize_texts(texts: pd.Series | list[str], nfc: bool = True) -> list[str]:
    if nfc:
        return [unicodedata.normalize("NFC", str(s)) for s in texts]
    return [str(s) for s in texts]


def extract_surface_features(texts: list[str]) -> np.ndarray:
    """Extract the 7 surface-level stylistic features (Surface-7)."""
    arr = np.zeros((len(texts), 7), dtype=np.float64)
    for idx, s in enumerate(texts):
        words = s.split()
        sents = max(len([seg for seg in _SENT_RE.split(s) if seg.strip()]), 1)
        arr[idx] = [
            len(s),
            len(words),
            len(words) / sents,
            sum(c in _DIGITS for c in s) / max(len(s), 1),
            sum(c in _PUNCT for c in s),
            s.count("।"),
            s.count(","),
        ]
    return arr


def fit_tfidf(
    train_texts: pd.Series | list[str],
    *,
    nfc: bool,
    max_word_feats: int,
    max_char_feats: int,
    min_df: int,
):
    tr = normalize_texts(train_texts, nfc=nfc)
    vec_word = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_word_feats,
        min_df=min_df,
        sublinear_tf=True,
    )
    vec_char = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=max_char_feats,
        min_df=min_df,
        sublinear_tf=True,
    )
    X_tr = hstack([vec_word.fit_transform(tr), vec_char.fit_transform(tr)]).tocsr()
    return (vec_word, vec_char), X_tr


def transform_tfidf(vecs, texts: pd.Series | list[str], *, nfc: bool):
    vec_word, vec_char = vecs
    te = normalize_texts(texts, nfc=nfc)
    return hstack([vec_word.transform(te), vec_char.transform(te)]).tocsr()


def make_tfidf_classifier(name: str, seed: int = 42):
    if name == "MultinomialNB":
        return MultinomialNB(alpha=0.5)
    if name == "ComplementNB":
        return ComplementNB(alpha=0.5)
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", random_state=seed)
    if name == "SGDClassifier":
        return SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=1000, class_weight="balanced", random_state=seed)
    if name == "LinearSVC":
        return LinearSVC(C=1.0, class_weight="balanced", random_state=seed)
    if name == "RidgeClassifier":
        return RidgeClassifier(alpha=1.0, class_weight="balanced", random_state=seed)
    raise ValueError(f"Unknown algorithm: {name}")


def predict_with_scores(clf, X_eval, n_classes: int):
    y_pred = clf.predict(X_eval)
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X_eval)
        y_score = probs[:, 1] if n_classes == 2 else probs
    elif hasattr(clf, "decision_function"):
        dec = clf.decision_function(X_eval)
        y_score = dec if n_classes == 2 else softmax(dec, axis=1)
    else:
        y_score = None
    return y_pred, y_score


def source_weights(df: pd.DataFrame) -> np.ndarray:
    counts = df.groupby(["label", "source_idx"])["label"].transform("count").astype(float)
    return (1.0 / counts).to_numpy()


def evaluate_full(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray | None,
    df_eval: pd.DataFrame,
    class_names: list[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    n_classes = len(class_names)
    labels = list(range(n_classes))
    w_src = source_weights(df_eval)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    p_mac, r_mac, f_mac, _ = precision_recall_fscore_support(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    _, _, f_w, _ = precision_recall_fscore_support(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
    f_src = float(f1_score(y_true_arr, y_pred_arr, average="macro", sample_weight=w_src, zero_division=0))

    if y_score is None:
        roc_micro = float("nan")
    elif n_classes == 2:
        roc_micro = float(roc_auc_score(y_true_arr, y_score))
    else:
        y_bin = label_binarize(y_true_arr, classes=labels)
        roc_micro = float(roc_auc_score(y_bin, y_score, average="micro"))

    rng = np.random.RandomState(seed)
    n_rows = len(y_true_arr)
    row_f1s = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.randint(0, n_rows, size=n_rows)
        row_f1s[b] = f1_score(y_true_arr[idx], y_pred_arr[idx], average="macro", zero_division=0)

    src_ids = df_eval["source_idx"].to_numpy()
    uniq_srcs = np.unique(src_ids)
    src_to_idx = {s: np.where(src_ids == s)[0] for s in uniq_srcs}
    n_srcs = len(uniq_srcs)
    src_f1s = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled = uniq_srcs[rng.randint(0, n_srcs, size=n_srcs)]
        idx = np.concatenate([src_to_idx[s] for s in sampled])
        src_f1s[b] = f1_score(y_true_arr[idx], y_pred_arr[idx], average="macro", sample_weight=w_src[idx], zero_division=0)

    return {
        "accuracy": acc,
        "macro_precision": float(p_mac),
        "macro_recall": float(r_mac),
        "macro_f1": float(f_mac),
        "ci_low": float(np.percentile(row_f1s, 2.5)),
        "ci_high": float(np.percentile(row_f1s, 97.5)),
        "weighted_f1": float(f_w),
        "macro_f1_source_weighted": f_src,
        "ci_low_source": float(np.percentile(src_f1s, 2.5)),
        "ci_high_source": float(np.percentile(src_f1s, 97.5)),
        "roc_auc_micro": roc_micro,
    }


def _log_row(
    rows: list[dict],
    task_tag: str,
    model_label: str,
    norm_tag: str,
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    met: dict[str, float],
    dur: float,
) -> None:
    rows.append({
        "Task": task_tag,
        "Model": model_label,
        "Text": norm_tag,
        "n_train": len(tr_df),
        "n_eval": len(ev_df),
        **met,
        "duration_s": dur,
    })
    print(
        f"[{task_tag}] {model_label:30s} ({norm_tag}) | "
        f"Acc={met['accuracy']:.4f} | "
        f"Macro-F1={met['macro_f1']:.4f} [{met['ci_low']:.4f}, {met['ci_high']:.4f}] | "
        f"Src-Wt={met['macro_f1_source_weighted']:.4f} | "
        f"AUC={met['roc_auc_micro']:.4f} | {dur:.1f}s"
    )


def run_suite(
    task_tag: str,
    frames: dict[str, pd.DataFrame],
    class_names: list[str],
    ai_label_id: int,
    eval_split: str,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr_df = frames["train"]
    ev_df = frames[eval_split]
    n_classes = len(class_names)
    rows: list[dict] = []
    preds: dict[str, np.ndarray] = {}

    # 1. Surface-7 + LogisticRegression (NFC)
    t0 = time.time()
    scaler = StandardScaler()
    X_tr_surf = scaler.fit_transform(extract_surface_features(normalize_texts(tr_df["text"], nfc=True)))
    X_ev_surf = scaler.transform(extract_surface_features(normalize_texts(ev_df["text"], nfc=True)))
    clf_surf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=args.seed)
    clf_surf.fit(X_tr_surf, tr_df["label"])
    yp_s, ys_s = predict_with_scores(clf_surf, X_ev_surf, n_classes)
    met_s = evaluate_full(ev_df["label"], yp_s, ys_s, ev_df, class_names, args.n_bootstrap, args.seed)
    _log_row(rows, task_tag, "Surface-7 + LogisticRegression", "NFC", tr_df, ev_df, met_s, round(time.time() - t0, 2))

    # 2. Six TF-IDF classifiers (NFC)
    t_vec = time.time()
    vecs_nfc, X_tr = fit_tfidf(
        tr_df["text"],
        nfc=True,
        max_word_feats=args.max_word_feats,
        max_char_feats=args.max_char_feats,
        min_df=args.min_df,
    )
    X_ev = transform_tfidf(vecs_nfc, ev_df["text"], nfc=True)
    vec_dur = time.time() - t_vec

    for name in TFIDF_ALGO_NAMES:
        t0 = time.time()
        clf = make_tfidf_classifier(name, args.seed).fit(X_tr, tr_df["label"])
        yp, ys = predict_with_scores(clf, X_ev, n_classes)
        preds[name] = yp
        met = evaluate_full(ev_df["label"], yp, ys, ev_df, class_names, args.n_bootstrap, args.seed)
        _log_row(rows, task_tag, f"TF-IDF + {name}", "NFC", tr_df, ev_df, met, round(vec_dur + (time.time() - t0), 2))

    # 3. Unnormalised Raw LinearSVC ablation
    t0 = time.time()
    vecs_raw, X_tr_raw = fit_tfidf(
        tr_df["text"],
        nfc=False,
        max_word_feats=args.max_word_feats,
        max_char_feats=args.max_char_feats,
        min_df=args.min_df,
    )
    X_ev_raw = transform_tfidf(vecs_raw, ev_df["text"], nfc=False)
    clf_raw = make_tfidf_classifier("LinearSVC", args.seed).fit(X_tr_raw, tr_df["label"])
    yp_raw, ys_raw = predict_with_scores(clf_raw, X_ev_raw, n_classes)
    preds["LinearSVC_Raw"] = yp_raw
    met_raw = evaluate_full(ev_df["label"], yp_raw, ys_raw, ev_df, class_names, args.n_bootstrap, args.seed)
    _log_row(rows, task_tag, "TF-IDF + LinearSVC", "Raw", tr_df, ev_df, met_raw, round(time.time() - t0, 2))

    # 4. Per-generator AI recall (LinearSVC NFC vs Raw)
    gen_rows: list[dict] = []
    for m in MODELS:
        mask = (ev_df["model"] == m).to_numpy()
        if not mask.any():
            continue
        r_nfc = float((preds["LinearSVC"][mask] == ai_label_id).mean())
        r_raw = float((preds["LinearSVC_Raw"][mask] == ai_label_id).mean())
        gen_rows.append({
            "Task": task_tag,
            "Generator": MODEL_DISPLAY[m],
            "Eval AI rows": int(mask.sum()),
            "Recall (NFC)": round(r_nfc, 4),
            "Recall (Raw)": round(r_raw, 4),
            "Delta (NFC - Raw)": round(r_nfc - r_raw, 4),
        })

    return pd.DataFrame(rows), pd.DataFrame(gen_rows)


def main() -> None:
    args = parse_args()
    eval_split = "val" if args.eval_split == "validation" else args.eval_split

    print(
        f"Environment | Python {sys.version.split()[0]} | scikit-learn {sklearn.__version__} | "
        f"seed={args.seed} | eval_split={eval_split}"
    )

    pools = load_v102_pools(args.data_dir, drop_val_test_dupes=not args.keep_near_dupes)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frames_3c = build_3class_frames(pools, seed=args.seed)
    print(
        f"[3-Class] train={len(frames_3c['train']):,} | val={len(frames_3c['val']):,} | "
        f"test={len(frames_3c['test']):,}"
    )

    all_res: dict[str, pd.DataFrame] = {}
    all_gen: dict[str, pd.DataFrame] = {}

    print("\n=== Task A: 3-Class (Real vs Human-Fake vs Accepted AI-Fake) ===")
    all_res["3class"], all_gen["3class"] = run_suite(
        "TaskA_3Class",
        frames_3c,
        ["real", "human_fake", "ai_fake"],
        ai_label_id=2,
        eval_split=eval_split,
        args=args,
    )

    if args.include_binary:
        frames_fa = build_fake_vs_ai_frames(pools, seed=args.seed)
        print(
            f"\n[Human-Fake vs AI] train={len(frames_fa['train']):,} | "
            f"val={len(frames_fa['val']):,} | test={len(frames_fa['test']):,}"
        )
        all_res["fake_vs_ai"], all_gen["fake_vs_ai"] = run_suite(
            "TaskB_HumanFake_vs_AI",
            frames_fa,
            ["human_fake", "ai_fake"],
            ai_label_id=1,
            eval_split=eval_split,
            args=args,
        )

        frames_ra = build_real_vs_ai_frames(pools, seed=args.seed)
        print(
            f"\n[Real vs AI] train={len(frames_ra['train']):,} | "
            f"val={len(frames_ra['val']):,} | test={len(frames_ra['test']):,}"
        )
        all_res["real_vs_ai"], all_gen["real_vs_ai"] = run_suite(
            "TaskC_Real_vs_AI",
            frames_ra,
            ["real", "ai_fake"],
            ai_label_id=1,
            eval_split=eval_split,
            args=args,
        )

    combined_res = pd.concat(all_res.values(), ignore_index=True)
    combined_gen = pd.concat(all_gen.values(), ignore_index=True)

    res_csv = args.output_dir / f"dib_baselines_{eval_split}_results.csv"
    gen_csv = args.output_dir / f"dib_baselines_{eval_split}_per_generator_recall.csv"
    summary_json = args.output_dir / f"dib_baselines_{eval_split}_summary.json"

    combined_res.to_csv(res_csv, index=False)
    combined_gen.to_csv(gen_csv, index=False)
    summary_json.write_text(
        json.dumps(
            {
                "eval_split": eval_split,
                "seed": args.seed,
                "drop_val_test_dupes": not args.keep_near_dupes,
                "split_counts_3class": {k: len(v) for k, v in frames_3c.items()},
                "results": combined_res.to_dict(orient="records"),
                "per_generator_recall": combined_gen.to_dict(orient="records"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Per-Generator AI-Fake Recall (3-Class) ===")
    print(all_gen["3class"].to_string(index=False))
    print(f"\nSaved results to {args.output_dir}")


if __name__ == "__main__":
    main()
