"""Draw the annotation sample and write one Excel sheet per annotator.

  python build_annotation_kit.py <deposit_dir>

Sample (main, test split): 100 real, 100 human-fake, 300 AI-fake (50 per model, styles balanced).
Pilot (val split): 10 real, 10 human-fake, 12 AI-fake (2 per model). Pilot items are not reused.
Rules: accepted AI rows only; text shown as released (content_clean / ai_content); sentence
punctuation present; 300-3,000 characters; no near-duplicate cluster appears twice, so no annotator
sees two versions of one story. Each annotator gets the items in a different random order.
"""
import os, sys
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

DEP = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 2026
MIN_CH, MAX_CH = 300, 3000
BLIND_ANNOTATORS = ["A1", "A2", "A3"]
PAIRED_ANNOTATORS = ["P1", "P2"]
PLAN = {"main": dict(split="test", real=100, human_fake=100, ai_per_model=50),
        "pilot": dict(split="val", real=10, human_fake=10, ai_per_model=2)}
MODELS = ["gpt-oss-20b", "mistral-ministral-8b", "qwen38-27b", "deepseek-v4-flash", "gemma-4-26b", "gemini-35-flash-lite"]
BLIND_Q = [("h_author", '"human,AI"', "Who wrote this? human / AI"),
           ("h_author_conf", '"1,2,3,4,5"', "How sure? 1 = guessing ... 5 = certain"),
           ("h_credibility", '"1,2,3,4,5"', "How believable as a news report? 1 = not at all ... 5 = completely"),
           ("h_fluency", '"1,2,3,4,5"', "How natural is the Bangla? 1 = very unnatural ... 5 = fully natural")]
PAIRED_Q = [("h_claims_kept", '"yes,partly,no"', "Does the rewrite keep every claim of the source?"),
            ("h_facts_added", '"yes,no"', "Does it add any fact not in the source?"),
            ("h_meaning_changed", '"yes,no"', "Did any name, number, date or speaker change?"),
            ("h_disclaimer", '"yes,no"', "Does it question, correct or warn about the claim?")]

rng = np.random.default_rng(SEED)
real = pd.read_parquet(os.path.join(DEP, "data", "real.parquet"))
hf = pd.read_parquet(os.path.join(DEP, "data", "human_fake.parquet"))
ai = pd.concat([pd.read_parquet(os.path.join(DEP, "data", "ai_fake", m + ".parquet"),
                                columns=["row_uid", "model_folder", "source_idx", "style_id", "split", "cluster_id",
                                         "ai_content", "accepted"]) for m in MODELS])
ok_len = lambda s: s.str.len().between(MIN_CH, MAX_CH)
has_punct = lambda s: s.str.contains("[।!?]")
real = real[ok_len(real.content_clean) & has_punct(real.content_clean)]
hf = hf[ok_len(hf.content_clean) & has_punct(hf.content_clean)]
ai = ai[ai.accepted & ok_len(ai.ai_content) & has_punct(ai.ai_content)]
src_text = dict(zip(hf.source_idx, hf.content_clean))
ai = ai[ai.source_idx.isin(src_text)]  # the paired check needs a usable source text


def take(df, n, used, cluster_col="cluster_id"):
    picked = []
    for i in rng.permutation(len(df)):
        row = df.iloc[i]
        if row[cluster_col] not in used:
            used.add(row[cluster_col])
            picked.append(row)
            if len(picked) == n:
                break
    if len(picked) < n:
        raise SystemExit(f"only {len(picked)} items available, need {n}")
    return pd.DataFrame(picked)


rows, used_fake_clusters, used_real_clusters = [], set(), set()
for stage, p in PLAN.items():
    r = take(real[real.split == p["split"]], p["real"], used_real_clusters)
    rows += [dict(stage=stage, **{"class": "real"}, real_idx=x.real_idx, text=x.content_clean) for x in r.itertuples()]
    for m in MODELS:
        pool = ai[(ai.split == p["split"]) & (ai.model_folder == m)]
        per_style = [p["ai_per_model"] // 3 + (1 if k < p["ai_per_model"] % 3 else 0) for k in range(3)]
        for style, n in zip(rng.permutation([1, 2, 4]), per_style):
            if n:
                a = take(pool[pool.style_id == style], n, used_fake_clusters)
                rows += [dict(stage=stage, **{"class": "ai_fake"}, model_folder=m, style_id=int(x.style_id),
                              row_uid=x.row_uid, source_idx=int(x.source_idx), text=x.ai_content,
                              source_text=src_text[x.source_idx]) for x in a.itertuples()]
    h = take(hf[hf.split == p["split"]], p["human_fake"], used_fake_clusters)
    rows += [dict(stage=stage, **{"class": "human_fake"}, source_idx=int(x.source_idx), text=x.content_clean) for x in h.itertuples()]

items = pd.DataFrame(rows)
codes = rng.choice(np.arange(10000, 99999), size=len(items), replace=False)
items.insert(0, "item_id", [f"{'M' if s == 'main' else 'P'}{c}" for s, c in zip(items.stage, codes)])
items.drop(columns=["text", "source_text"]).to_csv(os.path.join(HERE, "KEY_do_not_share_with_annotators.csv"),
                                                    index=False, encoding="utf-8")


def sheet(path, df, text_cols, questions, order_seed):
    df = df.iloc[np.random.default_rng(order_seed).permutation(len(df))]
    wb = Workbook()
    ws = wb.active
    ws.title = "annotate"
    head = ["item_id"] + [c for c, _ in text_cols] + [q for q, _, _ in questions] + ["comment"]
    ws.append(head)
    for _, x in df.iterrows():
        ws.append([x.item_id] + [x[c] for c, _ in text_cols] + [None] * len(questions) + [None])
    bold, fill = Font(bold=True), PatternFill("solid", fgColor="FFF2CC")
    for cell in ws[1]:
        cell.font = bold
    widths = {"item_id": 10, "comment": 30}
    for i, name in enumerate(head, 1):
        col = ws.cell(1, i).column_letter
        ws.column_dimensions[col].width = widths.get(name, 90 if name in dict(text_cols) else 16)
        for c in ws[col][1:]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if name in [q for q, _, _ in questions]:
                c.fill = fill
    for k, (q, choices, _) in enumerate(questions):
        col = ws.cell(1, 2 + len(text_cols) + k).column_letter
        dv = DataValidation(type="list", formula1=choices, allow_blank=True, showErrorMessage=True,
                            errorTitle="Invalid", error="Choose a value from the list")
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{len(df) + 1}")
    ws.freeze_panes = "B2"
    help_ws = wb.create_sheet("questions")
    help_ws.append(["column", "question", "allowed answers"])
    for q, choices, text in questions:
        help_ws.append([q, text, choices.strip('"')])
    help_ws.column_dimensions["A"].width, help_ws.column_dimensions["B"].width = 20, 80
    wb.save(path)


for stage in PLAN:
    os.makedirs(os.path.join(HERE, stage), exist_ok=True)
    s = items[items.stage == stage]
    for k, a in enumerate(BLIND_ANNOTATORS):
        sheet(os.path.join(HERE, stage, f"blind_{a}.xlsx"), s, [("text", "Article")], BLIND_Q, SEED + k)
    for k, a in enumerate(PAIRED_ANNOTATORS):
        sheet(os.path.join(HERE, stage, f"paired_{a}.xlsx"), s[s["class"] == "ai_fake"],
              [("source_text", "Source"), ("text", "Rewrite")], PAIRED_Q, SEED + 100 + k)
    print(stage, s["class"].value_counts().to_dict(), "AI per model:", s[s["class"] == "ai_fake"].model_folder.value_counts().to_dict(),
          "AI styles:", s[s["class"] == "ai_fake"].style_id.value_counts().to_dict(),
          "median chars by class:", s.groupby("class").text.apply(lambda t: int(t.str.len().median())).to_dict())
