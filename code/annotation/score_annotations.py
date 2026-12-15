"""Score the filled annotation sheets and write the files to add to the deposit (version 2).

  python score_annotations.py main          read main/*.xlsx, write results/
  python score_annotations.py main <dir>    read the filled sheets from <dir> instead
  python score_annotations.py pilot         same for the pilot
  python score_annotations.py selftest      check Krippendorff's alpha against a published example

Blind sheets (blind_A*.xlsx): agreement (Krippendorff's alpha), human-vs-AI accuracy against the key,
and mean ratings per class. Paired sheets (paired_P*.xlsx): agreement, and a final value per item:
the two annotators' answer when they agree, otherwise the adjudicator's (adjudication.xlsx, created
here on the first run when there are disagreements).
"""
import glob, json, math, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BLIND = {"h_author": ("nominal", ["human", "AI"]), "h_author_conf": ("ordinal", [1, 2, 3, 4, 5]),
         "h_credibility": ("ordinal", [1, 2, 3, 4, 5]), "h_fluency": ("ordinal", [1, 2, 3, 4, 5])}
PAIRED = {"h_claims_kept": ("ordinal", ["no", "partly", "yes"]), "h_facts_added": ("nominal", ["no", "yes"]),
          "h_meaning_changed": ("nominal", ["no", "yes"]), "h_disclaimer": ("nominal", ["no", "yes"])}


# --- Krippendorff's alpha (Krippendorff 2011, "Computing Krippendorff's Alpha-Reliability") ---
def alpha(units, level, order=None):
    """units: list of lists of values given to each unit (missing values left out).
    level: 'nominal' or 'ordinal'. order: value order for ordinal data."""
    units = [u for u in units if len(u) >= 2]
    values = sorted({v for u in units for v in u}, key=(order.index if order else None))
    if len(values) < 2:
        return float("nan")
    ix = {v: i for i, v in enumerate(values)}
    o = np.zeros((len(values), len(values)))
    for u in units:
        m = len(u)
        for a in range(m):
            for b in range(m):
                if a != b:
                    o[ix[u[a]], ix[u[b]]] += 1 / (m - 1)
    n_c = o.sum(1)
    n = n_c.sum()
    if level == "nominal":
        d = 1 - np.eye(len(values))
    else:  # ordinal metric
        d = np.zeros((len(values), len(values)))
        for c in range(len(values)):
            for k in range(len(values)):
                lo, hi = min(c, k), max(c, k)
                d[c, k] = (n_c[lo:hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2) ** 2
    observed = (o * d).sum()
    expected = (np.outer(n_c, n_c) * d).sum() / (n - 1)
    return 1 - observed / expected if expected else float("nan")


def selftest():
    # Krippendorff (2011) reliability-data example: 4 observers, 12 units, None = missing
    data = [[1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
            [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
            [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
            [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None]]
    units = [[r[j] for r in data if r[j] is not None] for j in range(12)]
    a_nom, a_ord = alpha(units, "nominal"), alpha(units, "ordinal", [1, 2, 3, 4, 5])
    print(f"nominal alpha {a_nom:.3f} (published 0.743), ordinal alpha {a_ord:.3f} (published 0.815)")
    assert abs(a_nom - 0.743) < 0.001 and abs(a_ord - 0.815) < 0.001
    print("selftest passed")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h


def read_sheets(pattern, questions):
    frames = []
    for path in sorted(glob.glob(pattern)):
        who = os.path.basename(path).split("_")[-1].split(".")[0]
        df = pd.read_excel(path, sheet_name="annotate", dtype={"item_id": str})
        df["annotator"] = who
        for q, (_, allowed) in questions.items():
            vals = df[q].map(lambda v: v if pd.isna(v) else (int(v) if isinstance(allowed[0], int) else str(v).strip()))
            bad = vals.notna() & ~vals.isin(allowed)
            if bad.any():
                raise SystemExit(f"{path}: invalid {q} values in rows {list(df.item_id[bad])[:10]}")
            missing = int(vals.isna().sum())
            if missing:
                print(f"warning: {os.path.basename(path)} has {missing} empty {q}")
            df[q] = vals
        frames.append(df[["item_id", "annotator"] + list(questions)])
    if not frames:
        raise SystemExit(f"no sheets match {pattern}")
    return pd.concat(frames, ignore_index=True)


def agreement(long, questions):
    out = {}
    for q, (level, allowed) in questions.items():
        units = [g[q].dropna().tolist() for _, g in long.groupby("item_id")]
        pairs = [u for u in units if len(u) >= 2]
        pct = np.mean([len(set(u)) == 1 for u in pairs]) if pairs else float("nan")
        out[q] = {"krippendorff_alpha": round(alpha(units, level, allowed if level == "ordinal" else None), 3),
                  "level": level, "percent_full_agreement": round(100 * pct, 1), "items_with_2plus": len(pairs)}
    return out


def write_adjudication(path, paired_sheet, wide, final, todo):
    """One row per disputed item, with the source and rewrite texts so the adjudicator can judge.
    For each question: both annotators' answers and a *_final cell. Agreed questions are pre-filled;
    disputed ones are left empty, highlighted, with a drop-down."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    texts = pd.read_excel(paired_sheet, sheet_name="annotate", dtype={"item_id": str}).set_index("item_id")
    who = list(wide[next(iter(PAIRED))].columns)
    head = ["item_id", "source_text", "rewrite"] + [c for q in PAIRED for c in [f"{q}_{a}" for a in who] + [q + "_final"]]
    wb = Workbook()
    ws = wb.active
    ws.title = "adjudicate"
    ws.append(head)
    yellow = PatternFill("solid", fgColor="FFF2CC")
    for r, i in enumerate(todo, start=2):
        row = [i, texts.loc[i, "source_text"], texts.loc[i, "text"]]
        for q in PAIRED:
            row += [wide.loc[i, (q, a)] for a in who] + [final.loc[i, q]]
        ws.append(row)
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for k, name in enumerate(head, start=1):
        col = ws.cell(1, k).column_letter
        ws.column_dimensions[col].width = 80 if name in ("source_text", "rewrite") else 14
        for c in ws[col][1:]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        if name.endswith("_final"):
            allowed = PAIRED[name[:-6]][1]
            dv = DataValidation(type="list", formula1='"' + ",".join(allowed) + '"', allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{col}2:{col}{len(todo) + 1}")
            for c in ws[col][1:]:
                if c.value in (None, ""):
                    c.fill = yellow
    ws.freeze_panes = "D2"
    wb.save(path)


def score(stage, folder=None):
    root = os.path.join(HERE, folder or stage)
    res_dir = os.path.join(HERE, "results", stage)
    os.makedirs(res_dir, exist_ok=True)
    key = pd.read_csv(os.path.join(HERE, "KEY_do_not_share_with_annotators.csv"), dtype={"item_id": str})
    key = key[key.stage == stage]
    report = {"stage": stage}

    blind = read_sheets(os.path.join(root, "blind_A*.xlsx"), BLIND)
    report["blind_agreement"] = agreement(blind, BLIND)
    b = blind.merge(key, on="item_id", how="left")
    assert b["class"].notna().all(), "sheet item_ids not in the key"
    b["truth"] = np.where(b["class"] == "ai_fake", "AI", "human")
    major = (b.dropna(subset=["h_author"]).groupby("item_id").h_author
             .agg(lambda s: s.mode().iloc[0] if (s.value_counts().iloc[0] > len(s) / 2) else "tie"))
    items = key.set_index("item_id").join(major.rename("h_author_majority"))
    items["truth"] = np.where(items["class"] == "ai_fake", "AI", "human")
    for q in ("h_author_conf", "h_credibility", "h_fluency"):
        items[q + "_mean"] = b.groupby("item_id")[q].mean()
    acc = {}
    for name, sel in [("all", items.index == items.index)] + [(c, items["class"] == c) for c in items["class"].unique()] \
            + [(f"ai_fake:{m}", items.model_folder == m) for m in items.model_folder.dropna().unique()]:
        x = items[sel & (items.h_author_majority != "tie")]
        k, n = int((x.h_author_majority == x.truth).sum()), len(x)
        p, lo, hi = wilson(k, n)
        acc[name] = {"n": n, "correct": k, "accuracy": round(p, 3), "ci95": [round(lo, 3), round(hi, 3)]}
    rec = [acc[c]["accuracy"] for c in ("real", "human_fake", "ai_fake") if c in acc]
    acc["balanced_accuracy_3class_recall_mean"] = round(float(np.mean(rec)), 3)
    # with an even number of annotators a split vote has no majority: report how many, and a
    # conservative accuracy that counts those items as wrong
    ties = int((items.h_author_majority == "tie").sum())
    k_all = int((items.h_author_majority == items.truth).sum())
    acc["tied_items"] = ties
    acc["all_items_ties_counted_wrong"] = dict(zip(["accuracy", "ci95_low", "ci95_high"],
                                                   [round(v, 3) for v in wilson(k_all, len(items))]))
    report["human_vs_ai_majority_accuracy"] = acc
    per_ann = {}
    for who, g in b.dropna(subset=["h_author"]).groupby("annotator"):
        k, n = int((g.h_author == g.truth).sum()), len(g)
        p, lo, hi = wilson(k, n)
        per_ann[who] = {"n": n, "accuracy": round(p, 3), "ci95": [round(lo, 3), round(hi, 3)]}
    report["human_vs_ai_accuracy_per_annotator"] = per_ann
    report["n_blind_annotators"] = int(b.annotator.nunique())
    report["mean_ratings_by_class"] = b.groupby("class")[["h_author_conf", "h_credibility", "h_fluency"]].mean().round(2).to_dict()

    paired_files = glob.glob(os.path.join(root, "paired_P*.xlsx"))
    if paired_files:
        paired = read_sheets(os.path.join(root, "paired_P*.xlsx"), PAIRED)
        report["paired_agreement"] = agreement(paired, PAIRED)
        wide = paired.pivot_table(index="item_id", columns="annotator", values=list(PAIRED), aggfunc="first")
        disagree = {}
        final = pd.DataFrame(index=wide.index)
        for q in PAIRED:
            vals = wide[q]
            same = vals.nunique(axis=1, dropna=True) == 1
            final[q] = np.where(same, vals.bfill(axis=1).iloc[:, 0], None)
            disagree[q] = list(vals.index[~same])
        adj_path = os.path.join(root, "adjudication.xlsx")
        todo = sorted({i for v in disagree.values() for i in v})
        if todo and not os.path.exists(adj_path):
            write_adjudication(adj_path, paired_files[0], wide, final, todo)
            print(f"{len(todo)} items need adjudication: fill the yellow *_final cells in {adj_path} and rerun")
        elif todo:
            adj = pd.read_excel(adj_path, dtype={"item_id": str}).set_index("item_id")
            for q, (_, allowed) in PAIRED.items():
                for i in disagree[q]:
                    v = str(adj.loc[i, q + "_final"]).strip()
                    if v not in allowed:
                        raise SystemExit(f"adjudication.xlsx: item {i} {q}_final must be one of {allowed}")
                    final.loc[i, q] = v
        report["paired_final_proportions"] = {q: final[q].value_counts(normalize=True).round(3).to_dict() for q in PAIRED}
        report["paired_items_needing_adjudication"] = len(todo)
        items = items.join(final.add_suffix("_final"))

    blind.to_csv(os.path.join(res_dir, "human_annotations_blind_long.csv"), index=False, encoding="utf-8")
    if paired_files:
        paired.to_csv(os.path.join(res_dir, "human_annotations_paired_long.csv"), index=False, encoding="utf-8")
    items.reset_index().to_csv(os.path.join(res_dir, "human_annotations_items.csv"), index=False, encoding="utf-8")
    json.dump(report, open(os.path.join(res_dir, "annotation_summary.json"), "w"), indent=1, default=str)
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    # optional second argument: the folder holding the filled sheets (default: the stage's own folder)
    selftest() if cmd == "selftest" else score(cmd, sys.argv[2] if len(sys.argv) > 2 else None)
