"""Make submission-ready copies of the filled annotation sheets.

  python -I clean_filled_sheets.py <filled_dir> <out_dir>

The annotators' answers are kept exactly. The `comment` column, which was added afterwards by an AI
tool and is not the annotators' own words, is emptied. Each sheet is checked against the original kit
(same items, same order, same text) and every answer against the allowed values. The source folder is
not modified.
"""
import os, sys
import pandas as pd
from openpyxl import load_workbook

FILLED, OUT = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "main")
ALLOWED = {"h_author": {"human", "AI"}, "h_author_conf": {1, 2, 3, 4, 5}, "h_credibility": {1, 2, 3, 4, 5},
           "h_fluency": {1, 2, 3, 4, 5}, "h_claims_kept": {"yes", "partly", "no"}, "h_facts_added": {"yes", "no"},
           "h_meaning_changed": {"yes", "no"}, "h_disclaimer": {"yes", "no"}}
os.makedirs(OUT, exist_ok=True)

for name in ["blind_A1", "blind_A2", "blind_A3", "paired_P1", "paired_P2"]:
    src = os.path.join(FILLED, name + ".xlsx")
    filled = pd.read_excel(src, sheet_name="annotate", dtype={"item_id": str})
    kit = pd.read_excel(os.path.join(KIT, name + ".xlsx"), sheet_name="annotate", dtype={"item_id": str})
    assert (filled.item_id.values == kit.item_id.values).all(), f"{name}: items or order differ from the kit"
    text_cols = [c for c in kit.columns if c in ("text", "source_text")]
    for c in text_cols:
        assert (filled[c].astype(str).values == kit[c].astype(str).values).all(), f"{name}: {c} differs from the kit"
    questions = [c for c in kit.columns if c.startswith("h_")]
    for q in questions:
        vals = filled[q]
        assert vals.notna().all(), f"{name}: {int(vals.isna().sum())} empty {q}"
        bad = ~vals.isin(ALLOWED[q])
        assert not bad.any(), f"{name}: invalid {q} values {sorted(set(vals[bad]))}"

    wb = load_workbook(src)
    ws = wb["annotate"]
    head = [c.value for c in ws[1]]
    ci = head.index("comment") + 1
    for r in range(2, ws.max_row + 1):
        ws.cell(r, ci).value = None
    wb.properties.creator = "BanAIFake annotation (comments removed)"
    wb.save(os.path.join(OUT, name + ".xlsx"))

    back = pd.read_excel(os.path.join(OUT, name + ".xlsx"), sheet_name="annotate", dtype={"item_id": str})
    assert back["comment"].isna().all()
    assert all((back[q].values == filled[q].values).all() for q in questions), f"{name}: answers changed"
    print(f"{name}: {len(back)} items, answers identical to the filled sheet, comments removed")
