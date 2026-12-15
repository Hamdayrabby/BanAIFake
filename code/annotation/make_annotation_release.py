"""Write the paired claim-preservation check into the deposit's annotation/ folder.

  python -I make_annotation_release.py <deposit_dir>

Only the paired task (300 AI-fake rewrites, annotators P1 and P2) is released. The blind task is
reserved for a separate study and is not written. Annotators appear only as P1 and P2, and no comments
are included.
"""
import json, os, shutil, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEP = sys.argv[1]
OUT = os.path.join(DEP, "annotation")
RES = os.path.join(HERE, "results", "main")
Q = ["h_claims_kept", "h_facts_added", "h_meaning_changed", "h_disclaimer"]
os.makedirs(OUT, exist_ok=True)

key = pd.read_csv(os.path.join(HERE, "KEY_do_not_share_with_annotators.csv"), dtype={"item_id": str})
key = key[(key.stage == "main") & (key["class"] == "ai_fake")]
links = key[["item_id", "row_uid", "model_folder", "style_id", "source_idx"]].copy()
links["style_id"] = links.style_id.astype(int)
links["source_idx"] = links.source_idx.astype(int)

long = pd.read_csv(os.path.join(RES, "human_annotations_paired_long.csv"), dtype={"item_id": str})
assert set(long.annotator) == {"P1", "P2"} and len(long) == 600
long = long[["item_id", "annotator"] + Q].sort_values(["item_id", "annotator"])
long.to_csv(os.path.join(OUT, "paired_annotations_long.csv"), index=False, encoding="utf-8")

# disputed answers and the adjudicating co-author's decisions, read from the filled adjudication sheet
sheet = pd.read_excel(os.path.join(HERE, "human_annotation_main", "adjudication.xlsx"), dtype={"item_id": str})
rows = []
for _, r in sheet.iterrows():
    for q in Q:
        p1, p2 = r[q + "_P1"], r[q + "_P2"]
        if p1 != p2:
            final = str(r[q + "_final"]).strip()
            assert final not in ("", "nan"), f"{r.item_id} {q}: adjudication not filled"
            rows.append(dict(item_id=r.item_id, question=q, P1=p1, P2=p2, final=final))
adj = pd.DataFrame(rows)
adj.to_csv(os.path.join(OUT, "adjudication.csv"), index=False, encoding="utf-8")

items = pd.read_csv(os.path.join(RES, "human_annotations_items.csv"), dtype={"item_id": str})
items = items[items["class"] == "ai_fake"][["item_id"] + [q + "_final" for q in Q]]
wide = long.pivot(index="item_id", columns="annotator", values=Q)
wide.columns = [f"{q}_{a}" for q, a in wide.columns]
items = links.merge(wide.reset_index(), on="item_id").merge(items, on="item_id")
disputed = adj.groupby("item_id").question.apply(lambda s: ";".join(sorted(s)))
items["adjudicated_questions"] = items.item_id.map(disputed).fillna("")
assert len(items) == 300 and items[[q + "_final" for q in Q]].notna().all().all()
cols = ["item_id", "row_uid", "model_folder", "style_id", "source_idx"] + \
       [c for q in Q for c in (f"{q}_P1", f"{q}_P2", f"{q}_final")] + ["adjudicated_questions"]
items[cols].to_csv(os.path.join(OUT, "paired_annotations_items.csv"), index=False, encoding="utf-8")

summary = json.load(open(os.path.join(RES, "annotation_summary.json")))
per_model = {m: g.h_claims_kept_final.value_counts().to_dict() for m, g in items.groupby("model_folder")}
release = {
    "task": "paired claim-preservation check: each accepted AI-fake rewrite compared with its source",
    "items": 300, "annotators": ["P1", "P2"],
    "agreement": summary["paired_agreement"],
    "disputed_items": int(adj.item_id.nunique()), "disputed_answers": int(len(adj)),
    "adjudication": "A co-author who did not annotate read both texts for each disputed item and decided the final value.",
    "final_counts": {q: items[q + "_final"].value_counts().to_dict() for q in Q},
    "final_proportions": summary["paired_final_proportions"],
    "claims_kept_by_model": per_model,
}
json.dump(release, open(os.path.join(OUT, "paired_summary.json"), "w", encoding="utf-8"), indent=1)
shutil.copy2(os.path.join(HERE, "GUIDELINES_FOR_ANNOTATORS.md"), os.path.join(OUT, "GUIDELINES_FOR_ANNOTATORS.md"))
print(json.dumps({k: release[k] for k in ("disputed_items", "disputed_answers", "final_counts")}, indent=1))
print(release["adjudication"])
