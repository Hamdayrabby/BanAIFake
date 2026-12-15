"""Generate accepted-only exports for all six generators + model_summary.json.

Reads the shipped all-rows CSVs in data/outputs/<model>/ and writes the accepted
subset next to each; totals land in analysis/model_summary.json.
"""
import csv, io, json, os

PACK = r'D:\nvidia\paper_package_ai_fake_6models'
OUT = os.path.join(PACK, 'data', 'outputs')
MODELS = ['gpt-oss-20b', 'mistral-ministral-8b', 'qwen38-27b',
          'deepseek-v4-flash', 'gemma-4-26b', 'gemini-35-flash-lite']

csv.field_size_limit(2**31 - 1)
summary = {}
for m in MODELS:
    src = os.path.join(OUT, m, 'aifake_all_rows.csv')
    dst = os.path.join(OUT, m, 'aifake_accepted_only.csv')
    total = acc = 0
    per_style, reject = {}, {}
    with io.open(src, encoding='utf-8', errors='replace', newline='') as f, \
         io.open(dst, 'w', encoding='utf-8', newline='') as g:
        r = csv.reader(f)
        w = csv.writer(g)
        header = next(r)
        w.writerow(header)
        ai = header.index('accepted')
        si = header.index('style_id')
        ri = header.index('reject_reason')
        for row in r:
            total += 1
            if row[ai].strip().lower() in ('true', '1'):
                acc += 1
                s = row[si].strip()
                per_style[s] = per_style.get(s, 0) + 1
                w.writerow(row)
            else:
                rr = row[ri] or '(none)'
                reject[rr] = reject.get(rr, 0) + 1
    summary[m] = {'total_rows': total, 'accepted': acc, 'rejected': total - acc,
                  'accepted_per_style': per_style, 'reject_tally': reject}
    print(f'{m:22} rows {total:6}  accepted {acc:6}  ({100*acc/total:.1f}%)')

tot = {'total_rows': sum(v['total_rows'] for v in summary.values()),
       'accepted': sum(v['accepted'] for v in summary.values())}
tot['rejected'] = tot['total_rows'] - tot['accepted']
summary['_totals'] = tot
with io.open(os.path.join(PACK, 'analysis', 'model_summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=1, ensure_ascii=False)
print('TOTALS:', tot)
