"""Compute all final statistics for the research-package report, and export the accepted-only CSV.

Numbers produced (all from the shipped files, reproducible):
- row counts: total / accepted / rejected per style
- reject_reason tally (final)
- length fidelity: chars, len_ratio distribution vs target
- quality means on accepted rows: jaccard vs source, number_recall, style markers
- corpus feature profile (REAL / HUMAN-FAKE / AI) for the shortcut table
- two-sample KS distances between AI length distribution and REAL / HUMAN-FAKE
- distinct source-article coverage
"""
import csv, io, json, os, sys
from collections import Counter

PACK = r'D:\nvidia\paper_package_ai_fake_6models'
PACK_SRC = os.path.join(PACK, 'code')   # self-contained: uses the package's own code copies
sys.path.insert(0, PACK_SRC)
from guards import jaccard, number_recall, style_marker_count  # noqa: E402
from corpus_style_baseline import profile  # noqa: E402

csv.field_size_limit(2**31 - 1)

ALL_ROWS = os.path.join(PACK, 'data', 'outputs', 'gpt-oss-20b', 'aifake_all_rows.csv')
ACCEPTED = os.path.join(PACK, 'data', 'outputs', 'gpt-oss-20b', 'aifake_accepted_only.csv')
INPUT_FAKE = os.path.join(PACK, 'data', 'input_human_fake_clean_8057.csv')
MASTER = os.path.join(PACK, 'data', 'All60Kdataset.csv')

out = {}
with io.open(ALL_ROWS, encoding='utf-8', errors='replace', newline='') as f, \
     io.open(ACCEPTED, 'w', encoding='utf-8', newline='') as g:
    r = csv.reader(f)
    w = csv.writer(g)
    header = next(r)
    w.writerow(header)
    ix = {name: i for i, name in enumerate(header)}
    i_style, i_acc, i_rej = ix['style_id'], ix['accepted'], ix['reject_reason']
    i_ai, i_src, i_tgt = ix['ai_content'], ix['source_content'], ix['target_len']
    i_sidx, i_fr = ix['source_idx'], ix['finish_reason']

    total = acc = 0
    per_style = {s: Counter() for s in ('1', '2', '4')}
    reject_tally = Counter()
    len_chars = []; len_ratios = []; jacs = []; nrs = []; sms = []
    acc_sources = set()
    ai_profiles = []

    for row in r:
        total += 1
        s = row[i_style].strip()
        accepted = row[i_acc].strip().lower() in ('true', '1')
        per_style.setdefault(s, Counter())['total'] += 1
        if accepted:
            acc += 1
            per_style[s]['accepted'] += 1
            tgt = float(row[i_tgt] or 0)
            text = row[i_ai] or ''
            n = len(text)
            len_chars.append(n)
            if tgt:
                len_ratios.append(n / tgt)
            jacs.append(jaccard(row[i_src], text))
            nr = number_recall(row[i_src], text)
            if nr is not None:
                nrs.append(nr)
            sms.append(style_marker_count(text))
            acc_sources.add(row[i_sidx])
            ai_profiles.append(profile(text))
            w.writerow(row)
        else:
            reject_tally[row[i_rej] or '(none)'] += 1

def agg_profiles(profiles):
    keys = ['chars', 'words', 'paras', 'sents', 'mean_sent_words', 'mean_word_chars',
            'type_token_ratio', 'bn_digit_share', 'single_newline', 'double_newline',
            'ch_em_dash', 'ch_nb_hyphen', 'ch_hyphen', 'ch_ldquo', 'ch_rdquo',
            'ch_straight_dquote', 'md_bold', 'md_heading', 'md_bullet', 'label_colon']
    o = {'n': len(profiles)}
    for k in keys:
        vals = [p[k] for p in profiles if p.get(k) is not None]
        if vals:
            o[k] = round(sum(vals) / len(vals), 4)
    return o

def med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else None

def ks(a, b):
    """Two-sample Kolmogorov–Smirnov D. Tied values advance both walks, so the
    statistic is the textbook sup|F1(x)-F2(x)|."""
    a, b = sorted(a), sorted(b)
    n, m = len(a), len(b)
    i = j = 0
    d = 0.0
    while i < n and j < m:
        if a[i] == b[j]:
            v = a[i]
            while i < n and a[i] == v:
                i += 1
            while j < m and b[j] == v:
                j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
        d = max(d, abs(i / n - j / m))
    return round(d, 4)

# real + human-fake source lengths
real_len, fake_len = [], []
with io.open(MASTER, encoding='utf-8', errors='replace', newline='') as f:
    for row in csv.DictReader(f):
        c = row.get('Content') or ''
        lab = (row.get('Label') or '').strip()
        if lab == '1' and len(c) >= 200:
            real_len.append(len(c))
        elif lab == '0' and len(c) >= 200:
            fake_len.append(len(c))
with io.open(INPUT_FAKE, encoding='utf-8', errors='replace', newline='') as f:
    for row in csv.DictReader(f):
        c = row.get('Content') or ''
        fake_len_clean = None
# cleaned pool lengths: reuse the real/human pools for KS; the clean-8057 lengths:
clean_len = []
with io.open(INPUT_FAKE, encoding='utf-8', errors='replace', newline='') as f:
    for row in csv.DictReader(f):
        clean_len.append(len(row.get('Content') or ''))

out['rows_total'] = total
out['rows_accepted'] = acc
out['rows_rejected'] = total - acc
out['acceptance_pct'] = round(100 * acc / total, 2)
out['per_style'] = {s: dict(c, acc_pct=round(100 * c['accepted'] / c['total'], 1)) for s, c in per_style.items()}
out['reject_tally'] = dict(reject_tally.most_common())
out['accepted'] = {
    'distinct_source_articles': len(acc_sources),
    'chars_median': med(len_chars), 'chars_mean': round(sum(len_chars) / len(len_chars), 1),
    'len_ratio_median': round(med(len_ratios), 3), 'len_ratio_mean': round(sum(len_ratios) / len(len_ratios), 3),
    'jaccard_mean': round(sum(jacs) / len(jacs), 3),
    'number_recall_mean': round(sum(nrs) / len(nrs), 3),
    'style_markers_mean': round(sum(sms) / len(sms), 2),
}
out['ai_profile'] = agg_profiles(ai_profiles)
bl = json.load(open(os.path.join(PACK_SRC, 'style_baseline.json'), encoding='utf-8'))
out['real_profile'] = {k: v['mean'] for k, v in bl['real'].items() if k in out['ai_profile'] and isinstance(v, dict)}
out['human_fake_profile'] = {k: v['mean'] for k, v in bl['human_fake'].items() if k in out['ai_profile'] and isinstance(v, dict)}
out['ks'] = {
    'ai_vs_real': ks(len_chars, real_len),
    'ai_vs_human_fake_pool': ks(len_chars, fake_len),
    'ai_vs_clean_8057': ks(len_chars, clean_len),
    'human_fake_pool_vs_real': ks(fake_len, real_len),
    'clean_8057_vs_real': ks(clean_len, real_len),
    'n_real': len(real_len), 'n_fake_pool': len(fake_len), 'n_clean': len(clean_len),
    'real_chars_median': med(real_len), 'clean_chars_median': med(clean_len),
}

os.makedirs(os.path.join(PACK, 'analysis'), exist_ok=True)
with io.open(os.path.join(PACK, 'analysis', 'report_stats.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
with io.open(os.path.join(PACK, 'analysis', 'lengths.json'), 'w', encoding='utf-8') as f:
    json.dump({'ai_accepted': len_chars, 'real': real_len, 'human_fake_pool': fake_len,
               'clean_8057': clean_len}, f)
print(json.dumps(out, ensure_ascii=False, indent=1))
