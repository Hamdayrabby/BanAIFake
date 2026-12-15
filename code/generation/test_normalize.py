"""Unit test for normalize_bangla_news — every fingerprint family, plus the
things that must NOT be touched."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Windows consoles default to cp1252; this file prints Bangla.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
from generate_aifake import normalize_bangla_news

BAD = (
    "**শিরোনাম:** পরীক্ষা\n\n"
    "## উপশিরোনাম\n"
    "- বুলেট আইটম\n"
    "1. তালিকা\n\n"
    "---\n\n"
    "চা‑শ্রমিক 12 জন, আর 25 টাকা, "
    "COVID-19 ও T20 ও U-17 অবিকল থাকবে।\n\n"
    "দ্বিতীয় প্যারা “উদ্ধৃতি” "
    "‘সিঙ্গল’ শেষ। ১৭৭১ সাল।"
)

clean, fx = normalize_bangla_news(BAD)
print("OUT:", clean)
print()
for k, v in sorted(fx.items()):
    print(f"  {k:22s} {v}")

print()
checks = [
    ("newlines removed",        clean.count("\n") == 0),
    ("U+2011 removed",          "‑" not in clean),
    ("markdown ** removed",     "**" not in clean),
    ("label removed",           not clean.startswith("শিরোনাম:")),
    ("bare 12 -> Bengali",      "১২ জন" in clean),
    ("bare 25 -> Bengali",      "২৫ টাকা" in clean),
    ("COVID-19 untouched",      "COVID-19" in clean),
    ("T20 untouched",           "T20" in clean),
    ("U-17 untouched",          "U-17" in clean),
    ("curly “” kept", "“" in clean and "”" in clean),
    ("curly ‘’ kept", "‘" in clean and "’" in clean),
    ("Bengali year 1971 kept",  "১৭৭১" in clean),
]
bad = [n for n, ok in checks if not ok]
for n, ok in checks:
    print(f"  [{'PASS' if ok else 'FAIL'}] {n}")
print()
print("ALL PASS" if not bad else "FAILURES: " + ", ".join(bad))

# idempotence: normalising clean text must change nothing
again, fx2 = normalize_bangla_news(clean)
print("idempotent:", again == clean, "| second-pass edits:", fx2.get("total_edits"))


# ---------------------------------------------------------------------------
# leading-headline removal. Measured: 1 of 6 sampled generations echoed the
# source headline as a bare first line (no 'শিরোনাম:' label), and flattening
# then welded it onto the body. Real/human-fake Content never opens with its
# own headline, so this is a structural giveaway, not just an untidy row.
# ---------------------------------------------------------------------------
HL = "আর কখনও ছেলেকে স্কুলে দিতে যাবেন না সাথী"
HEADLINE_CASES = [
    ("echoed source headline", True,
     HL + "\n\nশহরের সড়কে রুটিন বেঁধে রাখা ছিল সাথীর জীবনের অংশ। তিনি প্রতিদিন যেতেন।"),
    ("invented headline", True,
     "সিরাজগঞ্জে বাসচাপায় নারীর মৃত্যু\n\nসিরাজগঞ্জ, ২০ সেপ্টেম্বর: দুই বাসের চাপায় একজন নিহত হয়েছেন।"),
    # false positives that must survive
    ("dateline opening (long first line)", False,
     "ঢাকা, ২৭ মে ২০২৪: ইসলামী ঐক্যজোটের চেয়ারম্যান নারীনীতিবিরোধী আন্দোলন প্রসঙ্গে বলেন, "
     "কর্মসূচি চলবে।\n\nতিনি জানান, দাবি আদায় না হলে আন্দোলন চলবে।"),
    ("short first line ending in danda", False,
     "কুড়িগ্রাম।\n\nসদর থানার পুলিশ দুই শিক্ষার্থীর মৃতদেহ উদ্ধার করেছে।"),
    ("single block, no newlines", False,
     "সিরাজগঞ্জ, ২০ সেপ্টেম্বর: বাসচাপায় একজন নিহত হয়েছেন বলে পুলিশ জানিয়েছে।"),
    ("headline-only output must not be emptied", False, HL),
]
print()
hbad = []
for name, should_strip, txt in HEADLINE_CASES:
    c, f = normalize_bangla_news(txt, headline=HL)
    got = bool(f.get("headline_echoed"))
    if got != should_strip or not c.strip():
        hbad.append(name)
    print(f"  [{'PASS' if got == should_strip and c.strip() else 'FAIL'}] "
          f"strip={got!s:5s} expect={should_strip!s:5s}  {name}")
print("HEADLINE: ALL PASS" if not hbad else "HEADLINE FAILURES: " + ", ".join(hbad))

