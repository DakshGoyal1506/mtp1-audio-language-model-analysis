#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robust Hindi prompt splitter.
Keeps only prompts that are predominantly Devanagari AND pass a Hindi-lexical check.

Usage:
  python extract_hindi_prompts.py input.txt \
    --hindi hindi_prompts_strict.txt \
    --report prompt_language_report.csv \
    --min_len 6 --min_dev_ratio 0.70 --min_hindi_score 1
"""
import re, io, sys, argparse, unicodedata, csv

RANGES = {
    "Devanagari": [(0x0900, 0x097F)],
    "Bengali": [(0x0980, 0x09FF)],
    "Gurmukhi": [(0x0A00, 0x0A7F)],
    "Gujarati": [(0x0A80, 0x0AFF)],
    "Oriya": [(0x0B00, 0x0B7F)],
    "Tamil": [(0x0B80, 0x0BFF)],
    "Telugu": [(0x0C00, 0x0C7F)],
    "Kannada": [(0x0C80, 0x0CFF)],
    "Malayalam": [(0x0D00, 0x0D7F)],
    "Sinhala": [(0x0D80, 0x0DFF)],
}

DEVANAGARI_DIGITS = set("०१२३४५६७८९")
HINDI_HINTS = set("""है हूँ हैं था थे थीं होगा होगी होंगे नहीं क्या क्यों कैसे कब कहाँ कहा गई गया गये गया था कर दिया दी दिए दें रहे रही रहा करना करने करता करती करते तक तक़रीबन जैसे और या तो पर से में को का की के मेरा मेरी मेरे आपका आपकी आपके यह वह इन्हें उनके उनकी उनका क्योंकि अगर लेकिन तथा भी ही चाहिए चाहिएँ हेतु""".split()) | {
    "मैं","तुम","आप","हम","वो","ये","वे","उस","इस","अपने","लिये","लिए","बहुत","थोड़ा","अधिक","कम","साथ","बिना"
}

def char_script(ch):
    cp = ord(ch)
    for script, ranges in RANGES.items():
        for a,b in ranges:
            if a <= cp <= b:
                return script
    return "Other"

def script_counts(s):
    counts = {k:0 for k in list(RANGES.keys())+["Other"]}
    for ch in s:
        if ch.isspace() or unicodedata.category(ch).startswith(('P','S','Z')):
            continue
        counts[char_script(ch)] += 1
    total = sum(counts.values())
    return counts, total

def hindi_lexical_score(s):
    toks = re.findall(r'\w+', s, flags=re.UNICODE)
    return sum(1 for t in toks if t in HINDI_HINTS or any(d in t for d in DEVANAGARI_DIGITS))

def is_strict_hindi(s, min_len, min_dev_ratio, min_hindi_score):
    txt = s.strip()
    if len(txt) < min_len:
        return False
    counts, total = script_counts(txt)
    if total == 0:
        return False
    dev_ratio = counts["Devanagari"]/total
    dominant = max(counts, key=lambda k: counts[k])
    if dominant != "Devanagari":
        return False
    if dev_ratio < min_dev_ratio:
        return False
    if hindi_lexical_score(txt) < min_hindi_score:
        return False
    return True

def dedup(seq):
    seen = set(); out = []
    for s in seq:
        if s not in seen:
            seen.add(s); out.append(s)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="Input file (free-form; lines and quoted strings are scanned).")
    ap.add_argument("--hindi", default="hindi_prompts_strict.txt", help="Output file for strict Hindi prompts.")
    ap.add_argument("--report", default="prompt_language_report.csv", help="CSV report for manual auditing.")
    ap.add_argument("--min_len", type=int, default=6, help="Minimum length in characters.")
    ap.add_argument("--min_dev_ratio", type=float, default=0.70, help="Min Devanagari char ratio to keep.")
    ap.add_argument("--min_hindi_score", type=int, default=1, help="Min Hindi lexical score to keep.")
    args = ap.parse_args()

    with io.open(args.input, "r", encoding="utf-8") as f:
        text = f.read()

    candidates = []
    for i, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            candidates.append(("line", i, line.strip()))
    for m in re.finditer(r'(["“])(.*?)(["”])', text, flags=re.DOTALL):
        s = m.group(2).strip()
        if s:
            candidates.append(("quoted", m.start(), s))

    seen = set(); uniq = []
    for src, pos, s in candidates:
        if s not in seen:
            seen.add(s); uniq.append((src, pos, s))

    strict = []
    report_rows = []
    for src, pos, s in uniq:
        counts, total = script_counts(s)
        dominant = max(counts, key=lambda k: counts[k]) if total else "Other"
        dev_ratio = (counts["Devanagari"]/total) if total else 0.0
        lex = hindi_lexical_score(s)
        keep = is_strict_hindi(s, args.min_len, args.min_dev_ratio, args.min_hindi_score)
        if keep:
            strict.append(s)
        row = {"source": src, "position": pos, "prompt": s,
               "dominant_script": dominant,
               "devanagari_ratio": round(dev_ratio,4),
               "hindi_lex_score": lex}
        row.update(counts)
        report_rows.append(row)

    strict = dedup(strict)

    with io.open(args.hindi, "w", encoding="utf-8") as f:
        for s in strict:
            f.write(s + "\n")

    # CSV report
    if report_rows:
        headers = list(report_rows[0].keys())
        import csv
        with io.open(args.report, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=headers)
            w.writeheader()
            for r in report_rows:
                w.writerow(r)

    print(f"Kept {len(strict)} strict Hindi prompts → {args.hindi}")
    print(f"Wrote audit report → {args.report}")

if __name__ == "__main__":
    main()
