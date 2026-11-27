"""GSM8K strict-match per log, with the paper's rule: an answer over 32,768 tokens (here: 60k+ characters, as in the earlier capped runs) counts as wrong.
Usage: python score.py logs/*.log"""
import sys, collections
for f in sys.argv[1:]:
    sc, ln = collections.defaultdict(dict), collections.defaultdict(dict)
    for line in open(f, errors="ignore"):
        p = line.split()
        if line.startswith("@@ITEM") and len(p) == 7 and p[2] == "gsm8k" and p[4] == "strict-match":
            sc[p[1]][int(p[3])] = float(p[6])
        elif line.startswith("@@LEN") and len(p) == 5 and p[2] == "gsm8k":
            ln[p[1]][int(p[3])] = max(ln[p[1]].get(int(p[3]), 0), int(p[4]))
    for run, d in sc.items():
        long = [q for q, n in ln[run].items() if n > 60000]
        mid = [n for n in ln[run].values() if 20000 <= n <= 60000]
        raw = 100 * sum(d.values()) / len(d)
        cap = 100 * sum(0.0 if q in long else v for q, v in d.items()) / len(d)
        print(f"{run:60} n={len(d)} raw {raw:.2f} capped {cap:.2f}  answers>60k chars: {len(long)} (of them right: {sum(d[q] for q in long):.0f})  20k-60k: {sorted(mid)}")
