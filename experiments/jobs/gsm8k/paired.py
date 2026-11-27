"""Paired-by-question GSM8K delta and s.e. of a setting against default vLLM, capped as in score.py.
Usage: python paired.py --base base.log [...] --set a.log b.log c.log
Per question: mean capped score over the setting's runs minus mean over the base runs."""
import sys, collections, statistics as st
def load(f):
    sc, ln = {}, {}
    for line in open(f, errors="ignore"):
        p = line.split()
        if line.startswith("@@ITEM") and len(p) == 7 and p[2] == "gsm8k" and p[4] == "strict-match":
            sc[int(p[3])] = float(p[6])
        elif line.startswith("@@LEN") and len(p) == 5 and p[2] == "gsm8k":
            ln[int(p[3])] = max(ln.get(int(p[3]), 0), int(p[4]))
    return {q: (0.0 if ln.get(q, 0) > 60000 else v) for q, v in sc.items()}
a = sys.argv[1:]; i = a.index("--set")
base, sett = [load(f) for f in a[1:i]], [load(f) for f in a[i + 1:]]
qs = sorted(set.intersection(*[set(d) for d in base + sett]))
mean = lambda runs, q: sum(d[q] for d in runs) / len(runs)
diff = [100 * (mean(sett, q) - mean(base, q)) for q in qs]
print(f"n={len(qs)} base {st.mean(100*mean(base,q) for q in qs):.2f} setting {st.mean(100*mean(sett,q) for q in qs):.2f} "
      f"delta {st.mean(diff):+.2f} +- {st.stdev(diff)/len(diff)**0.5:.2f}")
