"""Prefill throughput of `dem-prefill-<model>-r<k>` logs: per seed, a setting's total tok/s against the mean of
the two default vLLM launches; then the mean and 95% t-interval over seeds. Usage: python prefill.py log [log ...]"""
import sys, collections, statistics as st
T = {2: 12.706, 3: 4.303, 4: 3.182}
d = collections.defaultdict(dict)
for f in sys.argv[1:]:
    for line in open(f, errors="ignore"):
        p = line.split()
        if line.startswith("@@ITEM serve"):
            tag, setting, rep = p[2].rsplit("_", 2)
            d[(tag, rep)][setting] = float(p[4])
tags = sorted({t for t, _ in d})
for tag in tags:
    seeds = [v for (t, _), v in sorted(d.items()) if t == tag]
    ref = [(s["base"] + s["base2"]) / 2 for s in seeds]
    print(tag, "default vLLM tok/s", " ".join(f"{r:.0f}" for r in ref),
          "launch gap %", " ".join(f"{100 * abs(s['base'] - s['base2']) / r:.1f}" for s, r in zip(seeds, ref)))
    for setting in seeds[0]:
        x = [100 * (s[setting] / r - 1) for s, r in zip(seeds, ref) if setting in s]
        h = T[len(x)] * st.stdev(x) / len(x) ** 0.5 if len(x) > 1 else float("nan")
        print(f"  {setting:45s} {st.mean(x):+.1f}% [{st.mean(x) - h:+.1f}, {st.mean(x) + h:+.1f}] n={len(x)}  " + " ".join(f"{v:+.1f}" for v in x))
