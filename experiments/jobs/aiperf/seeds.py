"""Mean and 95% interval over seeds of each setting's change against the mean of the default vLLM launches in the same log.
Usage: python seeds.py log [log ...]"""
import sys, re, collections, statistics as st
T = {2: 12.706, 3: 4.303, 4: 3.182}
cols = [("total_token_throughput", "avg"), ("time_to_first_token", "avg"), ("inter_token_latency", "avg")]
res = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sys.argv[1:]:
    d = collections.defaultdict(dict)
    for line in open(f, errors="replace"):
        m = re.search(r"@@ITEM aiperf (\S+) (\S+) (\S+) (\S+)", line)
        if m: d[m.group(1)][(m.group(2), m.group(3))] = float(m.group(4))
    base = [v for k, v in d.items() if re.search(r"_base2?_r\d", k)]
    for k, v in d.items():
        name = re.sub(r"_r\d+$", "", k).split("_", 1)[1]
        for c in cols:
            res[name][c].append(100 * (v[c] / (sum(b[c] for b in base) / len(base)) - 1))
for name, r in res.items():
    out = []
    for c in cols:
        x = r[c]; n = len(x)
        h = T[n] * st.stdev(x) / n ** 0.5 if n in T else float("nan")
        out.append(f"{c[0][:10]} {st.mean(x):+6.1f}% [{st.mean(x)-h:+6.1f}, {st.mean(x)+h:+6.1f}] n={n}")
    print(name.ljust(46), " | ".join(out))
