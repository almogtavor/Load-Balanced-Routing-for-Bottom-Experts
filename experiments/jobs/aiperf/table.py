import sys, re, collections
d = collections.defaultdict(dict)
for line in open(sys.argv[1], errors="replace"):
    m = re.search(r"@@ITEM aiperf (\S+) (\S+) (\S+) (\S+)", line)
    if m:
        d[m.group(1)][(m.group(2), m.group(3))] = float(m.group(4))
cols = [("total_token_throughput", "avg"), ("output_token_throughput", "avg"), ("request_throughput", "avg"),
        ("time_to_first_token", "avg"), ("time_to_first_token", "p99"), ("inter_token_latency", "avg"),
        ("request_latency", "avg"), ("request_error_rate", "avg"), ("request_count", "avg"),
        ("total_isl", "avg"), ("total_osl", "avg"), ("benchmark_duration", "avg")]
print("run".ljust(62), " ".join(f"{c[0][:14]}.{c[1]}".rjust(19) for c in cols))
base = [v for k, v in d.items() if re.search(r"_base2?_r\d", k)]
bm = {c: sum(b[c] for b in base) / len(base) for c in cols} if base else {}
for k, v in d.items():
    print(k.ljust(62), " ".join(f"{v.get(c, float('nan')):19.2f}" for c in cols))
print()
for k, v in d.items():
    print(k.ljust(62), " ".join((f"{100 * (v[c] / bm[c] - 1):+18.1f}%" if bm.get(c) else " " * 19) for c in cols[:7]))
