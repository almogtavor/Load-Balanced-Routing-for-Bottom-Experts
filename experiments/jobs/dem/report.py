"""`python report.py <decode|prefill>`: DEAR job logs -> throughput and MoE layer time against default vLLM.
Per seed, each setting is compared with the mean of that job's two default vLLM launches (base, base2);
base2 against base is the launch-to-launch floor."""
import glob, json, os, re, statistics as st, sys
shape = sys.argv[1]
bucket = {"decode": "16", "decode64": "64", "prefill": "8192"}[shape] if len(sys.argv) < 3 else sys.argv[2]
tps, moe = {}, {}                      # setting -> {seed: value}
for f in sorted(glob.glob(f"logs/{os.environ.get('TAG', 'dear-qwen30b')}-{shape}-g*-r?.log")):
    for l in open(f):
        if m := re.match(r"@@ITEM serve \S+?_([^_ ]+)_r(\d) (\S+) (\S+)", l):
            tps.setdefault(m[1], {})[int(m[2])] = float(m[3] if shape.startswith("decode") else m[4])
        elif m := re.match(r"@@MOE \S+?_([^_ ]+)_r(\d)_\d+ (.*)", l):
            for ph, b in json.loads(m[3]).items():
                if bucket in b:
                    moe.setdefault((m[1], ph), {}).setdefault(int(m[2]), []).append(b[bucket][0])
def row(name, d, ref):
    x = [100 * (d[s] / ref[s] - 1) for s in sorted(d) if s in ref]
    ci = 4.303 * st.stdev(x) / len(x) ** .5 if len(x) == 3 else float("nan")
    return f"{name:45s} {st.mean(x):+6.1f}% [{st.mean(x) - ci:+.1f}, {st.mean(x) + ci:+.1f}]  per seed " + " ".join(f"{v:+.1f}" for v in x)
ref = {s: (tps["base"][s] + tps["base2"][s]) / 2 for s in tps["base"] if s in tps.get("base2", {})}
print(f"{shape}: throughput against default vLLM ({'output' if shape.startswith('decode') else 'total'} tokens/s; default vLLM {st.mean(ref.values()):.0f})")
for k in tps:
    print(" ", row(k, tps[k], tps["base"] if k == "base2" else ref))
for ph in ("buckets", "disp", "comb"):
    mm = {k: {s: st.mean(v) for s, v in d.items()} for (k, p), d in moe.items() if p == ph}
    if "base" not in mm or "base2" not in mm:
        continue
    r = {s: (mm["base"][s] + mm["base2"][s]) / 2 for s in mm["base"] if s in mm["base2"]}
    print(f"{ {'buckets': 'whole MoE layer', 'disp': 'dispatch', 'comb': 'combine'}[ph] } time, forwards of {bucket}+ tokens (default vLLM {1e3 * st.mean(r.values()):.0f} us; negative = faster)")
    for k in mm:
        print(" ", row(k, mm[k], mm["base"] if k == "base2" else r))
