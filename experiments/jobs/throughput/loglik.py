"""HellaSwag (acc_norm), MMLU (acc, over all questions), GPQA-D (acc) and ARC-C (acc_norm) of a three-run job against the
default vLLM job; a benchmark missing from either log is skipped.
Usage: python loglik.py base.log setting.log [setting.log ...]
Per question: mean score over the setting's runs minus mean over the base runs; s.e. over questions."""
import sys, collections, statistics as st


def load(f):
    """{bench: {run: {question: score}}} from the `@@ITEM run task doc_id filter metric value` lines."""
    d = collections.defaultdict(lambda: collections.defaultdict(dict))
    for line in open(f, errors="ignore"):
        p = line.split()
        if not line.startswith("@@ITEM") or len(p) != 7:
            continue
        run, task, doc, metric, v = p[1], p[2], p[3], p[5], float(p[6])
        if task == "hellaswag" and metric == "acc_norm":
            d["hellaswag"][run][doc] = v
        elif task.startswith("mmlu") and metric == "acc":
            d["mmlu"][run][(task, doc)] = v
        elif (task, metric) in (("gpqa_diamond_letters", "acc"), ("arc_challenge", "acc_norm")):
            d[task][run][doc] = v
    return d


base = load(sys.argv[1])
for f in sys.argv[1:]:
    cur, out = load(f), [f.split("/")[-1].removesuffix(".log")]
    for b in ("hellaswag", "mmlu", "gpqa_diamond_letters", "arc_challenge"):
        if not cur[b] or not base[b]:
            continue
        runs, bruns = list(cur[b].values()), list(base[b].values())
        qs = sorted(set.intersection(*[set(r) for r in runs + bruns]))
        mean = lambda rs, q: sum(r[q] for r in rs) / len(rs)
        diff = [100 * (mean(runs, q) - mean(bruns, q)) for q in qs]
        per = " ".join(f"{100 * st.mean(r[q] for q in qs):.2f}" for r in runs)
        m, se = st.mean(diff), st.stdev(diff) / len(diff) ** 0.5
        cell = ("$0.0$" if abs(m) < 0.05 else f"${m:+.1f}$") + "\\scriptsize{$\\pm$" + f"{se:.1f}".removeprefix("0") + "}"
        out.append(f"{b} n={len(qs)} runs={len(runs)} [{per}] delta {m:+.3f} +- {se:.3f} {cell}")
    print(" | ".join(out))
