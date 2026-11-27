"""Write the three-run HellaSwag and MMLU cells of one model into tab:accall of the paper.
Usage: python accall.py <model> <row prefix of the model's absolute row>, run from hm3/."""
import re, subprocess, sys
model, head = sys.argv[1], sys.argv[2]
ROWS = {"EPLB": "eplb", "LBAR": "lbar", "PAR": "par", "LBAR+EPLB": "lbar-eplb", "PAR+EPLB": "par-eplb",
        "LBAR+PAR+EPLB": "lbar-par-eplb"}
logs = [f"logs/loglik3-{model}-{s}.log" for s in ["base", *ROWS.values()]]
out = subprocess.run([sys.executable, "loglik.py", *logs], capture_output=True, text=True, check=True).stdout.splitlines()
cells = {}
for line in out[1:]:
    name = line.split(" | ")[0].removeprefix(f"loglik3-{model}-")
    cells[name] = [re.search(rf"{b} n=(\d+) runs=3 .* (\$\S+)$", part).group(2)
                   for b, part in zip(("hellaswag", "mmlu"), line.split(" | ")[1:3])]
print(out[1].split("delta")[0], out[1].split(" | ")[2].split("delta")[0])
P = "../paper/acl_latex.tex"
L = open(P).read().split("\n")
i = next(k for k, l in enumerate(L) if l.startswith(head + " & ") and L[k + 1].startswith("\\quad EPLB & "))
for label, short in ROWS.items():
    k = next(k for k in range(i + 1, i + 8) if L[k].startswith(f"\\quad {label} & "))
    p = L[k].split(" & ")
    print(f"{label:14s} {p[1]} {p[2]}  ->  {cells[short][0]} {cells[short][1]}")
    p[1:3] = cells[short]
    L[k] = " & ".join(p)
open(P, "w").write("\n".join(L))
