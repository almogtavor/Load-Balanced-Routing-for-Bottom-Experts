"""DEAR end to end: `python gen.py <decode|prefill> <gpus>` writes specs/dear-qwen30b-<shape>-g<gpus>-r{0,1,2}.json.
serve_run.py throughput on real text (PROMPTS=text), one `vllm serve` per setting, DP = EP = <gpus>.
decode: 16 x gpus requests of 64 prompt tokens, 512 generated, so each DP rank decodes 16 tokens a step
(one kernel tile). prefill: the paper's shape, 64 requests of 4096 prompt tokens, 1 generated, 16384-token batches."""
import json, sys
shape, gpus = sys.argv[1], int(sys.argv[2])
DEAR, LBAR = "keep4-any-rank-distinct-cost4", "keep4-penalty8-any-rank"
ENV = {"decode": {"N_REQ": str(16 * gpus), "PROMPT_LEN": "64", "GEN_LEN": "512", "REPEATS": "4", "WARMUP": "1",
                  "SETTINGS": f"base,{DEAR},{LBAR},{LBAR}-distinct-cost4,base2"},
       "decode64": {"N_REQ": str(64 * gpus), "PROMPT_LEN": "64", "GEN_LEN": "512", "REPEATS": "4", "WARMUP": "1",
                    "SETTINGS": f"base,{DEAR},{LBAR},{LBAR}-distinct-cost4,base2"},   # 64 tokens a rank a step
       "prefill": {"N_REQ": "64", "PROMPT_LEN": "4096", "GEN_LEN": "1", "BATCH_TOK": "16384", "REPEATS": "6",
                   "SETTINGS": f"base,{DEAR},{LBAR},{LBAR}-distinct-cost4,base2"}}[shape]
tag = f"dear-compiled-launch-qwen30b-{shape}-g{gpus}"
ENV |= {"PROMPTS": "text", "GPUS": str(gpus), "DP": str(gpus), "TAG": tag, "MODEL": "/models/bf16",
        "EVAL_TASKS": "", "SCRIPT": "", "PATCH": open("../compiled/PATCH.b64").read().strip()}
tpl = json.load(open("../gsm12/specs/acc10-qwen30b-lbar-gen-r0.json"))
c = tpl["spec"]["template"]["spec"]["containers"][0]
have = {e["name"] for e in c["env"]}
c["env"] += [{"name": k, "value": ""} for k in ENV if k not in have]
head, _ = c["args"][0].split("SCRIPT=experiments/evalrun.py bash experiments/run.sh || true")
assert "|| { echo @@NOPATCH; exit 1; }" in head
head = head.replace("|| { echo @@NOPATCH; exit 1; }", "&& grep -q DISTINCT_COST src/placement_router/kernel.py && grep -q _KERNELS src/placement_router/kernel.py || { echo @@NOPATCH; exit 1; }")
c["args"] = [head + r'''cp -r . /tmp/placement-router && pip -q install --no-deps --no-build-isolation -e /tmp/placement-router
python3 experiments/check_distinct_cost.py && python3 experiments/check_new_rank_cost.py || { echo @@FAIL kernel check; exit 1; }
bash experiments/run.sh || true
python3 - <<'PY'
import glob, json
for f in sorted(glob.glob("runs/serve_*.json")):
    x = json.load(open(f))
    print("@@ITEM serve", f.split("serve_")[1][:-5], x["out_tok_per_s"], x["tot_tok_per_s"],
          " ".join(f"{r['out_tok_per_s']:.1f}" for r in x["throughput"]))
for f in sorted(glob.glob("runs/moetime_*.json")):
    x = json.load(open(f))
    print("@@MOE", f.split("moetime_")[1][:-5], json.dumps({k: v for k, v in x.items() if isinstance(v, dict)}))
PY
''']
for k in ("limits", "requests"):
    c["resources"][k]["nvidia.com/gpu"] = str(gpus)
    c["resources"][k]["memory"] = "350Gi" if gpus == 2 else c["resources"][k]["memory"]
tpl["metadata"]["labels"]["batch"] = "dear"
for r in (0, 1, 2):
    name = f"{tag}-r{r}"
    tpl["metadata"]["name"] = tpl["spec"]["template"]["metadata"]["labels"]["job"] = name
    for e in c["env"]:
        v = (ENV | {"REP0": str(r), "REPS": "1"}).get(e["name"])
        if v is not None:
            e["value"] = v
    json.dump(tpl, open(f"specs/{name}.json", "w"))
    print(name)
