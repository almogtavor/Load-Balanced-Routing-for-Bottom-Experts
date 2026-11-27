"""DEM (code name DEAR, setting keep4-any-rank-distinct-cost4) jobs, EP=4, label batch=hm3. Every job carries
the dear patch bundle (the gsm12 one has no distinct cost) and checks for it before it runs.
`dem-prefill-<model>-r<k>`: prefill throughput on real text, the paper's shape, seed k.
`dem-accuracy-<model>`: HellaSwag, MMLU, GPQA-D and ARC-C, three runs, then WikiText NLL (default vLLM first).
`dem-gsm8k-<model>-r<k>`: GSM8K run k; `dem-gsm8k-gemma26b-base` is Gemma's default vLLM run (no log of it is left).
`dem-sharegpt-qwen30b-r<k>`: the ShareGPT load of aiperf-qwen30b, seed k.
It also rewrites `loglik3-<model>-base` to score GPQA-D and ARC-C, so DEM pairs with it by question.
"""
import json
G = "../gsm12/specs/"
DEM, LBAR = "keep4-any-rank-distinct-cost4", "keep4-penalty8-any-rank"
MODELS = {"qwen30b": ("/models/bf16", ""), "qwen35": ("/models/q35_bf16", ""), "gemma26b": ("/models/gm_bf16", "1")}
PATCH = open("../dear/PATCH.b64").read().strip()
TASKS = "hellaswag,mmlu,gpqa_diamond_letters,arc_challenge"
OLD = "|| { echo @@NOPATCH; exit 1; }"
KILL = "nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 || true; /bin/sleep 15\n"
RUN = "SCRIPT=experiments/evalrun.py bash experiments/run.sh || true\n"
names = []


def write(src, name, env, body=None, dem=True):
    """Copy a gsm12 spec; `body(script)` rewrites the job script after the patch check."""
    j = json.load(open(G + src))
    j["metadata"]["name"] = name
    j["metadata"]["labels"]["batch"] = "hm3"
    t = j["spec"]["template"]; t["metadata"]["labels"]["job"] = name
    c = t["spec"]["containers"][0]
    if dem:
        env = env | {"PATCH": PATCH}
        assert c["args"][0].count(OLD) == 1
        c["args"][0] = c["args"][0].replace(OLD, "&& grep -q DISTINCT_COST src/placement_router/kernel.py " + OLD)
    if body:
        c["args"][0] = body(c["args"][0])
    have = {e["name"] for e in c["env"]}
    c["env"] += [{"name": k, "value": ""} for k in env if k not in have]
    for e in c["env"]:
        if e["name"] in env:
            e["value"] = env[e["name"]]
    if not any(v["name"] == "gm" for v in t["spec"]["volumes"]):
        t["spec"]["volumes"].append({"name": "gm", "persistentVolumeClaim": {"claimName": "model-gemma-4-26b-a4b-it-rwx"}})
        c["volumeMounts"].append({"mountPath": "/models/gm_bf16", "name": "gm", "readOnly": True})
    assert len(name) <= 63
    json.dump(j, open(f"specs/{name}.json", "w")); names.append(name)


def prefill(script):
    head, _ = script.split(RUN)
    return head + r'''cp -r . /tmp/placement-router && pip -q install --no-deps --no-build-isolation -e /tmp/placement-router
python3 experiments/check_distinct_cost.py && python3 experiments/check_new_rank_cost.py || { echo @@FAIL kernel check; exit 1; }
bash experiments/run.sh || true
python3 - <<'PY'
import glob, json
for f in sorted(glob.glob("runs/serve_*.json")):
    x = json.load(open(f))
    print("@@ITEM serve", f.split("serve_")[1][:-5], x["out_tok_per_s"], x["tot_tok_per_s"],
          " ".join(f"{r['tot_tok_per_s']:.1f}" for r in x["throughput"]))
PY
'''


def accuracy(model, chat):
    def body(script):
        head, tail = script.split(RUN)
        return head + RUN + KILL + (f"CHAT={chat} STREAM=wikitext EVAL_TASKS= SCRIPT=experiments/nllserve.py TAG=nll-wikitext-dem-{model} REPS=1 "
                                    f"SETTINGS=base,{DEM} bash experiments/run.sh || true\n") + tail + r'''python3 - <<'PY'
import glob, json
for f in glob.glob("runs/nll_*.json"):
    x = json.load(open(f))
    for s, r in x["settings"].items():
        print("@@NLL", x["tag"], s, r["nll"], r["dnll"], r["dnll_se"], x["n_win"], x["seq_len"], x["stream"])
PY
'''
    return body


for model, (path, chat) in MODELS.items():
    for k in (0, 1, 2):
        write("acc10-qwen30b-lbar-gen-r0.json", f"dem-prefill-{model}-r{k}",
              {"SETTINGS": f"base,{DEM},{LBAR},{LBAR}-distinct-cost4,base2", "MODEL": path, "TAG": f"dem-prefill-{model}",
               "REPS": "1", "REP0": str(k), "N_REQ": "64", "PROMPT_LEN": "4096", "GEN_LEN": "1", "BATCH_TOK": "16384",
               "REPEATS": "6", "WARMUP": "12", "PROMPTS": "text", "EVAL_TASKS": "", "MAX_LEN": "", "SCRIPT": ""}, prefill)
    write("acc10-qwen35-base-gen-r0.json", f"dem-accuracy-{model}",
          {"SETTINGS": DEM, "MODEL": path, "TAG": f"loglik3-{model}", "REPS": "3", "REP0": "0", "EVAL_TASKS": TASKS,
           "EVAL_CHAT": "", "MAX_LEN": ""}, accuracy(model, chat))
    write("acc10-qwen35-base-gen-r0.json", f"loglik3-{model}-base",
          {"SETTINGS": "base", "MODEL": path, "TAG": f"loglik3-{model}", "REPS": "3", "REP0": "0", "EVAL_TASKS": TASKS,
           "EVAL_CHAT": "", "MAX_LEN": ""}, dem=False)
    names.pop()  # already in the queue
    for k in (["base"] if model == "gemma26b" else []) + [0, 1, 2]:
        write("acc10-qwen35-base-gen-r0.json", f"dem-gsm8k-{model}-{k if k == 'base' else f'r{k}'}",
              {"SETTINGS": "base" if k == "base" else DEM, "MODEL": path, "TAG": f"acc10-{model}", "REPS": "1",
               "REP0": "0" if k == "base" else str(k), "EVAL_TASKS": "gsm8k", "EVAL_CHAT": chat, "MAX_LEN": "36864"})
for k in (0, 1, 2):
    write("aiperf-qwen30b-eplb-default-interval-r0.json", f"dem-sharegpt-qwen30b-r{k}",
          {"SETTINGS": f"base,{DEM},base2", "REP0": str(k), "TAG": "dem-sharegpt-qwen30b"})
print("\n".join(names))
