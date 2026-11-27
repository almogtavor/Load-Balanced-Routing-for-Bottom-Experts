"""Two batches, one 4-GPU job at a time (label batch=hm3):
`sharegpt-prefill-only-qwen30b-r<k>`: the ShareGPT load of aiperf-qwen30b, seed k, with LBAR+EPLB applied at prefill only.
`loglik3-<model>-<setting>`: three runs of HellaSwag and MMLU for each of the seven settings of tab:accall.
Specs are copies of the gsm12 ones (same image, patch, volumes) with the env changed.
"""
import json
G = "../gsm12/specs/"
LBAR, PAR = "keep4-penalty8-any-rank", "keep4-penalty8"
SET = {"base": "base", "eplb": "eplb", "lbar": LBAR, "par": PAR, "lbar-eplb": LBAR + "-with-eplb-ranks",
       "par-eplb": PAR + "-with-eplb-ranks", "lbar-par-eplb": LBAR + "-new-rank-cost4-with-eplb-ranks"}
MODELS = {"qwen30b": "/models/bf16", "qwen35": "/models/q35_bf16", "gemma26b": "/models/gm_bf16"}
names = []


def write(src, name, env):
    j = json.load(open(G + src))
    j["metadata"]["name"] = name
    j["metadata"]["labels"]["batch"] = "hm3"
    t = j["spec"]["template"]; t["metadata"]["labels"]["job"] = name
    c = t["spec"]["containers"][0]
    for e in c["env"]:
        if e["name"] in env:
            e["value"] = env.pop(e["name"])
    assert not env, env
    if not any(v["name"] == "gm" for v in t["spec"]["volumes"]):
        t["spec"]["volumes"].append({"name": "gm", "persistentVolumeClaim": {"claimName": "model-gemma-4-26b-a4b-it-rwx"}})
        c["volumeMounts"].append({"mountPath": "/models/gm_bf16", "name": "gm", "readOnly": True})
    json.dump(j, open(f"specs/{name}.json", "w")); names.append(name)


for k in (0, 1, 2):
    write("aiperf-qwen30b-eplb-default-interval-r0.json", f"sharegpt-prefill-only-qwen30b-r{k}",
          {"SETTINGS": f"base,eplb,{LBAR}-prefill-only-with-eplb-ranks,{SET['lbar-eplb']},base2", "REP0": str(k),
           "TAG": "sharegpt-prefill-only-qwen30b"})
for model in ("qwen30b", "qwen35", "gemma26b"):
    for short, s in SET.items():
        write("acc10-qwen35-base-gen-r0.json", f"loglik3-{model}-{short}",
              {"SETTINGS": s, "MODEL": MODELS[model], "TAG": f"loglik3-{model}", "REPS": "3", "REP0": "0",
               "EVAL_TASKS": "hellaswag,mmlu", "EVAL_CHAT": "", "MAX_LEN": ""})
first = len(names)  # the jobs above were queued at the start; the ones below were appended later
# The other one-run HellaSwag and MMLU cells: tab:e2e (any-rank, both Qwen models) and tab:acc30 (Qwen3-30B).
EXTRA = {"qwen30b": ["keep6-penalty8-any-rank", "keep1-mass0.7-penalty8-any-rank", "keep1-mass0.6-penalty8-any-rank",
                     "keep6-penalty8", "keep6-sampled-from-top32", "keep4-sampled-from-top32", "keep1-mass0.6", "keep1-mass0.7"],
         "qwen35": ["keep6-penalty8-any-rank", "keep1-mass0.7-penalty8-any-rank", "keep1-mass0.6-penalty8-any-rank"]}
for model, settings in EXTRA.items():
    for s in settings:
        write("acc10-qwen35-base-gen-r0.json", f"loglik3-{model}-{s.replace('.', 'p')}",
              {"SETTINGS": s, "MODEL": MODELS[model], "TAG": f"loglik3-{model}", "REPS": "3", "REP0": "0",
               "EVAL_TASKS": "hellaswag,mmlu", "EVAL_CHAT": "", "MAX_LEN": ""})
import sys
open("queue.txt", "w" if "init" in sys.argv else "a").write("\n".join(names if "init" in sys.argv else names[first:]) + "\n")
print(len(names), "jobs")
