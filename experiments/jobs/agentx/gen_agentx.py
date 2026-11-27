"""AgentX jobs (agentxrun.py), EP=4, label batch=hm3, built from a ShareGPT job spec so they run through the same queue.
`agentx-<model>-r<k>`: seed k, default vLLM twice, EPLB, LBAR prefill-only and LBAR+EPLB prefill-only.
`agentx-smoke-test-<model>`: one short default vLLM launch that checks the context window, the dataset and the cache.
"""
import json, sys
MODELS = {"qwen30b": "/models/bf16", "qwen35": "/models/q35_bf16", "gemma26b": "/models/gm_bf16"}
LBAR = "keep4-penalty8-any-rank-prefill-only"
SETTINGS = f"base,eplb,{LBAR},{LBAR}-with-eplb-ranks,base2"
model, conc = sys.argv[1], sys.argv[2]
script = open("agentxrun.py").read()
assert "PYEOF" not in script


def write(name, env):
    j = json.load(open("../hm3/specs/dem-sharegpt-qwen30b-r0.json"))   # carries the dear patch bundle and its check
    j["metadata"]["name"] = j["spec"]["template"]["metadata"]["labels"]["job"] = name
    c = j["spec"]["template"]["spec"]["containers"][0]
    head, _ = c["args"][0].split("cat > experiments/aiperfrun.py <<'PYEOF'")
    c["args"] = [head + "cat > experiments/agentxrun.py <<'PYEOF'\n" + script + "PYEOF\n"
                 "SCRIPT=experiments/agentxrun.py bash experiments/run.sh || true\n"]
    env = {"MODEL": MODELS[model], "TAG": f"agentx-{model}", "REPS": "1", "BATCH_TOK": "16384", "MAX_LEN": "",
           "HF_TOKEN": "", "AGENTX_CONCURRENCY": conc} | env
    have = {e["name"] for e in c["env"]}
    c["env"] += [{"name": k, "value": ""} for k in env if k not in have]
    for e in c["env"]:
        if e["name"] in env:
            e["value"] = env[e["name"]]
    assert len(name) <= 63
    json.dump(j, open(f"../hm3/specs/{name}.json", "w")); print(name)


write(f"agentx-smoke-test-{model}", {"SETTINGS": "base", "REP0": "0", "TAG": f"agentx-smoke-test-{model}",
                                     "AGENTX_SMOKE": "1", "AGENTX_DURATION": "240", "AGENTX_WARMUP": "60",
                                     "AGENTX_CONCURRENCY": "8"})
for k in (0, 1, 2):
    write(f"agentx-{model}-r{k}", {"SETTINGS": SETTINGS, "REP0": str(k)})
