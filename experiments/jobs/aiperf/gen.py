"""aiperf ShareGPT jobs, one per sweep, built from a GSM8K job spec so they run through the same queue."""
import json, sys
MODELS = {"qwen30b": "/models/bf16", "qwen35": "/models/q35_bf16"}
SETTINGS = "base,keep4-penalty8-any-rank,keep4-penalty8,eplb,keep4-penalty8-any-rank-with-eplb-ranks"
model = sys.argv[1]
# optional: "<input>x<output>" and the concurrency; InferenceX sends 10 x concurrency requests after 2 x concurrency warm-ups
work, conc = (sys.argv[2], int(sys.argv[3])) if len(sys.argv) > 2 else ("", 0)
extra = {"AIPERF_WORKLOAD": work, "AIPERF_CONCURRENCY": str(conc), "AIPERF_REQUESTS": str(10 * conc),
         "AIPERF_WARMUP": str(2 * conc)} if work else {}
sfx = f"-{work}" if work else ""
tpl = json.load(open("../gsm12/specs/acc10-qwen30b-lbar-gen-r0.json"))
c = tpl["spec"]["template"]["spec"]["containers"][0]
c["env"] += [{"name": k, "value": v} for k, v in extra.items()]
head, tail = c["args"][0].split("SCRIPT=experiments/evalrun.py bash experiments/run.sh || true")
script = open("aiperfrun.py").read()
assert "PYEOF" not in script
c["args"] = [head + "cat > experiments/aiperfrun.py <<'PYEOF'\n" + script + "PYEOF\n"
             "SCRIPT=experiments/aiperfrun.py bash experiments/run.sh || true\n"]
for r in (0, 1, 2):
    name = f"aiperf-{model}{sfx}-r{r}"
    tpl["metadata"]["name"] = tpl["spec"]["template"]["metadata"]["labels"]["job"] = name
    for e in c["env"]:
        v = {"SETTINGS": SETTINGS, "REP0": str(r), "MODEL": MODELS[model], "TAG": f"aiperf-{model}{sfx}",
             "EVAL_TASKS": ""}.get(e["name"])
        if v is not None:
            e["value"] = v
    json.dump(tpl, open(f"../gsm12/specs/{name}.json", "w"))
    print(name)
