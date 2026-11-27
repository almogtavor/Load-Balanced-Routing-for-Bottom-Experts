"""Job specs that use the direct-launch bundle (compiled/PATCH.b64). Run from the scratchpad root.
- hm3/specs/sharegpt-direct-launch-qwen30b-r<k>: ShareGPT load on 4 GPUs, EPLB against LBAR+EPLB, plus DEM.
- hm3/specs/agentx-qwen35-r<k>: same jobs, bundle swapped in place.
- dear/specs/aiperf-direct-launch-qwen30b-8192x1024-g2-r<k>: long-output load on 2 GPUs."""
import json, re, subprocess
PATCH = open("compiled/PATCH.b64").read().strip()
OLD = "|| { echo @@NOPATCH; exit 1; }"
LBAR = "keep4-penalty8-any-rank"
def make(src, dst, name, env, labels=None):
    d = json.load(open(src)); c = d["spec"]["template"]["spec"]["containers"][0]
    d["metadata"]["name"] = d["spec"]["template"]["metadata"]["labels"]["job"] = name
    for where in (d["metadata"], d["spec"]["template"]["metadata"]):
        where["labels"].update(labels or {})
    env = env | {"PATCH": PATCH}
    for e in c["env"]:
        if e["name"] in env:
            e["value"] = env.pop(e["name"])
    assert not env, env
    a = c["args"][0]; assert a.count(OLD) == 1
    if "_KERNELS" not in a:
        a = a.replace(OLD, "&& grep -q _KERNELS src/placement_router/kernel.py " + OLD)
    c["args"] = [a]
    for pat, f in re.findall(r'grep -q (?:"([^"]+)"|\S+) (\S+)', a.split(OLD)[0]):   # every check holds on the new bundle
        pat = pat or re.search(r"grep -q (\S+) " + re.escape(f), a)[1]
        assert subprocess.run(["grep", "-q", pat, "compiled/bundle/" + f]).returncode == 0, (pat, f)
    json.dump(d, open(dst, "w")); print(name, {e["name"]: e["value"] for e in c["env"] if e["name"] in ("SETTINGS", "TAG", "REP0", "GPUS", "EPLB_STEPS", "EPLB_WINDOW")}, d["metadata"]["labels"])
for k in range(3):
    make(f"hm3/specs/dem-sharegpt-qwen30b-r{k}.json", f"hm3/specs/sharegpt-direct-launch-qwen30b-r{k}.json",
         f"sharegpt-direct-launch-qwen30b-r{k}",
         {"SETTINGS": f"base,eplb,{LBAR}-prefill-only-with-eplb-ranks,{LBAR}-with-eplb-ranks,keep4-any-rank-distinct-cost4,base2",
          "TAG": "sharegpt-direct-launch-qwen30b"})
    make(f"hm3/specs/agentx-qwen35-r{k}.json", f"hm3/specs/agentx-qwen35-r{k}.json", f"agentx-qwen35-r{k}", {})
    make("aipg2/specs/aiperf-qwen30b-8192x1024-g2-eplb-default-interval-r0.json",
         f"dear/specs/aiperf-direct-launch-qwen30b-8192x1024-g2-r{k}.json", f"aiperf-direct-launch-qwen30b-8192x1024-g2-r{k}",
         {"SETTINGS": f"base,eplb,{LBAR}-with-eplb-ranks,{LBAR},base2", "TAG": "aiperf-direct-launch-qwen30b-8192x1024-g2",
          "REP0": str(k)}, {"batch": "dear"})
