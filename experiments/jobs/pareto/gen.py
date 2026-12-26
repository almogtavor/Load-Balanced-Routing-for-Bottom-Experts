"""Accuracy against the head's probability mass, and AgentX speed, for LBAR and PAR on prompt tokens only (Qwen3.5, EP=4).

`python gen.py <workdir>` reads <workdir>/PATCH.b64 and writes <workdir>/specs/*.json and <workdir>/queue.txt:
  pareto-acc-qwen35-{lbar,par}-r0   GSM8K, HellaSwag, MMLU, GPQA-Diamond and ARC-Challenge for every setting
  pareto-gsm8k-qwen35-r{1,2}        GSM8K again, since one GSM8K run swings by about a point
  pareto-agentx-qwen35-r*           AIPerf AgentX, 1800 s per setting (900 s was too noisy to rank settings), 3 seeds
  extraranks-prefill-qwen35-r*      prefill throughput of PAR whose tail may open 1 or 2 more ranks, 5 seeds
  extraranks-*-to-*-prefill-qwen35-r*  the same throughput with the warm-up text of one kind and the timed text of another, 3 launches
  extraranks-gsm8k-qwen35-r*        GSM8K for the settings in EXTRA_GSM8K (default: every extra-ranks setting), 7 runs
PATCH.b64 as in ../dear/gen.py. Run with ../dem/run.sh <workdir> (label batch=dear).
"""
import json, os, sys

W = sys.argv[1]
os.makedirs(f"{W}/specs", exist_ok=True)
os.makedirs(f"{W}/logs", exist_ok=True)
PATCH = open(f"{W}/PATCH.b64").read().strip()
AGENTX = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../agentx/agentxrun.py")).read()
assert "PYEOF" not in AGENTX
HEADS = ["keep4", "keep1-mass0.6", "keep1-mass0.4", "keep1-mass0.2"]
RULES = {"lbar": "-penalty8-any-rank-prefill-only", "par": "-penalty8-prefill-only"}
SET = {r: [h + t for h in HEADS] for r, t in RULES.items()}
ALL = SET["lbar"] + SET["par"]
HEAD = r'''set -xuo pipefail
cd /results/placement-router-tilemass
mkdir -p /tmp/w/runs && cp -r $(ls -A | grep -vx runs) /tmp/w/ && cd /tmp/w
echo "$PATCH" | base64 -d | tar xzf - && grep -q PROF_STEPS experiments/serve_run.py && grep -q "Hybrid models (Qwen3.5)" src/placement_router/plugin.py && grep -q EXTRA_RANKS src/placement_router/kernel.py || { echo @@NOPATCH; exit 1; }
cat > experiments/agentxrun.py <<'PYEOF'
''' + AGENTX + r'''PYEOF
bash experiments/run.sh || true
'''
# one sum per run, task, filter and metric (the per-item dump reached 13 MB and the node rotated the log mid-dump);
# GSM8K answers over 60k characters are listed so the scorer can count them wrong
EVAL = r"""cd /tmp/w && python3 - <<'PY'
import glob, json, collections
s = collections.defaultdict(lambda: [0, 0.0])
for f in glob.glob("runs/eval_*/*/samples_*.jsonl"):
    run, task = f.split("/")[1], f.split("samples_")[1].rsplit("_2026", 1)[0]
    for line in open(f):
        x = json.loads(line)
        for m in ("acc", "acc_norm", "exact_match"):
            if isinstance(x.get(m), (int, float)):
                k = (run, task, x.get("filter") or "none", m)
                s[k][0] += 1; s[k][1] += float(x[m])
                if m == "exact_match" and len(str(x.get("resps", ""))) > 60000:
                    print("@@LONG", *k, x["doc_id"], float(x[m]))
for k, (n, t) in sorted(s.items()):
    print("@@ITEMSUM", *k, n, t)  # starts with @@ITEM, which the queue runner checks for
PY
"""
SERVE = r"""cd /tmp/w && python3 - <<'PY'
import glob, json
for f in sorted(glob.glob("runs/serve_*.json")):
    x = json.load(open(f))
    print("@@ITEM serve", f.split("serve_")[1][:-5], x["out_tok_per_s"], x["tot_tok_per_s"],
          " ".join(f"{r['tot_tok_per_s']:.1f}" for r in x["throughput"]))
PY
"""
BASE = dict(USER="vllm", LOGNAME="vllm", HOME="/tmp", HF_HOME="/tmp/hf", XDG_CACHE_HOME="/tmp/.cache",
            TRITON_CACHE_DIR="/tmp/triton", VLLM_CACHE_ROOT="/tmp/vllm", REPS="1", A2A="deepep_high_throughput",
            DP="4", GPUS="4", MODEL="/models/q35_bf16", GPU_UTIL="0.75", EPLB_STEPS="40", PATCH=PATCH)


def job(name, tail, **env):
    env = BASE | {"TAG": name.rsplit("-r", 1)[0]} | env
    return {"apiVersion": "batch/v1", "kind": "Job",
            "metadata": {"name": name, "namespace": "llm-d-pic",
                         "labels": {"app": "placement-router", "owner": "almogtavor", "batch": "dear"}},
            "spec": {"backoffLimit": 0, "template": {
                "metadata": {"labels": {"app": "placement-router", "owner": "almogtavor", "job": name}},
                "spec": {"restartPolicy": "Never",
                         "affinity": {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {"nodeSelectorTerms": [
                             {"matchExpressions": [{"key": "kubernetes.io/hostname", "operator": "NotIn",
                                                    "values": ["pokprod-b93r43s1", "pokprod-b93r38s0"]}]}]}}},
                         "containers": [{"name": "run", "image": "vllm/vllm-openai:v0.31.0",
                                         "command": ["/bin/bash", "-lc"], "args": [HEAD + tail],
                                         "env": [{"name": k, "value": v} for k, v in env.items()]
                                         + [{"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "llm-d-hf-token", "key": "HF_TOKEN"}}}],
                                         "resources": {"limits": {"cpu": "32", "memory": "700Gi", "nvidia.com/gpu": "4"},
                                                       "requests": {"cpu": "8", "memory": "700Gi", "nvidia.com/gpu": "4"}},
                                         "volumeMounts": [{"mountPath": "/models/q35_bf16", "name": "q35", "readOnly": True},
                                                          {"mountPath": "/results", "name": "results"},
                                                          {"mountPath": "/dev/shm", "name": "dshm"}]}],
                         "volumes": [{"name": "q35", "persistentVolumeClaim": {"claimName": "model-qwen-qwen35-35b-a3b-bf16-rwx"}},
                                     {"name": "results", "persistentVolumeClaim": {"claimName": "kvcache-bench-results-almogtavor"}},
                                     {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "64Gi"}}]}}}}


ACC = dict(SCRIPT="experiments/evalrun.py", BATCH_TOK="8192", MAX_LEN="36864")
SUITE = "gsm8k,hellaswag,mmlu,gpqa_diamond_letters,arc_challenge"
jobs = [job(f"pareto-acc-qwen35-{r}-r0", EVAL, REP0="0", EVAL_TASKS=SUITE, TAG="pareto-acc-qwen35",
            SETTINGS=",".join((["base"] if r == "lbar" else []) + SET[r]), **ACC) for r in RULES]
# the node rotated the PAR job's pod log, so all of keep4 but the end of MMLU was lost: rerun it alone
jobs += [job("pareto-acc-qwen35-par-keep4-r0", EVAL, REP0="0", EVAL_TASKS=SUITE, TAG="pareto-acc-qwen35",
             SETTINGS=SET["par"][0], **ACC)]
jobs += [job(f"pareto-gsm8k-qwen35-r{k}", EVAL, REP0=str(k), EVAL_TASKS="gsm8k", SETTINGS=",".join(["base"] + ALL), **ACC)
         for k in (1, 2)]
jobs += [job(f"pareto-agentx-qwen35-r{k}", "", REP0=str(k), SCRIPT="experiments/agentxrun.py", BATCH_TOK="16384",
             MAX_LEN="", AGENTX_CONCURRENCY="16", AGENTX_DURATION="1800", SETTINGS=",".join(["base"] + ALL + ["base2"]))
         for k in (0, 1, 2)]
# AgentX is mostly prefix-cache hits, so a prompt-token rule has little to move there: the paper's prefill shape
# on real text, prefix cache off (serve_run's default)
jobs += [job(f"pareto-prefill-qwen35-r{k}", SERVE, REP0=str(k), PROMPTS="text", N_REQ="64", PROMPT_LEN="4096",
             GEN_LEN="1", BATCH_TOK="16384", REPEATS="6", WARMUP="12", EVAL_TASKS="", SCRIPT="", MAX_LEN="",
             SETTINGS=",".join(["base"] + ALL + ["base2"])) for k in (0, 1, 2)]
# PAR whose tail may open `n` more ranks, between PAR (0) and the any-rank tail (4)
MASSES = ["keep1-mass0.6", "keep1-mass0.4", "keep1-mass0.2"]
EXTRA = [f"{h}-penalty8-extra-ranks{n}-prefill-only" for n in (1, 2) for h in MASSES]
jobs += [job(f"extraranks-prefill-qwen35-r{k}", SERVE, REP0=str(k), PROMPTS="text", N_REQ="64", PROMPT_LEN="4096",
             GEN_LEN="1", BATCH_TOK="16384", REPEATS="6", WARMUP="12", EVAL_TASKS="", SCRIPT="", MAX_LEN="",
             SETTINGS=",".join(["base"] + [h + RULES["par"] for h in MASSES] + EXTRA + ["base2"])) for k in range(5)]
# mass 0.3 joined after the first sweep: one extra rank costs 2.3 GSM8K points at mass 0.2 and none at mass 0.4
jobs += [job(f"extraranks-mass03-prefill-qwen35-r{k}", SERVE, REP0=str(k), PROMPTS="text", N_REQ="64", PROMPT_LEN="4096",
             GEN_LEN="1", BATCH_TOK="16384", REPEATS="6", WARMUP="12", EVAL_TASKS="", SCRIPT="", MAX_LEN="",
             SETTINGS="base,keep1-mass0.3-penalty8-prefill-only,keep1-mass0.3-penalty8-extra-ranks1-prefill-only,base2")
         for k in range(5)]
# the same settings when the timed text is one kind (prose, chat or code) and the warm-up text is another kind;
# EPLB runs last, since it is the setting that learns from the warm-up
PARTS = ["prose", "chat", "code"]
jobs += [job(f"extraranks-{PARTS[(t + 1) % 3]}-to-{PARTS[t]}-prefill-qwen35-r{k}", SERVE, REP0=str(k), PROMPTS="text",
             SHIFT=f"{(t + 1) % 3}:{t}", N_REQ="64", PROMPT_LEN="4096", GEN_LEN="1", BATCH_TOK="16384", REPEATS="6",
             WARMUP="12", EVAL_TASKS="", SCRIPT="", MAX_LEN="",
             SETTINGS=",".join(["base", "keep1-mass0.6" + RULES["par"]]
                               + [f"keep1-mass{m}-penalty8-extra-ranks1-prefill-only" for m in (0.4, 0.3, 0.2)]
                               + ["base2", "eplb"])) for t in range(3) for k in range(3)]
# runs 7 to 9 are for a setting that joined late
jobs += [job(f"extraranks-gsm8k-qwen35-r{k}", EVAL, REP0=str(k), EVAL_TASKS="gsm8k",
             SETTINGS=os.environ.get("EXTRA_GSM8K") or ",".join(["base"] + EXTRA), **ACC) for k in range(10)]
for j in jobs:
    json.dump(j, open(f"{W}/specs/{j['metadata']['name']}.json", "w"))
open(f"{W}/queue.txt", "w").write("\n".join(j["metadata"]["name"] for j in jobs) + "\n")
print("\n".join(j["metadata"]["name"] for j in jobs))
