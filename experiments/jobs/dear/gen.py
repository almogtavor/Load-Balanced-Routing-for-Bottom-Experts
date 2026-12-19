"""DEAR at decode on Qwen3.5, 4 GPUs, DeepEP low-latency (CUDA graphs): the +55% setting.

`python gen.py <workdir>` reads <workdir>/PATCH.b64 and writes <workdir>/specs/*.json and <workdir>/queue.txt:
  dear-profile-qwen35-g4        base, DEAR, base2 with PROFILE=1: CUDA graph coverage of each (graphcov.py)
  dear-mass-head-qwen35-g4-r*   DEAR with a head picked by probability mass, 3 seeds
  dear-gsm8k-qwen35-g4-r*       GSM8K with full DEAR routing (prefill and decode) against default vLLM, 3 runs
PATCH.b64, from the repo root: tar czf - --exclude __pycache__ --exclude experiments/jobs experiments pyproject.toml src | base64
(one env value must stay under Linux's 128 KB per-argument limit, or the container fails to start).
Specs carry the code patch and a secret reference, so they stay out of git. Run them with ../dem/run.sh <workdir>.
"""
import json, os, sys

W = sys.argv[1]
os.makedirs(f"{W}/specs", exist_ok=True)
os.makedirs(f"{W}/logs", exist_ok=True)
PATCH = open(f"{W}/PATCH.b64").read().strip()
DEAR = "keep4-any-rank-distinct-cost4"
HEAD = r'''set -xuo pipefail
cd /results/placement-router-tilemass
mkdir -p /tmp/w/runs && cp -r $(ls -A | grep -vx runs) /tmp/w/ && cd /tmp/w
echo "$PATCH" | base64 -d | tar xzf - && grep -q PROF_STEPS experiments/serve_run.py && grep -q "n.numel()).to(topk_ids.dtype)" src/placement_router/kernel.py || { echo @@NOPATCH; exit 1; }
cp -r . /tmp/placement-router && pip -q install --no-deps --no-build-isolation -e /tmp/placement-router
python3 experiments/check_distinct_cost.py && python3 experiments/check_new_rank_cost.py || { echo @@FAIL kernel check; exit 1; }
bash experiments/run.sh || true
'''
SERVE = r'''[ -d /tmp/prof ] && python3 experiments/graphcov.py /tmp/prof
python3 - <<'PY'
import glob, json
for f in sorted(glob.glob("runs/serve_*.json")):
    x = json.load(open(f))
    print("@@ITEM serve", f.split("serve_")[1][:-5], x["out_tok_per_s"], x["tot_tok_per_s"],
          " ".join(f"{r['out_tok_per_s']:.1f}" for r in x["throughput"]))
PY
'''
EVAL = r'''python3 - <<'PY'
import glob, json
for f in glob.glob("runs/eval_*/*/samples_*.jsonl"):
    run, task = f.split("/")[1], f.split("samples_")[1].rsplit("_2026", 1)[0]
    for line in open(f):
        x = json.loads(line)
        if isinstance(x.get("exact_match"), (int, float)):
            print("@@LEN", run, task, x["doc_id"], len(str(x.get("resps", ""))))
            print("@@ITEM", run, task, x["doc_id"], x.get("filter") or "none", "exact_match", float(x["exact_match"]))
PY
'''
BASE = dict(USER="vllm", LOGNAME="vllm", HOME="/tmp", HF_HOME="/tmp/hf", XDG_CACHE_HOME="/tmp/.cache",
            TRITON_CACHE_DIR="/tmp/triton", VLLM_CACHE_ROOT="/tmp/vllm", REPS="1", A2A="deepep_low_latency",
            DP="4", GPUS="4", MODEL="/models/q35_bf16", BATCH_TOK="256", GPU_UTIL="0.75", MAX_LEN="36864",
            PROMPTS="text", N_REQ="32", PROMPT_LEN="64", GEN_LEN="512", REPEATS="4", WARMUP="1", PATCH=PATCH)


def job(name, tail, mem, **env):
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
                                         "resources": {"limits": {"cpu": "32", "memory": mem, "nvidia.com/gpu": "4"},
                                                       "requests": {"cpu": "8", "memory": mem, "nvidia.com/gpu": "4"}},
                                         "volumeMounts": [{"mountPath": "/models/qwen_tok", "name": "q30", "readOnly": True},
                                                          {"mountPath": "/models/q35_bf16", "name": "q35", "readOnly": True},
                                                          {"mountPath": "/results", "name": "results"},
                                                          {"mountPath": "/dev/shm", "name": "dshm"}]}],
                         "volumes": [{"name": "q30", "persistentVolumeClaim": {"claimName": "model-qwen-qwen3-30b-a3b-instruct-2507-rwx"}},
                                     {"name": "q35", "persistentVolumeClaim": {"claimName": "model-qwen-qwen35-35b-a3b-bf16-rwx"}},
                                     {"name": "results", "persistentVolumeClaim": {"claimName": "kvcache-bench-results-almogtavor"}},
                                     {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "64Gi"}}]}}}}


jobs = [job("dear-profile-qwen35-g4", SERVE, "350Gi", SETTINGS=f"base,{DEAR},base2", REP0="0", PROFILE="1")]
jobs += [job(f"dear-mass-head-qwen35-g4-r{r}", SERVE, "350Gi", REP0=str(r),
             SETTINGS=f"base,{DEAR},keep1-mass0.6-any-rank-distinct-cost4,keep1-mass0.8-any-rank-distinct-cost4,base2")
         for r in (0, 1, 2)]
jobs += [job(f"dear-gsm8k-qwen35-g4-r{r}", EVAL, "700Gi", REP0=str(r), SETTINGS=f"base,{DEAR}",
             SCRIPT="experiments/evalrun.py", EVAL_TASKS="gsm8k") for r in (0, 1, 2)]
for j in jobs:
    json.dump(j, open(f"{W}/specs/{j['metadata']['name']}.json", "w"))
open(f"{W}/queue.txt", "w").write("\n".join(j["metadata"]["name"] for j in jobs) + "\n")
print("\n".join(j["metadata"]["name"] for j in jobs))
