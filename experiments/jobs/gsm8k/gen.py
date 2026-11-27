"""The 12 missing GSM8K runs: plain LBAR and PAR on Qwen3-30B and Qwen3.5, runs 0-2, built like acc10."""
import json
PATCH = open("../patch/PATCH.b64").read().strip()
CHECK = ('echo "$PATCH" | base64 -d | tar xzf - && grep -q "EPLB\'s rank and not the block map" src/placement_router/kernel.py'
         ' && grep -q "timeout=86400" experiments/evalrun.py && grep -q "S.SETTING ==" experiments/nllserve.py'
         ' && grep -q "_ANY_RANK or _EPLB_RANKS" src/placement_router/plugin.py && grep -q NEW_RANK_COST src/placement_router/kernel.py'
         ' && grep -q "new_rank_cost=new_rank_cost()" src/placement_router/vendor/fused_topk_router.py || { echo @@NOPATCH; exit 1; }')
RUN = r'''set -xuo pipefail
cd /results/placement-router-tilemass
mkdir -p /tmp/w/runs && cp -r $(ls -A | grep -vx runs) /tmp/w/ && cd /tmp/w
''' + CHECK + r'''
SCRIPT=experiments/evalrun.py bash experiments/run.sh || true
python3 - <<'PY'
import glob, json
for f in glob.glob("runs/eval_*/*/samples_*.jsonl"):
    run, task = f.split("/")[1], f.split("samples_")[1].rsplit("_2026", 1)[0]
    for line in open(f):
        x = json.loads(line)
        for m in ("acc", "acc_norm", "exact_match", "math_verify"):
            if isinstance(x.get(m), (int, float)):
                if m in ("exact_match", "math_verify"):
                    print("@@LEN", run, task, x["doc_id"], len(str(x.get("resps", ""))))
                print("@@ITEM", run, task, x["doc_id"], x.get("filter") or "none", m, float(x[m]))
PY
'''
MODELS = {"qwen30b": "/models/bf16", "qwen35": "/models/q35_bf16"}
SET = {"lbar": "keep4-penalty8-any-rank", "par": "keep4-penalty8"}
names = []
for r in (0, 1, 2):
    for model in ("qwen35", "qwen30b"):
        for short, s in SET.items():
            name = f"acc10-{model}-{short}-gen-r{r}"
            env = dict(USER="vllm", LOGNAME="vllm", HOME="/tmp", HF_HOME="/tmp/hf", XDG_CACHE_HOME="/tmp/.cache",
                       TRITON_CACHE_DIR="/tmp/triton", VLLM_CACHE_ROOT="/tmp/vllm", SETTINGS=s, ARMS="", SCRIPT="",
                       REPS="1", REP0=str(r), A2A="deepep_high_throughput", DP="4", GPUS="4", MODEL=MODELS[model],
                       TAG=f"acc10-{model}", BATCH_TOK="8192", GPU_UTIL="0.75", EPLB_STEPS="40", EVAL_TASKS="gsm8k",
                       EVAL_CHAT="", MAX_LEN="36864", PATCH=PATCH)
            vols = [("qwen_tok", "q30", "/models/qwen_tok"), ("bf16", "q30", "/models/bf16"), ("q35", "q35", "/models/q35_bf16")]
            job = {"apiVersion": "batch/v1", "kind": "Job",
                   "metadata": {"name": name, "namespace": "llm-d-pic",
                                "labels": {"app": "placement-router", "owner": "almogtavor", "batch": "gsm12"}},
                   "spec": {"backoffLimit": 0, "template": {
                       "metadata": {"labels": {"app": "placement-router", "owner": "almogtavor", "job": name}},
                       "spec": {"restartPolicy": "Never",
                                "affinity": {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {"nodeSelectorTerms": [
                                    {"matchExpressions": [{"key": "kubernetes.io/hostname", "operator": "NotIn",
                                                           "values": ["pokprod-b93r43s1", "pokprod-b93r38s0"]}]}]}}},
                                "containers": [{"name": "run", "image": "vllm/vllm-openai:v0.31.0",
                                                "command": ["/bin/bash", "-lc"], "args": [RUN],
                                                "env": [{"name": k, "value": v} for k, v in env.items()]
                                                + [{"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "llm-d-hf-token", "key": "HF_TOKEN"}}}],
                                                "resources": {"limits": {"cpu": "32", "memory": "700Gi", "nvidia.com/gpu": "4"},
                                                              "requests": {"cpu": "8", "memory": "700Gi", "nvidia.com/gpu": "4"}},
                                                "volumeMounts": [{"mountPath": "/models/qwen_tok", "name": "q30", "readOnly": True},
                                                                 {"mountPath": "/models/bf16", "name": "q30", "readOnly": True},
                                                                 {"mountPath": "/models/q35_bf16", "name": "q35", "readOnly": True},
                                                                 {"mountPath": "/results", "name": "results"},
                                                                 {"mountPath": "/dev/shm", "name": "dshm"}]}],
                                "volumes": [{"name": "q30", "persistentVolumeClaim": {"claimName": "model-qwen-qwen3-30b-a3b-instruct-2507-rwx"}},
                                            {"name": "q35", "persistentVolumeClaim": {"claimName": "model-qwen-qwen35-35b-a3b-bf16-rwx"}},
                                            {"name": "results", "persistentVolumeClaim": {"claimName": "kvcache-bench-results-almogtavor"}},
                                            {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "64Gi"}}]}}}}
            json.dump(job, open(f"specs/{name}.json", "w")); names.append(name)
open("queue.txt", "w").write("\n".join(names) + "\n")
print(len(names), "jobs")
