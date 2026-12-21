"""One setting of the AgentX check: `aiperf profile --scenario inferencex-agentx-mvp` (SemiAnalysis's replay of
coding-agent traces, multi-turn streaming chat, most of each prompt a prefix-cache hit) against the `vllm serve`
(data-parallel, DeepEP) that `serve_run.py` starts.

Two server changes against the other runs, the same for every setting: the prefix cache is on, and a conversation
stays on one data-parallel rank (AgentX expects conversation-aware routing; vLLM's own balancer has none, each
rank has its own KV cache). The random seed is the sweep index, so every setting of a sweep replays the same traces.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

MW = "/tmp/agentx_middleware"
os.makedirs(MW, exist_ok=True)
with open(f"{MW}/session_rank.py", "w") as f:
    f.write('''import os
DP = int(os.environ.get("DP", 1))
ranks = {}  # conversation -> data-parallel rank, dealt in turn; one API server process, so one table


async def session_rank(request, call_next):
    sid = request.headers.get("x-session-id")
    if sid:
        rank = ranks.setdefault(sid, len(ranks) % DP)
        request.scope["headers"].append((b"x-data-parallel-rank", str(rank).encode()))
    return await call_next(request)
''')
cfg = json.load(open(os.path.join(os.environ["MODEL"], "config.json")))
native = max([v for c in (cfg, cfg.get("text_config") or {}) for k, v in c.items()
              if k == "max_position_embeddings" and isinstance(v, int)] or [0])
print("@@AGENTX native_context", native, flush=True)
os.environ["MAX_LEN"] = os.environ.get("MAX_LEN") or str(min(native or 262144, 262144))
import serve_run as S  # noqa: E402

CONCURRENCY = os.environ.get("AGENTX_CONCURRENCY") or "16"
DURATION = os.environ.get("AGENTX_DURATION") or "900"       # the scenario's minimum
WARMUP = os.environ.get("AGENTX_WARMUP") or "120"           # untimed, fills the prefix caches
SMOKE = os.environ.get("AGENTX_SMOKE") == "1"               # short run: aiperf marks it submission_valid=false
DATASET = "semianalysis_cc_traces_weka_062126_256k"          # no single request over 256k tokens
KEEP = "/results/aiperf"
_cmdline = S.cmdline


def cmdline() -> list[str]:
    return [a for a in _cmdline() if a != "--no-enable-prefix-caching"] + [
        "--enable-prompt-tokens-details", "--api-server-count", "1", "--middleware", "session_rank.session_rank"]


def main() -> None:
    S.setting_env()
    S.cmdline = cmdline
    run = f"{S.TAG}_{S.SETTING}_r{S.REP}"
    exe = "/tmp/aip14/bin/aiperf"
    if not os.path.exists(exe):  # its own venv, so aiperf's packages cannot change the vLLM being served
        subprocess.run([sys.executable, "-m", "venv", "/tmp/aip14"], check=True)
        subprocess.run(["/tmp/aip14/bin/python", "-m", "pip", "install", "-q", "aiperf==0.14.0"], check=True)
    out = S.OUT / f"aiperf_{run}"
    env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN" or v not in ("", "None")}
    env |= {"AIPERF_DATASET_CONFIGURATION_TIMEOUT": "1800", "AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT": "1800",
            "AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID": "1"}
    # Two pods got a cut traces.jsonl ("Trailing data") and every setting after reused it: parse it, fetch it again if cut.
    subprocess.run(["/tmp/aip14/bin/python", "-c", """import json
from huggingface_hub import hf_hub_download
for force in (False, True, True):
    f = hf_hub_download("semianalysisai/cc-traces-weka-062126-256k", "traces.jsonl", repo_type="dataset",
                        force_download=force)
    try:
        n = sum(1 for line in open(f) if line.strip() and json.loads(line))
        print("@@AGENTX traces", n, flush=True); break
    except ValueError as e:
        print("@@AGENTX traces cut, fetching again:", e, flush=True)"""], env=env)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [MW, os.environ.get("PYTHONPATH")]))  # for the server
    p = S.serve()
    try:
        rc = subprocess.run([
            exe, "profile", "--scenario", "inferencex-agentx-mvp", "--model", S.MODEL, "--url", S.URL,
            "--endpoint-type", "chat", "--streaming", "--public-dataset", DATASET, "--concurrency", CONCURRENCY,
            "--use-server-token-count", "--extra-inputs", "ignore_eos:true", "--cache-bust", "first_turn_prefix",
            "--system-idle-gap-cap-seconds", "10", "--trajectory-start-min-ratio", "0.0",
            "--trajectory-start-max-ratio", "1.0", "--benchmark-duration", DURATION,
            "--agentic-cache-warmup-duration", WARMUP, "--random-seed", S.REP,
            "--tokenizer", S.MODEL, "--tokenizer-trust-remote-code", "--ui-type", "none",
            "--no-gpu-telemetry", "--no-server-metrics", "--artifact-dir", str(out),
            *(["--unsafe-override"] if SMOKE else [])], env=env).returncode
    finally:
        S.kill(p)
    summary = out / "profile_export_aiperf.json"
    if rc or not summary.exists():
        print(f"@@FAIL agentx {run} rc={rc}", flush=True)
        return
    try:  # a spare copy only; the @@ITEM lines below carry the result, so a full PVC must not end the sweep
        os.makedirs(f"{KEEP}/{run}", exist_ok=True)
        shutil.copy(summary, f"{KEEP}/{run}/profile_export_aiperf.json")
    except OSError as e:
        print(f"@@WARN agentx {run} copy to {KEEP} failed: {e}", flush=True)
    j = json.load(open(summary))
    print("@@AGENTX", run, "concurrency", CONCURRENCY, "duration", DURATION, "max_len", os.environ["MAX_LEN"],
          {k: v for k, v in j.items() if isinstance(v, (str, int, float, bool))}, flush=True)
    for m, v in j.items():  # every metric aiperf reports, so cache reads and context overflows are in the log too
        for stat in ("avg", "p50", "p90", "p99"):
            if isinstance(v, dict) and isinstance(v.get(stat), (int, float)):
                print("@@ITEM aiperf", run, m, stat, v[stat], flush=True)


if __name__ == "__main__":
    main()
