"""One setting of the aiperf check: `aiperf profile` on its public ShareGPT dataset (multi-turn chat,
streaming), against the same `vllm serve` (data-parallel, DeepEP) that `serve_run.py` times.

The random seed is the sweep index, so the three sweeps are three shuffles of the dataset and every
setting of a sweep gets the same requests. `ignore_eos` holds each answer at the length ShareGPT
recorded for it, so the settings generate the same number of tokens.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

os.environ["MAX_LEN"] = os.environ.get("MAX_LEN") or "32768"   # multi-turn history; prompts are <= 1024 a turn
import serve_run as S  # noqa: E402

CONCURRENCY = os.environ.get("AIPERF_CONCURRENCY") or "128"
REQUESTS = os.environ.get("AIPERF_REQUESTS") or "2000"
WARMUP = os.environ.get("AIPERF_WARMUP") or "256"
# "sharegpt", or "<input tokens>x<output tokens>": the InferenceX fixed-sequence shape on aiperf's synthetic text
WORKLOAD = os.environ.get("AIPERF_WORKLOAD") or "sharegpt"
KEEP = "/results/aiperf"                                      # summaries and one copy of the dataset
DATA = "ShareGPT_V3_unfiltered_cleaned_split.json"
METRICS = ("request_throughput", "output_token_throughput", "total_token_throughput", "time_to_first_token",
           "inter_token_latency", "request_latency", "benchmark_duration", "request_count",
           "request_error_rate", "total_isl", "total_osl", "osl_mismatch_count")


def main() -> None:
    S.setting_env()
    run = f"{S.TAG}_{S.SETTING}_r{S.REP}"
    exe = "/tmp/aip/bin/aiperf"
    if not os.path.exists(exe):  # its own venv, so aiperf's packages cannot change the vLLM being served
        subprocess.run([sys.executable, "-m", "venv", "/tmp/aip"], check=True)
        subprocess.run(["/tmp/aip/bin/python", "-m", "pip", "install", "-q", "aiperf==0.13.0"], check=True)
    cache = f".cache/aiperf/datasets/{DATA}"                   # aiperf's cache, relative to the working directory
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    if not os.path.exists(cache) and os.path.exists(f"{KEEP}/{DATA}"):
        shutil.copy(f"{KEEP}/{DATA}", cache)
    out = S.OUT / f"aiperf_{run}"
    if WORKLOAD == "sharegpt":
        data = ["--public-dataset", "sharegpt", "--dataset-sampling-strategy", "shuffle"]
    else:
        isl, osl = WORKLOAD.split("x")
        data = ["--synthetic-input-tokens-mean", isl, "--synthetic-input-tokens-stddev", "0",
                "--output-tokens-mean", osl, "--output-tokens-stddev", "0"]
    p = S.serve()
    try:
        rc = subprocess.run([
            exe, "profile", "--model", S.MODEL, "--url", S.URL, "--endpoint-type", "chat", "--streaming",
            *data, "--random-seed", S.REP,
            "--tokenizer", S.MODEL, "--concurrency", CONCURRENCY, "--request-count", REQUESTS,
            "--warmup-request-count", WARMUP, "--extra-inputs", "ignore_eos:true", "--ui-type", "none",
            "--no-gpu-telemetry", "--no-server-metrics", "--artifact-dir", str(out)]).returncode
    finally:
        S.kill(p)
    os.makedirs(KEEP, exist_ok=True)
    if os.path.exists(cache) and not os.path.exists(f"{KEEP}/{DATA}"):
        shutil.copy(cache, f"{KEEP}/{DATA}.part")
        os.replace(f"{KEEP}/{DATA}.part", f"{KEEP}/{DATA}")
    summary = out / "profile_export_aiperf.json"
    if rc or not summary.exists():
        print(f"@@FAIL aiperf {run} rc={rc}", flush=True)
        return
    os.makedirs(f"{KEEP}/{run}", exist_ok=True)
    for f in ("profile_export_aiperf.json", "profile_export_aiperf.csv"):
        shutil.copy(out / f, f"{KEEP}/{run}/{f}")
    j = json.load(open(summary))
    for m in METRICS:
        for stat in ("avg", "p50", "p99"):
            if isinstance(j.get(m, {}).get(stat), (int, float)):
                print("@@ITEM aiperf", run, m, stat, j[m][stat], flush=True)


if __name__ == "__main__":
    main()
