"""CUDA graph coverage of the traces serve_run.py writes with PROFILE=1.

`python experiments/graphcov.py /tmp/prof`: for each setting directory and worker trace, how many
launches went through `cudaGraphLaunch` and how many were eager kernel launches, the GPU time of
graph and eager kernels, and the eager kernels by name. A setting whose forward fell out of the graph
shows many more eager launches per step than default vLLM.
"""
import collections, json, pathlib, sys

for d in sorted(pathlib.Path(sys.argv[1]).iterdir()):
    for f in sorted(d.glob("*.json")):
        ev = json.load(open(f))["traceEvents"]
        runtime = {e["args"]["correlation"]: e["name"] for e in ev
                   if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})}
        launches = collections.Counter(n for n in runtime.values() if "Launch" in n)
        graph_ms = eager_ms = 0.0
        eager = collections.Counter()
        for e in ev:
            if e.get("cat") != "kernel":
                continue
            if runtime.get(e["args"].get("correlation"), "").startswith("cudaGraphLaunch"):
                graph_ms += e.get("dur", 0) / 1e3
            else:
                eager_ms += e.get("dur", 0) / 1e3
                eager[e["name"][:90]] += 1
        n_graph = sum(v for k, v in launches.items() if k.startswith("cudaGraphLaunch"))
        print(f"@@PROF {d.name} {f.name.split('.')[0]} graph_launches={n_graph} "
              f"eager_launches={sum(launches.values()) - n_graph} graph_kernel_ms={graph_ms:.1f} "
              f"eager_kernel_ms={eager_ms:.1f}", flush=True)
        for name, n in eager.most_common(12):
            print(f"@@EAGER {d.name} {f.name.split('.')[0]} {n} {name}")
