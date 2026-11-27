"""Wall time of one routing call run eagerly from Python, as the engine runs it under DeepEP
(no CUDA graph): launch overhead on the host plus the GPU time. One H100, real Qwen3-30B router
logits, 128 experts. default vLLM = vLLM's own fused_topk op. Prints microseconds per call."""
import time
import torch
from placement_router.kernel import select
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk

d = torch.load("/results/advdump/q30_router_logits.pt")
z_all = torch.cat([v[0].float() for v in d["logits"].values()]).cuda()
K, KEEP, N = 8, 4, 2000


def timed(fn, z):
    for _ in range(50):
        fn(z)
    best = 1e9
    for _ in range(7):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(N):
            fn(z)
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t) / N * 1e6)
    return best


ranks = 2
rules = {"default vLLM": lambda z: fused_topk(z, z, K, True, torch.int64),
         "PAR head only (keep 4)": lambda z: select(z, K, KEEP, ranks, indices_dtype=torch.int64),
         "DEAR": lambda z: select(z, K, KEEP, ranks, indices_dtype=torch.int64, any_rank=True, distinct_cost=4.0),
         "LBAR": lambda z: select(z, K, KEEP, ranks, indices_dtype=torch.int64, any_rank=True, load_penalty=8.0),
         "DEAR+LBAR": lambda z: select(z, K, KEEP, ranks, indices_dtype=torch.int64, any_rank=True, load_penalty=8.0, distinct_cost=4.0)}
for t in (16, 64, 2048, 8192):
    z = z_all[:t].contiguous()
    print(f"@@HOST tokens={t:5d}  " + "  ".join(f"{n}: {timed(f, z):6.1f} us" for n, f in rules.items()), flush=True)
