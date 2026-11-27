"""GPU time of one routing call, replayed from a CUDA graph as the engine runs it (one H100).
default vLLM = softmax + top-8 + renormalize; the rest = placement_router.kernel.select.
Logits: real Qwen3-30B router logits, 128 experts. Prints microseconds per call."""
import torch
from placement_router.kernel import select

d = torch.load("/results/advdump/q30_router_logits.pt")
z_all = torch.cat([v[0].float() for v in d["logits"].values()]).cuda()
K, KEEP, N = 8, 4, 50


def default(z):
    w, i = torch.softmax(z, -1).topk(K, -1)
    return w / w.sum(-1, keepdim=True), i


def timed(fn, z):
    for _ in range(5):
        fn(z)                                   # compile
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(N):
            out = fn(z)
    best = 1e9
    for _ in range(30):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); g.replay(); e.record(); torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / N * 1000)
    return best


for ranks in (2, 4):
    rules = {"default vLLM": default,
             "PAR head only (keep 4)": lambda z: select(z, K, KEEP, ranks),
             "DEAR": lambda z: select(z, K, KEEP, ranks, any_rank=True, distinct_cost=4.0),
             "LBAR": lambda z: select(z, K, KEEP, ranks, any_rank=True, load_penalty=8.0),
             "DEAR+LBAR": lambda z: select(z, K, KEEP, ranks, any_rank=True, load_penalty=8.0, distinct_cost=4.0)}
    for t in (16, 64, 256, 2048, 8192):
        z = z_all[:t].contiguous()
        print(f"@@KERNEL ranks={ranks} tokens={t:5d}  " + "  ".join(f"{n}: {timed(f, z):6.1f} us" for n, f in rules.items()), flush=True)
