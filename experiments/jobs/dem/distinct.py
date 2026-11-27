"""Distinct experts a decode step touches, engine rule (placement_router.kernel.select), real
Qwen3-30B router logits, 2 DP ranks each routing its own M tokens (EP=2, 128 experts).
kept = share of default top-8 probability mass the picks keep."""
import torch
from placement_router.kernel import select

d = torch.load("/results/advdump/q30_router_logits.pt")
layers = [v[0].float().cuda() for v in d["logits"].values()]
print("@@SHAPE", len(layers), tuple(layers[0].shape), flush=True)
K, KEEP, R = 8, 4, 2


def default(z, **_):
    w, i = torch.softmax(z, -1).topk(K, -1)
    return w, i


def rule(**kw):
    return lambda z, bt: select(z, K, KEEP, R, indices_dtype=torch.int64, any_rank=True, block_t=bt, **kw)


rules = {"default vLLM": lambda z, bt: default(z),
         "DEAR cost 4": rule(distinct_cost=4.0), "DEAR cost 8": rule(distinct_cost=8.0),
         "DEAR cost 1e4": rule(distinct_cost=1e4), "LBAR": rule(load_penalty=8.0),
         "DEAR+LBAR": rule(load_penalty=8.0, distinct_cost=4.0)}
for m in (16, 64):
    for bt in (16, 64):
        if bt > m:
            continue
        out = []
        for name, fn in rules.items():
            n = cnt = kept = 0.0
            try:
                for z in layers:
                    p = torch.softmax(z, -1)
                    top = p.topk(K, -1).values.sum(-1)
                    for s in range(0, min(z.shape[0], 4096) - R * m + 1, R * m):
                        ids = torch.cat([fn(z[s + r * m: s + (r + 1) * m].contiguous(), bt)[1] for r in range(R)])
                        cnt += ids.unique().numel(); n += 1
                        kept += (p[s: s + R * m].gather(1, ids.long()).sum(-1) / top[s: s + R * m]).mean().item()
                out.append(f"{name}: {cnt / n:5.1f} distinct, kept {kept / n:.3f}")
            except Exception as e:
                out.append(f"{name}: {type(e).__name__} {str(e)[:60]}")
        print(f"@@DISTINCT tokens/rank={m} tile={bt}  " + "  |  ".join(out), flush=True)
