"""Per decode step (2 ranks, 16 tokens each, real Qwen3-30B router logits): distinct experts and
token-expert pairs each rank has to compute (rank = expert id // 64). Tests whether DEM cuts the
total distinct experts but not the busier rank's."""
import torch
from placement_router.kernel import select

d = torch.load("/results/advdump/q30_router_logits.pt")
layers = [v[0].float() for v in d["logits"].values()]
K, KEEP, R, M, E = 8, 4, 2, 16, 128
rule = lambda **kw: (lambda z: select(z, K, KEEP, R, indices_dtype=torch.int64, any_rank=True, block_t=M, **kw)[1])
rules = {"default vLLM": lambda z: z.topk(K, -1).indices, "DEM": rule(distinct_cost=4.0),
         "LBAR": rule(load_penalty=8.0), "LBAR+DEM": rule(load_penalty=8.0, distinct_cost=4.0)}
for name, fn in rules.items():
    rows = []
    for z in layers:
        for s in range(0, 2048, R * M):
            ids = torch.cat([fn(z[s + r * M: s + (r + 1) * M].contiguous()) for r in range(R)]).long().flatten()
            dist = [ids[ids // (E // R) == r].unique().numel() for r in range(R)]
            pairs = [(ids // (E // R) == r).sum().item() for r in range(R)]
            rows.append([sum(dist), max(dist), min(dist), max(pairs), min(pairs)])
    t = torch.tensor(rows, dtype=torch.float).mean(0).tolist()
    print(f"@@RANKWAIT {name:13s} steps {len(rows)}  distinct total {t[0]:5.1f}  busier rank {t[1]:5.1f}  other rank {t[2]:5.1f}"
          f"  pairs busier rank {t[3]:5.1f}  other {t[4]:5.1f}", flush=True)
