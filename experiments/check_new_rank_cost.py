"""`python experiments/check_new_rank_cost.py` (on a GPU): the new-rank cost in the kernel matches
the reference, cost 0 is the any-rank tail (LBaR) and a large cost is the hot-rank tail (PAR)."""
import torch

from placement_router.kernel import select

torch.manual_seed(0)
t, e, k, keep, g = 4096, 128, 8, 4, 4
z = torch.randn(t, e, device="cuda")
l2p = torch.full((e, 2), -1, dtype=torch.int64)
l2p[:, 0] = torch.arange(e)
extra = torch.randperm(e)[:16]
l2p[extra, 1] = e + torch.arange(16)
rc = 1 + (l2p[:, 1] >= 0).long()
for eplb in (None, (l2p.cuda(), rc.cuda(), e + 16)):
    cpu = None if eplb is None else tuple(x.cpu() if torch.is_tensor(x) else x for x in eplb)
    ids = lambda dev, **kw: select(z if dev == "cuda" else z.cpu(), k, keep, g, load_penalty=8.0,
                                   eplb=eplb if dev == "cuda" else cpu, **kw)[1].cpu().sort(1).values
    for c in (0.5, 1.0, 2.0):
        same = (ids("cuda", any_rank=True, new_rank_cost=c) == ids("cpu", any_rank=True, new_rank_cost=c)).all(1)
        assert same.float().mean() > 0.999, (c, same.float().mean())
    assert torch.equal(ids("cuda", any_rank=True, new_rank_cost=0.0), ids("cuda", any_rank=True))
    assert torch.equal(ids("cpu", any_rank=True, new_rank_cost=1e4), ids("cpu"))
    assert torch.equal(ids("cuda", any_rank=True, new_rank_cost=1e4), ids("cuda"))
print("new rank cost: kernel ok")
