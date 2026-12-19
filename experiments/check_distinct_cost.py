"""`python experiments/check_distinct_cost.py` (on a GPU): the distinct-expert cost (DEAR) in the
kernel matches the reference, cost 0 changes nothing, and a tile then uses fewer distinct experts."""
import torch

from placement_router.kernel import LOAD_TILE, select

torch.manual_seed(0)
t, e, k, keep, g = 4096, 128, 8, 4, 4
z = torch.randn(t, e, device="cuda")
pad = torch.rand(t, device="cuda") < 0.1
distinct = lambda i: sum(x[x >= 0].unique().numel() for x in i.view(-1, LOAD_TILE * k)) / (t // LOAD_TILE)
for kw in (dict(any_rank=True), dict(), dict(any_rank=True, load_penalty=8.0), dict(any_rank=True, is_padding=pad),
           dict(any_rank=True, mass=0.9, mass_norm=True), dict(any_rank=True, mass=0.9, mass_norm=True, is_padding=pad)):
    ids = lambda dev, c: select(z if dev == "cuda" else z.cpu(), k, keep, g, distinct_cost=c, **{
        n: v.to(dev) if torch.is_tensor(v) else v for n, v in kw.items()})[1].cpu().sort(1).values
    for c in (0.5, 2.0, 1e4):
        same = (ids("cuda", c) == ids("cpu", c)).all(1)
        assert same.float().mean() > 0.999, (kw, c, same.float().mean())
    assert torch.equal(ids("cuda", 0.0), select(z, k, keep, g, **kw)[1].cpu().sort(1).values)
    a, b = distinct(ids("cuda", 0.0)), distinct(ids("cuda", 1e4))
    assert b < a, (kw, a, b)
    print({n: v for n, v in kw.items() if n != "is_padding"}, "pad" if "is_padding" in kw else "",
          f"distinct experts per tile {a:.1f} -> {b:.1f}")
print("distinct cost: kernel ok")
