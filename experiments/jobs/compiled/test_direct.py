"""The direct-launch `select` against the dispatcher one: same outputs, then host time per call."""
import importlib.util, itertools, time, torch
import placement_router.kernel as NEW
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
sp = importlib.util.spec_from_file_location("kernel_ref", "/tmp/w/src/placement_router/kernel.py")
REF = importlib.util.module_from_spec(sp); sp.loader.exec_module(REF)
assert hasattr(NEW, "_KERNELS") and not hasattr(REF, "_KERNELS")
d = torch.load("/results/advdump/q30_router_logits.pt")
Z = torch.cat([v[0].float() for v in d["logits"].values()]).cuda().contiguous()
print("logits", tuple(Z.shape)); E = Z.shape[1]; K = 8
RULES = {"DEAR": dict(any_rank=True, distinct_cost=4.0), "LBAR": dict(any_rank=True, load_penalty=8.0),
         "LBAR+DEAR": dict(any_rank=True, load_penalty=8.0, distinct_cost=4.0), "PAR": dict(load_penalty=8.0),
         "keep only": dict(), "new rank cost": dict(load_penalty=8.0, any_rank=True, new_rank_cost=2.0),
         "mass": dict(load_penalty=8.0, mass=0.6, mass_norm=True)}
g = torch.Generator().manual_seed(0); n = 0
for (name, kw), t, G, dt in itertools.product(RULES.items(), (1, 16, 17, 64, 1000, 2048, 8192), (2, 4),
                                               (None, torch.int32, torch.int64, torch.uint32)):
    z = Z[:t] if t <= Z.shape[0] else Z.repeat(t // Z.shape[0] + 1, 1)[:t].contiguous()
    extras = [dict(), dict(is_padding=(torch.rand(t, generator=g) < 0.2).cuda()), dict(scale=(torch.rand(E, generator=g) + 0.5).cuda())]
    if "load_penalty" in kw:
        extras.append(dict(eplb=(torch.randint(0, E + 16, (E, 4), generator=g).cuda(), torch.randint(1, 5, (E,), generator=g).cuda(), E + 16)))
    for ex in extras:
        rw, ri = REF.select(z, K, 4, G, indices_dtype=dt, **kw, **ex)
        for rep in range(3):                       # first call compiles, later ones launch directly
            w, i = NEW.select(z, K, 4, G, indices_dtype=dt, **kw, **ex)
            assert i.dtype == ri.dtype and torch.equal(i, ri) and torch.equal(w, rw), (name, t, G, dt, list(ex), rep)
        n += 1
# a view that starts off a 16-byte boundary takes the dispatcher and must agree too
zo = Z.half().flatten()[1:1 + 64 * E].view(64, E); assert zo.data_ptr() % 16
for _ in range(2):
    assert torch.equal(NEW.select(zo, K, 4, 2, **RULES["DEAR"])[1], REF.select(zo, K, 4, 2, **RULES["DEAR"])[1])
print("identical outputs in", n, "cases;", len(NEW._KERNELS), "compiled kernels kept")

def timed(fn, N=3000):
    for _ in range(200): fn()
    best = 1e9
    for _ in range(7):
        torch.cuda.synchronize(); s = time.perf_counter()
        for _ in range(N): fn()
        torch.cuda.synchronize(); best = min(best, (time.perf_counter() - s) / N * 1e6)
    return best
for t in (16, 64, 2048, 8192):
    z = Z[:t] if t <= Z.shape[0] else Z.repeat(t // Z.shape[0] + 1, 1)[:t].contiguous()
    row = [f"default vLLM {timed(lambda: fused_topk(z, z, K, True, torch.int64)):.1f}"]
    for name in ("DEAR", "LBAR", "LBAR+DEAR"):
        kw = RULES[name]
        row.append(f"{name} dispatcher {timed(lambda: REF.select(z, K, 4, 2, indices_dtype=torch.int64, **kw)):.1f} "
                   f"direct {timed(lambda: NEW.select(z, K, 4, 2, indices_dtype=torch.int64, **kw)):.1f}")
    print(f"@@HOST tokens {t} us per call: " + "; ".join(row), flush=True)
