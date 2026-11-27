import time, torch, triton, inspect
from triton.runtime import driver
from triton import knobs
from triton.compiler.compiler import CompiledKernel
import placement_router.kernel as KM
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
print(inspect.getsource(CompiledKernel.launch_metadata))
print("hooks", knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook, knobs.runtime.add_stages_inspection_hook)
print(inspect.getsource(type(driver.active).__init__)[-900:])
d = torch.load("/results/advdump/q30_router_logits.pt")
z = torch.cat([v[0].float() for v in d["logits"].values()]).cuda()[:16].contiguous()
N = 3000
def timed(fn):
    for _ in range(100): fn()
    best = 1e9
    for _ in range(7):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(N): fn()
        torch.cuda.synchronize(); best = min(best, (time.perf_counter() - t) / N * 1e6)
    return best
sel = lambda: KM.select(z, 8, 4, 2, indices_dtype=torch.int64, any_rank=True, distinct_cost=4.0)
print("default vLLM", timed(lambda: fused_topk(z, z, 8, True, torch.int64)))
print("select", timed(sel))
print("select int32 out (no cast)", timed(lambda: KM.select(z, 8, 4, 2, any_rank=True, distinct_cost=4.0)))
print("2x empty", timed(lambda: (torch.empty(16, 8, dtype=torch.int32, device=z.device), torch.empty(16, 8, dtype=torch.float32, device=z.device))))
o = torch.empty(16, 8, dtype=torch.int32, device=z.device)
print("to int64", timed(lambda: o.to(torch.int64)))
dev = driver.active.get_current_device()
print("get device", timed(lambda: driver.active.get_current_device()), "get stream", timed(lambda: driver.active.get_current_stream(dev)))
print("raw stream", timed(lambda: torch._C._cuda_getCurrentRawStream(dev)))
# the compiled kernel and its bound argument list, then the launcher alone
jf = KM._par_select
w = torch.empty(16, 8, dtype=torch.float32, device=z.device)
kw = dict(K=8, KEEP=4, N_RANKS=2, BLOCK_T=16, BLOCK_E=128, BLOCK_G=2, HAS_EPLB=False, HAS_PAD=False, HAS_SCALE=False,
          LOAD_PENALTY=0.0, MASS=0.0, MASS_NORM=False, ANY_RANK=True, NEW_RANK_COST=0.0, DISTINCT_COST=4.0, num_warps=8)
pos = (z, o, w, o, w, o, o, o.stride(0), 1, z.stride(0), 16, 128)
kern = jf.run(*pos, grid=(1,), warmup=False, **kw)
binder = jf.device_caches[dev][4]
bound, spec, opts = binder(*pos, **kw)
print("specialization", spec); print("bound keys", list(bound.keys()))
vals = list(bound.values())
stream = driver.active.get_current_stream(dev)
print("binder", timed(lambda: binder(*pos, **kw)))
print("jit run (kernel + dispatcher)", timed(lambda: jf.run(*pos, grid=(1,), warmup=False, **kw)))
print("launcher only", timed(lambda: kern.run(1, 1, 1, stream, kern.function, kern.packed_metadata, None, None, None, *vals)))
