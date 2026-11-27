import sys
p = sys.argv[1]; s = open(p).read()
a = s.index("        out = torch.empty(t, k, dtype=torch.int32, device=logits.device)\n")
b = s.index("        return w, out.to(indices_dtype or torch.int32)\n") + len("        return w, out.to(indices_dtype or torch.int32)\n")
new = '''        # The kernel stores ids straight into a signed target dtype; an unsigned one still takes
        # the cast, because -1 must reinterpret there as the 4294967295 vLLM's own padding produces.
        dt = indices_dtype or torch.int32
        out = torch.empty(t, k, dtype=dt if dt in (torch.int32, torch.int64) else torch.int32,
                          device=logits.device)
        w = torch.empty(t, k, dtype=torch.float32, device=logits.device)
        bt = block_t if load_penalty or distinct_cost else 1
        # A lone tile is latency-bound and splits over 8 warps; once the grid fills the GPU, 4
        # win (H100, 32-16384 tokens). `t` is fixed per captured graph, so this is two compiles.
        warps = 8 if bt > 1 and t <= 1024 else 4
        pad = out if is_padding is None else is_padding
        sc = w if scale is None else scale
        l2p, rc, n_phys = eplb if eplb is not None else (out, out, n_ranks)
        args = (logits, out, w, pad, sc, l2p, rc, l2p.stride(0), n_phys // n_ranks,
                logits.stride(0), t, e, k, keep, n_ranks, bt, triton.next_power_of_2(e),
                triton.next_power_of_2(n_ranks), is_padding is not None, scale is not None,
                eplb is not None, float(load_penalty), float(mass), bool(mass_norm),
                bool(any_rank), float(new_rank_cost), float(distinct_cost))
        # Triton's Python dispatcher binds and hashes all 27 arguments on every call, about twice
        # the host time of default vLLM's compiled top-k. So the compiled kernel is kept under
        # everything Triton specializes on (dtypes, integer values, constexprs; pointers 16-byte
        # aligned) and later calls go to its launcher directly. Ceiling: this skips Triton's
        # launch hooks, so a profiler attached through them does not see these launches.
        dev = triton.runtime.driver.active.get_current_device()
        key = (dev, logits.dtype, out.dtype, pad.dtype, sc.dtype, l2p.dtype, rc.dtype, warps) + args[7:]
        kern = _KERNELS.get(key)
        grid = triton.cdiv(t, bt)
        if kern is None or (logits.data_ptr() | pad.data_ptr() | sc.data_ptr() | l2p.data_ptr()
                            | rc.data_ptr()) & 15:
            _KERNELS[key] = _par_select.run(*args, grid=(grid,), warmup=False, num_warps=warps)
        else:
            kern.run(grid, 1, 1, triton.runtime.driver.active.get_current_stream(dev), kern.function,
                     kern.packed_metadata, None, None, None, *args)
        return w, out if out.dtype == dt else out.to(dt)
'''
s = s[:a] + new + s[b:]
anchor = "def select(logits: torch.Tensor, k: int, keep: int, n_ranks: int,\n"
assert s.count(anchor) == 1
s = s.replace(anchor, "_KERNELS: dict = {}  # what Triton specializes on -> the compiled `_par_select`\n\n\n" + anchor)
open(p, "w").write(s)
