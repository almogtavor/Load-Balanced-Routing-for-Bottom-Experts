"""The placement-aware rewrite of a top-k selection, as a kernel.

A top-k MoE router sends every token to `k` experts. Under expert parallelism those experts
sit on up to `k` different ranks, and the all-to-all dispatch moves a token's hidden state
once per *destination rank* - so a layer's communication volume is `sum_t d(t)`, the per-token
rank fan-out, not `sum_t k`. The expert GEMM work is `sum_t k` and nothing here changes it.

The rule: keep the top `keep` picks by score, then replace the remaining `k - keep` picks with
the highest-scoring experts that live on ranks the head already forces a visit to. Fan-out
collapses to `|ranks of the top keep|` and every destination stays one the token was already
paying for.

`load_penalty` is the correction for what that rule gets wrong. Summed volume is not what sets a step:
the all-to-all and the expert GEMM behind it both end when the *slowest rank* ends, and total
expert work is `sum_t k` whatever `keep` is - so only its spread over ranks can move. Taking the
highest logit on a hot rank piles the tail onto whichever rank the head already loaded most,
and `experiments/imbalance.py` measures the busiest rank's work rising 10-20% while the summed
volume falls 24-52%. The busiest rank is a property of the batch, not of one token, so the
penalty is too: each tail pass charges an expert `load_penalty` times the picks already on its
rank per token, counted over a tile of `block_t` consecutive tokens, and every token in the tile
pays that same penalty. A rank the batch is piling onto costs more for all of them at once.
`block_t=1` is the per-token penalty, which sees only a token's own picks and so cannot see the
pile-up; on Qwen3-30B's logits at `load_penalty=1` it left the busiest rank 3-32% busier than
default vLLM at `keep <= 4`. At `block_t=16` and `load_penalty=8`, decoding 256 sequences of text
at EP 4-16, the busiest rank does 15-24% less expert work than under default vLLM at keep 6 and 4,
in at least 99.8% of calls; at keep 2 only 4-9% less, and in 60-88% of calls.
In prefill forwards of 16384 tokens of the same text it is 14-21% less at keep 6 and 4, in at least
97% of calls, and at keep 2 between 5% less and 2% more.

None of this touches traffic. At any penalty the tail stays on the head's ranks, so each rank
receives exactly what `keep` alone sends it, never more than under the default top-k. The counts
live in one program's registers, so the penalty costs no launch, no memory traffic and no
collective. It does cost kernel time, since one program runs a tile's passes in series: on an
H100 at 32-1024 tokens the call takes 6.6-8.5 us at E=128 and 10.3-12.2 us at E=256, against
3.8-5.4 us for default vLLM's top-k, and at 16384 tokens 31-37 and 67-78 us against 17 and 33.
That is also why it is a tile and not the whole batch: sharing counts across programs
takes atomics, and those make the routing depend on scheduling order. A batch whose tiles are each
balanced is balanced. It is a different selection, so unlike `keep` alone it has to be
re-measured for quality, not just for rate, and a token's experts now depend on its tile.

`mass` makes the head per token. Picks go in descending logit order, and one is head while
fewer than `keep` are placed or while the picks so far hold less than `mass` of the softmax -
the full one, or with `mass_norm` default vLLM's renormalized top-k, the weights it serves. A
confident token keeps few picks and replaces many, an uncertain one keeps its whole selection.
The tail is the same as above: the head's ranks only, at the tile's load penalty.

`select` *is* the routing, not a pass over its output: it takes the gate logits and returns
the selection and its gate weights, replacing the router's own top-k instead of following it.
One Triton launch per MoE layer, where default vLLM also spends one, so `keep == top_k` asks
for no substitution and costs nothing measurable - which is what makes that setting a control.

`rewrite_torch` is the readable reference and the specification; `_par_select` is one program
per tile of tokens with no `[T, E]` temporary, and is the one that runs under vLLM.
"""

from __future__ import annotations

import sys

import torch

try:
    import triton
    import triton.language as tl
except ImportError:                                                    # CPU-only dev boxes
    triton = None

__all__ = ["select", "rewrite_torch", "gate_weights", "expected_fanout"]

# Tokens per load-balancing tile. Big enough that one token's picks barely move the penalty, small
# enough that a tile's tokens do not all herd onto the same cheap rank in one pass.
LOAD_TILE = 16


def expected_fanout(n_picks: int, n_ranks: int, n_experts: int) -> float:
    """Mean distinct ranks a top-`n_picks` selection touches, for uniform random logits.

    A rank holds `E/G` of the `E` experts, so a top-k drawn without replacement misses it with
    probability `prod_i (E - E/G - i)/(E - i)`. The rewrite leaves a token's rank set equal to
    its top-`keep`'s, so this is the baseline fan-out at `n_picks = k` and the rewritten one at
    `n_picks = keep` - and their ratio is the ceiling on what the rule can cut. It is governed
    by `n_ranks`, not by how many tokens are in flight.
    """
    import math

    return n_ranks * (1 - math.prod((n_experts - n_experts // n_ranks - i) / (n_experts - i)
                                    for i in range(n_picks)))


def rewrite_torch(logits: torch.Tensor, topk_ids: torch.Tensor, keep: int,
                  n_ranks: int, load_penalty: float = 0.0, block_t: int = LOAD_TILE,
                  is_padding: torch.Tensor | None = None, mass: float = 0.0,
                  mass_norm: bool = False, any_rank: bool = False,
                  phys_rank: torch.Tensor | None = None, new_rank_cost: float = 0.0,
                  distinct_cost: float = 0.0, extra_ranks: int = 0) -> torch.Tensor:
    """The reference rewrite. `logits` is `[T, E]`, `topk_ids` is `[T, k]`.

    Rank is `e * G // E`, which is the map `determine_expert_map` gives rank `r` the experts
    `[r * E/G, (r+1) * E/G)`. The head is ranked by gathered score rather than by re-running a
    top-k, which is cheaper and robust to a router that returns its picks unsorted.

    `any_rank` is the ablation without placement: every rank counts as hot, so the tail is
    the load penalty alone over all free experts, and fan-out is no longer bounded by the head's.

    `phys_rank` (`[T, E]`, see `eplb_ranks`) replaces the block map: row `t`'s pick of expert `e`
    is sent to, adds to and is charged the load of rank `phys_rank[t, e]`, and the hot ranks are
    the ones the head's picks are sent to.

    `new_rank_cost` (with `any_rank` and a load penalty) is LBaR and PAR together: the tail is
    still drawn from every rank, but a pick on a rank the row is not yet sent to pays this
    much more, so PAR is the limit of a large cost and LBaR the cost 0.

    `distinct_cost` is DEAR: a tail pick of an expert no real row of the tile has picked yet pays
    this much more, so the tile reads fewer distinct experts' weights. With `mass` it is charged on
    the tail picks only, as the load penalty is.

    `extra_ranks` (with `mass`) lets each row's tail open that many ranks its head is not sent to,
    taken as the picks come: 0 is PAR, `n_ranks` the any-rank tail. Ceiling: the mass head only.
    """
    assert not extra_ranks or mass, "extra_ranks needs the mass head"
    t, e = logits.shape
    k = topk_ids.shape[1]
    ids = topk_ids.long()
    rank = torch.arange(e, device=logits.device) * n_ranks // e
    lane = rank.expand(t, e) if phys_rank is None else phys_rank       # [T, E] rank of each pick
    # Padding rows are routed and then dropped by the dispatch, so they are never counted.
    rows = torch.arange(t, device=logits.device)
    tile = rows // block_t
    real = torch.ones(t, device=logits.device) if is_padding is None else (~is_padding).float()
    n = torch.zeros(-(-t // block_t), device=logits.device).index_add_(0, tile, real).clamp_(min=1)
    inv = torch.full_like(n, load_penalty) / n                     # a true divide, as `div_rn`
    load = torch.zeros(n.numel(), n_ranks, device=logits.device)

    def place(picks):
        load.index_put_((tile[:, None].expand_as(picks),
                         rank[picks] if phys_rank is None else phys_rank.gather(1, picks)),
                        real[:, None].expand_as(picks), accumulate=True)

    def charge():
        # `load * (penalty / n)` in float32, the kernel's exact operation order.
        if phys_rank is not None:
            return load[tile].gather(1, phys_rank) * inv[tile, None]
        return load[tile][:, rank] * inv[tile, None]

    if mass:
        return _mass_torch(logits, k, keep, lane, n_ranks, rows, tile, charge, place,
                           mass, mass_norm, any_rank, distinct_cost, real, n.numel(),
                           extra_ranks).to(topk_ids.dtype)
    order = logits.gather(1, ids).argsort(dim=-1, descending=True)
    head = ids.gather(1, order[:, :keep])                              # [T, keep]
    if k <= keep:
        return head.to(topk_ids.dtype)
    hot = torch.zeros(t, n_ranks, dtype=torch.bool, device=logits.device)
    hot.scatter_(1, lane.gather(1, head), torch.ones_like(head, dtype=torch.bool))
    near = hot.clone()                                                 # ranks the row is sent to
    hot |= any_rank
    taken = torch.zeros_like(logits, dtype=torch.bool)
    taken.scatter_(1, head, torch.ones_like(head, dtype=torch.bool))
    # Highest scores among experts on a hot rank and not already in the head. A rank block
    # holds `E/G >= k` experts and at most `keep` of them are head, so the pool is never empty.
    pool = hot.gather(1, lane) & ~taken
    z = logits.masked_fill(~pool, torch.finfo(logits.dtype).min)
    if not load_penalty and not distinct_cost:
        sub = z.topk(k - keep, dim=-1).indices
        return torch.cat([head, sub], dim=1).to(topk_ids.dtype)
    # With a load penalty the picks stop being independent: each pass charges a rank for what the
    # whole tile has placed on it so far, so this is `k - keep` argmaxes and not one top-k.
    place(head)
    sub = []
    for _ in range(k - keep):
        s = z - charge() - new_rank_cost * ~near.gather(1, lane)
        if distinct_cost:
            used = torch.zeros(n.numel(), e, device=logits.device).index_add_(
                0, tile, taken.float() * real[:, None]) > 0
            s = torch.where(used[tile], s, s - distinct_cost)
        pick = s.argmax(-1)
        sub.append(pick)
        taken[rows, pick] = True
        near[rows, lane[rows, pick]] = True
        z = logits.masked_fill(~(hot.gather(1, lane) & ~taken), torch.finfo(logits.dtype).min)
        place(pick[:, None])
    return torch.cat([head, torch.stack(sub, 1)], dim=1).to(topk_ids.dtype)


def _mass_torch(logits, k, keep, lane, n_ranks, rows, tile, charge, place, mass, norm,
                any_rank=False, distinct_cost=0.0, real=None, n_tiles=1, extra_ranks=0):
    """The per-token head, over the tile: one loop of `k` passes, the kernel's own.

    In each pass a row whose head is not complete takes its best free expert, and one whose
    head is complete takes a tail pick exactly as `rewrite_torch` does - hot ranks only, less
    the tile's load penalty. Every pass counts what the tile placed in the passes before it,
    head and tail alike. Without padding, at `load_penalty=0` or `block_t=1` this is the
    per-token kernel's rule, pick for pick.
    """
    z = logits.float()
    p = z.softmax(-1)
    if norm:
        p = p / p.topk(k, -1).values.sum(-1, keepdim=True)
    hot = torch.full((z.shape[0], n_ranks), any_rank, dtype=torch.bool, device=z.device)
    taken = torch.zeros_like(z, dtype=torch.bool)
    cum = torch.zeros(z.shape[0], device=z.device)
    opened = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)  # ranks a row's tail has opened
    picks = []
    for i in range(k):
        head = (cum < mass) | (i < keep)
        free = z.masked_fill(taken, -float("inf"))
        s = (free - charge()).masked_fill(~(hot.gather(1, lane) | (opened < extra_ranks)[:, None]),
                                          -float("inf"))
        if distinct_cost:
            used = torch.zeros(n_tiles, z.shape[1], device=z.device).index_add_(
                0, tile, taken.float() * real[:, None]) > 0
            s = torch.where(used[tile], s, s - distinct_cost)
        pick = torch.where(head, free.argmax(-1), s.argmax(-1))
        picks.append(pick)
        cum += p[rows, pick]
        taken[rows, pick] = True
        opened += ~head & ~hot[rows, lane[rows, pick]]
        hot[rows, lane[rows, pick]] = True
        place(pick[:, None])
    return torch.stack(picks, 1)


def eplb_ranks(logical_to_physical_map: torch.Tensor, logical_replica_count: torch.Tensor,
               n_physical: int, n_ranks: int, t: int) -> torch.Tensor:
    """`[T, E]`: the rank row `t`'s pick of logical expert `e` is sent to under EPLB.

    vLLM 0.31 (`_eplb_map_and_record_i32_kernel`) sends row `t` to replica
    `(t * 2654435769 mod 2^32) % count[e]`, on rank `physical_id // (n_physical / G)`. The kernel
    computes the same from the live maps; this is its reference.
    """
    h = (torch.arange(t, device=logical_to_physical_map.device) * 2654435769) & 0xFFFFFFFF
    rep = h[:, None] % logical_replica_count.long().clamp(min=1)[None, :]
    e = torch.arange(rep.shape[1], device=rep.device)
    return logical_to_physical_map.long()[e[None, :], rep] // (n_physical // n_ranks)


def replicas_torch(topk_ids: torch.Tensor, logical_to_physical_map: torch.Tensor,
                   logical_replica_count: torch.Tensor, n_physical: int, n_ranks: int,
                   block_t: int = LOAD_TILE) -> torch.Tensor:
    """`[T, k]` physical ids: each pick sent to the copy of its expert on the least loaded rank.

    vLLM picks a copy by hashing the row (see `eplb_ranks`), blind to load. Here the picks are
    placed column by column, each on the copy whose rank the row's tile has loaded least so far,
    plus half a pick if the row does not already visit that rank, so a near tie goes to a rank
    the token is sent to anyway. An exact tie keeps vLLM's own copy. `-1` stays `-1`.
    """
    t, k = topk_ids.shape
    per = n_physical // n_ranks
    dev = topk_ids.device
    l2p, rc = logical_to_physical_map.long(), logical_replica_count.long().clamp(min=1)
    rows = torch.arange(t, device=dev)
    tile = rows // block_t
    h = (rows * 2654435769) & 0xFFFFFFFF
    load = torch.zeros(-(-t // block_t), n_ranks, device=dev)
    hot = torch.zeros(t, n_ranks, dtype=torch.bool, device=dev)
    out = torch.full_like(topk_ids, -1)
    slot = torch.arange(l2p.shape[1], device=dev)
    for i in range(k):
        e = topk_ids[:, i].long()
        ok = (e >= 0) & (e < l2p.shape[0])
        se = e.clamp(0, l2p.shape[0] - 1)
        p = l2p[se]                                                    # [T, slots]
        g = (p // per).clamp(min=0)
        cost = load[tile[:, None], g] + 0.5 * ~hot.gather(1, g)
        cost = cost.masked_fill(slot[None, :] >= rc[se, None], float("inf"))
        first = h % rc[se]
        pick = torch.where(cost.gather(1, first[:, None])[:, 0] == cost.min(1).values,
                           first, cost.argmin(1))
        ph = p.gather(1, pick[:, None])[:, 0]
        gh = ph // per
        out[:, i] = torch.where(ok, ph, -1).to(out.dtype)
        hot[rows[ok], gh[ok]] = True
        load.index_put_((tile[ok], gh[ok]), torch.ones(int(ok.sum()), device=dev), accumulate=True)
    return out


def gate_weights(logits: torch.Tensor, topk_ids: torch.Tensor,
                 renormalize: bool) -> torch.Tensor:
    """The gate weights the router would have given these experts.

    The rewrite changes *which* experts a token visits; each one still carries the weight the
    gate itself assigns it. With renormalization that is the softmax over the selection, which
    is identical to `softmax(all) / sum(selected)` and reaches it in one step instead of two.
    """
    z = logits.float()
    zs = z.gather(1, topk_ids.long())
    return zs.softmax(-1) if renormalize else (zs - z.logsumexp(-1, keepdim=True)).exp()


if triton is not None:

    @triton.jit
    def _charge(cnt, inv, rank, prk, ranks, HAS_EPLB: tl.constexpr):
        """Each lane's load penalty: `[1, BLOCK_E]` by block rank, `[BLOCK_T, BLOCK_E]` by EPLB's."""
        if HAS_EPLB:
            ci = cnt * inv
            c = tl.zeros(prk.shape, tl.float32)
            for g in tl.static_range(ci.shape[0]):
                c = tl.where(prk == g, tl.sum(tl.where(ranks == g, ci, 0.0), axis=0), c)
        else:
            # Before the gather, so the multiply cannot be contracted into an FMA with the
            # subtract after it: the reference matches bit for bit.
            c = tl.gather(cnt * inv, rank, 0)[None, :]
        return c

    @triton.jit
    def _placed(re, hit, prk, ranks, real, HAS_EPLB: tl.constexpr):
        """`[BLOCK_T, BLOCK_G]`: the rank load each row's pick adds, padding rows none."""
        if HAS_EPLB:
            re = tl.sum(tl.where(hit, prk, 0), axis=1)
        return ((ranks[None, :] == re[:, None]) & real[:, None]).to(tl.float32)

    @triton.jit
    def _par_select(logits_ptr, out_ptr, w_ptr, pad_ptr, scale_ptr, l2p_ptr, rc_ptr, slots, per,
                    stride_lm, T, E,
                    K: tl.constexpr, KEEP: tl.constexpr, N_RANKS: tl.constexpr,
                    BLOCK_T: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_G: tl.constexpr,
                    HAS_PAD: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_EPLB: tl.constexpr,
                    LOAD_PENALTY: tl.constexpr = 0.0, MASS: tl.constexpr = 0.0,
                    MASS_NORM: tl.constexpr = False, ANY_RANK: tl.constexpr = False,
                    NEW_RANK_COST: tl.constexpr = 0.0, DISTINCT_COST: tl.constexpr = 0.0,
                    EXTRA_RANKS: tl.constexpr = 0):
        """Top-k and the placement-aware rewrite, in one pass over a tile of `BLOCK_T` logit rows."""
        rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
        offs = tl.arange(0, BLOCK_E)
        live = offs < E
        row_ok = rows < T
        z = tl.load(logits_ptr + rows[:, None] * stride_lm + offs[None, :],
                    mask=row_ok[:, None] & live[None, :], other=-float("inf")).to(tl.float32)
        # A NaN or -inf logit (a cudagraph padding row can carry either) would let an argmax pass
        # repeat a lane, leaving ids unwritten; floored, every pass takes a new lane.
        z = tl.where(z > -1e30, z, -1e30)
        # Masked-off lanes must never contribute a rank bit, so their shift is forced to 0.
        rank = tl.where(live, offs * N_RANKS // E, 0)
        pad = rows < 0
        if HAS_PAD:
            pad = tl.load(pad_ptr + rows, mask=row_ok, other=0) != 0
        # The rows a load is counted over: the dispatch drops padding, so it adds no work.
        real = row_ok & ~pad
        # One correctly rounded divide per program; a tail pass then charges with one multiply.
        inv = tl.math.div_rn(tl.full([], LOAD_PENALTY, tl.float32),
                             tl.maximum(tl.sum(real.to(tl.float32), axis=0), 1.0))
        ranks = tl.arange(0, BLOCK_G)
        # Under EPLB, the rank each row's pick of each expert is sent to: vLLM's own replica hash
        # over the live maps (see `eplb_ranks`), read once per tile.
        prk = tl.zeros([BLOCK_T, BLOCK_E], tl.int32)
        if HAS_EPLB:
            h = (rows.to(tl.int64) * 2654435769) & 0xFFFFFFFF
            rc = tl.maximum(tl.load(rc_ptr + offs, mask=live, other=1).to(tl.int64), 1)
            prk = (tl.load(l2p_ptr + offs[None, :] * slots + h[:, None] % rc[None, :],
                           mask=live[None, :], other=0).to(tl.int64) // per).to(tl.int32)

        col = tl.zeros([BLOCK_T, BLOCK_E], tl.int32)
        taken = col != 0                                               # all-false bool block
        if MASS != 0.0:
            # The per-token head (see `_mass_torch`): one loop of K passes in which a row's pick
            # is head while fewer than KEEP are placed or their mass is under MASS, and tail -
            # hot ranks only, less the tile's load penalty - after. Each pick's own mass is
            # `exp(z - max) / denom`, read off one `[BLOCK_T, BLOCK_E]` exp at the hit lane.
            zmax = tl.max(z, axis=1)
            pe = tl.exp(z - zmax[:, None])
            if MASS_NORM:
                # Over default vLLM's top-K only, the weights it serves: one sort and one sum.
                zs = tl.sort(z, dim=1, descending=True)
                denom = tl.sum(tl.where(offs[None, :] < K, tl.exp(zs - zmax[:, None]), 0.0), axis=1)
            else:
                denom = tl.sum(pe, axis=1)
            cum = tl.zeros([BLOCK_T], tl.float32)
            on_hot = taken                                             # all-false bool block
            if ANY_RANK:
                on_hot = ~taken & live[None, :]                        # every rank hot
            if LOAD_PENALTY != 0.0:
                cnt = tl.zeros([BLOCK_G], tl.float32)
            if EXTRA_RANKS != 0:
                opened = tl.zeros([BLOCK_T], tl.int32)                 # ranks a row's tail has opened
            for i in range(K):
                in_head = (i < KEEP) | (cum < MASS)
                s = z
                if LOAD_PENALTY != 0.0:
                    s = z - _charge(cnt, inv, rank, prk, ranks, HAS_EPLB)
                if DISTINCT_COST != 0.0:
                    used = tl.max((taken & real[:, None]).to(tl.int32), axis=0)
                    s = tl.where(used[None, :] != 0, s, s - DISTINCT_COST)
                s = tl.where(in_head[:, None], z, s)
                ok = live[None, :] & ~taken & (on_hot | in_head[:, None])
                if EXTRA_RANKS != 0:
                    # The tail may still open a rank the row is not sent to.
                    ok = live[None, :] & ~taken & (on_hot | (in_head | (opened < EXTRA_RANKS))[:, None])
                e = tl.argmax(tl.where(ok, s, -float("inf")), axis=1)
                hit = offs[None, :] == e[:, None]
                if EXTRA_RANKS != 0:
                    opened += (~in_head & (tl.max((hit & on_hot).to(tl.int32), axis=1) == 0)).to(tl.int32)
                taken = taken | hit
                col = tl.where(hit, i, col)
                re = e * N_RANKS // E
                if HAS_EPLB:
                    # The rank the pick is sent to, and the lanes on it, are EPLB's.
                    re = tl.sum(tl.where(hit, prk, 0), axis=1)
                    on_hot = on_hot | ((prk == re[:, None]) & live[None, :])
                else:
                    on_hot = on_hot | ((rank[None, :] == re[:, None]) & live[None, :])
                cum = cum + tl.sum(tl.where(hit, pe, 0.0), axis=1) / denom
                if LOAD_PENALTY != 0.0:
                    cnt += tl.sum(_placed(re, hit, prk, ranks, real, HAS_EPLB), axis=0)
        else:
            hot = tl.zeros([BLOCK_T], tl.int32)
            # Picks the tile has placed on each rank, shared by every row in it. Counted per rank
            # and not per lane, so an update is a `[BLOCK_T, BLOCK_G]` sum and not `[BLOCK_T, BLOCK_E]`.
            # A constexpr 0.0 compiles it and its updates away, so the plain rule pays nothing for it.
            head_cnt = tl.zeros([BLOCK_T, BLOCK_G], tl.float32)
            # The head: `KEEP` argmax passes over each whole row, which is the global top-`KEEP`
            # by construction - nothing on the way in has to be sorted, or trusted to be.
            for i in range(KEEP):
                e = tl.argmax(tl.where(live[None, :] & ~taken, z, -float("inf")), axis=1)
                hit = offs[None, :] == e[:, None]
                taken = taken | hit
                col = tl.where(hit, i, col)
                re = e * N_RANKS // E
                if HAS_EPLB:
                    re = tl.sum(tl.where(hit, prk, 0), axis=1)
                hot = hot | (1 << re)
                if LOAD_PENALTY != 0.0:
                    # Per row, so the head needs one cross-row sum after its loop and not one per pass.
                    head_cnt += _placed(re, hit, prk, ranks, real, HAS_EPLB)
            if LOAD_PENALTY != 0.0:
                cnt = tl.sum(head_cnt, axis=0)

            # The rest, drawn only from ranks each row's head already forces a visit to.
            on_hot = (((hot[:, None] >> rank[None, :]) & 1) == 1) & live[None, :]
            if HAS_EPLB:
                # Under EPLB a lane's rank is the one this row's pick of it is sent to.
                on_hot = (((hot[:, None] >> prk) & 1) == 1) & live[None, :]
            near = on_hot                                              # lanes on ranks the row is sent to
            if ANY_RANK:
                on_hot = live[None, :] | taken                         # every rank hot
            for i in range(K - KEEP):
                s = z
                if LOAD_PENALTY != 0.0:
                    # One penalty per rank for the whole tile.
                    s = z - _charge(cnt, inv, rank, prk, ranks, HAS_EPLB)
                if NEW_RANK_COST != 0.0:
                    s = tl.where(near, s, s - NEW_RANK_COST)
                if DISTINCT_COST != 0.0:
                    # DEAR: an expert no real row of the tile has picked yet costs more.
                    used = tl.max((taken & real[:, None]).to(tl.int32), axis=0)
                    s = tl.where(used[None, :] != 0, s, s - DISTINCT_COST)
                e = tl.argmax(tl.where(on_hot & ~taken, s, -float("inf")), axis=1)
                hit = offs[None, :] == e[:, None]
                taken = taken | hit
                col = tl.where(hit, KEEP + i, col)
                re = e * N_RANKS // E
                if LOAD_PENALTY != 0.0:
                    cnt += tl.sum(_placed(re, hit, prk, ranks, real, HAS_EPLB), axis=0)
                if NEW_RANK_COST != 0.0:
                    if HAS_EPLB:
                        re = tl.sum(tl.where(hit, prk, 0), axis=1)
                        near = near | ((prk == re[:, None]) & live[None, :])
                    else:
                        near = near | ((rank[None, :] == re[:, None]) & live[None, :])

        zt = tl.where(taken, z, -float("inf"))
        p = tl.exp(zt - tl.max(zt, axis=1)[:, None])
        w = p / tl.sum(p, axis=1)[:, None]
        if HAS_SCALE:
            w = w * tl.load(scale_ptr + offs, mask=live, other=1.0).to(tl.float32)[None, :]
        ids = tl.broadcast_to(offs[None, :], [BLOCK_T, BLOCK_E])
        if HAS_PAD:
            # vLLM's own sentinel: `VLLM_MOE_SKIP_PADDING` (on by default) forces a cudagraph
            # or DP padding token's expert ids to -1, and the dispatch drops the row on that
            # exact value. Routing it would add volume this setting does not owe.
            ids = tl.where(pad[:, None], -1, ids)
        out = taken & row_ok[:, None]
        tl.store(out_ptr + rows[:, None] * K + col, ids, mask=out)
        tl.store(w_ptr + rows[:, None] * K + col, w, mask=out)


    @triton.jit
    def _replica_map(ids_ptr, out_ptr, l2p_ptr, rc_ptr, load_ptr, rec_ptr, unpad_ptr, T, E, slots,
                     per, out_size, K: tl.constexpr, BLOCK_T: tl.constexpr,
                     BLOCK_G: tl.constexpr, HAS_UNPAD: tl.constexpr):
        """`replicas_torch` over a tile of rows, and EPLB's load record, as vLLM's own map does."""
        rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
        row_ok = rows < T
        real = row_ok
        if HAS_UNPAD:
            real = real & (rows < tl.load(unpad_ptr))
        rec = tl.load(rec_ptr) != 0
        ranks = tl.arange(0, BLOCK_G)
        cnt = tl.zeros([BLOCK_G], tl.float32)
        hot = tl.zeros([BLOCK_T], tl.int32)
        h = (rows.to(tl.int64) * 2654435769) & 0xFFFFFFFF
        for i in tl.static_range(K):
            e = tl.load(ids_ptr + rows * K + i, mask=row_ok, other=-1).to(tl.int64)
            ok = row_ok & (e >= 0) & (e < E)
            se = tl.where(ok, e, 0)
            rc = tl.maximum(tl.load(rc_ptr + se, mask=ok, other=1).to(tl.int64), 1)
            best = tl.load(l2p_ptr + se * slots + h % rc, mask=ok, other=0).to(tl.int64)
            bg = (best // per).to(tl.int32)
            bc = (tl.sum(tl.where(ranks[None, :] == bg[:, None], cnt[None, :], 0.0), axis=1)
                  + tl.where(((hot >> bg) & 1) == 1, 0.0, 0.5))
            # A runtime loop: EPLB's map has a column per redundant expert (17 at 16), and
            # unrolling K x 17 bodies stalls the compile for minutes on every rank.
            for r in range(0, slots):
                use = ok & (r < rc)
                p = tl.load(l2p_ptr + se * slots + r, mask=use, other=0).to(tl.int64)
                g = (p // per).to(tl.int32)
                c = (tl.sum(tl.where(ranks[None, :] == g[:, None], cnt[None, :], 0.0), axis=1)
                     + tl.where(((hot >> g) & 1) == 1, 0.0, 0.5))
                better = use & (c < bc)
                best = tl.where(better, p, best)
                bg = tl.where(better, g, bg)
                bc = tl.where(better, c, bc)
            tl.store(out_ptr + rows * K + i, tl.where(ok, best, -1), mask=row_ok)
            hot = hot | tl.where(ok, 1 << bg, 0)
            cnt += tl.sum(((ranks[None, :] == bg[:, None]) & (ok & real)[:, None]).to(tl.float32), axis=0)
            tl.atomic_add(load_ptr + best, 1, mask=ok & real & rec & (best < out_size))


_KERNELS: dict = {}  # what Triton specializes on -> the compiled `_par_select`


def select(logits: torch.Tensor, k: int, keep: int, n_ranks: int,
           is_padding: torch.Tensor | None = None, scale: torch.Tensor | None = None,
           indices_dtype: torch.dtype | None = None, load_penalty: float = 0.0,
           block_t: int = LOAD_TILE, mass: float = 0.0, mass_norm: bool = False,
           any_rank: bool = False, eplb: tuple | None = None, new_rank_cost: float = 0.0,
           distinct_cost: float = 0.0, extra_ranks: int = 0):
    """`(gate weights, ids)`. Triton where it can run, the reference everywhere else.

    `is_padding` is vLLM's `[T]` bool mask of cudagraph/DP padding rows, `scale` an optional
    `[E]` per-expert factor on the gate weights (Gemma's, folded in here so its path costs no
    launch either). The dummy pointers for an absent one are never dereferenced - the `HAS_*`
    constexprs compile the load away. `block_t` is the load-balancing tile, a power of two; without
    a `load_penalty` there is nothing to share and each program takes one token, as before.
    `mass` and `mass_norm` make the head per token (see `_mass_torch`); 0.0 compiles them away.
    `any_rank` draws the tail from every rank, the ablation without placement. `eplb` is
    `(logical_to_physical_map, logical_replica_count, n_physical)`, EPLB's live placement, which
    the load penalty then counts per row (see `eplb_ranks`). `new_rank_cost`, `distinct_cost`,
    `extra_ranks`: see `rewrite_torch`; the distinct cost shares the load penalty's tile.
    """
    assert not extra_ranks or mass, "extra_ranks needs the mass head"
    if triton is not None and logits.is_cuda:
        logits = logits.contiguous()
        t, e = logits.shape
        # The kernel stores ids straight into a signed target dtype; an unsigned one still takes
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
                bool(any_rank), float(new_rank_cost), float(distinct_cost), int(extra_ranks))
        # Triton's Python dispatcher binds and hashes all 28 arguments on every call, about twice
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
    ids = rewrite_torch(logits, logits.topk(k, -1).indices, keep, n_ranks, load_penalty, block_t,
                        is_padding, mass, mass_norm, any_rank,
                        None if eplb is None else eplb_ranks(*eplb, n_ranks, logits.shape[0]),
                        new_rank_cost, distinct_cost, extra_ranks)
    w = gate_weights(logits, ids, renormalize=True)
    if scale is not None:
        w = w * scale[ids.long()].to(w.dtype)
    if is_padding is not None:
        ids = ids.masked_fill(is_padding.unsqueeze(1), -1)
    return w, ids.to(indices_dtype or torch.int32)


def replicas(topk_ids: torch.Tensor, logical_to_physical_map: torch.Tensor,
             logical_replica_count: torch.Tensor, n_physical: int, n_ranks: int,
             expert_load_view: torch.Tensor, record_enabled: torch.Tensor,
             num_unpadded_tokens: torch.Tensor | None = None) -> torch.Tensor:
    """In place of vLLM's EPLB map: physical ids by `replicas_torch`'s rule, load recorded.

    One launch, as vLLM's own `_eplb_map_and_record_i32_kernel` is, so it costs nothing extra.
    """
    if triton is None or not topk_ids.is_cuda:
        return replicas_torch(topk_ids, logical_to_physical_map, logical_replica_count,
                              n_physical, n_ranks)
    ids = topk_ids.contiguous()
    t, k = ids.shape
    out = torch.empty_like(ids)
    if t == 0:
        return out
    l2p = logical_to_physical_map
    _replica_map[(triton.cdiv(t, LOAD_TILE),)](
        ids, out, l2p, logical_replica_count, expert_load_view, record_enabled,
        record_enabled if num_unpadded_tokens is None else num_unpadded_tokens,
        t, l2p.shape[0], l2p.stride(0), n_physical // n_ranks, expert_load_view.shape[0],
        K=k, BLOCK_T=LOAD_TILE, BLOCK_G=triton.next_power_of_2(n_ranks),
        HAS_UNPAD=num_unpadded_tokens is not None)
    return out


def sample_tail(logits: torch.Tensor, k: int, keep: int, tau: float, top: int,
                indices_dtype: torch.dtype | None = None):
    """`(gate weights, ids)` with Expert-Sample's tail: the quality control, placement ignored.

    The top `keep` stay; the other `k - keep` are drawn without replacement, by softmax(logit / tau),
    from the rest of the top `top` ("certain head, uncertain tail"). Torch, not Triton: it is
    only ever scored for accuracy, never timed.
    """
    z = logits.float()
    v, i = z.topk(top, -1)
    pick = torch.multinomial((v[:, keep:] / tau).softmax(-1), k - keep)
    ids = torch.cat([i[:, :keep], i[:, keep:].gather(1, pick)], 1)
    return gate_weights(logits, ids, renormalize=True), ids.to(indices_dtype or torch.int32)


def _fanout(topk_ids: torch.Tensor, n_ranks: int, n_experts: int) -> torch.Tensor:
    """`[T]`: distinct ranks each token's selection touches. The comm volume unit."""
    rank = (torch.arange(n_experts, device=topk_ids.device) * n_ranks
            // n_experts)[topk_ids.long()]
    hot = torch.zeros(topk_ids.shape[0], n_ranks, dtype=torch.bool, device=topk_ids.device)
    hot.scatter_(1, rank, torch.ones_like(rank, dtype=torch.bool))
    return hot.sum(1)


def _check() -> None:
    """The rule's essential properties, against closed-form expectations.

    Uniform random logits make the fan-out analytic (see `expected_fanout`), so an off-by-one
    in the rank map, a head that does not survive, or a substitute taken off a cold rank all
    move the measured fan-out away from the closed form.
    """
    torch.manual_seed(0)
    E, G, K, T = 256, 4, 8, 20000
    z = torch.randn(T, E)
    base = z.topk(K, -1).indices
    devs = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    assert abs(_fanout(base, G, E).float().mean() - expected_fanout(K, G, E)) < 0.02

    for keep, load_penalty, bt in ((K, 0.0, 1), (6, 0.0, 1), (4, 0.0, 1), (2, 0.0, 1), (4, 1.0, 1),
                                   (2, 0.5, 1), (6, 8.0, 16), (4, 8.0, 16), (2, 16.0, 32)):
        want = expected_fanout(keep, G, E)
        for dev in devs:
            zz, bb = z.to(dev), base.to(dev)
            gw, got = select(zz, K, keep, G, load_penalty=load_penalty, block_t=bt)
            sel = got.long().sort(-1).values
            # The fan-out assertion below is the one that matters for `load_penalty`: a penalised
            # pick is still confined to the head's ranks, so the closed form is unchanged.
            assert torch.equal(sel,
                               rewrite_torch(zz, bb, keep, G, load_penalty, bt).long().sort(-1).values)
            assert sel.diff(dim=-1).min() > 0, "repeated expert"
            assert bool((got.unsqueeze(2) == bb[:, :keep].unsqueeze(1)).any(1).all()), "head"
            f = _fanout(got, G, E).float().mean().item()
            assert abs(f - want) < 0.02, f"keep={keep}: {f:.3f} vs {want:.3f}"
            # At `keep == K` the rule asks for nothing and must return the selection itself,
            # or every other setting is measuring the rewrite's own perturbation.
            if keep == K:
                assert torch.equal(sel, bb.long().sort(-1).values), "no-op"
            # Checked on the ids the kernel returned, not the reference's, which may order
            # them differently. float32 softmax in registers vs. torch's, hence 1e-6.
            assert torch.allclose(gw, gate_weights(zz, got, renormalize=True), atol=1e-6), \
                f"{dev} keep={keep} weights"
            sc = torch.rand(E, device=dev) + 0.5
            sw, sids = select(zz, K, keep, G, scale=sc, load_penalty=load_penalty, block_t=bt)
            assert torch.equal(sids, got), f"{dev} keep={keep} scale changed the selection"
            assert torch.allclose(sw, gw * sc[got.long()], atol=1e-6), f"{dev} scale fold"
        # Gemma keeps its own gate and the plugin reproduces its weights rather than running
        # it again. The reference is vLLM's `gemma4_routing_function_torch`, inlined so that a
        # change to it fails here: softmax over every expert, masked to the selection,
        # renormalized over it, then scaled. The first three are `gate_weights` - the
        # renormalization divides out the denominator the mask changed - so only the scale is
        # folded on. If this stops holding, Gemma's path has to call the router's own function.
        ids = rewrite_torch(z, base, keep, G, load_penalty, bt)
        scale = torch.rand(E) + 0.5
        probs = z.softmax(-1) * torch.nn.functional.one_hot(ids.long(), E).sum(-2)
        ref = (probs / probs.sum(-1, keepdim=True)).gather(1, ids.long()) * scale[ids.long()]
        w = gate_weights(z, ids, renormalize=True) * scale[ids.long()]
        assert torch.allclose(w, ref, atol=1e-6), "gemma scale fold"
        print(f"  keep={keep} load_penalty={load_penalty} block_t={bt} fan-out {_fanout(ids, G, E).float().mean():.3f} "
              f"(expected {want:.3f})")

    # Without placement: the kernel against the reference, no repeats, the head kept.
    for keep, mass in ((4, 0.0), (2, 0.0), (1, 0.6), (1, 0.7)):
        ref = rewrite_torch(z, base, keep, G, 8.0, 16, mass=mass, mass_norm=True,
                            any_rank=True).long()
        for dev in devs:
            _, got = select(z.to(dev), K, keep, G, load_penalty=8.0, mass=mass,
                            mass_norm=True, any_rank=True)
            g = got.cpu().long()
            assert torch.equal(g.sort(-1).values, ref.sort(-1).values), f"{dev} any_rank keep={keep} mass={mass}"
            assert g.sort(-1).values.diff(dim=-1).min() > 0, "repeated expert"
            assert bool((g.unsqueeze(2) == base[:, :keep].unsqueeze(1)).any(1).all()), "head"
        print(f"  any_rank keep={keep} mass={mass} fan-out {_fanout(ref, G, E).float().mean():.3f} "
              f"(default vLLM {_fanout(base, G, E).float().mean():.3f})")

    # Extra ranks: 0 is PAR and G the any-rank tail, the kernel matches the reference, and one
    # extra rank adds at most one rank to a row's fan-out.
    for mass in (0.2, 0.4, 0.6):
        kw = dict(load_penalty=8.0, mass=mass, mass_norm=True)
        ref = lambda **x: rewrite_torch(z, base, 1, G, 8.0, 16, mass=mass, mass_norm=True, **x).long()
        par, one = ref(), ref(extra_ranks=1)
        assert torch.equal(ref(extra_ranks=G), ref(any_rank=True)), "extra_ranks=G is the any-rank tail"
        assert int((_fanout(one, G, E) - _fanout(par, G, E)).max()) <= 1, "one extra rank"
        assert _fanout(par, G, E).sum() < _fanout(one, G, E).sum() < _fanout(ref(any_rank=True), G, E).sum()
        for dev in devs:
            got = lambda n: select(z.to(dev), K, 1, G, extra_ranks=n, **kw)[1].cpu().long().sort(-1).values
            assert torch.equal(got(0), select(z.to(dev), K, 1, G, **kw)[1].cpu().long().sort(-1).values)
            same = (got(1) == one.sort(-1).values).all(-1)
            assert same.float().mean() > 0.999, f"{dev} extra_ranks mass={mass} {same.float().mean():.4f}"
        print(f"  extra ranks mass={mass} fan-out: PAR {_fanout(par, G, E).float().mean():.3f}, "
              f"one extra rank {_fanout(one, G, E).float().mean():.3f}, "
              f"any rank {_fanout(ref(any_rank=True), G, E).float().mean():.3f}")

    # The tile penalty, on a ragged last tile with padding in it. Padding is dropped by the
    # dispatch, so it must not move a real row's choice: flipping its logits must change nothing.
    pad = torch.zeros(100, dtype=torch.bool)
    pad[::3] = True
    zp = z[:100].clone()
    for keep, mass in ((4, 0.0), (1, 0.925)):
        ref = rewrite_torch(zp, zp.topk(K, -1).indices, keep, G, 8.0, 16, pad, mass=mass,
                            mass_norm=True)
        for dev in devs:
            for zq in (zp, torch.where(pad[:, None], -zp, zp)):
                _, got = select(zq.to(dev), K, keep, G, is_padding=pad.to(dev), load_penalty=8.0,
                                block_t=16, mass=mass, mass_norm=True)
                got = got.cpu().long()
                assert bool((got[pad] == -1).all()), f"{dev} padded rows must be the sentinel"
                assert torch.equal(got[~pad].sort(-1).values, ref[~pad].long().sort(-1).values), \
                    f"{dev} mass={mass} padding moved a real row's tail"

    # The purpose. The batch's busiest rank, counted in expert assignments, must end up below
    # default vLLM's, on logits where some experts are popular across the whole batch, which is
    # where piling the tail onto the head's ranks hurts. Volume is the fan-out check above.
    zs = z + 2 * torch.randn(E)
    busiest = lambda ids: torch.bincount((ids.long() * G // E).flatten(), minlength=G).max().item()
    for keep in (6, 4, 2):
        top = busiest(zs.topk(K, -1).indices)
        per_token = busiest(select(zs, K, keep, G, load_penalty=1.0, block_t=1)[1])
        tiled = busiest(select(zs, K, keep, G, load_penalty=8.0, block_t=16)[1])
        assert tiled < top, f"keep={keep}: busiest rank {tiled} vs default vLLM's {top}"
        print(f"  keep={keep} busiest rank: default vLLM {top}, per-token penalty {per_token}, "
              f"tile penalty {tiled}")

    # Under EPLB the experts sit on a shuffled, replicated placement. A penalty that counts the
    # block map balances ranks no expert is on; `eplb` must cut the busiest *physical* rank.
    # A 16-expert pool of redundant copies, each replica on its own rank, picked as vLLM does.
    perm = torch.randperm(E)
    phys = torch.cat([perm, perm[:16]])                            # physical id -> logical
    l2p = torch.full((E, 17), -1, dtype=torch.long)      # vLLM's width at 16 redundant experts
    for i, l in enumerate(phys.tolist()):
        l2p[l, int(l2p[l, 0] >= 0)] = i
    cnt = (l2p >= 0).sum(1)
    pr = eplb_ranks(l2p, cnt, len(phys), G, zs.shape[0])
    per = len(phys) // G

    def busiest_phys(ids):
        tok = torch.arange(ids.shape[0])[:, None].expand_as(ids)
        rep = ((tok * 2654435769) & 0xFFFFFFFF) % cnt[ids.long()]
        return torch.bincount((l2p[ids.long(), rep] // per).flatten(), minlength=G).max().item()

    for keep, mass in ((4, 0.0), (1, 0.6)):
        top = busiest_phys(zs.topk(K, -1).indices)
        blocks = rewrite_torch(zs, zs.topk(K, -1).indices, keep, G, 8.0, 16, mass=mass,
                               mass_norm=True, any_rank=True)
        ref = rewrite_torch(zs, zs.topk(K, -1).indices, keep, G, 8.0, 16, mass=mass,
                            mass_norm=True, any_rank=True, phys_rank=pr)
        assert busiest_phys(ref) < busiest_phys(blocks), f"keep={keep} eplb"
        for dev in devs:
            _, got = select(zs.to(dev), K, keep, G, load_penalty=8.0, mass=mass, mass_norm=True,
                            any_rank=True, eplb=(l2p.to(dev), cnt.to(dev), len(phys)))
            # A sum over G in another order can flip a near tie, and then the tile's later rows.
            same = (got.cpu().long().sort(-1).values == ref.long().sort(-1).values).all(-1)
            assert same.float().mean() > 0.99, f"{dev} eplb keep={keep} {same.float().mean():.4f}"
        print(f"  EPLB keep={keep} mass={mass} busiest physical rank: default vLLM {top}, "
              f"block map {busiest_phys(blocks)}, EPLB ranks {busiest_phys(ref)}")

    # Placement-aware under EPLB: every tail pick is sent to a rank the row's head is sent to,
    # EPLB's rank and not the block map's, so the head bounds the fan-out as without EPLB.
    for keep, mass in ((4, 0.0), (1, 0.6)):
        ref = rewrite_torch(zs, zs.topk(K, -1).indices, keep, G, 8.0, 16, mass=mass,
                            mass_norm=True, phys_rank=pr)
        sent = pr.gather(1, ref.long())
        if not mass:
            assert all(set(r[keep:].tolist()) <= set(r[:keep].tolist()) for r in sent), \
                f"keep={keep}: an EPLB tail pick off the head's ranks"
        fan = lambda s: torch.zeros(s.shape[0], G, dtype=torch.bool).scatter_(1, s, True).sum(1)
        top = fan(pr.gather(1, zs.topk(K, -1).indices)).float().mean().item()
        assert fan(sent).float().mean().item() < top, f"keep={keep} mass={mass}: EPLB fan-out"
        for dev in devs:
            _, got = select(zs.to(dev), K, keep, G, load_penalty=8.0, mass=mass, mass_norm=True,
                            eplb=(l2p.to(dev), cnt.to(dev), len(phys)))
            same = (got.cpu().long().sort(-1).values == ref.long().sort(-1).values).all(-1)
            assert same.float().mean() > 0.99, f"{dev} eplb placed keep={keep} {same.float().mean():.4f}"
        print(f"  EPLB keep={keep} mass={mass} placement-aware fan-out: default vLLM {top:.3f}, "
              f"EPLB ranks {fan(sent).float().mean().item():.3f}")

    # Load-aware copies: every pick goes to a real copy of its own expert, and the busiest
    # physical rank falls below vLLM's hashed copy. EPLB copies the hottest experts, so here too.
    hottest = torch.bincount(zs.topk(K, -1).indices.flatten(), minlength=E).argsort(descending=True)
    phys = torch.cat([perm, hottest[:16]])
    l2p = torch.full((E, 17), -1, dtype=torch.long)      # vLLM's width at 16 redundant experts
    for i, l in enumerate(phys.tolist()):
        l2p[l, int(l2p[l, 0] >= 0)] = i
    cnt = (l2p >= 0).sum(1)
    for name, ids in (("default vLLM", zs.topk(K, -1).indices),
                      ("keep=4", rewrite_torch(zs, zs.topk(K, -1).indices, 4, G, 8.0, 16, any_rank=True,
                                               phys_rank=eplb_ranks(l2p, cnt, len(phys), G, T)))):
        tok = torch.arange(ids.shape[0])[:, None].expand_as(ids)
        hashed = l2p[ids.long(), ((tok * 2654435769) & 0xFFFFFFFF) % cnt[ids.long()]]
        ref = replicas_torch(ids, l2p, cnt, len(phys), G)
        assert bool((phys[ref] == ids.long()).all()), f"{name}: a pick sent to another expert's copy"
        fan = lambda p: torch.zeros(p.shape[0], G, dtype=torch.bool).scatter_(
            1, p // per, True).sum(1).float().mean().item()
        top = lambda p: torch.bincount((p // per).flatten(), minlength=G).max().item()
        assert top(ref) < top(hashed), f"{name}: busiest rank {top(ref)} vs hashed {top(hashed)}"
        for dev in devs[1:]:
            rec = torch.ones(1, dtype=torch.int32, device=dev)
            lv = torch.zeros(len(phys), dtype=torch.int64, device=dev)
            unpad = torch.tensor([ids.shape[0]], dtype=torch.int32, device=dev)
            got = replicas(ids.to(dev).int(), l2p.to(dev), cnt.to(dev), len(phys), G, lv, rec, unpad)
            assert torch.equal(got.cpu().long(), ref.long()), f"{name}: kernel vs reference"
            assert torch.equal(lv.cpu(), torch.bincount(ref.flatten(), minlength=len(phys))), name
        print(f"  EPLB copies for {name}: busiest physical rank hashed {top(hashed)}, "
              f"load-aware {top(ref)}; fan-out {fan(hashed):.3f} -> {fan(ref):.3f}")

    # The mass head has no closed-form fan-out, so it is checked by its definition: a row's
    # first m picks are its top-m, m = max(keep, picks until `mass` is held), and every later
    # pick sits on one of their ranks.
    zm = z * 3                                     # peaked enough for the head size to vary
    pm = zm.softmax(-1).gather(1, base)
    for keep, mass, norm, load_penalty, bt in ((1, 0.925, True, 8.0, 16), (1, 0.95, True, 8.0, 16),
                                               (1, 0.7, False, 1.0, 1), (2, 0.9, True, 0.0, 1),
                                               (1, 0.6, True, 8.0, 16)):
        q = pm / pm.sum(-1, keepdim=True) if norm else pm
        held = torch.cat([torch.zeros(T, 1), q.cumsum(-1)[:, :-1]], 1)  # mass before each pick
        m = (held < mass).sum(-1).clamp(min=keep)
        in_head = torch.arange(K) < m[:, None]
        ref = rewrite_torch(zm, base, keep, G, load_penalty, bt, mass=mass, mass_norm=norm).long()
        for dev in devs:
            gw, got = select(zm.to(dev), K, keep, G, load_penalty=load_penalty, block_t=bt,
                             mass=mass, mass_norm=norm)
            g = got.cpu().long()
            assert torch.equal(g, ref), f"{dev} mass={mass} kernel vs reference"
            assert torch.equal(torch.where(in_head, g, base), base), f"{dev} mass={mass} head"
            sel = g.sort(-1).values
            assert sel.diff(dim=-1).min() > 0, "repeated expert"
            rk = g * G // E
            hot = torch.zeros(T, G, dtype=torch.bool).scatter_(
                1, torch.where(in_head, rk, rk[:, :1]), torch.ones_like(rk, dtype=torch.bool))
            assert bool(hot.gather(1, rk).all()), f"{dev} mass={mass} tail off the head's ranks"
            assert torch.allclose(gw, gate_weights(zm.to(dev), got, renormalize=True), atol=1e-6)
            sc = torch.rand(E, device=dev) + 0.5
            sw, sids = select(zm.to(dev), K, keep, G, scale=sc, load_penalty=load_penalty,
                              block_t=bt, mass=mass, mass_norm=norm)
            assert torch.equal(sids, got) and torch.allclose(sw, gw * sc[got.long()], atol=1e-6)
        print(f"  keep={keep} mass={mass} norm={norm} load_penalty={load_penalty} block_t={bt} "
              f"head {m.float().mean():.2f} fan-out {_fanout(ref, G, E).float().mean():.3f} "
              f"(default vLLM {_fanout(base, G, E).float().mean():.3f})")

    if torch.cuda.is_available():
        zz = z[:64].cuda()
        # The dispatch drops a padding row on the exact value -1, including under an unsigned
        # index dtype, where it has to arrive as the 4294967295 vLLM's own path produces.
        pad = torch.zeros(64, dtype=torch.bool, device="cuda")
        pad[::3] = True
        for dt in (torch.int32, torch.uint32):
            _, got = select(zz, K, 4, G, is_padding=pad, indices_dtype=dt)
            got = got.view(torch.int32)                 # torch's unsigned dtypes do little
            assert bool((got[::3] == -1).all()), f"padded rows must be the sentinel ({dt})"
            assert bool((got[1::3] < E).all()), "real rows in the same batch are still routed"
        # The rule stated exactly, rather than "the row changed", which is only probable:
        # the row's rank set *is* its head's rank set.
        _, got = select(zz, K, 4, G)
        head = {int(e) // (E // G) for e in zz[0].topk(4).indices}
        assert {int(e) // (E // G) for e in got[0]} == head, "row collapsed onto its head"
        # `keep == top_k` carries the whole claim that the rule is free to install, so it is
        # checked against vLLM's own `topk_softmax` and not just against the reference.
        try:
            from placement_router.vendor.fused_topk_router import vllm_topk_softmax
        except Exception:                                              # no vLLM on this box
            vllm_topk_softmax = None
        if vllm_topk_softmax is not None:
            vw = torch.empty(64, K, dtype=torch.float32, device="cuda")
            vi = torch.empty(64, K, dtype=torch.int32, device="cuda")
            vt = torch.empty(64, K, dtype=torch.int32, device="cuda")
            vllm_topk_softmax(vw, vi, vt, zz, True)
            w, got = select(zz, K, K, G)
            # By expert id, not by column: which column an expert ends up in is the router's own
            # business and changes nothing downstream, the id-to-weight map does.
            o, vo = got.argsort(-1), vi.argsort(-1)
            assert torch.equal(got.gather(1, o), vi.gather(1, vo)), "keep == top_k is not default vLLM"
            assert torch.allclose(w.gather(1, o), vw.gather(1, vo), atol=1e-6), "default vLLM weights"
            print("  keep == top_k reproduces vLLM's own topk_softmax, ids and weights")

    print(f"placement_router.kernel: ok (triton {'present' if triton else 'absent'})")


if __name__ == "__main__":
    # The Triton half is skipped wherever CUDA is missing, which is right on a laptop and
    # wrong on a GPU job: a node whose driver is sick reports no devices, and then the one
    # gate that proves the kernel agrees with the reference *on this hardware* passes by
    # testing nothing. `--cpu` is the laptop's way of asking for the reduced check.
    if "--cpu" not in sys.argv:
        assert torch.cuda.is_available(), "no CUDA device: run with --cpu to check the reference"
    _check()
    z = torch.randn(64, 128)
    w, ids = sample_tail(z, 8, 6, 1.0, 32)
    assert torch.equal(ids[:, :6].long(), z.topk(6, -1).indices)              # head untouched
    assert (ids.long().sort(-1).values.diff(dim=-1) > 0).all()                # no repeats
    assert (z.gather(1, ids.long()) >= z.topk(32, -1).values[:, -1:]).all()  # tail inside top 32
    assert torch.allclose(w.sum(-1), torch.ones(64))
