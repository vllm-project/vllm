# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash whole-layer sparse-attention MonoKernel on CDNA4 and gfx942, a process
a rank.

Every stage is checked on the kernel's own inputs to it, against the fp64 math of
`reference.py`: the attention-side mHC (and vLLM's mHC op beside it), the q_a /
kv_a / indexer projections, the norms and the MLA cache row, q_b, W_UK, the pool
scores, the sparse attention and W_UV, R'' on the TP sum of the o_proj partials
and the FFN half. Three stages have no fp64 model here and are checked against
the vLLM kernel the kernel replaces, on the same inputs (stage names end in "vs
vLLM"): the kpool compression and tail ring, and the FWHT FP8 index query. The
top-512 selection and its tail fit are checked exactly, and its misses of the fp64
top 512 against vLLM's. Rows mix short (every token), long (scored), pool completing
and padding rows."""

import torch

from ._ffn import (
    POLL_TIMEOUT_US,
    REPLAYS,
    _Layer,
    _on_gfx942,
    _vllm_seam,
    add_ffn_half,
)
from .reference import F64, Bound, Numerics, _rms_norm, mhc_post, mhc_pre, rel

BLOCK = 64  # MLA tokens a cache block: 16 kpool entries a block (preshuffled)
MAX_LEN = 8192
# tokens of each row including the new one (0: padding); 4100, 1500, 7000, 64 and
# 6200 complete a pool, 2050 / 2049 / 3333 keep a 2 / 1 / 1-token tail
LENS = (4100, 1500, 2050, 7000, 2049, 64, 3333)
# 128k with no tail and with a 1-token tail, and 200k
LONG_LENS = (131072, 131073, 200000)
# more pools than gfx942 scores for every row in one task
LONGEST_LENS = (300000,)
GFX942 = _on_gfx942()
# the index cache's FP8, as vLLM stores it on this arch
IDX_FP8, IDX_MAX = (
    (torch.float8_e4m3fnuz, 240.0) if GFX942 else (torch.float8_e4m3fn, 448.0)
)


def _bf16(w):
    wb = w.bfloat16().contiguous()
    return wb, None, wb.float()


def _fp8_block(w):
    """FP8 E4M3 with f32 128 x 128 block scales: (q, scales, dequantized)."""
    R, K = w.shape
    wb = w.float().view(R // 128, 128, K // 128, 128)
    s = wb.abs().amax((1, 3)) / 448.0 + 1e-12
    q = (wb / s[:, None, :, None]).to(torch.float8_e4m3fn)
    deq = (q.float() * s[:, None, :, None]).view(R, K)
    return q.view(R, K), s.contiguous(), deq


def _icache_perm(ipb: int, device) -> torch.Tensor:
    """Byte of (pool offset, dim) in an index-cache block (16 x 16-byte tiles)."""
    off = torch.arange(ipb, device=device)[:, None]
    d = torch.arange(128, device=device)[None, :]
    if ipb == 1:
        return (off * 128 + d).reshape(-1)
    return ((off // 16) * 2048 + (d // 16) * 256 + (off % 16) * 16 + d % 16).reshape(-1)


def _icache_read(cache):
    """(values [NB, IPB, 128] f32, scales [NB, IPB]) of an index cache."""
    nb, ipb = cache.shape[:2]
    flat = cache.view(nb, -1)
    vals = flat[:, _icache_perm(ipb, cache.device)].contiguous()
    vals = vals.view(IDX_FP8).float().view(nb, ipb, 128)
    scales = flat[:, ipb * 128 :].contiguous().view(torch.float32)
    return vals, scales


class _Dsa:
    """One sparse-attention layer's random weights (every rank builds the same) and
    this rank's shard, in vLLM's post-load layouts."""

    def __init__(self, rank: int, tp: int, device, fp8=(True, True, True)) -> None:
        from vllm.models.glm5next.amd.specialized_decode.mono.config import (
            HC_MULT,
            HIDDEN,
            INDEX_DIM,
            INDEX_HEADS,
            KV_LORA,
            MLA_HEADS,
            NOPE_DIM,
            Q_LORA,
            V_DIM,
        )

        g = torch.Generator(device=device).manual_seed(2)
        H = MLA_HEADS // tp
        self.H, self.tp, self.rank = H, tp, rank

        def rnd(*shape, scale=1.0):
            return torch.randn(*shape, generator=g, device=device) * scale

        nmix = HC_MULT * (2 + HC_MULT)
        self.hc_fn = rnd(nmix, HC_MULT * HIDDEN, scale=0.01)
        self.hc_scale = torch.rand(3, generator=g, device=device) + 0.5
        self.hc_base = rnd(nmix, scale=0.1)
        self.g_in = (1 + 0.1 * rnd(HIDDEN)).bfloat16()
        quant = [_fp8_block if f else _bf16 for f in fp8]
        self.w_qkv, self.s_qkv, self.d_qkv = quant[0](
            rnd(Q_LORA + KV_LORA, HIDDEN, scale=HIDDEN**-0.5)
        )
        self.w_idx = rnd(INDEX_DIM + INDEX_HEADS, HIDDEN, scale=HIDDEN**-0.5).bfloat16()
        self.w_gate = rnd(INDEX_DIM, HIDDEN, scale=HIDDEN**-0.5).bfloat16()
        self.g_qa = (1 + 0.1 * rnd(Q_LORA)).bfloat16()
        self.g_kv = (1 + 0.1 * rnd(KV_LORA)).bfloat16()
        self.ln_w = 1 + 0.1 * rnd(INDEX_DIM)
        self.ln_b = 0.1 * rnd(INDEX_DIM)
        self.ape = 0.5 * rnd(4, INDEX_DIM)
        q_b, s_qb, d_qb = quant[1](
            rnd(MLA_HEADS * NOPE_DIM, Q_LORA, scale=Q_LORA**-0.5)
        )
        rows = slice(rank * H * NOPE_DIM, (rank + 1) * H * NOPE_DIM)
        self.w_qb, self.d_qb = q_b[rows].contiguous(), d_qb[rows]
        self.s_qb = (
            None
            if s_qb is None
            else s_qb[rank * H * 2 : (rank + 1) * H * 2].contiguous()
        )
        self.w_iq = rnd(INDEX_HEADS * INDEX_DIM, Q_LORA, scale=Q_LORA**-0.5).bfloat16()
        kv_b = rnd(MLA_HEADS * (NOPE_DIM + V_DIM), KV_LORA, scale=KV_LORA**-0.5)
        per = NOPE_DIM + V_DIM
        self.w_kvb = kv_b[rank * H * per : (rank + 1) * H * per].bfloat16().contiguous()
        heads = self.w_kvb.view(H, per, KV_LORA)
        self.w_uk = heads[:, :NOPE_DIM].transpose(1, 2).contiguous()  # [H, 512, 256]
        self.w_uv = heads[:, NOPE_DIM:]  # [H, 256, 512]
        w_o, s_o, d_o = quant[2](
            rnd(HIDDEN, MLA_HEADS * V_DIM, scale=(MLA_HEADS * V_DIM) ** -0.5)
        )
        self.d_o_full = d_o
        cols = slice(rank * H * V_DIM, (rank + 1) * H * V_DIM)
        self.w_o = w_o[:, cols].contiguous()
        self.s_o = (
            None
            if s_o is None
            else s_o[:, rank * H * 2 : (rank + 1) * H * 2].contiguous()
        )

    def weights(self):
        from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
            FlashDsaWeights,
        )

        return FlashDsaWeights(
            hc_fn=self.hc_fn,
            hc_scale=self.hc_scale,
            hc_base=self.hc_base,
            g_norm=self.g_in,
            w_qkv=self.w_qkv,
            s_qkv=self.s_qkv,
            w_idx=self.w_idx,
            w_gate=self.w_gate,
            g_qa=self.g_qa,
            g_kv=self.g_kv,
            ln_w=self.ln_w,
            ln_b=self.ln_b,
            ape=self.ape,
            w_qb=self.w_qb,
            s_qb=self.s_qb,
            w_iq=self.w_iq,
            w_uk=self.w_uk,
            w_kvb=self.w_kvb,
            w_o=self.w_o,
            s_o=self.s_o,
        )


class _Caches:
    """Random caches for S / tpr requests of up to MAX_LEN tokens, the block table,
    and the step's row table: `tpr` rows a request (an MTP verify step: its
    token and drafts at consecutive positions, the index cache's block table a
    row a token as vLLM's indexer flattens the step, here with the blocks of
    that token's own pools only); the requests take `lens` in turn, the last one
    pads when there is more than one (`pad`; a served step has no padding
    request). `ib` is the index cache's block table a request: the MLA one, or on
    gfx942 in a verify step one of its own (`_own_index_blocks`)."""

    def __init__(
        self,
        S: int,
        device,
        seed: int,
        tpr: int = 1,
        kv_fp8: bool = False,
        max_len: int = MAX_LEN,
        lens: tuple[int, ...] = LENS,
        pad: bool = True,
    ) -> None:
        from vllm.models.glm5next.amd.specialized_decode.mono.config import (
            INDEX_DIM,
            KV_LORA,
        )
        from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
            ROW_BT,
            ROW_IBT,
            ROW_WORDS,
        )
        from vllm.models.glm5next.amd.specialized_decode.runtime.spec import tail_ring

        g = torch.Generator(device=device).manual_seed(seed)
        per = max_len // BLOCK
        R = S // tpr
        ring = tail_ring(tpr)
        self.tpr, self.ring = tpr, ring
        nb = 1 + R * per
        ipb = BLOCK // 4
        self.ipb = ipb
        self.kv = torch.randn(nb, BLOCK, KV_LORA, generator=g, device=device).bfloat16()
        # an e4m3 cache over a per-tensor scale (vLLM's _k_scale; not 1 here so
        # the test sees it applied)
        self.k_scale = None
        if kv_fp8:
            self.k_scale = torch.tensor([0.5], device=device)
            self.kv = _e4m3(self.kv, self.k_scale)
        vals = (torch.randn(nb, ipb, INDEX_DIM, generator=g, device=device) * 64).clamp(
            -IDX_MAX, IDX_MAX
        )
        scales = torch.exp2(
            -torch.randint(6, 10, (nb, ipb), generator=g, device=device).float()
        )
        idx = torch.zeros(nb, ipb, INDEX_DIM + 4, dtype=torch.uint8, device=device)
        flat = idx.view(nb, -1)
        flat[:, _icache_perm(ipb, device)] = (
            vals.to(IDX_FP8).view(torch.uint8).view(nb, -1)
        )
        flat[:, ipb * INDEX_DIM :] = scales.view(torch.uint8).view(nb, -1)
        self.idx = idx
        self.tail = torch.randn(
            R + 1, 2, ring, INDEX_DIM, generator=g, device=device
        ).bfloat16()
        perm = torch.randperm(nb - 1, generator=g, device=device) + 1
        self.bt = perm[: R * per].view(R, per).int().contiguous()
        self.ibt = self.bt.repeat_interleave(tpr, 0)
        real = max(R - 1, 1) if pad else R
        lens = [lens[q % len(lens)] for q in range(real)] + [0] * (R - real)
        self.lens = lens
        rows = torch.full((S, ROW_WORDS), -1, dtype=torch.int32, device=device)
        for q, n in enumerate(lens):
            for j in range(tpr):
                r = q * tpr + j
                rows[r, ROW_BT] = q
                rows[r, ROW_IBT] = r
                if n == 0:
                    continue
                pos = n - tpr + j
                if tpr > 1:
                    # block 0 is no request's: a row read for another token shows
                    self.ibt[r, -(-((pos + 1) // 4) // ipb) :] = 0
                blk = int(self.bt[q, pos // BLOCK])
                rows[r, 0] = pos
                rows[r, 1] = blk * BLOCK + pos % BLOCK
                rows[r, 2] = blk * ipb + (pos // 4) % ipb if pos % 4 == 3 else -1
                rows[r, 3] = (q + 1) * ring + pos % ring
        self.rows = rows
        self.ib = self.bt
        if tpr > 1 and GFX942:
            self._own_index_blocks()

    def _own_index_blocks(self) -> None:
        """Makes a read of index blocks through another table or row show: the
        index cache's blocks move to ids of their own (none keeps its MLA block's
        id), token r names row 2 r + 1 of the index block table, and the rows
        between hold its request's blocks in another order."""
        from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import ROW_IBT

        nb, ipb, rows = self.idx.shape[0], self.ipb, self.rows
        move = torch.arange(nb, device=rows.device)
        move[1:] = 1 + (move[1:] - 1 + nb // 2) % (nb - 1)
        idx = torch.empty_like(self.idx)
        idx[move] = self.idx
        self.idx = idx
        slot = rows[:, 2].long().clamp(min=0)
        moved = (move[slot // ipb] * ipb + slot % ipb).int()
        rows[:, 2] = torch.where(rows[:, 2] < 0, rows[:, 2], moved)
        rows[:, ROW_IBT] = 2 * torch.arange(len(rows), device=rows.device).int() + 1
        self.ib = move[self.bt.long()].int()
        other = self.ib.repeat_interleave(self.tpr, 0).flip(1)
        token = move[self.ibt.long()].int()
        self.ibt = torch.stack([other, token], 1).flatten(0, 1)

    def caches(self):
        from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
            FlashDsaCaches,
        )

        return FlashDsaCaches(self.kv, self.idx, self.tail, self.k_scale)

    def deq(self, rows: torch.Tensor) -> torch.Tensor:
        """Cache rows as fp32 values."""
        if self.k_scale is None:
            return rows.float()
        return rows.view(torch.float8_e4m3fn).float() * self.k_scale

    def clone(self):
        c = object.__new__(_Caches)
        c.__dict__.update(self.__dict__)
        c.kv, c.idx, c.tail = self.kv.clone(), self.idx.clone(), self.tail.clone()
        return c


def _box(rt, name, n, packed=False):
    """The first `n` values of a mailbox: f32 pairs, or packed bf16 pairs."""
    words = rt.scratch[rt.sc[name] :].view(torch.int32)
    if packed:
        return words[:n:2].contiguous().view(torch.bfloat16)
    return words[: 2 * n : 2].contiguous().view(torch.float32)


def _rms(x, w, eps=1e-5):
    x = x.float()
    return (
        x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    ).bfloat16()


def _e4m3(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The fp8 MLA cache write of vLLM (`concat_and_cache_mla`): x / scale,
    saturated to the e4m3 range, as raw bytes."""
    e4m3 = (x.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return e4m3.view(torch.uint8)


def _issue(ops, ins, cache, tables) -> list[list[torch.Tensor]]:
    """A step's launches on the same inputs, each one's outputs copied: the
    runtime writes an output set again two launches on."""
    return [
        [t.clone() for t in op.launch(*ins, caches=cache.caches(), **tables)]
        for op in ops
    ]


def _check(
    rank: int,
    tp: int,
    device,
    fp8,
    tpr: int,
    kv_fp8: bool,
    widths: tuple[int, ...],
    bounds: dict[str, Bound],
    lens: tuple[int, ...] = LENS,
    max_len: int = 0,
    pad: bool = True,
    served: tuple[int, int] | None = None,
) -> None:
    """`max_len`: a model length to build the launch for, past the histories.
    `pad` off: every request is one of `lens`, as in a served step. `served`
    (launches a step, pool limit): the launch is built as the service builds it,
    with early-out polls, and issued that many times on the same inputs, as a
    step's layers follow each other; every launch gives the first one's outputs."""
    import torch.distributed as dist
    import torch.nn.functional as F

    from vllm.distributed import get_tp_group
    from vllm.models.glm5next.amd.ops.kpool_compress import (
        kpool_decode_update_and_maybe_write_cache_batched,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        HC_MULT,
        HIDDEN,
        INDEX_DIM,
        INDEX_EPS,
        INDEX_HEADS,
        KV_LORA,
        MLA_SCALE,
        NOPE_DIM,
        Q_LORA,
        TOPK_POOLS,
        TOPK_TOKENS,
        V_DIM,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
        FlashFfnOp,
        FlashFfnRuntime,
    )
    from vllm.models.glm5next.nvidia.ops.kpool_compress import fwht128_quant_fp8

    lay, dsa = _Layer(rank, tp, device), _Dsa(rank, tp, device, fp8)
    H = dsa.H
    group = get_tp_group().cpu_group
    max_len = max(MAX_LEN, -(-max(max_len, *lens) // 1024) * 1024)
    launches, max_pools = served or (1, max_len // 4)
    wfmt = "/".join("fp8" if f else "bf16" for f in fp8)
    title = f"DSA layer, TP{tp}, q_a|kv_a/q_b/o_proj {wfmt}, KV cache "
    title += "fp8" if kv_fp8 else "bf16"
    if tpr > 1:
        title += f", verify step of {tpr} tokens a request"
    num = Numerics(title, bounds, rank)
    for S in widths:
        rt = FlashFfnRuntime(
            S,
            rank,
            tp,
            group,
            2048 // tp,
            launches,
            POLL_TIMEOUT_US,
            served is not None,
            dsa=True,
            max_pools=max_pools,
            dsa_fp8=fp8,
            tpr=tpr,
            kv_fp8=kv_fp8,
        )
        w, dw = lay.weights(), dsa.weights()
        ops = [FlashFfnOp(rt, w, i, dsa=dw) for i in range(launches)]
        g = lay.g
        x = torch.randn(S, HIDDEN, generator=g, device=device).bfloat16()
        res = torch.randn(S, HC_MULT, HIDDEN, generator=g, device=device).bfloat16()
        post = torch.rand(S, HC_MULT, 1, generator=g, device=device) * 2
        comb = torch.softmax(
            torch.randn(S, HC_MULT, HC_MULT, generator=g, device=device), -1
        )
        cache = _Caches(
            S,
            device,
            seed=10 + S,
            tpr=tpr,
            kv_fp8=kv_fp8,
            max_len=max_len,
            lens=lens,
            pad=pad,
        )
        before = cache.clone()
        rows = cache.rows
        # the last request pads, unless it is the only one or `pad` is off
        live = S if not pad or (tpr > 1 and tpr == S) else S - tpr
        pos = rows[:, 0].long()
        dist.barrier(group)
        tables = dict(rows=rows, block_table=cache.bt, idx_block_table=cache.ibt)
        # the cache writes are idempotent
        step = _issue(ops, (x, res, post, comb), cache, tables)
        torch.accelerator.synchronize()
        assert not rt.words.any(), f"S={S}: expired waits {rt.words.tolist()}"
        outs = step[0]
        for k, again in enumerate(step[1:], 1):
            assert all(torch.equal(o, w) for o, w in zip(again, outs)), (
                f"S={S}: launch {k} of the step differs from the first"
            )
        y, r2, p2, c2 = outs
        gathered = [torch.empty_like(y).cpu() for _ in range(tp)]
        dist.all_gather(gathered, y.cpu(), group=group)
        assert all(torch.equal(gathered[0], o) for o in gathered), f"S={S}: ranks"

        # attention-side mHC (post of the previous layer, pre of this one)
        from types import SimpleNamespace

        alay = SimpleNamespace(
            fn=dsa.hc_fn, scale=dsa.hc_scale, base=dsa.hc_base, gamma=dsa.g_in
        )
        ra, pa, ca, a_vllm = _vllm_seam(alay, x, res, post, comb)
        ra64 = mhc_post(x, res, post, comb)
        pa64, ca64, a64 = mhc_pre(ra64, dsa.hc_fn, dsa.hc_scale, dsa.hc_base, dsa.g_in)
        a_in = _box(rt, "a_in", S * HIDDEN, packed=True).view(S, HIDDEN)
        num.add("attention input", S, a_in[:live], a64[:live], a_vllm[:live])
        a = a_in.to(F64)

        # q_a | kv_a (FP8 or bf16 weights on bf16 activations), wk | weights_proj
        # | gate: fp64 GEMMs on the kernel's own input and the dequantized weights
        qa = _box(rt, "qa", S * Q_LORA).view(S, Q_LORA)
        kva = _box(rt, "kva", S * KV_LORA).view(S, KV_LORA)
        got = torch.cat([qa, kva], 1)
        num.add("q_a | kv_a", S, got[:live], (a @ dsa.d_qkv.to(F64).T)[:live])
        ik = _box(rt, "ik", S * INDEX_DIM).view(S, INDEX_DIM)
        iw = _box(rt, "iw", S * INDEX_HEADS).view(S, INDEX_HEADS)
        ig = _box(rt, "ig", S * INDEX_DIM).view(S, INDEX_DIM)
        kw = a @ dsa.w_idx.to(F64).T
        num.add("index k", S, ik[:live], kw[:live, :INDEX_DIM])
        num.add("index head weights", S, iw[:live], kw[:live, INDEX_DIM:])
        num.add("index gate", S, ig[:live], (a @ dsa.w_gate.to(F64).T)[:live])

        # q_a RMSNorm; KV RMSNorm into the MLA cache at the row's slot (worst row)
        q_an = _box(rt, "q_an", S * Q_LORA, packed=True).view(S, Q_LORA)
        num.add("q_a norm", S, q_an[:live], _rms_norm(qa, dsa.g_qa, 1e-5)[:live])
        kv64 = _rms_norm(kva, dsa.g_kv, 1e-5)
        kv_want = _rms(kva, dsa.g_kv)
        flat_kv = cache.kv.view(-1, KV_LORA)
        errs = []
        for r in range(live):
            errs.append(rel(cache.deq(flat_kv[int(rows[r, 1])]), kv64[r]))
            if kv_fp8:
                # the bytes vLLM's write makes of the same normed row; a bf16 ulp
                # in the norm can move a value across an e4m3 rounding boundary
                want8 = _e4m3(kv_want[r], cache.k_scale)
                diff = (flat_kv[int(rows[r, 1])] != want8).float().mean()
                assert diff < 0.02, f"S={S} row {r}: e4m3 bytes differ at {diff}"
        num.add_errors("KV cache row (worst)", S, max(errs))
        changed = before.kv.view(-1, KV_LORA).ne(flat_kv).any(-1)
        assert int(changed.sum()) <= live, f"S={S}: stray MLA cache writes"

        # index k LayerNorm + kpool: vLLM's decode kernel on the kernel's inputs
        k_ref = F.layer_norm(ik, (INDEX_DIM,), dsa.ln_w, dsa.ln_b, INDEX_EPS).bfloat16()
        ref = before.clone()
        n = live
        pool_slot = torch.tensor(
            [
                int(cache.ib[r // tpr, int(pos[r]) // BLOCK]) * cache.ipb
                + (int(pos[r]) // 4) % cache.ipb
                for r in range(n)
            ],
            dtype=torch.int32,
            device=device,
        )
        # one row of [requests, tpr] a request, its tokens in position order
        nq = n // tpr
        kpool_decode_update_and_maybe_write_cache_batched(
            ref.idx,
            ref.tail,
            rows[:n, 3].reshape(nq, tpr).contiguous(),
            k_ref[:n].view(nq, tpr, INDEX_DIM),
            ig[:n].bfloat16().view(nq, tpr, INDEX_DIM),
            dsa.ape,
            pool_slot.view(nq, tpr),
            rows[:n, 0].reshape(nq, tpr).contiguous(),
            4,
            INDEX_DIM,
            round_scale=True,
        )
        num.add("kpool tail vs vLLM", S, cache.tail, ref.tail)
        v_got, s_got = _icache_read(cache.idx)
        v_ref, s_ref = _icache_read(ref.idx)
        deq_got = v_got * s_got[..., None]
        deq_ref = v_ref * s_ref[..., None]
        num.add("index cache vs vLLM", S, deq_got, deq_ref)
        errs = []
        for r in range(n):
            if int(pos[r]) % 4 == 3:
                b, o = int(pool_slot[r]) // cache.ipb, int(pool_slot[r]) % cache.ipb
                errs.append(rel(deq_got[b, o], deq_ref[b, o]))
        if errs:
            num.add_errors("new pool vs vLLM (worst)", S, max(errs))

        # q_b (FP8 or bf16) and the index query (FWHT + ue8m0 FP8) and head weights
        q_nope = _box(rt, "q_nope", S * H * NOPE_DIM, packed=True).view(S, H, NOPE_DIM)
        want = (q_an.to(F64) @ dsa.d_qb.to(F64).T).view(S, H, NOPE_DIM)
        num.add("q_b", S, q_nope[:live], want[:live])
        iq = (q_an.float() @ dsa.w_iq.float().T).bfloat16().view(-1, INDEX_DIM)
        q8_ref, qs_ref = fwht128_quant_fp8(iq.contiguous())
        iq8 = rt.scratch[rt.sc["iq8"] :].view(torch.int32)[
            : 2 * S * INDEX_HEADS * 32 : 2
        ]
        q8 = iq8.contiguous().view(IDX_FP8).float().view(S, INDEX_HEADS, 128)
        iqw = _box(rt, "iqw", S * INDEX_HEADS).view(S, INDEX_HEADS)
        w64 = iw.to(F64) * (INDEX_DIM**-0.5 * INDEX_HEADS**-0.5)
        # gfx942: vLLM's query bytes read as FNUZ, half its values at twice its scale
        w_ref = w64 * qs_ref.view(S, INDEX_HEADS) * (2 if GFX942 else 1)
        qs_got = iqw / (iw * (INDEX_DIM**-0.5 * INDEX_HEADS**-0.5))
        deq_q = q8 * qs_got[..., None]
        deq_ref = q8_ref.float().view(S, INDEX_HEADS, 128) * qs_ref.view(
            S, INDEX_HEADS, 1
        )
        num.add("index q vs vLLM", S, deq_q[:live], deq_ref[:live])
        num.add("index weights vs vLLM", S, iqw[:live], w_ref[:live])

        # absorbed query
        q_lat = _box(rt, "q_lat", S * H * KV_LORA, packed=True).view(S, H, KV_LORA)
        want = torch.einsum("shn,hln->shl", q_nope.to(F64), dsa.w_uk.to(F64))
        num.add("q_lat (W_UK)", S, q_lat[:live], want[:live])

        # pool scores of long rows, on the kernel's own query and updated cache
        scores = _box(rt, "iscores", S * max_pools).view(S, max_pools)
        sel = rt.scratch[rt.sc["tok_sel"] :].view(torch.int32)[: S * TOPK_TOKENS]
        sel = sel.view(S, TOPK_TOKENS)
        vals, kscale = _icache_read(cache.idx)
        # the fp64 index query: Hadamard-128 of q_a norm @ w_iq, no FP8
        had = torch.ones(1, 1, device=device, dtype=F64)
        while had.shape[0] < INDEX_DIM:
            had = torch.cat([torch.cat([had, had], 1), torch.cat([had, -had], 1)])
        q64 = (q_an.to(F64) @ dsa.w_iq.to(F64).T).view(S, INDEX_HEADS, INDEX_DIM)
        q64 = q64 @ had * INDEX_DIM**-0.5
        misses = [0, 0]
        errs = []
        for r in range(live):
            L = int(pos[r]) + 1
            if L <= TOPK_TOKENS:
                continue
            npool = L // 4
            p = torch.arange(npool, device=device)
            blk = cache.ib[r // tpr, (p * 4) // BLOCK].long()
            off = p % cache.ipb
            k8 = vals[blk, off].to(F64)  # [P, 128]
            dots = torch.relu(k8 @ q8[r].to(F64).T)  # [P, 32]
            want = (dots * iqw[r].to(F64)).sum(-1) * kscale[blk, off].to(F64)
            got_s = scores[r, :npool]
            errs.append(rel(got_s, want))
            # selection: 512 distinct pools at or above the 512th score, then the tail
            tail = L - 4 * npool
            keep = TOPK_TOKENS - tail
            toks = sel[r].long()
            assert torch.equal(
                toks[keep:], torch.arange(4 * npool, L, device=device)
            ), f"S={S} row {r}: tail tokens"
            pools = torch.unique(toks[:keep] // 4)
            assert pools.numel() == TOPK_POOLS, f"S={S} row {r}: {pools.numel()} pools"
            thresh = got_s.topk(TOPK_POOLS).values[-1]
            assert bool((got_s[pools] >= thresh).all()), f"S={S} row {r}: selection"
            if tail:
                last = toks[keep - 1] // 4
                assert got_s[last] == got_s[pools].min(), f"S={S} row {r}: fit drop"
            # misses of the fp64 top 512: the kernel's selection and vLLM's query's
            ks64 = kscale[blk, off].to(F64)
            top64 = (torch.relu(k8 @ q64[r].T) @ w64[r] * ks64).topk(TOPK_POOLS).indices
            v_s = torch.relu(k8 @ deq_ref[r].to(F64).T) @ w64[r] * ks64
            for i, sel_p in enumerate((pools, v_s.topk(TOPK_POOLS).indices)):
                misses[i] += TOPK_POOLS - int(torch.isin(top64, sel_p).sum())
        if errs:
            num.add_errors("pool scores (worst row)", S, max(errs))
            n_long = len(errs) * TOPK_POOLS
            num.add_errors(
                "index top-512 miss", S, misses[0] / n_long, misses[1] / n_long
            )
            # near ties: a pool a row
            assert misses[0] <= misses[1] + len(errs), f"S={S}: misses {misses}"

        # sparse attention + W_UV on the kernel's q_lat and selection
        o_in = _box(rt, "o_in", S * H * V_DIM, packed=True).view(S, H, V_DIM)
        errs = []
        for r in range(S):
            L = int(pos[r]) + 1
            if L == 0:
                assert not o_in[r].float().abs().max() > 0, f"S={S}: padding row output"
                continue
            toks = torch.arange(L, device=device) if L <= TOPK_TOKENS else sel[r].long()
            blk = cache.bt[r // tpr, toks // BLOCK].long()
            kvr = cache.deq(cache.kv[blk, toks % BLOCK]).to(F64)  # [T, 512]
            sc = torch.einsum("hl,tl->ht", q_lat[r].to(F64), kvr) * MLA_SCALE
            o_lat = torch.softmax(sc, -1) @ kvr
            want = torch.einsum("hl,hvl->hv", o_lat, dsa.w_uv.to(F64))
            errs.append(rel(o_in[r], want))
        num.add_errors("attention (worst row)", S, max(errs))

        # R'' on the TP sum of every rank's o_proj partial: fp64 over the fp64
        # attention-side streams, vLLM's sum of bf16 partials (its all-reduce) over
        # its own; then the FFN half on the kernel's own R''
        o_flat = o_in.view(S, H * V_DIM).contiguous()
        o_all = [torch.empty_like(o_flat) for _ in range(tp)]
        dist.all_gather(o_all, o_flat)
        x_attn = torch.zeros(S, HIDDEN, device=device)
        x_attn64 = torch.zeros(S, HIDDEN, device=device, dtype=F64)
        for r in range(tp):
            w_o = dsa.d_o_full[:, r * H * V_DIM : (r + 1) * H * V_DIM]
            x_attn += (o_all[r].float() @ w_o.T).bfloat16().float()
            x_attn64 += o_all[r].to(F64) @ w_o.to(F64).T
        v_r = _vllm_seam(lay, x_attn.bfloat16(), ra, pa, ca)[0]
        r64 = mhc_post(x_attn64, ra64, pa64, ca64)
        num.add("residual", S, r2[:live], r64[:live], v_r[:live])
        add_ffn_half(num, S, lay, r2, p2, c2, y, rt, live)

        # graph replays: the cache writes are idempotent, every replay bit-exact
        dist.barrier(group)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rt.advance_step()
            res_g = _issue(ops, (x, res, post, comb), cache, tables)
        for i in range(REPLAYS):
            graph.replay()
            if i % 100 == 99 or i == REPLAYS - 1:
                torch.accelerator.synchronize()
                for again in res_g:
                    assert all(torch.equal(o, w) for o, w in zip(again, outs)), (
                        f"S={S}: replay {i} differs"
                    )
        assert not rt.words.any()
        dist.barrier(group)
        rt.close()
    num.check()


def _check_stray_tail(rank: int, tp: int, device, fp8, tpr: int) -> None:
    """One request's verify step whose kpool tail slots lie past the tail cache
    (vLLM's decode update takes such a slot for invalid): the launch completes and
    stashes nothing, in the cache or in the memory after it."""
    import torch.distributed as dist

    from vllm.distributed import get_tp_group
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        HC_MULT,
        HIDDEN,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
        FlashFfnOp,
        FlashFfnRuntime,
    )

    lay, dsa = _Layer(rank, tp, device), _Dsa(rank, tp, device, fp8)
    group = get_tp_group().cpu_group
    rt = FlashFfnRuntime(
        tpr,
        rank,
        tp,
        group,
        2048 // tp,
        1,
        POLL_TIMEOUT_US,
        False,
        dsa=True,
        max_pools=MAX_LEN // 4,
        dsa_fp8=fp8,
        tpr=tpr,
    )
    op = FlashFfnOp(rt, lay.weights(), 0, dsa=dsa.weights())
    g = lay.g
    x = torch.randn(tpr, HIDDEN, generator=g, device=device).bfloat16()
    res = torch.randn(tpr, HC_MULT, HIDDEN, generator=g, device=device).bfloat16()
    post = torch.rand(tpr, HC_MULT, 1, generator=g, device=device) * 2
    comb = torch.softmax(
        torch.randn(tpr, HC_MULT, HC_MULT, generator=g, device=device), -1
    )
    cache = _Caches(tpr, device, seed=10 + tpr, tpr=tpr)
    # the tail cache is the first blocks of a buffer the test owns
    blocks = cache.tail.shape[0]
    whole = torch.cat([cache.tail, torch.zeros_like(cache.tail)])
    cache.tail = whole[:blocks]
    rows = cache.rows.clone()
    rows[:, 3] = blocks * cache.ring + rows[:, 0] % cache.ring
    before = whole.clone()
    dist.barrier(group)
    outs = op.launch(
        x,
        res,
        post,
        comb,
        caches=cache.caches(),
        rows=rows,
        block_table=cache.bt,
        idx_block_table=cache.ibt,
    )
    torch.accelerator.synchronize()
    assert not rt.words.any(), f"expired waits {rt.words.tolist()}"
    assert all(torch.isfinite(o.float()).all() for o in outs)
    assert torch.equal(whole.view(torch.int16), before.view(torch.int16)), (
        "a tail slot past the cache was written"
    )
    dist.barrier(group)
    rt.close()


# q_a | kv_a, q_b, o_proj: FP8 block-128, or bf16 (vLLM dequantizes some on load)
def _check_fault(
    rank: int,
    tp: int,
    device,
    tpr: int = 1,
    width: int = 0,
    served: tuple[int, int] | None = None,
) -> None:
    """A stalled rank in a whole sparse-attention launch at the serving settings
    (early-out polls, rows past the indexer's 2048 tokens): the waiting ranks
    expire, report it, and finish the launch without a memory fault; the step
    before, the same launch not stalled, sets no error word. `tpr` > 1: the
    launch of an MTP verify step of `width` rows. `served`: a served step's
    launches and the pool limit they are built for; the step is whole requests
    of long contexts (`LONGEST_LENS`, `LONG_LENS`), none padding, and the rank
    stalls in the first of its launches."""
    import os
    import tempfile

    import torch.distributed as dist

    # a private cache keeps the stalling build apart
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = tempfile.mkdtemp(prefix="mono_fault_")

    from vllm.distributed import get_tp_group
    from vllm.models.glm5next.amd.specialized_decode.mono.abi import FaultSpec
    from vllm.models.glm5next.amd.specialized_decode.mono.config import HC_MULT, HIDDEN
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
        FlashFfnOp,
        FlashFfnRuntime,
    )

    from ._ffn import FAULT_POLL_TIMEOUT_US

    S = width or (4 if GFX942 else 8)
    fmt = FORMATS["bf16" if GFX942 else "mixed"]
    lay, dsa = _Layer(rank, tp, device), _Dsa(rank, tp, device, fmt)
    group = get_tp_group().cpu_group
    lens, max_len = LENS, MAX_LEN
    launches, max_pools = served or (1, MAX_LEN // 4)
    if served:
        lens = (*LONGEST_LENS, *LONG_LENS)
        max_len = -(-max(lens) // 1024) * 1024
    rt = FlashFfnRuntime(
        S,
        rank,
        tp,
        group,
        2048 // tp,
        launches,
        FAULT_POLL_TIMEOUT_US,
        True,
        dsa=True,
        max_pools=max_pools,
        dsa_fp8=fmt,
        tpr=tpr,
        fault=FaultSpec(rank=1, step=1, us=2_000_000),
    )
    w, dw = lay.weights(), dsa.weights()
    ops = [FlashFfnOp(rt, w, i, dsa=dw) for i in range(launches)]
    g = lay.g
    x = torch.randn(S, HIDDEN, generator=g, device=device).bfloat16()
    res = torch.randn(S, HC_MULT, HIDDEN, generator=g, device=device).bfloat16()
    post = torch.rand(S, HC_MULT, 1, generator=g, device=device) * 2
    comb = torch.softmax(
        torch.randn(S, HC_MULT, HC_MULT, generator=g, device=device), -1
    )
    cache = _Caches(
        S, device, seed=10 + S, tpr=tpr, max_len=max_len, lens=lens, pad=not served
    )
    tables = dict(rows=cache.rows, block_table=cache.bt, idx_block_table=cache.ibt)
    report = [None] * tp
    # step 0 is not stalled, step 1 is; the cache writes are idempotent
    for stalled in (False, True):
        dist.barrier(group)
        for op in ops:
            op.launch(x, res, post, comb, caches=cache.caches(), **tables)
        torch.accelerator.synchronize()
        dist.barrier(group)
        dist.all_gather_object(report, rt.words.tolist(), group=group)
        if not stalled:
            assert not any(any(w) for w in report), report
            rt.advance_step()
    if rank == 0:
        waiting = [r for r in range(tp) if r != 1]
        assert rt.flags is not None
        flags = rt.flags.tolist()
        assert all(any(report[r]) for r in waiting), report
        assert all(flags[r] for r in waiting), flags
    rt.close()


# the held-wave cells, named by what the held task's workgroup goes on to (`18-`:
# in a step of three requests): the requests' tokens and the index-query task
HELD = {
    "select": (LENS[:2], 33),
    "scoring": ((LENS[0], LENS[3]), 1),
    "18-select": ((*LENS[:2], LENS[3]), 93),
}


def _after_index_q(pos: list[int], tp: int, tpr: int, task: int) -> str | None:
    """The first stage behind index-query task `task` with work on that task's
    workgroup, in a wide verify step of rows at `pos`: "uk", "scoring" (a
    pool-scoring tile of a scored row, tiled as `dsa_iscore` tiles), "select" (a
    scored row's pool select) or None."""
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        KPOOL,
        TOPK_TOKENS,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
        POOLS_PER_TASK,
        stage_tasks,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.verify_layout import (
        row_groups,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.layout import BLOCKS

    S = len(pos)
    order = stage_tasks(S, 2048 // tp, tp, dsa=True, tpr=tpr, wide=True)
    base, acc = {}, 0
    for name, n in order:
        base[name], acc = acc % BLOCKS, acc + n
    wg = base["index_q"] + task
    tile = (wg - base["uk"]) % BLOCKS
    if tile < dict(order)["uk"]:
        return "uk"
    pools = [(p + 1) // KPOOL if p >= TOPK_TOKENS else 0 for p in pos]
    sets = row_groups(S, 6)
    if len(sets) == 1:
        # one group: the select workgroups' tiles are exchanged for late ones
        lo, hi = (base["iselect"] - base["uk"]) % BLOCKS, BLOCKS - 2 * S
        if lo <= tile < lo + S or hi <= tile < hi + S:
            tile += hi - lo if tile < hi else lo - hi
    for gi, (first, count) in enumerate(sets):
        mine = (tile + gi * (BLOCKS // len(sets))) % BLOCKS
        if mine * POOLS_PER_TASK < max(pools[first : first + count]):
            return "scoring"
    row = (wg - base["iselect"]) % BLOCKS
    return "select" if row < S and pools[row] else None


def _check_held_wave(rank: int, tp: int, device, writer: str) -> None:
    """A verify step of two requests (12 rows) or of three (18 rows, the `18-`
    cell), launched as built and launched with one wave of an index-query task
    held behind its first row group's barrier (`_hold`): the same bytes. The
    task's workgroup goes straight on to write the LDS words the held wave has
    yet to read: at 18 rows the task's second row group (16 rows are staged at
    once), and for `writer` (`HELD`) a row's pool select or a pool-scoring tile
    of the second request."""
    import os
    import tempfile

    import torch.distributed as dist

    # a private cache keeps the held build apart
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = tempfile.mkdtemp(prefix="mono_hold_")

    from vllm.distributed import get_tp_group
    from vllm.models.glm5next.amd.specialized_decode.mono.abi import FaultSpec
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        HC_MULT,
        HIDDEN,
        INDEX_DIM,
        INDEX_HEADS,
        TOPK_TOKENS,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn import verify_dsa
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
        FlashFfnOp,
        FlashFfnRuntime,
    )

    from . import _hold

    tpr, us = 6, 2000
    lens, task = HELD[writer]
    S = tpr * len(lens)
    fmt = FORMATS["bf16"]
    lay, dsa = _Layer(rank, tp, device), _Dsa(rank, tp, device, fmt)
    group = get_tp_group().cpu_group
    g = lay.g
    x = torch.randn(S, HIDDEN, generator=g, device=device).bfloat16()
    res = torch.randn(S, HC_MULT, HIDDEN, generator=g, device=device).bfloat16()
    post = torch.rand(S, HC_MULT, 1, generator=g, device=device) * 2
    comb = torch.softmax(
        torch.randn(S, HC_MULT, HC_MULT, generator=g, device=device), -1
    )
    cache = _Caches(S, device, seed=10 + S, tpr=tpr, lens=lens, pad=False)
    after = _after_index_q(cache.rows[:, 0].tolist(), tp, tpr, task)
    want = writer.rpartition("-")[2]
    assert after == want, f"task {task}'s workgroup goes on to {after}"
    stage = verify_dsa.dsa_index_q
    seen = []
    for hold in (False, True):
        c = cache.clone()
        if hold:
            verify_dsa.dsa_index_q = _hold.held(stage, task, 7, us)
        try:
            rt = FlashFfnRuntime(
                S,
                rank,
                tp,
                group,
                2048 // tp,
                1,
                POLL_TIMEOUT_US,
                False,
                dsa=True,
                max_pools=MAX_LEN // 4,
                dsa_fp8=fmt,
                tpr=tpr,
                # no such rank stalls; its `us` keeps the held build's key apart
                fault=FaultSpec(rank=tp, step=0, us=us) if hold else None,
            )
            op = FlashFfnOp(rt, lay.weights(), 0, dsa=dsa.weights())
            dist.barrier(group)
            outs = op.launch(
                x,
                res,
                post,
                comb,
                caches=c.caches(),
                rows=c.rows,
                block_table=c.bt,
                idx_block_table=c.ibt,
            )
            torch.accelerator.synchronize()
        finally:
            verify_dsa.dsa_index_q = stage
        assert not rt.words.any(), f"hold={hold}: expired waits {rt.words.tolist()}"
        iq8 = rt.scratch[rt.sc["iq8"] :].view(torch.int32)
        sel = rt.scratch[rt.sc["tok_sel"] :].view(torch.int32)
        seen.append(
            [
                t.clone()
                for t in (
                    *outs,
                    iq8[: S * INDEX_HEADS * INDEX_DIM // 2],
                    sel[: S * TOPK_TOKENS],
                    c.kv,
                    c.idx,
                    c.tail,
                )
            ]
        )
        dist.barrier(group)
        rt.close()
    names = ("x", "residual", "post", "comb", "index query", "selection")
    names += ("MLA cache", "index cache", "kpool tail")
    for name, plain, late in zip(names, *seen):
        assert torch.equal(plain, late), f"{name}: differs with a held wave"


TIE_LENS = (62593, 65536, 40000, 2050, 64, 16001, 62592)


def _second_histogram(scores: torch.Tensor) -> bool:
    """Whether the verify step's pool select takes its second histogram for a row
    with these pool scores: more pools than its candidates hold share the top 12
    bits of the 512th largest key, and no more its top 24."""
    from vllm.models.glm5next.amd.specialized_decode.mono.config import TOPK_POOLS
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.verify_layout import (
        SELECT_CAP,
    )

    bits = scores.contiguous().view(torch.int32).long()
    # the select's radix key: unsigned, in the scores' order
    key = torch.where(bits >= 0, bits + 2**31, ~bits)
    edge = key.topk(TOPK_POOLS).values[-1]
    in12, in24 = (int((key >> shift == edge >> shift).sum()) for shift in (20, 8))
    return in12 > SELECT_CAP >= in24


def _check_ties(
    rank: int, tp: int, device, live: float, tpr: int = 1, spread: float = 0.0
) -> None:
    """Rows up to the model length on an index cache whose pools mostly score
    exactly 0 (`live`: the share of pools with nonzero keys), so the top-512
    threshold falls in a bin of thousands of tied pools: every row still
    attends 2048 distinct tokens of its own, and the launch completes. `tpr` >
    1: a verify step of four requests, whose pools are a top 512 of the launch's
    own scores. `spread`: every pool has one key and a scale up to `spread` above
    the smallest, so a row's scores share 12 bits of the select's key and no more."""
    import torch.distributed as dist

    from vllm.distributed import get_tp_group
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        HC_MULT,
        HIDDEN,
        INDEX_DIM,
        TOPK_POOLS,
        TOPK_TOKENS,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
        FlashFfnOp,
        FlashFfnRuntime,
    )

    S, max_len = 4 * tpr if tpr > 1 or GFX942 else 8, 65536
    fmt = FORMATS["bf16" if GFX942 else "mixed"]
    lay, dsa = _Layer(rank, tp, device), _Dsa(rank, tp, device, fmt)
    group = get_tp_group().cpu_group
    rt = FlashFfnRuntime(
        S,
        rank,
        tp,
        group,
        2048 // tp,
        1,
        POLL_TIMEOUT_US,
        True,
        dsa=True,
        max_pools=max_len // 4,
        dsa_fp8=fmt,
        tpr=tpr,
    )
    op = FlashFfnOp(rt, lay.weights(), 0, dsa=dsa.weights())
    g = lay.g
    x = torch.randn(S, HIDDEN, generator=g, device=device).bfloat16()
    res = torch.randn(S, HC_MULT, HIDDEN, generator=g, device=device).bfloat16()
    post = torch.rand(S, HC_MULT, 1, generator=g, device=device) * 2
    comb = torch.softmax(
        torch.randn(S, HC_MULT, HC_MULT, generator=g, device=device), -1
    )
    cache = _Caches(S, device, seed=10 + S, tpr=tpr, max_len=max_len, lens=TIE_LENS)
    tables = {"idx_block_table": cache.ibt} if tpr > 1 else {}
    # zero the FP8 keys of all but a ``live`` share of the pools (alike on every
    # rank: the index is replicated)
    nb, ipb = cache.idx.shape[:2]
    keep = torch.rand(nb, ipb, generator=torch.Generator().manual_seed(7)) < live
    vals = cache.idx.view(nb, -1)[:, _icache_perm(ipb, device)].view(nb, ipb, INDEX_DIM)
    vals[~keep.to(device)] = 0
    if spread:
        vals[:] = vals[0, 0].clone()
        order = torch.randperm(nb * ipb, generator=torch.Generator().manual_seed(7))
        scales = 2.0**-7 * (1 + spread * order.view(nb, ipb) / (nb * ipb))
        cache.idx.view(nb, -1)[:, ipb * INDEX_DIM :] = (
            scales.float().to(device).view(torch.uint8)
        )
    cache.idx.view(nb, -1)[:, _icache_perm(ipb, device)] = vals.view(nb, -1)
    dist.barrier(group)
    outs = [
        t.clone()
        for t in op.launch(
            x,
            res,
            post,
            comb,
            caches=cache.caches(),
            rows=cache.rows,
            block_table=cache.bt,
            **tables,
        )
    ]
    torch.accelerator.synchronize()
    assert not rt.words.any(), f"expired waits {rt.words.tolist()}"
    assert all(torch.isfinite(o.float()).all() for o in outs)
    sel = rt.scratch[rt.sc["tok_sel"] :].view(torch.int32)[: S * TOPK_TOKENS]
    sel = sel.view(S, TOPK_TOKENS).cpu()
    scores = _box(rt, "iscores", S * (max_len // 4)).view(S, -1).cpu()
    second = False
    # a row's history: the tokens through its own
    for r, n in enumerate((cache.rows[:, 0] + 1).tolist()):
        if n <= TOPK_TOKENS:
            continue
        t = sel[r]
        assert int(t.min()) >= 0 and int(t.max()) < n, (r, n, t.min(), t.max())
        assert t.unique().numel() == TOPK_TOKENS, (r, n, t.unique().numel())
        tail = n % 4
        assert set(range(n - tail, n)) <= set(t.tolist()), (r, n, "tail")
        if tpr > 1:
            own = scores[r, : n // 4]
            pools = (t[t < n - tail] // 4).unique()
            assert pools.numel() == TOPK_POOLS, (r, n, pools.numel())
            edge = own.topk(TOPK_POOLS).values[-1]
            assert bool((own[pools] >= edge).all()), (r, n, "below the 512th score")
            second |= _second_histogram(own)
    assert second or not spread, "no row's select took its second histogram"
    rt.close()


FORMATS = {
    "fp8": (True, True, True),
    "bf16": (False, False, False),
    "mixed": (False, True, True),
}
