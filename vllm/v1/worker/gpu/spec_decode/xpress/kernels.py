# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for one XPress Jacobi pass.

A pass over a batch of N blocks (B slots each, slot 0 = the verified anchor) is:

    latent   u[n, b, :] = causal_mix(hcache[n, b] + embed(prev[n, b]) @ W_lat)
             x[n, b, :] = u[n, b, :] + SwiGLU_MLP(u[n, b, :])
    readout  logits[n, b, :] = base[n, b, :] + x[n, b, :] @ W2      (a matmul)
    argmax   blk[n, b] = argmax_v logits[n, b, v]

Only the latent and argmax stages are custom. The latent stage is a dozen tiny
ops per block that torch launches separately; fusing them removes the launch
floor, which is what bounds a small head. The argmax stage would otherwise
materialize [N * (B - 1), V] bf16 logits per pass (~146 MB at N = 32, V = 152k)
only to reduce them; fusing the add into the reduction never writes them.
"""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _xpress_add_argmax_partial_kernel(
    base_ptr,
    bias_ptr,
    out_val_ptr,
    out_idx_ptr,
    V,
    stride_base_r,
    stride_bias_r,
    stride_ov_r,
    stride_oi_r,
    BLOCK_V: tl.constexpr,
):
    """Stage 1 of the fused argmax: per (row, vocab chunk) max and its index.

    Grid: (ceil(V / BLOCK_V), rows). Each program sums one BLOCK_V-wide chunk of
    `base[row] + bias[row]` in registers and reduces it, so the full [rows, V]
    sum is never stored.

    Args:
        base_ptr (tl.tensor): [rows, V] base logits (bf16), row stride
            `stride_base_r`.
        bias_ptr (tl.tensor): [rows, V] refiner bias, same layout.
        out_val_ptr (tl.tensor): [rows, num_chunks] fp32 chunk maxima (written).
        out_idx_ptr (tl.tensor): [rows, num_chunks] int64 chunk argmax, in vocab
            ids (written).
        V (int): vocabulary size; the last chunk is masked to it.
        stride_base_r (int): row stride of `base_ptr`.
        stride_bias_r (int): row stride of `bias_ptr`.
        stride_ov_r (int): row stride of `out_val_ptr`.
        stride_oi_r (int): row stride of `out_idx_ptr`.
        BLOCK_V: vocab chunk width per program.

    """
    pid_v = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < V
    a = tl.load(base_ptr + row * stride_base_r + offs, mask=mask, other=0.0)
    b = tl.load(bias_ptr + row * stride_bias_r + offs, mask=mask, other=0.0)
    s = (a + b).to(base_ptr.dtype.element_ty).to(tl.float32)
    s = tl.where(mask, s, -float("inf"))
    val = tl.max(s, axis=0)
    idx = tl.argmax(s, axis=0)
    tl.store(out_val_ptr + row * stride_ov_r + pid_v, val)
    tl.store(out_idx_ptr + row * stride_oi_r + pid_v, pid_v * BLOCK_V + idx)


@triton.jit
def _xpress_latent_kernel(
    blk_ptr,
    am1_ptr,
    xh_ptr,
    lat_out_ptr,
    w1_ptr,
    wlat_ptr,
    mixl_ptr,
    wg_ptr,
    wu_ptr,
    wd_ptr,
    B: tl.constexpr,
    R: tl.constexpr,
    H: tl.constexpr,
    BP: tl.constexpr,
    KC: tl.constexpr,
    RC: tl.constexpr,
    HT: tl.constexpr,
    DO_MLP: tl.constexpr,
):
    """The latent stage of one Jacobi pass for one block, fused end to end.

    Grid: (N, R // RC), one program per block and RC latent channels. For every
    slot b it gathers the previous slot's token embedding (slot 0 reads the
    anchor's predecessor `am1`), adds the pass-invariant hidden cache, applies
    the folded causal mixer
    `u[b] = sum_{j <= b} L[b, j, :] * x[j]`, then a SwiGLU MLP with a
    residual, and writes the latent for slots 1..B-1 (slot 0 is the anchor and
    is never read out).

    Args:
        blk_ptr (tl.tensor): [N, B] int64 current block tokens; slot b reads
            `blk[b - 1]`.
        am1_ptr (tl.tensor): [N] int64 token preceding each block's anchor.
        xh_ptr (tl.tensor): [N, B, R] hidden cache, `down_h(h) ++ down_g(mean h)`
            projected to R, constant across passes.
        lat_out_ptr (tl.tensor): [N, B - 1, R] latent output (written).
        w1_ptr (tl.tensor): [V, R] token embedding.
        wlat_ptr (tl.tensor): [R, R] embedding-to-latent projection (transposed).
        mixl_ptr (tl.tensor): [B, B, R] folded mixer `L * tril + I`, per channel.
        wg_ptr (tl.tensor): [R, H] SwiGLU gate (transposed).
        wu_ptr (tl.tensor): [R, H] SwiGLU up (transposed).
        wd_ptr (tl.tensor): [H, R] SwiGLU down (transposed).
        B: block size.
        R: latent rank.
        H: MLP hidden size.
        BP: B rounded up to a power of two (tile size).
        KC: rank chunk of the embedding projection; R holds all of W_lat at once.
        RC: latent channels per program. Below R the MLP cannot run here, and the
            mixer becomes one [BP, BP, RC] product, which only fits registers when
            RC is small.
        HT: MLP hidden tile size.
        DO_MLP: whether to run the SwiGLU MLP here. False stops after the mixer
            and hands its output back, so `xpress_latent_pass` can run the
            SwiGLU as GEMMs instead -- see the comment at the MLP loop for why
            that can be faster.

    """
    n = tl.program_id(0).to(tl.int64)
    offs_b = tl.arange(0, BP)
    offs_r = tl.arange(0, RC)
    if RC < R:
        offs_r += tl.program_id(1) * RC
    mask_b = offs_b < B

    x = tl.load(
        xh_ptr + n * B * R + offs_b[:, None] * R + offs_r[None, :],
        mask=mask_b[:, None],
        other=0.0,
    ).to(tl.float32)

    for k0 in tl.static_range(0, R, KC):
        offs_k = k0 + tl.arange(0, KC)
        wlat = tl.load(wlat_ptr + offs_k[:, None] * R + offs_r[None, :])
        prev = tl.load(
            blk_ptr + n * B + offs_b - 1, mask=mask_b & (offs_b >= 1), other=0
        )
        am1 = tl.load(am1_ptr + n)
        prev = tl.where(offs_b == 0, am1, prev)
        lat = tl.load(
            w1_ptr + prev[:, None] * R + offs_k[None, :],
            mask=mask_b[:, None],
            other=0.0,
        )
        x += tl.dot(lat, wlat, out_dtype=tl.float32)

    if RC < R:
        mix = tl.load(
            mixl_ptr
            + offs_b[:, None, None] * B * R
            + offs_b[None, :, None] * R
            + offs_r[None, None, :],
            mask=mask_b[:, None, None] & mask_b[None, :, None],
            other=0.0,
        ).to(tl.float32)
        u = tl.sum(mix * x[None, :, :], axis=1)
    else:
        u = tl.zeros([BP, R], dtype=tl.float32)
        for j in tl.static_range(B):
            lj = tl.load(
                mixl_ptr + offs_b[:, None] * B * R + j * R + offs_r[None, :],
                mask=mask_b[:, None],
                other=0.0,
            ).to(tl.float32)
            xj = tl.sum(tl.where(offs_b[:, None] == j, x, 0.0), axis=0)
            u += lj * xj[None, :]

    ub = u.to(wg_ptr.dtype.element_ty)
    x = u
    # DO_MLP=False stops after the mixer and hands u back, so the caller can run the
    # SwiGLU as GEMMs. The MLP's wg/wu/wd are ~768KB of the ~940KB this program
    # reads, and with grid (N,) one SM pulls all of it; GEMMs spread the same reads
    # over many SMs, at the cost of extra launches, which still take time in a graph.
    for h0 in range(0, H if DO_MLP else 0, HT):
        offs_ht = h0 + tl.arange(0, HT)
        g = tl.dot(
            ub,
            tl.load(wg_ptr + offs_r[:, None] * H + offs_ht[None, :]),
            out_dtype=tl.float32,
        )
        v = tl.dot(
            ub,
            tl.load(wu_ptr + offs_r[:, None] * H + offs_ht[None, :]),
            out_dtype=tl.float32,
        )
        m = (g * tl.sigmoid(g) * v).to(wd_ptr.dtype.element_ty)
        x += tl.dot(
            m,
            tl.load(wd_ptr + offs_ht[:, None] * R + offs_r[None, :]),
            out_dtype=tl.float32,
        )

    tl.store(
        lat_out_ptr + n * (B - 1) * R + (offs_b[:, None] - 1) * R + offs_r[None, :],
        x.to(lat_out_ptr.dtype.element_ty),
        mask=mask_b[:, None] & (offs_b[:, None] >= 1),
    )


def xpress_latent_pass(
    blk,
    tok_am1,
    xh,
    lat_out,
    w1_weight,
    wlat_t,
    mix_kjc,
    wg_t,
    wu_t,
    wd_t,
    wgu_t: torch.Tensor | None = None,
    do_mlp: bool | None = None,
    kc: int | None = None,
    rc: int | None = None,
    ht: int = 64,
    num_stages: int | None = None,
) -> None:
    """Run `_xpress_latent_kernel` over N blocks; see its docstring for shapes.

    The caller follows this with the readout matmul `lat_out @ W2` and one of
    the fused argmax entry points below. `do_mlp` runs the SwiGLU MLP in the
    kernel, else as GEMMs after it on `wgu_t` ([R, 2 * H], `wg_t` and `wu_t`
    side by side). `kc`, `rc`, `ht` and `num_stages` set the kernel's
    `KC`, `RC`, `HT` and pipelining depth; None picks the platform default.
    """
    N, B = blk.shape
    R = xh.shape[-1]
    H = wg_t.shape[-1]
    rocm = current_platform.is_rocm()
    if do_mlp is None:
        # On MI355 the in-kernel MLP cannot pipeline within gfx950's LDS at HT=64,
        # and running it as GEMMs after the kernel is faster than any fused config.
        do_mlp = not rocm
    if kc is None:
        # As fast as R on MI355, and at R=256 the W_lat tile then fits gfx942's 64KB.
        kc = R // 2 if rocm else R
    if kc <= 0 or kc & (kc - 1) or R % kc:
        raise ValueError(f"kc must be a positive power of two dividing R={R}, got {kc}")
    if rc is None:
        # MI355, the kernel alone at N = 1/64/256: 11.7/12.0/12.3us with one
        # 8-warp program per block, 3.1/3.7/6.8us with one warp per 32 channels.
        rc = R if do_mlp else min(R, 32)
    if rc != R and (do_mlp or rc < 16 or rc & (rc - 1) or R % rc):
        raise ValueError(
            f"rc must be R={R}, or without the MLP a power of two >= 16 dividing R"
            f", got {rc}"
        )
    if not do_mlp and wgu_t is None:
        raise ValueError("the GEMM MLP needs wgu_t, [R, 2 * H]")
    _xpress_latent_kernel[(N, R // rc)](
        blk,
        tok_am1,
        xh,
        lat_out,
        w1_weight,
        wlat_t,
        mix_kjc,
        wg_t,
        wu_t,
        wd_t,
        B=B,
        R=R,
        H=H,
        BP=triton.next_power_of_2(B),
        KC=kc,
        RC=rc,
        HT=ht,
        DO_MLP=do_mlp,
        num_warps=8 if rc == R else 1,
        # 3 stages, measured: one pass at bs=1 drops 76.7us -> 61.0us, because the
        # weight loads (wlat, wg, wu, wd: ~940KB per program) then overlap with the
        # dots instead of each one exposing its full latency. 4+ stages do not
        # compile -- the tiles already use most of the shared memory. gfx950's 160KB
        # LDS fits only one stage at HT=64.
        num_stages=num_stages or (1 if rocm else 3),
    )
    if not do_mlp:
        u = lat_out.view(-1, R)
        m = u.new_empty(u.shape[0], H)
        torch.ops._C.silu_and_mul(m, u @ wgu_t)
        u.addmm_(m, wd_t)


@triton.jit
def _xpress_add_argmax_reduce_to_blk_kernel(
    out_val_ptr,
    out_idx_ptr,
    blk_ptr,
    N,
    Bm1,
    stride_ov_r,
    stride_oi_r,
    BLOCK_N: tl.constexpr,
):
    """Stage 2 of the fused argmax: reduce one row's chunk maxima into `blk`.

    Grid: (rows,). Row r is slot `1 + r % (B - 1)` of block `r // (B - 1)`;
    the winner is written to `blk[n, slot]` so the next pass reads it in place.
    """
    row = tl.program_id(0).to(tl.int64)
    best_val = -float("inf")
    best_idx = tl.zeros([], dtype=tl.int64)
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(
            out_val_ptr + row * stride_ov_r + offs, mask=mask, other=-float("inf")
        )
        pos = tl.argmax(vals, axis=0)
        val = tl.max(vals, axis=0)
        idx = tl.load(out_idx_ptr + row * stride_oi_r + start + pos)
        take = val > best_val
        best_val = tl.where(take, val, best_val)
        best_idx = tl.where(take, idx, best_idx)
    n = row // Bm1
    b = row % Bm1
    tl.store(blk_ptr + n * (Bm1 + 1) + 1 + b, best_idx)


def fused_add_argmax_to_blk(
    base: torch.Tensor,
    bias: torch.Tensor,
    out_val: torch.Tensor,
    out_idx: torch.Tensor,
    blk: torch.Tensor,
    block_v: int = 4096,
) -> None:
    """`blk[n, 1 + b] = argmax_v(base[r, v] + bias[r, v])` for row r = n * (B-1) + b.

    The [rows, V] sum is never materialized: stage 1 reduces it chunk-wise in
    registers, stage 2 reduces the chunk maxima and scatters the winner into the
    block buffer, so one pass stays at three launches inside the captured graph.

    Args:
        base: [N * (B - 1), V] base logits for the draft slots.
        bias: [N * (B - 1), V] refiner bias for the same rows.
        out_val: [rows, ceil(V / block_v)] fp32 scratch for the chunk maxima.
        out_idx: [rows, ceil(V / block_v)] int64 scratch for the chunk argmax.
        blk: [N, B] int64 block buffer; slots 1..B-1 are written.
        block_v: vocab chunk width for stage 1; sets the scratch width.

    """
    rows, v = base.shape
    if bias.shape != base.shape:
        raise ValueError(
            f"bias {tuple(bias.shape)} must match base {tuple(base.shape)}"
        )
    num_v_blocks = (v + block_v - 1) // block_v
    scratch_shape = (rows, num_v_blocks)
    if out_val.shape != scratch_shape or out_idx.shape != scratch_shape:
        raise ValueError(
            f"out_val {tuple(out_val.shape)} and out_idx {tuple(out_idx.shape)} "
            f"must have shape {scratch_shape}"
        )
    if blk.ndim != 2 or blk.shape[1] < 2 or blk.shape[0] * (blk.shape[1] - 1) != rows:
        raise ValueError(
            f"blk {tuple(blk.shape)} must be [N, B] with N * (B - 1) == {rows}"
        )
    # The kernels assume contiguous columns; materialize any view so its
    # logical values are read, and write a strided blk through a contiguous copy.
    base = base.contiguous()
    bias = bias.contiguous()
    out_val_dst = out_val if not out_val.is_contiguous() else None
    out_val = out_val.contiguous()
    out_idx_dst = out_idx if not out_idx.is_contiguous() else None
    out_idx = out_idx.contiguous()
    blk_dst = blk if not blk.is_contiguous() else None
    if blk_dst is not None:
        blk = blk_dst.contiguous()
    _xpress_add_argmax_partial_kernel[(num_v_blocks, rows)](
        base,
        bias,
        out_val,
        out_idx,
        v,
        base.stride(0),
        bias.stride(0),
        out_val.stride(0),
        out_idx.stride(0),
        BLOCK_V=block_v,
        num_warps=8,
    )
    _xpress_add_argmax_reduce_to_blk_kernel[(rows,)](
        out_val,
        out_idx,
        blk,
        num_v_blocks,
        blk.shape[1] - 1,
        out_val.stride(0),
        out_idx.stride(0),
        BLOCK_N=64,
        num_warps=1,
    )
    if out_val_dst is not None:
        out_val_dst.copy_(out_val)
    if out_idx_dst is not None:
        out_idx_dst.copy_(out_idx)
    if blk_dst is not None:
        blk_dst.copy_(blk)


@triton.jit
def _xpress_topc_argmax_to_blk_kernel(
    base_ptr,
    bias_ptr,
    cand_ptr,
    blk_ptr,
    C,
    B: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Argmax over a slot's C candidates, written straight back as a token id.

    Grid: (N * (B - 1),), one program per draft slot. The candidate axis fits in one
    block at the C values this path uses, so unlike the full-vocab epilogue there is
    no partial/reduce split; the gather from candidate index to vocab id happens in
    the same program, which removes a second kernel and its round trip.

    Args:
        base_ptr (tl.tensor): [rows, C] base logits gathered at the candidates (bf16).
        bias_ptr (tl.tensor): [rows, C] refiner bias on the same candidates.
        cand_ptr (tl.tensor): [rows, C] int64 vocab ids of the candidates.
        blk_ptr (tl.tensor): [N, B] int64 block tokens; slot j of row n is written
            at j + 1.
        C (int): candidates per slot.
        B: block size, to map a row back to its (block, slot).
        BLOCK_C: C rounded up to a power of two.

    """
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    a = tl.load(base_ptr + row * C + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(bias_ptr + row * C + offs, mask=mask, other=0.0).to(tl.float32)
    # Round the sum back to the input dtype before comparing, exactly as the
    # full-vocab epilogue does: the reference spelling adds two bf16 tensors, so
    # keeping fp32 precision here would break ties differently and change the draft.
    s = (a + b).to(base_ptr.dtype.element_ty).to(tl.float32)
    s = tl.where(mask, s, float("-inf"))
    best = tl.argmax(s, axis=0)
    tok = tl.load(cand_ptr + row * C + best)
    n = row // (B - 1)
    j = row % (B - 1)
    tl.store(blk_ptr + n * B + j + 1, tok)


def fused_topc_argmax_to_blk(
    base_c: torch.Tensor, bias_c: torch.Tensor, cand: torch.Tensor, blk: torch.Tensor
) -> None:
    """Run `_xpress_topc_argmax_to_blk_kernel`; see it for shapes."""
    N, Bm1, C = base_c.shape
    if bias_c.shape != base_c.shape:
        raise ValueError(
            f"bias_c {tuple(bias_c.shape)} must match base_c {tuple(base_c.shape)}"
        )
    if cand.shape != base_c.shape:
        raise ValueError(
            f"cand {tuple(cand.shape)} must match base_c {tuple(base_c.shape)}"
        )
    if blk.shape != (N, Bm1 + 1):
        raise ValueError(f"blk {tuple(blk.shape)} must have shape {(N, Bm1 + 1)}")
    base_c = base_c.contiguous()
    bias_c = bias_c.contiguous()
    cand = cand.contiguous()
    blk_dst = blk if not blk.is_contiguous() else None
    if blk_dst is not None:
        blk = blk_dst.contiguous()
    _xpress_topc_argmax_to_blk_kernel[(N * Bm1,)](
        base_c,
        bias_c,
        cand,
        blk,
        C,
        B=Bm1 + 1,
        BLOCK_C=triton.next_power_of_2(C),
        num_warps=4,
    )
    if blk_dst is not None:
        blk_dst.copy_(blk)
