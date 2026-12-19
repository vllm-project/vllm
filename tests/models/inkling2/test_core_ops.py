# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 core kernels against plain torch references of the same math."""

from collections.abc import Iterator
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

import vllm.models.inkling2.nvidia.ops.sconv as sconv_ops
from tests.models.inkling2.test_attention import shear_rel_logits
from vllm.models.inkling2 import (
    attention_prologue,
    attn_res,
    rms_norm,
    shift_rel_proj,
    short_conv,
)
from vllm.models.inkling2.amd import is_supported_rocm_arch
from vllm.models.inkling2.nvidia.ops.conv_mix import conv_mix
from vllm.platforms import current_platform

_cuda_sm12x = (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
)

_is_rocm = current_platform.is_rocm()

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or (_is_rocm and not is_supported_rocm_arch()),
    reason="needs CUDA, gfx942, gfx950 or RDNA4",
)

DEVICE = "cuda"
# The looped model's modules of this platform's implementation.
_LOOP_PACKAGE = "vllm.models.inkling2." + ("amd" if _is_rocm else "nvidia")


@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [4608, 128])
def test_rms_norm_rounds_once_to_bf16(in_dtype, width):
    x = torch.randn(37, width, device=DEVICE).to(in_dtype) * 3
    weight = torch.randn(width, device=DEVICE).bfloat16()
    ref = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    ref = ref * weight.float()
    out = rms_norm(x, weight, 1e-6, torch.bfloat16)
    torch.testing.assert_close(out, ref.bfloat16(), atol=0, rtol=1e-2)


@pytest.mark.parametrize("tokens", [0, 1, 8, 37, 8192])
@pytest.mark.parametrize("broadcast", [False, True])
def test_loop_norm_preserves_stacked_reference_and_graph(tokens, broadcast):
    """The fused upstream pair norm preserves direct-write normalization."""
    pair_rms_norm = import_module(f"{_LOOP_PACKAGE}.ops.loop").pair_rms_norm

    torch.manual_seed(42)
    streams, width = 3, 2304
    source = torch.randn(1 if broadcast else streams, tokens, width, device=DEVICE)
    dest = source.expand(streams, -1, -1)
    message = torch.randn(streams, tokens, width, device=DEVICE)
    weight = torch.ones(width, device=DEVICE)

    def reference():
        pair = torch.stack((dest, message), dim=2)
        return rms_norm(pair, weight, 1e-6, torch.bfloat16).flatten(2)

    out = pair_rms_norm(dest, message)
    torch.testing.assert_close(out, reference(), atol=0, rtol=0)
    if tokens:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = pair_rms_norm(dest, message)
        for _ in range(3):
            source.copy_(torch.randn_like(source))
            message.copy_(torch.randn_like(message))
            graph.replay()
            torch.testing.assert_close(out, reference(), atol=0, rtol=0)


@pytest.mark.skipif(not _is_rocm, reason="CUDA runs flashinfer's fused_add_rmsnorm")
@pytest.mark.parametrize("rows", [1, 37])
def test_fused_add_rms_norm_matches_add_then_norm(rows):
    """In place: `residual += x`, rounded once to bf16, and `x` = the RMSNorm
    of the fp32 sum."""
    from vllm.models.inkling2.amd.ops.norm import fused_add_rms_norm

    torch.manual_seed(0)
    width = 4608
    x = (torch.randn(rows, width, device=DEVICE) * 3).bfloat16()
    residual = (torch.randn(rows, width, device=DEVICE) * 3).bfloat16()
    weight = torch.randn(width, device=DEVICE).bfloat16()
    total = x.float() + residual.float()
    ref = total * torch.rsqrt(total.square().mean(-1, keepdim=True) + 1e-6)
    ref = (ref * weight.float()).bfloat16()
    fused_add_rms_norm(x, residual, weight, 1e-6)
    assert torch.equal(residual, total.bfloat16())
    torch.testing.assert_close(x, ref, atol=0, rtol=1e-2)


def _clip(x, threshold, eps=1e-6):
    norm = x.norm(dim=-1, keepdim=True)
    return x * (threshold / (norm + eps)).clamp(max=1.0)


def _prologue_qr(
    q,
    r,
    q_scale,
    r_scale,
    tau,
    rel_proj,
    kv_heads,
    seqs=None,
    is_local=False,
):
    """Run the attention prologue for q/r only: zero K/V, no KV-cache writes.

    Returns the sheared relative logits of requests `seqs` (`(q_len,
    kv_len)` each). By default the tokens form one request after 2048 cached
    ones, so that every distance is present, and the logits come unsheared.
    """
    tokens, heads, dim = q.shape
    extent = rel_proj.shape[1]
    out_q = q.new_empty(tokens, heads, dim)
    rel = q.new_empty(tokens + 128, heads, extent + 256)
    past = 2048
    q_lens = [tokens] if seqs is None else [q_len for q_len, _ in seqs]
    kv_lens = [tokens + past] if seqs is None else [kv_len for _, kv_len in seqs]
    cu_seqlens_q = torch.tensor(
        [0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32, device=DEVICE
    )
    seq_idx = torch.repeat_interleave(
        torch.arange(len(q_lens), device=DEVICE), torch.tensor(q_lens, device=DEVICE)
    ).int()
    kv = q.new_zeros(tokens, kv_heads * dim)
    kv_cache = q.new_zeros(1, 16, kv_heads, 2 * dim)
    cache, table = _conv_cache_and_table(kv_heads, 4, 1024, tokens // 4 + 1)
    idx = torch.arange(tokens, device=DEVICE)
    no_slot = torch.full_like(idx, -1)
    key_cache, value_cache = kv_cache.split(dim, dim=-1)
    attention_prologue(
        q,
        r,
        kv,
        kv,
        q_scale,
        r_scale,
        tau,
        shift_rel_proj(rel_proj, is_local),
        q.new_zeros(kv_heads * dim, 4),
        q.new_zeros(kv_heads * dim, 4),
        None,
        None,
        cache,
        idx,
        table[:1],
        seq_idx,
        no_slot,
        torch.zeros_like(idx).int(),
        key_cache,
        value_cache,
        no_slot,
        out_q,
        rel,
        cu_seqlens_q,
        torch.tensor(kv_lens, dtype=torch.int32, device=DEVICE),
        clip_threshold=22.6,
        rel_threshold=8.0,
        norm_eps=1e-6,
    )
    if seqs is not None:
        return out_q, rel
    tile_end = ((idx // 128 + 1) * 128).clamp(max=tokens)
    diag = past + idx - ((past + tile_end + 127) // 128 - 10) * 128
    cols = diag[:, None] - torch.arange(extent, device=DEVICE)
    rel = rel[:tokens].gather(2, cols[:, None].expand(-1, heads, -1))
    return out_q, rel


@pytest.mark.parametrize("heads,kv_heads", [(12, 2), (6, 1), (48, 8)])
@pytest.mark.parametrize("with_tau", [True, False])
def test_qr_clip_rel_rounds_before_tau(heads, kv_heads, with_tau):
    torch.manual_seed(0)
    tokens, dim, d_rel, extent = 33, 128, 16, 1024
    # q and r are strided column slices of the fused projection.
    proj = torch.randn(tokens, heads * (dim + d_rel) + 64, device=DEVICE) * 4
    proj = proj.bfloat16()
    q = proj[:, : heads * dim].view(tokens, heads, dim)
    r = proj[:, heads * dim : heads * (dim + d_rel)].view(tokens, heads, d_rel)
    q_scale = torch.rand(heads, dim, device=DEVICE).bfloat16() * 2
    r_scale = torch.rand(heads, d_rel, device=DEVICE).bfloat16() * 2
    rel_proj = torch.randn(d_rel, extent, device=DEVICE).bfloat16()
    tau = 1 + torch.rand(tokens, device=DEVICE) if with_tau else None

    def ref_clip(x, scale, threshold):
        y = _clip(x.float() * scale.float(), threshold).bfloat16()
        if tau is None:
            return y
        return (y.float() * tau[:, None, None]).bfloat16()

    ref_q = ref_clip(q, q_scale, 22.6)
    ref_r = ref_clip(r, r_scale, 8.0)
    ref_rel = torch.einsum("thd,de->the", ref_r, rel_proj)
    out_q, rel = _prologue_qr(q, r, q_scale, r_scale, tau, rel_proj, kv_heads)
    torch.testing.assert_close(out_q, ref_q, atol=0, rtol=1e-2)
    # A 1-ulp difference in a clipped r element shifts its 1024 logits by
    # about ulp(r) * |rel_proj|.
    torch.testing.assert_close(rel, ref_rel, atol=0.25, rtol=1e-2)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("is_local", [False, True])
def test_prologue_shears_rel_logits(is_local, split, monkeypatch):
    """The relative logits land in tml_fa4's sheared layout, padding
    included, for decode, verify, chunked and fresh prefill requests, also
    from the separate q/r launch of large batches (`split`)."""
    if split and _is_rocm:
        pytest.skip("ROCm's prologue runs q/r in the K/V conv launch")
    if split:
        monkeypatch.setattr(sconv_ops, "_PROLOGUE_SPLIT_MIN_TOKENS", 0)
    torch.manual_seed(0)
    heads, kv_heads, dim, d_rel, extent = 12, 2, 128, 16, 1024
    seqs = [(1, 3000), (8, 1500), (300, 300), (200, 1700), (130, 1029)]
    tokens = sum(q_len for q_len, _ in seqs)
    q = torch.randn(tokens, heads, dim, device=DEVICE).bfloat16()
    r = (torch.randn(tokens, heads, d_rel, device=DEVICE) * 4).bfloat16()
    q_scale = q.new_ones(heads, dim)
    r_scale = q.new_ones(heads, d_rel)
    rel_proj = torch.randn(d_rel, extent, device=DEVICE).bfloat16()
    args = (q, r, q_scale, r_scale, None, rel_proj, kv_heads)
    _, rel = _prologue_qr(*args, seqs=seqs, is_local=is_local)
    _, compact = _prologue_qr(*args)
    ref = shear_rel_logits(compact, seqs, 128, is_local)
    torch.testing.assert_close(rel[:tokens], ref[:tokens], atol=0, rtol=0)


@pytest.mark.parametrize("num_stack,num_q,with_addend", [(1, 1, False), (5, 3, True)])
@pytest.mark.parametrize("normalize", [True, False])
# Small batches keep rows in registers; large ones loop over D chunks.
@pytest.mark.parametrize("tokens", [29, 300])
def test_attn_res_matches_softmax_mix_then_norm(
    num_stack, num_q, with_addend, normalize, tokens
):
    dim = 4608
    stack = torch.randn(num_stack, tokens, dim, device=DEVICE).bfloat16()
    last = torch.randn(tokens, dim, device=DEVICE).bfloat16()
    addend = torch.randn(tokens, dim, device=DEVICE).bfloat16() if with_addend else None
    queries = torch.randn(num_q, dim, device=DEVICE) * dim**-0.5
    weight = torch.randn(num_q, dim, device=DEVICE).bfloat16()

    values = torch.cat([stack, last[None]]).float()
    if addend is not None:
        values[-1] += addend.float()
    inv_rms = torch.rsqrt(values.square().mean(-1) + 1e-6)
    probs = torch.einsum("ntd,qd,nt->qtn", values, queries, inv_rms).softmax(-1)
    if normalize:
        values = values * inv_rms[..., None]
    mix = torch.einsum("qtn,ntd->qtd", probs, values)
    ref = mix * torch.rsqrt(mix.square().mean(-1, keepdim=True) + 1e-6)
    ref = (ref * weight.float()[:, None]).bfloat16()

    out = attn_res(stack, last, addend, queries, weight, 1e-6, normalize)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-2)


@pytest.mark.parametrize("num_stack,with_addend", [(1, False), (3, True)])
# Small batches keep rows in registers; large ones loop over D chunks.
@pytest.mark.parametrize("tokens", [29, 300])
def test_attn_res_without_norm_returns_fp32_mix(num_stack, with_addend, tokens):
    """Without a norm weight, `attn_res` returns the fp32 softmax mix (the
    loop's sublayer inputs before their controllers, and its message reads:
    a mix of two blocks)."""
    dim = 2304
    stack = torch.randn(num_stack, tokens, dim, device=DEVICE).bfloat16()
    last = torch.randn(tokens, dim, device=DEVICE).bfloat16()
    addend = torch.randn(tokens, dim, device=DEVICE).bfloat16() if with_addend else None
    queries = torch.randn(4, dim, device=DEVICE) * dim**-0.5

    values = torch.cat([stack, last[None]]).float()
    if addend is not None:
        values[-1] += addend.float()
    inv_rms = torch.rsqrt(values.square().mean(-1) + 1e-6)
    probs = torch.einsum("ntd,qd,nt->qtn", values, queries, inv_rms).softmax(-1)
    ref = torch.einsum("qtn,ntd->qtd", probs, values * inv_rms[..., None])

    out = attn_res(stack, last, addend, queries, None, 0.0, True)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("tokens", [1, 300])
def test_loop_blend_matches_per_stream_controllers(tokens):
    """The stream-batched controllers (shared `dest` and norm weight, as a
    local layer's q/k/v) equal each stream's reference controller followed by
    its RMSNorm."""
    loop = import_module(f"{_LOOP_PACKAGE}.loop")
    Inkling2LoopDecoderLayer = loop.Inkling2LoopDecoderLayer
    Inkling2MessageController = loop.Inkling2MessageController

    dim, rank, streams = 2304, 64, 3
    down = torch.randn(streams, rank, 2 * dim, device=DEVICE) * 0.02
    gain_forget = torch.randn(streams, 2 * dim, rank, device=DEVICE) * 0.1
    layer: Any = SimpleNamespace(
        controller_down=down.bfloat16(), controller_gain_forget=gain_forget.bfloat16()
    )
    dest = torch.randn(1, tokens, dim, device=DEVICE).expand(streams, -1, -1)
    message = torch.randn(streams, tokens, dim, device=DEVICE)
    norm_weight = torch.randn(1, dim, device=DEVICE).bfloat16().expand(streams, -1)

    out = Inkling2LoopDecoderLayer.blend(
        layer, slice(0, streams), dest, message, norm_weight, 1e-6
    )
    assert out.dtype == torch.bfloat16 and out.shape == (streams, tokens, dim)
    for s in range(streams):
        controller = Inkling2MessageController(
            layer.controller_down[s],
            layer.controller_gain_forget[s, :dim],
            layer.controller_gain_forget[s, dim:],
        )
        ref = rms_norm(controller(dest[s], message[s]), norm_weight[s], 1e-6)
        torch.testing.assert_close(out[s].float(), ref.float(), atol=2e-2, rtol=2e-2)


def _dense_conv(x, weight, dyn):
    """Torch reference over whole sequences; x: (L, C)."""
    width = weight.shape[0] if dyn is not None else weight.shape[1]
    padded = torch.cat([x.new_zeros(width - 1, x.shape[1]), x]).float()
    acc = torch.zeros_like(x, dtype=torch.float32)
    # Sum the taps in the kernel's order; the bf16 products are exact in fp32,
    # so static-weight outputs match bit for bit.
    for lag in range(width) if dyn is not None else reversed(range(width)):
        value = padded[width - 1 - lag : width - 1 - lag + x.shape[0]]
        if dyn is None:
            w = weight[:, width - 1 - lag].float()
        else:
            head_dim = x.shape[1] // dyn.shape[1]
            w = weight[lag].float() + dyn[:, :, lag].float().repeat_interleave(
                head_dim, dim=1
            )
        acc += value * w
    scale = (width * (2 if dyn is not None else 1) + 1) ** -0.5
    return ((acc + x.float()) * scale).to(x.dtype)


_ConvMeta = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _chunked_steps(
    lengths_steps, block_table, block, pad=0
) -> Iterator[tuple[Any, Any, Any, _ConvMeta]]:
    """Yield per-step conv metadata for chunked prefill + decode, with `pad`
    trailing padding rows (position 0, request 0, no slot, start 0)."""
    done = [0] * len(lengths_steps[0])
    for step in lengths_steps:
        reqs = [i for i in range(len(step)) if step[i]]
        rows = [torch.arange(done[i], done[i] + step[i], device=DEVICE) for i in reqs]
        starts = torch.tensor([0, *[step[i] for i in reqs]]).cumsum(0)
        seq_idx = torch.repeat_interleave(
            torch.arange(len(reqs)), torch.tensor([step[i] for i in reqs])
        )
        slots = torch.cat(
            [
                block_table[i][r // block].long() * block + r % block
                for i, r in zip(reqs, rows)
            ]
        )
        zeros = torch.zeros(pad, dtype=torch.long, device=DEVICE)
        meta = (
            torch.cat([*rows, zeros]),
            block_table[reqs],
            torch.cat([seq_idx.to(DEVICE), zeros]).int(),
            torch.cat([slots, zeros - 1]),
            torch.cat([starts[seq_idx].to(DEVICE), zeros]).int(),
        )
        yield reqs, rows, starts, meta
        for i in reqs:
            done[i] += step[i]


STEPS = [[3, 7, 2, 9], [2, 6, 0, 0], [1, 1, 1, 1]]
# Steps of over 256 tokens take the prefill tiling.
LONG_STEPS = [[3, 150, 2, 140], [200, 6, 90, 0], [1, 1, 1, 1]]
# A long step ending in a request that continues earlier context, so with
# padding its last prefill tile ends in padding rows.
PADDED_STEPS = [[120, 100, 3, 2], [120, 0, 138, 1]]


def _conv_cache_and_table(heads, block, row, blocks_per_req=8):
    num_blocks = 4 * blocks_per_req
    cache = torch.zeros(2 * num_blocks, heads, block, row, device=DEVICE).bfloat16()
    perm = torch.randperm(2 * num_blocks - 1, device=DEVICE)[:num_blocks] + 1
    return cache, perm.view(4, blocks_per_req).int()


@pytest.mark.parametrize("fused_residual", [False, True])
@pytest.mark.parametrize("steps", [STEPS, LONG_STEPS, PADDED_STEPS])
def test_short_conv_chunked_matches_full_sequence(fused_residual, steps):
    """Chunked prefill + decode through the paged conv state, with trailing
    padding rows, equals one pass; the residual update `(res + addend) + y` is
    fused in fp32."""
    pad = 3
    width, block, heads, stream_width, offset, row = 4, 4, 2, 128, 128, 1024
    channels = heads * stream_width
    totals = [sum(s[i] for s in steps) for i in range(4)]
    xs = [torch.randn(n, channels, device=DEVICE).bfloat16() for n in totals]
    adds = [torch.randn(n, channels, device=DEVICE).bfloat16() for n in totals]
    ress = [torch.randn(n, channels, device=DEVICE).bfloat16() for n in totals]
    weight = torch.randn(channels, width, device=DEVICE).bfloat16()
    cache, block_table = _conv_cache_and_table(heads, block, row, 64)

    outs: list[list[torch.Tensor]] = [[] for _ in totals]
    for reqs, rows, starts, meta in _chunked_steps(steps, block_table, block, pad):
        x, res, add = (
            F.pad(torch.cat([t[i][r] for i, r in zip(reqs, rows)]), (0, 0, 0, pad))
            for t in (xs, ress, adds)
        )
        kwargs = dict(addend=add, residual=res, out=res) if fused_residual else {}
        out = short_conv(x, weight, cache, *meta, offset, stream_width, **kwargs)
        for j, i in enumerate(reqs):
            outs[i].append(out[starts[j] : starts[j + 1]])
    for i in range(4):
        ref = _dense_conv(xs[i], weight, None)
        if fused_residual:
            ref = (ress[i].float() + adds[i].float() + ref.float()).bfloat16()
        torch.testing.assert_close(torch.cat(outs[i]), ref, atol=0, rtol=1e-2)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Sparse conv history is CUDA-only"
)
def test_short_conv_and_conv_mix_skip_null_block_writes():
    """Interior block-0 slots still compute convolution and never write cache[0],
    while subsequent chunks read the retained step tails."""
    pad, width, block, heads, dim, offset = 3, 4, 4, 2, 2304, 256
    stream_width = dim // heads
    row = offset + stream_width
    totals = [sum(s[i] for s in LONG_STEPS) for i in range(4)]
    xs = [torch.randn(n, dim, device=DEVICE).bfloat16() for n in totals]
    weight = torch.randn(dim, width, device=DEVICE).bfloat16()
    queries = torch.randn(1, dim, device=DEVICE) * dim**-0.5
    cache, block_table = _conv_cache_and_table(heads, block, row, 64)
    # Keep only blocks holding the W - 1 taps before each step end; map the rest
    # to null block 0.
    backed_per_req: list[set[int]] = [set() for _ in range(4)]
    done = [0] * 4
    for step in LONG_STEPS:
        for i, n in enumerate(step):
            done[i] += n
            for lag in range(1, width):
                if done[i] >= lag:
                    backed_per_req[i].add((done[i] - lag) // block)
    for i, backed in enumerate(backed_per_req):
        for blk_idx in range(block_table.shape[1]):
            if blk_idx not in backed:
                block_table[i, blk_idx] = 0
    cache[0].fill_(3.25)
    sentinel = cache[0].clone()
    ref_cache = cache.clone()

    outs: list[list[torch.Tensor]] = [[] for _ in totals]
    for reqs, rows, starts, meta in _chunked_steps(LONG_STEPS, block_table, block, pad):
        x = F.pad(torch.cat([xs[i][r] for i, r in zip(reqs, rows)]), (0, 0, 0, pad))
        ref_conv = short_conv(x, weight, ref_cache, *meta, offset, stream_width)
        assert torch.equal(ref_cache[0], sentinel)
        conv = torch.empty_like(x)
        stack = torch.randn(1, x.shape[0], dim, device=DEVICE).bfloat16()
        conv_mix(
            x,
            weight,
            cache,
            *meta,
            offset,
            stream_width,
            conv,
            None,
            None,
            stack,
            None,
            queries,
            None,
            0.0,
        )
        assert torch.equal(cache[0], sentinel)
        torch.testing.assert_close(conv, ref_conv, atol=0, rtol=0)
        torch.testing.assert_close(cache, ref_cache, atol=0, rtol=0)
        for j, i in enumerate(reqs):
            outs[i].append(ref_conv[starts[j] : starts[j + 1]])
    for i in range(4):
        ref = _dense_conv(xs[i], weight, None)
        torch.testing.assert_close(torch.cat(outs[i]), ref, atol=0, rtol=1e-2)


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="conv_mix is a CUDA op (ROCm runs short_conv, then attn_res)",
)
@pytest.mark.parametrize(
    "num_stack,num_q,with_last,with_residual",
    [
        (1, 1, True, False),
        (2, 1, False, False),
        (3, 1, False, True),
        (8, 3, False, True),
    ],
)
@pytest.mark.parametrize("dim", [4608, 2304])
@pytest.mark.parametrize("with_norm", [True, False])
def test_conv_mix_matches_conv_then_attn_res(
    num_stack, num_q, with_last, with_residual, dim, with_norm
):
    """The fused prefill conv + mix kernel equals short_conv then attn_res over
    chunked steps (bitwise conv and cache; the mix up to its fp32 summation
    order), with the RMSNorm or returning the fp32 mixes."""
    block, heads, offset = 4, 2, 256
    stream_width = dim // heads
    row = offset + stream_width
    weight = torch.randn(dim, 4, device=DEVICE).bfloat16()
    queries = torch.randn(num_q, dim, device=DEVICE) * dim**-0.5
    norm_w = torch.randn(num_q, dim, device=DEVICE).bfloat16() if with_norm else None
    eps = 1e-6 if with_norm else 0.0
    cache, block_table = _conv_cache_and_table(heads, block, row, 64)
    ref_cache = cache.clone()
    for _, _, _, meta in _chunked_steps(LONG_STEPS, block_table, block):
        tokens = meta[0].shape[0]
        x = torch.randn(tokens, dim, device=DEVICE).bfloat16()
        stack = torch.randn(num_stack, tokens, dim, device=DEVICE).bfloat16()
        last = torch.randn(tokens, dim, device=DEVICE).bfloat16()
        addend = torch.randn(tokens, dim, device=DEVICE).bfloat16()
        residual = torch.randn(tokens, dim, device=DEVICE).bfloat16()
        ref_conv = residual.clone() if with_residual else None
        ref_conv = short_conv(
            x,
            weight,
            ref_cache,
            *meta,
            offset,
            stream_width,
            addend if with_residual else None,
            ref_conv,
            ref_conv,
        )
        if with_last:
            ref = attn_res(stack, last, ref_conv, queries, norm_w, eps, True)
        else:
            ref = attn_res(stack, ref_conv, None, queries, norm_w, eps, True)
        conv = residual.clone() if with_residual else torch.empty_like(x)
        out = conv_mix(
            x,
            weight,
            cache,
            *meta,
            offset,
            stream_width,
            conv,
            conv if with_residual else None,
            addend if with_residual else None,
            stack,
            last if with_last else None,
            queries,
            norm_w,
            eps,
        )
        torch.testing.assert_close(conv, ref_conv, atol=0, rtol=0)
        torch.testing.assert_close(cache, ref_cache, atol=0, rtol=0)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
def test_attention_prologue_writes_clipped_k_and_normed_v(dynamic, split, monkeypatch):
    """K/V convs over chunked steps, then K L2 clipping and V RMSNorm, land in
    the paged KV cache at each token's slot; padded tokens (slot -1, as in
    CUDA graph padding) write nothing. `split`: the K/V conv launch of large
    batches (q/r in their own launch)."""
    if split and _is_rocm:
        pytest.skip("ROCm's prologue runs q/r in the K/V conv launch")
    if split:
        monkeypatch.setattr(sconv_ops, "_PROLOGUE_SPLIT_MIN_TOKENS", 0)
    width, block, heads, dim, kv_block = 4, 4, 2, 128, 16
    channels = heads * dim
    totals = [sum(s[i] for s in STEPS) for i in range(4)]
    ks, vs = (
        [torch.randn(n, channels, device=DEVICE).bfloat16() * 3 for n in totals]
        for _ in range(2)
    )
    dks, dvs = (
        [torch.randn(n, heads * width, device=DEVICE).bfloat16() for n in totals]
        for _ in range(2)
    )
    shape = (width, channels) if dynamic else (channels, width)
    wk, wv = (torch.randn(shape, device=DEVICE).bfloat16() for _ in range(2))
    cache, block_table = _conv_cache_and_table(heads, block, 1024)
    kv = torch.zeros(32, heads, kv_block, 2 * dim, device=DEVICE).bfloat16()
    key_cache, value_cache = kv.transpose(1, 2).split(dim, dim=-1)
    perm = torch.randperm(32 * kv_block, device=DEVICE)[: sum(totals)]
    kv_slots = list(perm.split(totals))

    for reqs, rows, starts, meta in _chunked_steps(STEPS, block_table, block):

        def cat(ts, reqs=reqs, rows=rows, pad=None):
            x = torch.cat([ts[i][r] for i, r in zip(reqs, rows)])
            pad = torch.full_like(x[:2], -1) if pad is None else pad(x[:2])
            return torch.cat([x, pad])

        positions, table, seq_idx, slots, qstart = meta
        num_tokens = positions.shape[0] + 2
        q = torch.zeros(num_tokens, 6, dim, device=DEVICE).bfloat16()
        r = q.new_zeros(num_tokens, 6, 16)
        attention_prologue(
            q,
            r,
            cat(ks, pad=torch.randn_like),
            cat(vs, pad=torch.randn_like),
            q.new_ones(6, dim),
            q.new_ones(6, 16),
            None,
            shift_rel_proj(q.new_zeros(16, 1024), True),
            wk,
            wv,
            cat(dks, pad=torch.randn_like) if dynamic else None,
            cat(dvs, pad=torch.randn_like) if dynamic else None,
            cache,
            torch.cat([positions, positions[:2]]),
            table,
            torch.cat([seq_idx, seq_idx[:2]]),
            torch.cat([slots, torch.full_like(slots[:2], -1)]),
            torch.cat([qstart, qstart[:2]]),
            key_cache,
            value_cache,
            cat(kv_slots),
            torch.empty_like(q),
            q.new_empty(num_tokens + 128, 6, 1024 + 256),
            starts.int().to(DEVICE),
            starts.diff().int().to(DEVICE) + 4096,
            clip_threshold=22.6,
            rel_threshold=8.0,
            norm_eps=1e-6,
        )
    for i in range(4):
        dyn = (
            (dks[i].view(-1, heads, width), dvs[i].view(-1, heads, width))
            if dynamic
            else (None, None)
        )
        k = _dense_conv(ks[i], wk, dyn[0]).float().view(-1, heads, dim)
        v = _dense_conv(vs[i], wv, dyn[1]).float().view(-1, heads, dim)
        ref_k = _clip(k, 22.6).bfloat16()
        ref_v = (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
        slot = kv_slots[i]
        got_k = key_cache[slot // kv_block, slot % kv_block]
        got_v = value_cache[slot // kv_block, slot % kv_block]
        torch.testing.assert_close(got_k, ref_k, atol=0, rtol=1e-2)
        torch.testing.assert_close(got_v, ref_v, atol=0, rtol=1e-2)
    num_tokens = sum(totals)
    assert (kv != 0).any(-1).sum() == num_tokens * heads
    assert (cache[..., : 2 * dim] != 0).any(-1).sum() == num_tokens * heads


@pytest.mark.skipif(_is_rocm, reason="ROCm stores BF16 KV only")
@pytest.mark.parametrize("cache_dtype", [torch.float16, torch.float8_e4m3fn])
def test_attention_prologue_stores_low_precision_kv_without_touching_padding(
    cache_dtype,
):
    """Known convolutions store normalized K/V and preserve empty slots."""
    heads, dim, tokens = 2, 128, 3
    q = torch.zeros(tokens, 6, dim, device=DEVICE).bfloat16()
    kv_input = torch.full((tokens, heads * dim), 2.0, device=DEVICE).bfloat16()
    weights = torch.zeros(heads * dim, 4, device=DEVICE).bfloat16()
    weights[:, -1] = 1
    conv, table = _conv_cache_and_table(heads, 4, 1024)
    kv = torch.full((1, 16, heads, 2 * dim), -3.0, device=DEVICE).to(cache_dtype)
    keys, values = kv.split(dim, dim=-1)
    indices = torch.arange(tokens, device=DEVICE)
    slots = torch.tensor([2, 7, -1], device=DEVICE)
    attention_prologue(
        q,
        q.new_zeros(tokens, 6, 16),
        kv_input,
        kv_input,
        q.new_ones(6, dim),
        q.new_ones(6, 16),
        None,
        shift_rel_proj(q.new_zeros(16, 1024), True),
        weights,
        weights,
        None,
        None,
        conv,
        indices,
        table[:1],
        torch.zeros_like(indices).int(),
        indices,
        torch.zeros_like(indices).int(),
        keys,
        values,
        slots,
        torch.empty_like(q),
        q.new_empty(tokens + 128, 6, 1280),
        torch.tensor([0, tokens], device=DEVICE, dtype=torch.int32),
        torch.tensor([tokens], device=DEVICE, dtype=torch.int32),
        clip_threshold=32.0,
        rel_threshold=8.0,
        norm_eps=1e-6,
    )
    expected = torch.full_like(kv.float(), -3.0)
    # The static four-tap convolution includes the residual and scales by sqrt(5).
    expected[:, [2, 7], :, :dim] = (
        torch.tensor(4 / 5**0.5).bfloat16().to(cache_dtype).float()
    )
    expected[:, [2, 7], :, dim:] = 1.0
    torch.testing.assert_close(kv.float(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("tokens", [1, 4, 8, 16] if _cuda_sm12x else [])
@pytest.mark.parametrize("shape", [(131, 130), (6552, 2304)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_sm12x_ll_gemm_projection_and_graph(tokens, shape, dtype):
    """Handle tail tiles, row strides, output storage, bias and graph replay."""
    from vllm.models.inkling2.nvidia.ops.ll_gemm_sm120 import sm12x_bf16_ll_gemm

    torch.manual_seed(0)
    n, k = shape
    x = torch.randn(tokens, k + 8, device=DEVICE).bfloat16()[:, :k]
    weight = torch.randn(n, k + 8, device=DEVICE).bfloat16()[:, :k]
    bias = torch.randn(n, device=DEVICE).bfloat16()
    storage = torch.full((tokens, n + 8), float("nan"), device=DEVICE, dtype=dtype)
    out = storage[:, :n]

    def run():
        return sm12x_bf16_ll_gemm(x, weight, bias, out=out)

    def check():
        if k == 2304:
            # Match the existing tensor-core accumulation, including its
            # rounding. Four rows select that path for the one-row reference.
            inputs = x.repeat(4, 1) if tokens == 1 else x
            reference = torch.mm(inputs, weight.t(), out_dtype=torch.float32)
            reference = (reference[:tokens] + bias.float()).to(dtype)
            torch.testing.assert_close(out, reference, atol=0, rtol=0)
        else:
            reference = x.double() @ weight.double().T + bias.double()
            rounding = (reference.to(dtype).double() - reference).abs()
            assert ((out.double() - reference).abs() <= 2e-4 + rounding).all()
        assert torch.isnan(storage[:, n:]).all()

    assert run().data_ptr() == out.data_ptr()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(3):
        x.copy_(torch.randn_like(x))
        expected = run().clone()
        graph.replay()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        check()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA's linear")
def test_sm12x_linear_large_batch_fallback():
    """Rows beyond the GEMV tile must retain the complete cuBLAS output."""
    from vllm.models.inkling2.nvidia.ops.linear import linear

    torch.manual_seed(0)
    x = torch.randn(33, 256, device=DEVICE).bfloat16()
    weight = torch.randn(129, 256, device=DEVICE).bfloat16()
    expected = torch.nn.functional.linear(x, weight)
    torch.testing.assert_close(linear(x, weight), expected, atol=0, rtol=0)


def test_importing_inkling2_preserves_global_lora_dispatch():
    """Import order must not replace LoRA discovery functions or wrappers."""
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import vllm.lora.utils as utils
import vllm.lora.model_manager as manager

before = (
    utils._all_lora_classes,
    utils.get_supported_lora_modules,
    utils.is_supported_lora_module,
    manager.get_supported_lora_modules,
    manager.is_supported_lora_module,
)
import vllm.models.inkling2.nvidia.model
after = (
    utils._all_lora_classes,
    utils.get_supported_lora_modules,
    utils.is_supported_lora_module,
    manager.get_supported_lora_modules,
    manager.is_supported_lora_module,
)
assert all(old is new for old, new in zip(before, after))
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("shared_input", [False, True])
@pytest.mark.parametrize("tokens", [1, 7, 33])
def test_inkling2_projection_lora_matches_slice_reference(
    dist_init, shared_input, tokens
):
    """Preserve Q/K/V input selection, padding and mixed adapter slots."""
    from vllm.config.lora import LoRAConfig
    from vllm.lora.layers import (
        Inkling2QKVRWithLoRA,
        LoRAMapping,
    )
    from vllm.lora.punica_wrapper import get_punica_wrapper
    from vllm.lora.utils import from_layer
    from vllm.models.inkling2.nvidia.attention import Inkling2QKVR
    from vllm.models.inkling2.nvidia.model import Inkling2ForConditionalGeneration

    packed = Inkling2ForConditionalGeneration.packed_modules_mapping["qkvr"]

    torch.manual_seed(73)
    config = LoRAConfig(max_loras=2, max_lora_rank=8, lora_dtype=torch.bfloat16)
    sizes = [128, 16, 128, 1, 128, 128, 7]
    with torch.device("cuda"), torch.inference_mode():

        def values(*shape):
            return (torch.randint(-2, 3, shape) / 16).bfloat16()

        base = Inkling2QKVR(
            128,
            sizes[:6],
            padding_size=sizes[6],
            bias=False,
            params_dtype=torch.bfloat16,
        )
        base.weight.copy_(values(*base.weight.shape))
        sharded_config = LoRAConfig(max_lora_rank=8, fully_sharded_loras=True)
        assert from_layer(base, 2, sharded_config, packed) is base
        layer = from_layer(base, 2, config, packed)
        assert isinstance(layer, Inkling2QKVRWithLoRA)
        punica = get_punica_wrapper(tokens, tokens, "cuda", lora_config=config)
        layer.set_mapping(punica)
        ids = [(i + 1) % 3 for i in range(tokens)]
        mapping = LoRAMapping(ids, ids, is_prefill=True)
        punica.update_metadata(mapping, [1, 2], 3, 128)
        adapters = []
        for slot in range(2):
            a = [values(8, 128) for _ in sizes[:6]]
            b = [values(size, 8) for size in sizes[:6]]
            if slot == 1:
                # K alone must stay in slice 4 despite the trailing padding.
                a = [None, None, None, None, a[4], None]
                b = [None, None, None, None, b[4], None]
            layer.set_lora(slot, a, b)
            adapters.append((a, b))
        xq = values(tokens, 128)
        xk, xv = (
            (xq, xq) if shared_input else (values(tokens, 128), values(tokens, 128))
        )

        def reference():
            outputs = []
            start = 0
            for i, (size, x) in enumerate(zip(sizes[:6], [xq] * 4 + [xk, xv])):
                y = torch.nn.functional.linear(x, base.weight[start : start + size])
                for row, adapter_id in enumerate(ids):
                    if adapter_id:
                        a, b = adapters[adapter_id - 1]
                        if a[i] is None:
                            continue
                        delta = x[row].float() @ a[i].float().T @ b[i].float().T
                        y[row] += delta.bfloat16()
                outputs.append(y)
                start += size
            return outputs

        actual = layer(input_=xq, x_k=xk, x_v=xv)
        for got, expected in zip(actual, reference()):
            torch.testing.assert_close(got, expected, atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = layer(xq, xk, xv)
        xq.copy_(values(tokens, 128))
        graph.replay()
        expected = reference()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

        # Switch from separate GEMMs to packed BMM on SM12x with the same weights.
        if tokens == 33 and not shared_input:
            short = LoRAMapping(ids[:7], ids[:7], is_prefill=True)
            punica.update_metadata(short, [1, 2], 3, 128)
            actual = layer(xq[:7], xk[:7], xv[:7])
            torch.testing.assert_close(
                actual, [y[:7] for y in expected], atol=0, rtol=0
            )
            punica.update_metadata(mapping, [1, 2], 3, 128)

        layer.reset_lora(0)
        layer.reset_lora(1)
        actual = layer(xq, xk, xv)
        for got, expected in zip(actual, base(input_=xq, x_k=xk, x_v=xv)):
            torch.testing.assert_close(got, expected, atol=0, rtol=0)


def test_inkling2_wo_ud_lora_writes_output_buffer(dist_init):
    from vllm.config.lora import LoRAConfig
    from vllm.lora.layers import LoRAMapping
    from vllm.lora.punica_wrapper import get_punica_wrapper
    from vllm.lora.utils import from_layer
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.models.inkling2.nvidia.attention import _project_output

    dtype = torch.bfloat16
    config = LoRAConfig(max_lora_rank=8, lora_dtype=dtype)
    with torch.device("cuda"), torch.inference_mode():
        base = RowParallelLinear(
            128, 128, bias=False, reduce_results=False, params_dtype=dtype
        )
        base.weight.fill_(1 / 128)
        layer = from_layer(base, 1, config, [])
        punica = get_punica_wrapper(33, 2, "cuda", lora_config=config)
        layer.set_mapping(punica)
        mapping = LoRAMapping([1] + [0] * 32, [1, 0], is_prefill=True)
        punica.update_metadata(mapping, [1], 2, 128)
        a = torch.full((8, 128), 1 / 128, dtype=dtype)
        b = torch.ones(128, 8, dtype=dtype)
        layer.set_lora(0, a, b)
        x = torch.ones(33, 128, dtype=dtype)
        out = torch.empty_like(x)
        _project_output(layer, x, out)
        expected = F.linear(x, base.weight)
        expected[:1] += F.linear(F.linear(x[:1], a), b)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="the software E4M3 encoder is CUDA's"
)
def test_fp32_to_e4m3_sw_matches_pytorch():
    from vllm.models.inkling2.nvidia.ops.sconv import _fp32_to_e4m3_sw
    from vllm.triton_utils import tl, triton

    @triton.jit
    def encode(src, dst, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        tl.store(
            dst + offs, _fp32_to_e4m3_sw(tl.load(src + offs, mask=mask)), mask=mask
        )

    codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    codes = codes[~codes.isnan()]
    mids = (codes[:-1] + codes[1:]) / 2  # ties round to even
    gen = torch.Generator().manual_seed(0)
    scale = torch.empty(4096).uniform_(-12, 9, generator=gen).exp2()
    x = torch.cat([codes, mids, torch.randn(4096, generator=gen) * scale])
    x = torch.cat([x, x.nextafter(x + 1), x.nextafter(x - 1)]).to(DEVICE)
    out = torch.empty(x.numel(), device=DEVICE, dtype=torch.uint8)
    encode[(triton.cdiv(x.numel(), 1024),)](x, out, x.numel(), BLOCK=1024)
    # Saturating, unlike torch's out-of-range -> NaN.
    expected = x.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(out, expected)
