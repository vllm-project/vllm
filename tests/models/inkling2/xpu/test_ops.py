# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 XPU core kernels (`vllm/models/inkling2/xpu/ops/`) against plain
torch references of the same math, at Inkling 2 shapes (hidden 2304 / 4608,
1024-wide relative extent)."""

import pytest
import torch

from tests.models.inkling2.test_core_ops import LONG_STEPS
from tests.models.inkling2.xpu.utils import (
    DEVICE,
    chunked_steps,
    conv_cache_and_table,
    pad_rows,
    requires_first_config,
)
from vllm.models.inkling2.xpu import conv_state
from vllm.models.inkling2.xpu.ops import linear as linear_ops
from vllm.models.inkling2.xpu.ops import sconv as sconv_ops
from vllm.models.inkling2.xpu.ops.platform import use_kernel_td
from vllm.models.inkling2.xpu.ops.sconv import (
    attention_prologue,
    shift_rel_proj,
    short_conv,
)
from vllm.triton_utils import tensor_descriptor_compatible, triton
from vllm.triton_utils.allocation import set_triton_allocator


def _ordered_groups(x, w):
    return [
        x[:, g : g + 1024].float() @ w[:, g : g + 1024].float().T
        for g in range(0, x.shape[1], 1024)
    ]


@pytest.mark.parametrize(
    "tokens,n,k",
    [(1, 128, 2304), (37, 384, 4608), (300, 32, 4608), (2048, 128, 2304)],
)
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_k_group_partials_match_ordered_groups(tokens, n, k, out_dtype):
    """`k_group_partials` keeps fp32 1024-wide K-group partials (or their
    in-order sum), as the routers' reference `linear`."""
    torch.manual_seed(0)
    x = torch.randn(tokens, k, device=DEVICE).bfloat16()
    w = torch.randn(n, k, device=DEVICE).bfloat16()
    groups = _ordered_groups(x, w)
    out = linear_ops.k_group_partials(x, w, out_dtype)
    if out.shape[0] == len(groups):
        expected = torch.stack(groups)
    else:
        total = groups[0]
        for partial in groups[1:]:
            total = total + partial
        expected = total[None].to(out_dtype)
    torch.testing.assert_close(out.float(), expected.float(), atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize(
    "tokens,n,k",
    # Router / dynamic taps (split K groups) and an unsplit in-order sum.
    [(8, 32, 4608), (40, 384, 4608), (300, 128, 2304), (4096, 128, 2304)],
)
def test_k_group_tiles_and_paths_are_bitwise_identical(tokens, n, k):
    """Every autotuned K-group tile, with and without tensor descriptors,
    gives the bits of the fixed pointer launch, so neither the tuned pick
    (per process, per TP rank) nor the load path can change a router's
    top-k."""
    torch.manual_seed(0)
    x = torch.randn(tokens, k, device=DEVICE).bfloat16()
    w = torch.randn(n, k, device=DEVICE).bfloat16()
    groups = triton.cdiv(k, 1024)
    split = groups > 1 and tokens < 4096
    set_triton_allocator(x.device)
    results = []
    for use_td in (False, True):
        for bm, bn, warps, stages in linear_ops._TUNED_TILES:
            out = torch.empty(groups if split else 1, tokens, n, device=DEVICE)
            if use_td:
                assert tensor_descriptor_compatible(x, w, out[0])
            grid = (triton.cdiv(n, bn), triton.cdiv(tokens, bm), out.shape[0])
            linear_ops._k_group_kernel[grid](
                x,
                w,
                out,
                tokens,
                n,
                k,
                bm,
                bn,
                split,
                USE_TD=use_td,
                num_warps=warps,
                num_stages=stages,
                enable_fp_fusion=False,
            )
            results.append(((use_td, bm, bn, warps, stages), out))
    first = results[0][1]
    for tile, out in results[1:]:
        assert torch.equal(out.view(torch.int32), first.view(torch.int32)), tile


@pytest.mark.parametrize("tokens,hidden", [(1, 4608), (33, 1152), (4000, 4608)])
def test_linear_k_groups_fp32(tokens, hidden):
    """The split-K partials summed by `_k_group_sum_kernel` (few tokens) and
    the in-program group sum both give the fp32 product."""
    torch.manual_seed(0)
    x = torch.randn(tokens, hidden, device=DEVICE).bfloat16()
    w = (torch.randn(384, hidden, device=DEVICE) * 0.02).bfloat16()
    out = linear_ops.linear_k_groups(x, w)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, x.double() @ w.double().T, check_dtype=False)


def _prologue_qr(
    q, r, q_scale, r_scale, tau, rel_proj, kv_heads, seqs=None, is_local=False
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
    cache, table = conv_cache_and_table(kv_heads, 4, 1024, tokens // 4 + 1)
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


def test_attention_prologue_reuses_jit_across_prefill_lengths():
    """A prefill length off the %16 grid reuses the prologue and q/r kernels
    compiled for an aligned one (both long enough for the separate q/r
    launch)."""
    heads, kv_heads, dim, d_rel, extent = 12, 2, 128, 16, 1024
    device = torch.accelerator.current_device_index()
    caches = [
        kernel.device_caches[device][0]
        for kernel in (sconv_ops._attn_prologue_kernel, sconv_ops._qr_rel_kernel)
    ]
    for cache in caches:
        cache.clear()

    added = []
    for tokens in (2048, 2056):
        before = [len(cache) for cache in caches]
        q = torch.randn(tokens, heads, dim, device=DEVICE).bfloat16()
        r = torch.randn(tokens, heads, d_rel, device=DEVICE).bfloat16()
        rel_proj = torch.randn(d_rel, extent, device=DEVICE).bfloat16()
        q_scale, r_scale = q.new_ones(heads, dim), q.new_ones(heads, d_rel)
        _prologue_qr(q, r, q_scale, r_scale, None, rel_proj, kv_heads)
        added.append([len(cache) - n for cache, n in zip(caches, before)])

    assert added == [[1, 1], [0, 0]], added


def test_seq_metadata_reuses_jit_across_batches():
    """Batches whose request and token counts fall in different
    specialization classes (==1, %16, other) reuse one compiled kernel and
    fill the reference per-token request index and query start."""
    device = torch.accelerator.current_device_index()
    kernel_cache = conv_state._seq_metadata_kernel.device_caches[device][0]
    kernel_cache.clear()
    seq_idx = torch.empty(64, dtype=torch.int32, device=DEVICE)
    query_start = torch.empty_like(seq_idx)

    added = []
    # (query lengths, padded tokens): 16 requests / 32 tokens, 1 / 1, 3 / 17
    # padded to 24.
    for q_lens, num_padded in (([2] * 16, 32), ([1], 1), ([5, 1, 11], 24)):
        qsl = torch.tensor(
            [0, *torch.tensor(q_lens).cumsum(0).tolist()],
            dtype=torch.int32,
            device=DEVICE,
        )
        num_actual = sum(q_lens)
        before = len(kernel_cache)
        conv_state.sconv_seq_metadata(
            qsl, len(q_lens), num_actual, seq_idx, query_start, num_padded
        )
        added.append(len(kernel_cache) - before)
        owner = torch.repeat_interleave(torch.arange(len(q_lens)), torch.tensor(q_lens))
        pad = num_padded - num_actual
        expected_idx = torch.cat([owner, owner.new_zeros(pad)]).int()
        expected_start = torch.cat([qsl.cpu()[owner], owner.new_zeros(pad)]).int()
        torch.testing.assert_close(seq_idx[:num_padded].cpu(), expected_idx)
        torch.testing.assert_close(query_start[:num_padded].cpu(), expected_start)

    assert added == [1, 0, 0], added


def _run_short_conv(steps, fused_residual, pad, seed=0, td_inputs=None):
    """`short_conv` over the chunked `steps` of 4 requests: per request the
    concatenated outputs and its inputs, and the conv-state cache. With a
    `td_inputs` list, appends per launch whether its tensors meet the
    tensor-descriptor condition of `short_conv`."""
    torch.manual_seed(seed)
    block, heads, stream_width, offset, row = 4, 2, 128, 128, 1024
    channels = heads * stream_width
    totals = [sum(s[i] for s in steps) for i in range(4)]
    xs = [torch.randn(n, channels, device=DEVICE).bfloat16() for n in totals]
    adds = [torch.randn(n, channels, device=DEVICE).bfloat16() for n in totals]
    ress = [torch.randn(n, channels, device=DEVICE).bfloat16() for n in totals]
    weight = torch.randn(channels, 4, device=DEVICE).bfloat16()
    cache, block_table = conv_cache_and_table(heads, block, row, 64)
    outs: list[list[torch.Tensor]] = [[] for _ in totals]
    for reqs, rows, starts, meta in chunked_steps(steps, block_table, block):
        x = torch.cat([xs[i][r] for i, r in zip(reqs, rows)])
        kwargs: dict[str, torch.Tensor] = {}
        if fused_residual:
            res = torch.cat([ress[i][r] for i, r in zip(reqs, rows)])
            add = torch.cat([adds[i][r] for i, r in zip(reqs, rows)])
            kwargs = dict(addend=add, residual=res, out=res)
        if pad:
            for name, t in kwargs.items():
                kwargs[name] = torch.cat([t, t.new_zeros(pad, channels)])
            if fused_residual:
                kwargs["out"] = kwargs["residual"]
            x, meta = pad_rows(x, meta, pad)
        if td_inputs is not None:
            td_inputs.append(
                tensor_descriptor_compatible(
                    x, kwargs.get("out"), kwargs.get("addend"), kwargs.get("residual")
                )
            )
        out = short_conv(x, weight, cache, *meta, offset, stream_width, **kwargs)
        for j, i in enumerate(reqs):
            outs[i].append(out[starts[j] : starts[j + 1]])
    outs_cat = [torch.cat(o) for o in outs]
    return outs_cat, (xs, adds, ress, weight), cache


@requires_first_config
@pytest.mark.parametrize("fused_residual", [False, True])
def test_short_conv_descriptor_path_matches_pointer_path(kernel_env, fused_residual):
    """The tensor-descriptor row tiles of `short_conv` give the pointer
    path's outputs and conv-state cache bitwise, at the same tile."""
    results = []
    for use_td in ("0", "1"):
        kernel_env(VLLM_TRITON_USE_TD=use_td)
        assert use_kernel_td() == (use_td == "1")
        td_inputs: list[bool] = []
        outs, _, cache = _run_short_conv(
            LONG_STEPS, fused_residual, 0, td_inputs=td_inputs
        )
        # Every launch could take the descriptor path, so with TD on it did.
        assert td_inputs and all(td_inputs)
        results.append((outs, cache))
    (td_outs, td_cache), (outs, cache) = results[1], results[0]
    assert torch.equal(td_cache, cache)
    for td_out, out in zip(td_outs, outs):
        assert torch.equal(td_out, out)
