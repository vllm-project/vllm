# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
import random

import pytest
import torch

import vllm._custom_ops as ops
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.platform_utils import num_compute_units

pytestmark = pytest.mark.skip_global_cleanup


def cal_diff(
    x: torch.Tensor,
    y: torch.Tensor,
    name: str,
    use_fp8: bool = False,
    diff_threshold: float | None = None,
) -> None:
    x, y = x.double(), y.double()
    cos_diff = 1 - 2 * (x * y).sum().item() / max((x * x + y * y).sum().item(), 1e-12)
    if diff_threshold is not None:
        # directly compare the cos_diff with the threshold
        assert cos_diff < diff_threshold
    else:
        # use the default threshold
        if use_fp8:
            assert cos_diff < 1e-4
        else:
            assert cos_diff < 1e-5


CUTLASS_MLA_UNSUPPORTED_REASON = (
    "Cutlass MLA Requires compute capability of 100 or above."
    if not current_platform.is_device_capability_family(100)
    else "Cutlass MLA is supported"
)


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason=CUTLASS_MLA_UNSUPPORTED_REASON,
)
@pytest.mark.parametrize("b", [128])
@pytest.mark.parametrize("s_q", [1])
@pytest.mark.parametrize("mean_sk", [4096, 8192, 16384])
@pytest.mark.parametrize("h_q", [16, 32, 64, 128])
@pytest.mark.parametrize("h_kv", [1])
@pytest.mark.parametrize("d", [576])
@pytest.mark.parametrize("dv", [512])
@pytest.mark.parametrize("block_size", [64])
@pytest.mark.parametrize("causal", [True])
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize(
    "torch_dtype",
    [
        torch.bfloat16,
        # fp8 can have occasional precision-related failures.
        pytest.param(torch.float8_e4m3fn, marks=pytest.mark.flaky(reruns=2)),
    ],
)
@torch.inference_mode()
def test_cutlass_mla_decode(
    b, s_q, mean_sk, h_q, h_kv, d, dv, block_size, causal, varlen, torch_dtype
):
    device = torch.device("cuda:0")
    init_dtype = torch.bfloat16 if torch_dtype == torch.float8_e4m3fn else torch_dtype
    torch.set_default_dtype(init_dtype)
    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)
    torch.manual_seed(42)
    random.seed(42)

    print(
        f"{b=}, {s_q=}, {mean_sk=}, {h_q=}, {h_kv=}, "
        f"{d=}, {dv=}, {causal=}, {varlen=}, {torch_dtype=}"
    )

    use_fp8 = torch_dtype == torch.float8_e4m3fn
    scale = math.sqrt(d) ** (-1)
    cache_seqlens = torch.full((b,), mean_sk, dtype=torch.int32)
    if varlen:
        for i in range(b):
            cache_seqlens[i] = max(random.normalvariate(mean_sk, mean_sk / 2), s_q)
    total_seqlens = cache_seqlens.sum().item()
    max_seqlen = cache_seqlens.max().item()
    max_seqlen_pad = triton.cdiv(max_seqlen, 256) * 256

    q = torch.randn(b, s_q, h_q, d)
    block_table = torch.arange(
        b * max_seqlen_pad // block_size, dtype=torch.int32
    ).view(b, max_seqlen_pad // block_size)
    blocked_k = torch.randn(block_table.numel(), block_size, h_kv, d)

    init_dtype = q.dtype
    if use_fp8:
        fp8_dtype = torch.float8_e4m3fn
        descale_q = torch.ones((1), dtype=torch.float32)
        descale_k = torch.ones((1), dtype=torch.float32)

        q = q.to(fp8_dtype)
        blocked_k = blocked_k.to(fp8_dtype)
    else:
        descale_q = None
        descale_k = None

    def cutlass_mla():
        MAX_HEADS = 128

        q_reshaped = q.squeeze(1)
        q_nope = q_reshaped[:, :, :dv].clone()
        q_pe = q_reshaped[:, :, dv:].clone()

        if h_q < MAX_HEADS:
            q_nope_padded = q_nope.new_empty((b, MAX_HEADS, dv))
            q_nope_padded[:, :h_q] = q_nope
            q_nope = q_nope_padded

            q_pe_padded = q_pe.new_empty((b, MAX_HEADS, d - dv))
            q_pe_padded[:, :h_q] = q_pe
            q_pe = q_pe_padded

        kv_cache_flat = blocked_k.squeeze(2)
        sm_count = num_compute_units(device.index)
        workspace_size = ops.sm100_cutlass_mla_get_workspace_size(
            max_seqlen * block_size, b, sm_count, num_kv_splits=1
        )
        workspace = torch.empty(workspace_size, device="cuda", dtype=torch.uint8)

        out_ans = torch.empty(b, MAX_HEADS, dv, dtype=init_dtype)
        output_lse = torch.empty(
            (b, MAX_HEADS), dtype=torch.float32, device=q_nope.device
        )
        ops.sm100_cutlass_mla_decode(
            out_ans,
            output_lse,
            q_nope,
            q_pe,
            kv_cache_flat,
            cache_seqlens,
            block_table,
            workspace,
            scale,
            1,
        )
        return out_ans[:, :h_q].contiguous(), output_lse[:, :h_q].contiguous()

    def scaled_dot_product_attention(query, key, value, is_causal=False):
        query = query.float()
        key = key.float()
        value = value.float()
        if h_kv == 1:
            # Avoid materializing h_q copies of key/value (~20 GiB in FP32
            # at h_q=128, max_seqlen=~38k) by multiplying as 2D matrices.
            q_2d = query.reshape(-1, query.size(-1))
            attn_weight = (q_2d @ key.squeeze(0).transpose(-2, -1)).reshape(
                query.size(0), query.size(1), key.size(1)
            ) / math.sqrt(query.size(-1))
        else:
            key = key.repeat_interleave(h_q // h_kv, dim=0)
            value = value.repeat_interleave(h_q // h_kv, dim=0)
            attn_weight = query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))
        if is_causal:
            s_q = query.shape[-2]
            s_k = key.shape[-2]
            attn_bias = torch.zeros(s_q, s_k, dtype=query.dtype)
            temp_mask = torch.ones(s_q, s_k, dtype=torch.bool).tril(diagonal=s_k - s_q)
            attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
            attn_weight += attn_bias
        lse = attn_weight.logsumexp(dim=-1)
        attn_weight = torch.softmax(attn_weight, dim=-1, dtype=torch.float32)
        if h_kv == 1:
            out_i = (
                attn_weight.reshape(-1, attn_weight.size(-1)) @ value.squeeze(0)
            ).reshape(query.size(0), query.size(1), value.size(-1))
            return out_i, lse
        return attn_weight @ value, lse

    def ref_mla():
        q_ = (q.to(torch.float) * descale_q).to(init_dtype) if use_fp8 else q
        flat_k = blocked_k.view(-1, h_kv, d)
        out = torch.empty(b, s_q, h_q, dv, dtype=torch.float32)
        lse = torch.empty(b, h_q, s_q, dtype=torch.float32)
        for i in range(b):
            begin = i * max_seqlen_pad
            end = begin + cache_seqlens[i]
            # Dequantize per sequence instead of materializing full-batch FP32
            # copies of blocked_k and blocked_v (~45-50 GiB at mean_sk=16384).
            k_i = flat_k[begin:end]
            if use_fp8:
                k_i = (k_i.to(torch.float) * descale_k).to(init_dtype)
            v_i = k_i[..., :dv]
            out_i, lse_i = scaled_dot_product_attention(
                q_[i].transpose(0, 1),
                k_i.transpose(0, 1),
                v_i.transpose(0, 1),
                is_causal=causal,
            )
            out[i] = out_i.transpose(0, 1)
            lse[i] = lse_i
        return out, lse

    out_cutlass, lse_cutlass = cutlass_mla()
    out_torch, lse_torch = ref_mla()
    # Extract the single token (s_q=1) slice to match cutlass output shape
    out_torch_slice = out_torch[:, 0, :, :]  # [b, h_q, dv]
    lse_torch_slice = lse_torch[:, 0, :]  # [b, h_q]
    cal_diff(out_cutlass, out_torch_slice, "out", use_fp8)
    # lse has larger numerical error, so use a larger threshold
    cal_diff(lse_cutlass, lse_torch_slice, "lse", use_fp8, diff_threshold=1e-3)

    t = triton.testing.do_bench(cutlass_mla)
    FLOPS = s_q * total_seqlens * h_q * (d + dv) * 2
    bytes = (total_seqlens * h_kv * d + b * s_q * h_q * d) * (
        torch.finfo(torch_dtype).bits // 8
    ) + (b * s_q * h_q * dv) * (torch.finfo(init_dtype).bits // 8)
    print(
        f"{t:.3f} ms, {FLOPS / 10**9 / t:.0f} TFLOPS,", f"{bytes / 10**6 / t:.0f} GB/s"
    )


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason=CUTLASS_MLA_UNSUPPORTED_REASON,
)
@torch.inference_mode()
def test_cutlass_mla_decode_cross_layer_view():
    """The kernel must read the cache's page-dim stride instead of assuming
    pages are packed back-to-back. A per-layer view into a cross-layer
    (block-major) cache has stride(0) inflated by num_layers; outputs must
    match a contiguous cache holding the same data exactly."""
    device = torch.device("cuda:0")
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(device)
    torch.manual_seed(42)

    b, mean_sk, d, dv, block_size = 4, 512, 576, 512, 64
    num_layers, layer_idx = 3, 1
    scale = math.sqrt(d) ** (-1)

    num_pages = b * (mean_sk // block_size)
    cache_seqlens = torch.full((b,), mean_sk, dtype=torch.int32)
    block_table = torch.arange(num_pages, dtype=torch.int32).view(
        b, mean_sk // block_size
    )

    kv_contig = torch.randn(num_pages, block_size, d)
    # Neighbor layers hold random data so packed-pages addressing reads
    # garbage rather than zeros.
    kv_cross_layer = torch.randn(num_pages, num_layers, block_size, d)
    kv_view = kv_cross_layer[:, layer_idx]
    kv_view.copy_(kv_contig)
    assert kv_view.stride(0) == num_layers * block_size * d

    q_nope = torch.randn(b, 128, dv)
    q_pe = torch.randn(b, 128, d - dv)
    sm_count = num_compute_units(device.index)
    workspace_size = ops.sm100_cutlass_mla_get_workspace_size(
        mean_sk, b, sm_count, num_kv_splits=1
    )
    workspace = torch.empty(workspace_size, dtype=torch.uint8)

    def run(cache):
        out = torch.empty(b, 128, dv)
        lse = torch.empty(b, 128, dtype=torch.float32)
        ops.sm100_cutlass_mla_decode(
            out,
            lse,
            q_nope,
            q_pe,
            cache,
            cache_seqlens,
            block_table,
            workspace,
            scale,
            1,
        )
        return out, lse

    out_contig, lse_contig = run(kv_contig)
    out_view, lse_view = run(kv_view)

    # Same data and same compute order; only addressing differs.
    assert torch.equal(out_contig, out_view)
    assert torch.equal(lse_contig, lse_view)
