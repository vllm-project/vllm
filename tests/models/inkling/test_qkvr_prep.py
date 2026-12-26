# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.models.inkling.amd import sconv_swa_attn as amd_sconv_swa_attn
from vllm.models.inkling.amd import short_conv as amd_short_conv
from vllm.models.inkling.amd.ops import qkvr_prep as amd_qkvr_prep
from vllm.models.inkling.amd.ops import sconv as amd_sconv
from vllm.models.inkling.nvidia import sconv_swa_attn as nvidia_sconv_swa_attn
from vllm.models.inkling.nvidia import short_conv as nvidia_short_conv
from vllm.models.inkling.nvidia.ops import qkvr_prep as nvidia_qkvr_prep
from vllm.models.inkling.nvidia.ops import sconv as nvidia_sconv
from vllm.platforms import current_platform
from vllm.v1.core.kv_cache_planning import unify_kv_cache_spec_page_size
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec

_is_rocm = current_platform.is_rocm()
qkvr_prep = amd_qkvr_prep if _is_rocm else nvidia_qkvr_prep
sconv = amd_sconv if _is_rocm else nvidia_sconv
sconv_swa_attn = amd_sconv_swa_attn if _is_rocm else nvidia_sconv_swa_attn
short_conv = amd_short_conv if _is_rocm else nvidia_short_conv

_cap = (
    current_platform.get_device_capability()
    if current_platform.is_cuda_alike()
    else None
)


def _make_inputs(*, is_local: bool, tokens: int = 33, tp_size: int = 4):
    torch.manual_seed(0)
    heads = 64 // tp_size
    kv_heads = (16 if is_local else 8) // tp_size
    head_dim = 128
    d_rel = 16
    rel_extent = 512 if is_local else 1024
    page_size = 16
    num_blocks = (tokens + page_size - 1) // page_size
    q_width = heads * head_dim
    kv_width = kv_heads * head_dim
    r_width = heads * d_rel
    device = "cuda"

    qkvr = torch.randn(
        tokens,
        q_width + 2 * kv_width + r_width,
        device=device,
        dtype=torch.bfloat16,
    )
    k_weight = torch.randn(kv_width, 4, device=device, dtype=torch.bfloat16)
    v_weight = torch.randn_like(k_weight)
    q_norm_weight = torch.randn(head_dim, device=device, dtype=torch.bfloat16)
    k_norm_weight = torch.randn_like(q_norm_weight)
    rel_proj = torch.randn(d_rel, rel_extent, device=device, dtype=torch.bfloat16)
    conv_cache = torch.zeros(
        num_blocks,
        kv_heads,
        page_size,
        2 * head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    key_cache = torch.empty(
        num_blocks,
        page_size,
        kv_heads,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    value_cache = torch.empty_like(key_cache)
    positions = torch.arange(tokens, device=device, dtype=torch.int64)
    block_table = torch.arange(num_blocks, device=device, dtype=torch.int32)[None]
    seq_idx = torch.zeros(tokens, device=device, dtype=torch.int32)
    slots = torch.arange(tokens, device=device, dtype=torch.int64)
    query_start = torch.zeros(tokens, device=device, dtype=torch.int32)
    log_scaling_n_floor = None if is_local else 128000
    log_scaling = None
    if log_scaling_n_floor is not None:
        log_scaling = torch.linspace(
            1.0,
            1.1,
            tokens,
            device=device,
            dtype=torch.float32,
        )
    return (
        qkvr,
        k_weight,
        v_weight,
        q_norm_weight,
        k_norm_weight,
        rel_proj,
        1e-6,
        heads,
        kv_heads,
        head_dim,
        d_rel,
        conv_cache,
        key_cache,
        value_cache,
        positions,
        block_table,
        seq_idx,
        slots,
        query_start,
        slots,
        0,
        head_dim,
        page_size,
        log_scaling,
    )


def _reference(args):
    qkvr = args[0]
    heads, kv_heads, head_dim, d_rel = args[7:11]
    q_width = heads * head_dim
    kv_width = kv_heads * head_dim
    q, k, v, r = qkvr.split((q_width, kv_width, kv_width, heads * d_rel), dim=1)
    conv_cache = args[11].clone()
    k = sconv.fused_sconv(
        k.contiguous(),
        args[1],
        conv_cache,
        args[14],
        args[15],
        args[16],
        args[17],
        args[18],
        args[20],
        head_dim,
        args[22],
    )
    v = sconv.fused_sconv(
        v.contiguous(),
        args[2],
        conv_cache,
        args[14],
        args[15],
        args[16],
        args[17],
        args[18],
        args[21],
        head_dim,
        args[22],
    )

    def rms_norm(x, weight):
        x = x.reshape(-1, head_dim).float()
        rstd = torch.rsqrt(x.square().mean(1, keepdim=True) + args[6])
        return (x * rstd * weight.float()).to(qkvr.dtype)

    q = rms_norm(q, args[3]).view(qkvr.shape[0], heads, head_dim)
    k = rms_norm(k, args[4]).view(qkvr.shape[0], kv_heads, head_dim)
    v = v.view(qkvr.shape[0], kv_heads, head_dim)
    rel = torch.mm(r.reshape(-1, d_rel), args[5]).view(qkvr.shape[0], heads, -1)
    if args[23] is not None:
        q = (q.float() * args[23][:, None, None]).to(q.dtype)
        rel = (rel.float() * args[23][:, None, None]).to(rel.dtype)

    key_cache = args[12].clone()
    value_cache = args[13].clone()
    slots = args[19]
    valid = slots >= 0
    key_cache.view(-1, kv_heads, head_dim)[slots[valid]] = k[valid]
    value_cache.view(-1, kv_heads, head_dim)[slots[valid]] = v[valid]
    return q.flatten(1), rel, key_cache, value_cache


@pytest.mark.skipif(
    _cap is None,
    reason="Inkling QKVR prep kernels require CUDA or ROCm",
)
@pytest.mark.parametrize(
    ("is_local", "tokens", "tp_size"),
    [
        (True, 9, 4),
        (False, 33, 4),
        (True, 33, 8),
        (True, 128, 4),
        (False, 128, 8),
        (True, 512, 4),
        (False, 640, 8),
    ],
)
@torch.inference_mode()
def test_qkvr_prep_matches_reference(is_local, tokens, tp_size):
    args = _make_inputs(is_local=is_local, tokens=tokens, tp_size=tp_size)
    ref_q, ref_rel, ref_key, ref_value = _reference(args)

    q, rel = qkvr_prep.fused_qkvr_prep(*args)

    torch.testing.assert_close(q, ref_q, rtol=0.01, atol=0.02)
    torch.testing.assert_close(rel, ref_rel, rtol=0.02, atol=0.125)
    torch.testing.assert_close(args[12], ref_key, rtol=0.01, atol=0.01)
    torch.testing.assert_close(args[13], ref_value, rtol=0, atol=0)


@pytest.mark.skipif(
    _cap is None,
    reason="Inkling QKVR prep kernels require CUDA or ROCm",
)
@pytest.mark.parametrize("tokens", [9, 128])
@torch.inference_mode()
def test_qkvr_log_scaling_preserves_bf16_norm_output(tokens):
    args = list(_make_inputs(is_local=False, tokens=tokens, tp_size=8))
    tau = args[23]
    assert tau is not None

    scaled_q, scaled_rel = qkvr_prep.fused_qkvr_prep(*args)
    args[23] = None
    unscaled_q, unscaled_rel = qkvr_prep.fused_qkvr_prep(*args)

    expected_q = (unscaled_q.float() * tau[:, None]).to(unscaled_q.dtype)
    expected_rel = (unscaled_rel.float() * tau[:, None, None]).to(unscaled_rel.dtype)
    torch.testing.assert_close(scaled_q, expected_q, rtol=0, atol=0)
    torch.testing.assert_close(scaled_rel, expected_rel, rtol=0, atol=0)


@pytest.mark.skipif(
    _cap is None,
    reason="Inkling QKVR prep kernels require CUDA or ROCm",
)
@pytest.mark.parametrize("tokens", [9, 128])
@torch.inference_mode()
def test_qkvr_prep_negative_slots_skip_cache_writes(tokens):
    args = list(_make_inputs(is_local=True, tokens=tokens))
    args[17].fill_(-1)
    args[19].fill_(-1)
    conv_cache = args[11].clone()
    key_cache = args[12].clone()
    value_cache = args[13].clone()

    qkvr_prep.fused_qkvr_prep(*args)

    torch.testing.assert_close(args[11], conv_cache, rtol=0, atol=0)
    torch.testing.assert_close(args[12], key_cache, rtol=0, atol=0)
    torch.testing.assert_close(args[13], value_cache, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_fused_sconv_negative_slots_skip_cache_writes():
    args = list(_make_inputs(is_local=True, tokens=9))
    args[17].fill_(-1)
    cache = args[11].clone()

    sconv.fused_sconv(
        args[0][:, 16 * 128 : 16 * 128 + 4 * 128].contiguous(),
        args[1],
        args[11],
        args[14],
        args[15],
        args[16],
        args[17],
        args[18],
        0,
        128,
        args[22],
    )

    torch.testing.assert_close(args[11], cache, rtol=0, atol=0)


@pytest.mark.skipif(
    _cap is None,
    reason="Inkling sconv kernels require CUDA or ROCm",
)
@torch.inference_mode()
def test_short_conv_indexes_planner_enlarged_conv_blocks(monkeypatch):
    """Index the conv cache with the planner's block size, not the window W.

    The conv owner reports W-token blocks. When an attention page is larger,
    `unify_kv_cache_spec_page_size` scales the conv block until the pages match,
    and slot mappings are built with that size. Indexing with W instead lands
    conv-state reads and writes in the wrong blocks (garbage output) and, with
    a large cache, past its end (illegal memory access).
    """
    kernel_size, kv_heads, head_dim = 4, 4, 128
    owner = sconv_swa_attn.InklingConvState.__new__(sconv_swa_attn.InklingConvState)
    nn.Module.__init__(owner)
    owner.prefix = "model.layers.0.conv_state"
    owner.sparse_history = False
    owner.num_kv_heads = kv_heads
    owner.head_size = 1024
    owner.sliding_window = owner.block_size = kernel_size
    owner._dtype = torch.bfloat16
    owner.stream_ranges = ((0, head_dim),)
    owner.kv_cache = torch.tensor([])

    attn_config = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=64,
            num_kv_heads=kv_heads,
            head_size=head_dim,
            dtype=torch.bfloat16,
        )
    )
    unified = unify_kv_cache_spec_page_size(
        {"conv": owner.get_kv_cache_config(None), "attn": attn_config}
    )
    block_size = unified["conv"].spec.block_size
    assert block_size == 4 * kernel_size

    torch.manual_seed(0)
    device = "cuda"
    # Out-of-order physical blocks; sized so that indices divided by W instead
    # of block_size stay in bounds and show up as mismatches, not faults.
    block_table = torch.tensor([[5, 2]], device=device, dtype=torch.int32)
    num_blocks = (int(block_table.max()) + 1) * block_size // kernel_size
    cache = torch.zeros(
        num_blocks,
        kv_heads,
        block_size,
        owner.head_size,
        device=device,
        dtype=torch.bfloat16,
    )
    ref_cache = cache.clone()
    owner.kv_cache = cache

    layer = short_conv.InklingShortConv.__new__(short_conv.InklingShortConv)
    nn.Module.__init__(layer)
    layer.dim = kv_heads * head_dim
    layer.kernel_size = kernel_size
    layer.owner = owner
    layer.stream_idx = 0
    layer.weight = torch.randn(
        layer.dim, 1, kernel_size, device=device, dtype=torch.bfloat16
    )

    # Prefill 21 tokens across both blocks, then decode one token whose window
    # is read back from the cache.
    for start, num_tokens in ((0, 21), (21, 1)):
        positions = torch.arange(
            start, start + num_tokens, device=device, dtype=torch.int64
        )
        slots = (
            block_table[0, positions // block_size].to(torch.int64) * block_size
            + positions % block_size
        )
        seq_idx = torch.zeros(num_tokens, device=device, dtype=torch.int32)
        query_start = torch.zeros_like(seq_idx)
        metadata = sconv_swa_attn.InklingSconvMetadata(
            block_table=block_table,
            slot_mapping=slots,
            seq_idx=seq_idx,
            query_start=query_start,
        )
        monkeypatch.setattr(
            short_conv,
            "get_forward_context",
            lambda metadata=metadata: SimpleNamespace(
                attn_metadata={owner.prefix: metadata}
            ),
        )
        x = torch.randn(num_tokens, layer.dim, device=device, dtype=torch.bfloat16)

        out = layer(x, positions)
        ref = sconv.fused_sconv(
            x,
            layer.weight.squeeze(1),
            ref_cache,
            positions,
            block_table,
            seq_idx,
            slots,
            query_start,
            0,
            head_dim,
            block_size,
            activation=None,
            use_residual=True,
        )

        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        torch.testing.assert_close(cache, ref_cache, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("rel_extent", "last_latency_rows", "first_throughput_rows"),
    [(512, 8191, 8192), (1024, 2047, 2048)],
)
def test_rel_projection_schedule_crossover(
    rel_extent, last_latency_rows, first_throughput_rows
):
    assert not qkvr_prep.use_rel_proj_throughput(last_latency_rows, rel_extent)
    assert qkvr_prep.use_rel_proj_throughput(first_throughput_rows, rel_extent)


@pytest.mark.skipif(
    _cap is None,
    reason="Inkling QKVR prep kernels require CUDA or ROCm",
)
@pytest.mark.parametrize(
    ("op", "tokens", "kv_heads"), [("rel", 32769, 8), ("q", 262145, 16)]
)
@torch.inference_mode()
def test_qkvr_prep_offsets_past_int32(op, tokens, kv_heads):
    """With 64 q heads per rank (DEP), rel_out store offsets pass 2**31 at 32,769
    tokens (rel_extent 1024); _q_kernel's qkvr input passes it at 161,321 tokens
    (local layer) and q_out at 262,145. The tail rows must match running them
    alone."""
    if torch.accelerator.get_memory_info()[0] < 12 * 1024**3:
        pytest.skip("Requires at least 12 GiB of free device memory")
    torch.manual_seed(0)
    heads, head_dim, rel_extent = 64, 128, 1024
    width = heads * head_dim + 2 * kv_heads * head_dim + heads * 16
    qkvr = torch.randn((tokens, width), dtype=torch.bfloat16, device="cuda")
    shape = (16, rel_extent) if op == "rel" else (head_dim,)
    weight = torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    def run(x):
        if op == "rel":
            out = x.new_empty((x.shape[0], heads, rel_extent))
            qkvr_prep.qkvr_rel_proj(
                x,
                weight,
                out,
                None,
                num_q_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=head_dim,
                d_rel=16,
            )
        else:
            out = x.new_empty((x.shape[0], heads * head_dim))
            positions = torch.zeros(x.shape[0], dtype=torch.int64, device=x.device)
            qkvr_prep._run_tiled_q(
                x,
                weight,
                out,
                positions,
                eps=1e-6,
                num_q_heads=heads,
                head_dim=head_dim,
                log_scaling=None,
            )
        return out

    assert torch.equal(run(qkvr)[-128:], run(qkvr[-128:]))


@pytest.mark.skipif(
    _cap is None,
    reason="Inkling sconv kernels require CUDA or ROCm",
)
@torch.inference_mode()
def test_fused_sconv_offsets_past_int32():
    """Row offset (tokens - 1) x 6144 passes 2**31 at 349,527 tokens. With every slot
    padded the output is the residual alone, so it must equal the input."""
    if torch.accelerator.get_memory_info()[0] < 12 * 1024**3:
        pytest.skip("Requires at least 12 GiB of free device memory")
    tokens, heads, ws = 349527, 8, 768
    x = torch.randn((tokens, heads * ws), dtype=torch.bfloat16, device="cuda")
    cache = torch.zeros((1, heads, 4, 2048), dtype=torch.bfloat16, device="cuda")
    weight = torch.randn((heads * ws, 4), dtype=torch.bfloat16, device="cuda")
    zeros = torch.zeros(tokens, dtype=torch.int32, device="cuda")
    out = sconv.fused_sconv(
        x,
        weight,
        cache,
        zeros.long(),
        torch.zeros((1, 1), dtype=torch.int32, device="cuda"),
        zeros,
        torch.full((tokens,), -1, dtype=torch.int64, device="cuda"),
        zeros,
        256,
        ws,
        4,
    )
    assert torch.equal(out, x)
