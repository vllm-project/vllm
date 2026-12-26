# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed decode/prefill state updates through real Qwen and OLMo GDN layers.

The decode-first split must match a single chunked recurrence over identical
projected inputs. Convolution state is exact; recurrent math uses the existing
chunk-versus-update tolerances.
"""

from __future__ import annotations

import dataclasses
from unittest.mock import patch

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn_mod
from vllm.model_executor.layers.mamba.gdn.olmo_gdn_linear_attn import (
    OlmoHybridGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateShapeCalculator,
    get_conv_state_layout,
    is_conv_state_dim_first,
)
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="GDN layer kernels require CUDA"
)

BLOCK_SIZE = 16
PREFIX = "model.layers.0.linear_attn"


def _make_vllm_config(model, backend):
    cfg = create_vllm_config(
        model_name=(
            "Qwen/Qwen3.5-0.8B" if model == "qwen" else "allenai/Olmo-Hybrid-7B"
        ),
        block_size=BLOCK_SIZE,
        dtype="bfloat16",
    )
    cfg.cache_config.enable_prefix_caching = False
    cfg.model_config.hf_text_config.update(
        {
            "hidden_size": 64,
            "linear_num_key_heads": 4 if model == "qwen" else 2,
            "linear_num_value_heads": 8 if model == "qwen" else 2,
            "linear_key_head_dim": 128 if model == "qwen" else 96,
            "linear_value_head_dim": 128 if model == "qwen" else 192,
            "linear_conv_kernel_dim": 4,
        }
    )
    if backend is None:
        backend = (
            "cutedsl"
            if model == "qwen" and current_platform.is_device_capability_family(100)
            else "triton"
        )
    cfg.additional_config = {"gdn_prefill_backend": backend}
    return cfg


def _build_layer(cfg, model, conv_state, ssm_state, a_log, dt_bias, conv_weight):
    prefix = (
        f"model.layers.{len(cfg.compilation_config.static_forward_context)}.linear_attn"
    )
    layer_type = (
        QwenGatedDeltaNetAttention
        if model == "qwen"
        else OlmoHybridGatedDeltaNetAttention
    )
    with (
        set_current_vllm_config(cfg),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        layer = layer_type(cfg.model_config.hf_text_config, cfg, prefix=prefix)
    layer.load_state_dict(
        {
            "A_log": a_log,
            "dt_bias": dt_bias,
            "conv1d.weight": conv_weight,
        },
        strict=False,
    )
    layer.kv_cache = (conv_state, ssm_state)
    return layer


def _run_forward_core(layer, cfg, meta, mixed_qkv, b, a):
    out = torch.zeros(
        mixed_qkv.shape[0],
        layer.num_v_heads,
        layer.head_v_dim,
        dtype=mixed_qkv.dtype,
        device=mixed_qkv.device,
    )
    with set_current_vllm_config(cfg), set_forward_context({layer.prefix: meta}, cfg):
        layer._forward_core(mixed_qkv.clone(), b.clone(), a.clone(), out)
    return out


requires_flashinfer_gdn = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not (
        current_platform.is_device_capability_family(80)
        or current_platform.is_device_capability(90)
        or (
            current_platform.get_cuda_runtime_major() >= 13
            and (
                current_platform.is_device_capability_family(100)
                or current_platform.is_device_capability_family(120)
            )
        )
    ),
    reason="FlashInfer GDN needs SM8.x or SM90, or SM100/SM120 with CUDA 13.",
)


@pytest.mark.parametrize(
    "model,backend",
    [
        ("qwen", None),
        ("olmo", None),
        pytest.param("qwen", "flashinfer", marks=requires_flashinfer_gdn),
    ],
)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_decodes,prefill_lens", [(3, [512, 300]), (4, [64, 5])])
@pytest.mark.parametrize("fresh_prefill", [False, True])
@torch.inference_mode()
def test_forward_core_split_matches_unified(
    dist_init,
    model,
    backend,
    state_dtype,
    num_decodes,
    prefill_lens,
    fresh_prefill,
):
    torch.manual_seed(0)
    device = torch.device("cuda")
    cfg = _make_vllm_config(model, backend)
    config = cfg.model_config.hf_text_config
    h, hv = config.linear_num_key_heads, config.linear_num_value_heads
    k, v = config.linear_key_head_dim, config.linear_value_head_dim
    conv_dim = 2 * h * k + hv * v
    conv_shape, ssm_shape = MambaStateShapeCalculator.gated_delta_net_state_shape(
        1, h, hv, k, v, 4, 0
    )
    cfg.cache_config.mamba_ssm_cache_dtype = (
        "float32" if state_dtype == torch.float32 else "bfloat16"
    )
    batch = BatchSpec(
        seq_lens=[64] * num_decodes
        + [
            length if fresh_prefill and i == 0 else length + 37
            for i, length in enumerate(prefill_lens)
        ],
        query_lens=[1] * num_decodes + list(prefill_lens),
    )
    builder = GDNAttentionMetadataBuilder(
        MambaSpec(
            block_size=BLOCK_SIZE,
            shapes=(conv_shape, ssm_shape),
            dtypes=(torch.bfloat16, state_dtype),
        ),
        [PREFIX],
        cfg,
        device,
    )
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, device, arange_block_indices=True
    )
    # Block zero is the null slot, not a live request's recurrent state.
    common = common.replace(block_table_tensor=common.block_table_tensor + 1)
    with set_current_vllm_config(cfg):
        meta_split = builder.build(0, common)
    if backend == "flashinfer":
        assert builder.gdn_prefill_backend == "flashinfer"
    assert meta_split.num_decodes == num_decodes
    assert meta_split.num_prefills == len(prefill_lens)
    assert meta_split.spec_sequence_masks is None
    cu_full = meta_split.non_spec_query_start_loc
    assert cu_full is not None
    if builder.gdn_prefill_backend == "cutedsl":
        from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import (
            prepare_metadata_cutedsl,
        )

        chunk_indices, chunk_offsets = prepare_metadata_cutedsl(
            cu_full, int(cu_full[-1].item()), FLA_CHUNK_SIZE
        )
    else:
        chunk_indices = prepare_chunk_indices(cu_full.cpu(), FLA_CHUNK_SIZE).to(device)
        chunk_offsets = prepare_chunk_offsets(cu_full.cpu(), FLA_CHUNK_SIZE).to(device)
    meta_unified = dataclasses.replace(
        meta_split,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=meta_split.num_decodes + meta_split.num_prefills,
        num_prefill_tokens=batch.compute_num_tokens(),
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        prefill_query_start_loc=cu_full,
        prefill_state_indices=meta_split.non_spec_state_indices_tensor,
        prefill_has_initial_state=meta_split.has_initial_state,
    )
    assert meta_split.non_spec_state_indices_tensor is not None
    pool_size = int(meta_split.non_spec_state_indices_tensor.max().item()) + 1
    conv_state = (
        torch.randn(pool_size, *conv_shape, dtype=torch.bfloat16, device=device) * 0.05
    )
    ssm_state = (
        torch.randn(pool_size, *ssm_shape, dtype=state_dtype, device=device) * 0.05
    )
    a_log = torch.randn(hv, dtype=torch.float32, device=device) * 0.1
    dt_bias = torch.randn_like(a_log) * 0.1
    conv_weight = torch.randn(conv_dim, 1, 4, dtype=torch.bfloat16, device=device) * 0.1
    mixed_qkv = (
        torch.randn(
            batch.compute_num_tokens(), conv_dim, dtype=torch.bfloat16, device=device
        )
        * 0.1
    )
    a = (
        torch.randn(batch.compute_num_tokens(), hv, dtype=torch.bfloat16, device=device)
        * 0.1
    )
    b = torch.randn_like(a) * 0.1
    split_layer = _build_layer(
        cfg, model, conv_state.clone(), ssm_state.clone(), a_log, dt_bias, conv_weight
    )
    unified_layer = _build_layer(
        cfg, model, conv_state.clone(), ssm_state.clone(), a_log, dt_bias, conv_weight
    )
    out_split = _run_forward_core(split_layer, cfg, meta_split, mixed_qkv, b, a)
    out_unified = _run_forward_core(unified_layer, cfg, meta_unified, mixed_qkv, b, a)
    torch.testing.assert_close(
        split_layer.kv_cache[0], unified_layer.kv_cache[0], atol=0, rtol=0
    )
    atol = rtol = 2e-2 if state_dtype == torch.float32 else 6e-2
    torch.testing.assert_close(out_split, out_unified, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        split_layer.kv_cache[1], unified_layer.kv_cache[1], atol=atol, rtol=rtol
    )


@requires_flashinfer_gdn
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "num_decodes,prefill_lens,context_parallel",
    # Many short prefills take FlashInfer's regular route, a few with 8k tokens
    # its context-parallel route, which clears the null slot instead of skipping
    # the dummy row's write.
    [(2, [13] * 48, False), (0, [300, 8192], True)],
)
@torch.inference_mode()
def test_flashinfer_prefill_correctness(
    dist_init, state_dtype, num_decodes, prefill_lens, context_parallel
):
    """FlashInfer reads and writes the prefill states in place in the cache,
    Triton/FLA, the reference, gathers and scatters them. Every other prefill
    is fresh: it starts from the zero state, not from the stale state in its
    slot. The slots outside the batch keep their contents. A dummy row, as in
    CUDA-graph capture, points at the null slot and writes no state there: the
    context-parallel route leaves it zeroed, the other route untouched."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)

    def randn(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device=device, generator=gen).to(dtype)

    prefill_lens = [*prefill_lens, 8]  # the fresh dummy row
    batch = BatchSpec(
        seq_lens=[64] * num_decodes
        + [length + 37 * (i % 2) for i, length in enumerate(prefill_lens)],
        query_lens=[1] * num_decodes + list(prefill_lens),
    )
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, device, arange_block_indices=True
    )
    # Block zero is the null slot, not a live request's recurrent state.
    common = common.replace(block_table_tensor=common.block_table_tensor + 1)
    pool_size = int(common.block_table_tensor.max().item()) + 1
    common.block_table_tensor[-1] = NULL_BLOCK_ID
    config = _make_vllm_config("qwen", "triton").model_config.hf_text_config
    h, hv = config.linear_num_key_heads, config.linear_num_value_heads
    k, v = config.linear_key_head_dim, config.linear_value_head_dim
    conv_dim = 2 * h * k + hv * v
    conv_shape, ssm_shape = MambaStateShapeCalculator.gated_delta_net_state_shape(
        1, h, hv, k, v, 4, 0
    )
    num_tokens = batch.compute_num_tokens()
    conv_state = randn(pool_size, *conv_shape) * 0.05
    # The null slot holds a stale state too, so that a write to it shows.
    ssm_state = randn(pool_size, *ssm_shape, dtype=state_dtype)
    # Slow decay, so that a stale state read by a fresh prefill shows.
    a_log = randn(hv, dtype=torch.float32) * 0.1 - 8
    dt_bias = randn(hv, dtype=torch.float32) * 0.1
    conv_weight = randn(conv_dim, 1, 4) * 0.1
    mixed_qkv = randn(num_tokens, conv_dim) * 0.1
    a = randn(num_tokens, hv) * 0.1
    b = randn(num_tokens, hv) * 0.1

    results = []
    for backend in ("triton", "flashinfer"):
        cfg = _make_vllm_config("qwen", backend)
        cfg.cache_config.mamba_ssm_cache_dtype = (
            "float32" if state_dtype == torch.float32 else "bfloat16"
        )
        builder = GDNAttentionMetadataBuilder(
            MambaSpec(
                block_size=BLOCK_SIZE,
                shapes=(conv_shape, ssm_shape),
                dtypes=(torch.bfloat16, state_dtype),
            ),
            [PREFIX],
            cfg,
            device,
        )
        assert builder.gdn_prefill_backend == backend
        with set_current_vllm_config(cfg):
            meta = builder.build(0, common)
        layer = _build_layer(
            cfg,
            "qwen",
            conv_state.clone(),
            ssm_state.clone(),
            a_log,
            dt_bias,
            conv_weight,
        )
        # The context-parallel route needs fewer (sequence, head) pairs than
        # SMs: pin the count so that the route taken does not depend on the GPU.
        with patch.object(current_platform, "num_compute_units", return_value=1024):
            out = _run_forward_core(layer, cfg, meta, mixed_qkv, b, a)
        results.append((out, *layer.kv_cache))

    (out_ref, conv_ref, ssm_ref), (out, conv, ssm) = results
    atol = rtol = 2e-2 if state_dtype == torch.float32 else 6e-2
    # The conv kernel skips null-block rows: the dummy row's output is undefined.
    real = slice(None, -prefill_lens[-1])
    torch.testing.assert_close(out[real], out_ref[real], atol=atol, rtol=rtol)
    torch.testing.assert_close(conv, conv_ref, atol=0, rtol=0)
    assert meta.non_spec_state_indices_tensor is not None
    in_batch = torch.zeros(pool_size, dtype=torch.bool, device=device)
    in_batch[meta.non_spec_state_indices_tensor.long()] = True
    in_batch[NULL_BLOCK_ID] = False
    torch.testing.assert_close(ssm[in_batch], ssm_ref[in_batch], atol=atol, rtol=rtol)
    if context_parallel:
        ssm_state[NULL_BLOCK_ID] = 0
    assert torch.equal(ssm[~in_batch], ssm_state[~in_batch])


@pytest.fixture(params=["SD", "DS"])
def conv_layout(request, monkeypatch):
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", request.param)
    get_conv_state_layout.cache_clear()
    yield request.param
    get_conv_state_layout.cache_clear()


def _install_dispatch_spies(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    counts = {
        "gdn_prefill_conv": 0,
        "causal_conv1d_update": 0,
        "packed_decode": 0,
        "sigmoid_gating": 0,
    }
    for key, attr in (
        ("gdn_prefill_conv", "gdn_prefill_conv"),
        ("causal_conv1d_update", "causal_conv1d_update"),
        ("packed_decode", "fused_recurrent_gated_delta_rule_packed_decode"),
        ("sigmoid_gating", "fused_sigmoid_gating_delta_rule_update"),
    ):
        orig = getattr(gdn_mod, attr)

        def _wrap(fn, k):
            def _inner(*args, **kwargs):
                counts[k] += 1
                return fn(*args, **kwargs)

            return _inner

        monkeypatch.setattr(gdn_mod, attr, _wrap(orig, key))
    return counts


def _run_strided(layer, cfg, meta, mixed_qkv, b, a):
    out = torch.full(
        (mixed_qkv.shape[0], layer.num_v_heads, layer.head_v_dim),
        float("nan"),
        dtype=mixed_qkv.dtype,
        device=mixed_qkv.device,
    )
    with set_current_vllm_config(cfg), set_forward_context({layer.prefix: meta}, cfg):
        layer._forward_core(mixed_qkv, b, a, out)
    return out


def _make_mixed_case(
    seq_lens: list[int],
    query_lens: list[int],
    is_prefilling: list[bool],
    *,
    state_dtype: torch.dtype = torch.float32,
    enable_prefix_caching: bool = False,
    block_size: int = BLOCK_SIZE,
    checkpoints: dict[int, tuple[int, int]] | None = None,
    seed: int = 0,
):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(seed)
    cfg = _make_vllm_config("qwen", "triton")
    cfg.cache_config.block_size = block_size
    cfg.cache_config.enable_prefix_caching = enable_prefix_caching
    cfg.cache_config.mamba_ssm_cache_dtype = (
        "float32" if state_dtype == torch.float32 else "bfloat16"
    )
    c = cfg.model_config.hf_text_config
    h, hv = c.linear_num_key_heads, c.linear_num_value_heads
    k, v = c.linear_key_head_dim, c.linear_value_head_dim
    conv_dim = 2 * h * k + hv * v
    conv_shape, ssm_shape = MambaStateShapeCalculator.gated_delta_net_state_shape(
        1, h, hv, k, v, 4, 0
    )

    pool_size = len(seq_lens) + 3
    conv_init = (
        torch.randn(
            pool_size, *conv_shape, dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.05
    )
    ssm_init = (
        torch.randn(
            pool_size, *ssm_shape, dtype=state_dtype, device=device, generator=gen
        )
        * 0.05
    )
    ssm_init[0] = 0
    a_log = (
        torch.randn(hv, dtype=torch.float32, device=device, generator=gen) * 0.1 - 3.0
    )
    dt_bias = torch.randn(hv, dtype=torch.float32, device=device, generator=gen) * 0.1
    conv_weight = (
        torch.randn(conv_dim, 1, 4, dtype=torch.bfloat16, device=device, generator=gen)
        * 0.1
    )

    def build_layer():
        return _build_layer(
            cfg,
            "qwen",
            conv_init.clone(),
            ssm_init.clone(),
            a_log,
            dt_bias,
            conv_weight,
        )

    # Register a layer before creating the builder so checkpoint alignment resolves.
    first_layer = build_layer()
    builder = GDNAttentionMetadataBuilder(
        MambaSpec(
            block_size=block_size,
            shapes=(conv_shape, ssm_shape),
            dtypes=(torch.bfloat16, state_dtype),
        ),
        [first_layer.prefix],
        cfg,
        device,
    )
    batch = BatchSpec(seq_lens=seq_lens, query_lens=query_lens)
    common = create_common_attn_metadata(
        batch, block_size, device, arange_block_indices=True
    )
    bt = (
        torch.arange(1, batch.batch_size + 1, dtype=torch.int32, device=device)
        .unsqueeze(1)
        .expand(-1, common.block_table_tensor.shape[1])
        .contiguous()
    )
    common = common.replace(
        block_table_tensor=bt,
        is_prefilling=torch.tensor(is_prefilling, dtype=torch.bool),
        mamba_prefill_checkpoints=checkpoints,
    )
    with set_current_vllm_config(cfg):
        meta = builder.build(0, common)

    # Strided [q, k, v] and (b, a) slices matching Qwen3.5 packed projections.
    num_tokens = batch.compute_num_tokens()
    qkv_size, z_size = conv_dim, hv * v
    mixed_qkvz = (
        torch.randn(
            num_tokens,
            qkv_size + z_size,
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.1
    )
    ba = (
        torch.randn(
            num_tokens, 2 * hv, dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.1
    )
    mixed_qkv, _ = mixed_qkvz.split([qkv_size, z_size], dim=-1)
    b, a = ba.chunk(2, dim=-1)
    assert mixed_qkv.stride(0) == qkv_size + z_size and mixed_qkv.stride(1) == 1
    assert a.stride(0) == 2 * hv and b.stride(0) == 2 * hv
    return (
        cfg,
        builder,
        meta,
        first_layer,
        build_layer,
        conv_init,
        ssm_init,
        mixed_qkv,
        b,
        a,
        conv_dim,
    )


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_decodes,prefill_lens", [(1, [128]), (4, [512, 300])])
@pytest.mark.parametrize("enable_packed", [True, False])
@torch.inference_mode()
def test_mixed_split_fused_conv_and_packed_decode_matches_fallback(
    dist_init,
    monkeypatch,
    conv_layout,
    state_dtype,
    num_decodes,
    prefill_lens,
    enable_packed,
):
    """Mixed non-spec fused conv + packed decode (and its sigmoid fallback)
    matches the unfused fallback across SD/DS layouts, D=1 and D>1 writebacks,
    and strided read-only QKV inputs."""
    monkeypatch.setenv(
        "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE", "1" if enable_packed else "0"
    )
    assert is_conv_state_dim_first() == (conv_layout == "DS")
    seq_lens = [64] * num_decodes + [
        length + 37 * (i % 2) for i, length in enumerate(prefill_lens)
    ]
    query_lens = [1] * num_decodes + list(prefill_lens)
    is_pref = [False] * num_decodes + [True] * len(prefill_lens)
    (
        cfg,
        _,
        meta,
        ref_layer,
        build_layer,
        conv_init,
        ssm_init,
        mixed_qkv,
        b,
        a,
        conv_dim,
    ) = _make_mixed_case(seq_lens, query_lens, is_pref, state_dtype=state_dtype)
    expected_conv_shape = (
        (conv_init.shape[0], conv_dim, 3)
        if conv_layout == "DS"
        else (conv_init.shape[0], 3, conv_dim)
    )
    assert conv_init.shape == expected_conv_shape
    assert meta.num_decodes == num_decodes and meta.num_prefills == len(prefill_lens)
    qkv_orig = mixed_qkv.clone()

    with monkeypatch.context() as mp:
        mp.setattr(gdn_mod, "gdn_prefill_conv_supported", lambda *args, **kwargs: False)
        out_ref = _run_strided(ref_layer, cfg, meta, mixed_qkv, b, a)

    counts = _install_dispatch_spies(monkeypatch)
    new_layer = build_layer()
    out_new = _run_strided(new_layer, cfg, meta, mixed_qkv, b, a)

    assert counts["gdn_prefill_conv"] == 1
    assert counts["causal_conv1d_update"] == 1
    assert counts["packed_decode"] == (1 if enable_packed else 0)
    assert counts["sigmoid_gating"] == (0 if enable_packed else 1)
    assert torch.equal(mixed_qkv, qkv_orig)
    assert torch.equal(new_layer.kv_cache[0], ref_layer.kv_cache[0])
    assert not out_new.isnan().any()

    tol = 5e-3 if state_dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out_new, out_ref, atol=tol, rtol=tol)
    assert meta.non_spec_state_indices_tensor is not None
    in_batch = torch.zeros(ssm_init.shape[0], dtype=torch.bool, device=ssm_init.device)
    in_batch[meta.non_spec_state_indices_tensor.long()] = True
    torch.testing.assert_close(
        new_layer.kv_cache[1][in_batch],
        ref_layer.kv_cache[1][in_batch],
        atol=tol,
        rtol=tol,
    )
    assert torch.equal(new_layer.kv_cache[1][~in_batch], ssm_init[~in_batch])


@pytest.mark.parametrize(
    "seq_lens,is_prefilling,expected_decodes,expected_prefills",
    [
        ([1, 64, 128], [True, False, True], 0, 3),
        ([64, 1, 128], [False, True, True], 1, 2),
    ],
)
@torch.inference_mode()
def test_mixed_split_one_token_row_orderings(
    dist_init,
    monkeypatch,
    seq_lens,
    is_prefilling,
    expected_decodes,
    expected_prefills,
):
    """Both cold/stateful 1-token orderings take the expected branch."""
    cfg, _, meta, ref_layer, build_layer, _, _, mixed_qkv, b, a, _ = _make_mixed_case(
        seq_lens, [1, 1, 128], is_prefilling, seed=7
    )
    assert meta.num_decodes == expected_decodes
    assert meta.num_prefills == expected_prefills

    with monkeypatch.context() as mp:
        mp.setattr(gdn_mod, "gdn_prefill_conv_supported", lambda *args, **kwargs: False)
        out_ref = _run_strided(ref_layer, cfg, meta, mixed_qkv, b, a)

    counts = _install_dispatch_spies(monkeypatch)
    new_layer = build_layer()
    out_new = _run_strided(new_layer, cfg, meta, mixed_qkv, b, a)

    assert counts["gdn_prefill_conv"] == 1
    assert counts["causal_conv1d_update"] == (1 if expected_decodes > 0 else 0)
    assert counts["packed_decode"] == (1 if expected_decodes > 0 else 0)
    assert torch.equal(new_layer.kv_cache[0], ref_layer.kv_cache[0])
    torch.testing.assert_close(out_new, out_ref, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(
        new_layer.kv_cache[1], ref_layer.kv_cache[1], atol=5e-3, rtol=5e-3
    )


@torch.inference_mode()
def test_mixed_split_prefix_caching_checkpoint_export_and_resume(
    dist_init, monkeypatch
):
    """Export an internal prefill checkpoint during a mixed batch, then resume
    the suffix from the exported checkpoint slot."""
    device = torch.device("cuda")
    ckpt_block_size, ckpt_slot, num_decodes, prefill_len = 128, 6, 3, 200
    (
        cfg,
        builder,
        meta1,
        ref_layer,
        build_layer,
        _,
        _,
        qkv1,
        b1,
        a1,
        _,
    ) = _make_mixed_case(
        [64] * num_decodes + [prefill_len],
        [1] * num_decodes + [prefill_len],
        [False] * num_decodes + [True],
        enable_prefix_caching=True,
        block_size=ckpt_block_size,
        checkpoints={num_decodes: (ckpt_block_size, ckpt_slot)},
        seed=11,
    )
    assert meta1.checkpoint is not None
    assert meta1.num_decodes == num_decodes and meta1.num_prefills == 1

    batch2 = BatchSpec(
        seq_lens=[prefill_len], query_lens=[prefill_len - ckpt_block_size]
    )
    common2 = create_common_attn_metadata(
        batch2, ckpt_block_size, device, arange_block_indices=True
    )
    common2 = common2.replace(
        block_table_tensor=torch.full_like(common2.block_table_tensor, ckpt_slot),
        is_prefilling=torch.tensor([True], dtype=torch.bool),
    )
    with set_current_vllm_config(cfg):
        meta2 = builder.build(0, common2)
    assert meta2.num_decodes == 0 and meta2.num_prefills == 1
    assert meta2.has_initial_state is not None
    assert meta2.has_initial_state.tolist() == [True]

    qkv1_orig = qkv1.clone()
    suffix = slice(num_decodes + ckpt_block_size, None)
    qkv2, b2, a2 = qkv1[suffix], b1[suffix], a1[suffix]

    reset_workspace_manager()
    init_workspace_manager(device)
    try:
        with monkeypatch.context() as mp:
            mp.setattr(
                gdn_mod, "gdn_prefill_conv_supported", lambda *args, **kwargs: False
            )
            out1_ref = _run_strided(ref_layer, cfg, meta1, qkv1, b1, a1)
            ckpt_conv_ref = ref_layer.kv_cache[0][ckpt_slot].clone()
            ckpt_ssm_ref = ref_layer.kv_cache[1][ckpt_slot].clone()
            out2_ref = _run_strided(ref_layer, cfg, meta2, qkv2, b2, a2)

        counts = _install_dispatch_spies(monkeypatch)
        new_layer = build_layer()
        out1_new = _run_strided(new_layer, cfg, meta1, qkv1, b1, a1)
        assert counts["gdn_prefill_conv"] == 1
        assert counts["causal_conv1d_update"] == 1
        assert counts["packed_decode"] == 1
        assert torch.equal(qkv1, qkv1_orig)
        assert torch.equal(new_layer.kv_cache[0][ckpt_slot], ckpt_conv_ref)
        torch.testing.assert_close(
            new_layer.kv_cache[1][ckpt_slot], ckpt_ssm_ref, atol=5e-3, rtol=5e-3
        )

        out2_new = _run_strided(new_layer, cfg, meta2, qkv2, b2, a2)
        torch.testing.assert_close(out2_new, out2_ref, atol=5e-3, rtol=5e-3)
        torch.testing.assert_close(out2_new, out1_ref[suffix], atol=5e-3, rtol=5e-3)
        torch.testing.assert_close(out1_new, out1_ref, atol=5e-3, rtol=5e-3)
    finally:
        reset_workspace_manager()


@pytest.mark.parametrize("guard_kind", ["batch_invariant", "bf16_a_log", "replayssm"])
@torch.inference_mode()
def test_mixed_split_guards_and_replayssm_precedence(
    dist_init, monkeypatch, guard_kind
):
    """VLLM_BATCH_INVARIANT=1 and BF16 A_log skip both fused conv and packed
    decode; ReplaySSM keeps precedence over packed decode."""
    if guard_kind == "batch_invariant":
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    cfg, _, meta, layer, _, _, _, mixed_qkv, b, a, conv_dim = _make_mixed_case(
        [64, 64, 128], [1, 1, 128], [False, False, True], seed=19
    )
    qkv_orig = mixed_qkv.clone()
    replay_calls = 0

    if guard_kind == "bf16_a_log":
        layer.A_log.data = layer.A_log.data.to(torch.bfloat16)
    elif guard_kind == "replayssm":
        layer.use_replayssm = True
        layer._plans_replayssm_decode = False

        def _fake_replayssm(decode_conv_out, a_d, b_d, indices, out_d, attn_meta):
            nonlocal replay_calls
            assert decode_conv_out.is_contiguous()
            assert decode_conv_out.shape == (2, conv_dim)
            replay_calls += 1
            out_d.fill_(0.25)

        monkeypatch.setattr(layer, "_replayssm_decode", _fake_replayssm)

    counts = _install_dispatch_spies(monkeypatch)
    out = _run_strided(layer, cfg, meta, mixed_qkv, b, a)
    assert not out.isnan().any()
    assert torch.equal(mixed_qkv, qkv_orig)
    assert counts["packed_decode"] == 0
    if guard_kind == "replayssm":
        assert replay_calls == 1
        assert counts["gdn_prefill_conv"] == 1
        assert counts["causal_conv1d_update"] == 1
        assert counts["sigmoid_gating"] == 0
        assert torch.all(out[:2] == 0.25)
    else:
        assert counts["gdn_prefill_conv"] == 0
        assert counts["sigmoid_gating"] == 1
        assert counts["causal_conv1d_update"] == (
            1 if guard_kind == "batch_invariant" else 0
        )
