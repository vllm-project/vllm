# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

import vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp as mtp_ops  # noqa: E501
import vllm.third_party.flash_linear_attention.ops.fused_recurrent_replayssm as replayssm_ops  # noqa: E501
from vllm.model_executor.layers.mamba import checkpoint as checkpoint_ops
from vllm.model_executor.layers.mamba.ops import gdn_replayssm
from vllm.model_executor.warmup.qwen_triton_warmup import (
    _FLA_POST_CONV_WARMUP_LENGTHS,
    _QwenGDNWarmupConfig,
    _warm_causal_conv1d_fwd_kernel,
    _warm_fused_gdn_decode_post_conv_mtp_kernel,
    _warm_fused_post_conv_kernel,
    _warm_gated_rms_norm_kernel,
    _warm_gdn_replayssm_verify_kernel,
    _warm_prefill_checkpoint_export_kernel,
    _warm_replayssm_decode_kernel,
    _warm_state_gather_scatter_kernels,
)
from vllm.platforms import current_platform
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


def _cuda_gdn_config() -> _QwenGDNWarmupConfig:
    h, hv, k, v = 2, 2, 16, 16
    conv_kernel_size = 4
    conv_dim = 2 * h * k + hv * v
    device = torch.device("cuda")
    conv_state = torch.empty(
        (8, conv_dim, conv_kernel_size - 1),
        dtype=torch.bfloat16,
        device=device,
    )
    return _QwenGDNWarmupConfig(
        h=h,
        hv=hv,
        k=k,
        v=v,
        conv_kernel_size=conv_kernel_size,
        conv_state=conv_state,
        conv_dtype=conv_state.dtype,
        norm_weight_dtype=torch.bfloat16,
        norm_before_gate=True,
        norm_activation="silu",
        a_log=torch.zeros(hv, dtype=torch.float32, device=device),
        dt_bias=torch.zeros(hv, dtype=torch.float32, device=device),
        state_stride_token=hv * v * k,
        state_dtype=torch.float32,
    )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA is required")
def test_qwen_gdn_prefill_warmup_kernels_compile_on_gpu() -> None:
    config = _cuda_gdn_config()
    device = torch.device("cuda")
    _warm_gated_rms_norm_kernel(
        device, config, max_num_tokens=16, x_dtype=config.conv_dtype
    )
    _warm_causal_conv1d_fwd_kernel(device, config)
    _warm_fused_post_conv_kernel(device, config)
    _warm_state_gather_scatter_kernels(device, config)
    assert _FLA_POST_CONV_WARMUP_LENGTHS == (1, 2, 16)
    torch.accelerator.synchronize(device)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm-only Triton kernel")
@pytest.mark.parametrize("max_num_reqs", [1, 1024])
def test_qwen_gdn_fused_mtp_warmup_covers_reachable_tile_sizes(
    max_num_reqs: int,
) -> None:
    """The MTP decode warmup compiles every V tile size the wrapper can pick
    for up to max_num_reqs requests."""
    k = v = 128
    config = replace(
        _cuda_gdn_config(),
        k=k,
        v=v,
        state_stride_token=2 * v * k,
        fused_spec_decode=True,
    )
    device = torch.device("cuda")
    kernel = mtp_ops.fused_gdn_decode_post_conv_mtp_triton
    with patch.object(
        mtp_ops, "fused_gdn_decode_post_conv_mtp_triton", wraps=kernel
    ) as wrapped:
        _warm_fused_gdn_decode_post_conv_mtp_kernel(
            device,
            config,
            torch.bfloat16,
            num_spec_tokens=3,
            max_num_reqs=max_num_reqs,
        )
    torch.accelerator.synchronize(device)

    num_cus = num_compute_units(device.index)
    tiles = set()
    for call in wrapped.call_args_list:
        num_reqs = call.kwargs["cu_seqlens"].numel() - 1
        assert num_reqs <= max_num_reqs
        heads = num_reqs * config.hv
        tiles.add(32 if heads < num_cus else 64 if heads <= 4 * num_cus else v)
    assert tiles == ({32} if max_num_reqs == 1 else {32, 64, v})


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA is required")
@pytest.mark.parametrize("recurrent_rows", [True, False])
def test_qwen_gdn_checkpoint_export_warmup_covers_serving_launch(
    recurrent_rows: bool,
) -> None:
    """After the warmup, exporting a prefill's checkpoints compiles nothing,
    with the checkpoint states in plan order (FlashInfer prefill, an int64 row
    map sliced out of the plan tensor) or one per row."""
    device = torch.device("cuda")
    exporter = checkpoint_ops.MambaPrefillCheckpointExporter(state_len=3)
    config = replace(
        _cuda_gdn_config(),
        checkpoint_exporter=exporter,
        checkpoint_recurrent_rows=recurrent_rows,
    )
    kernel = checkpoint_ops.store_cache_checkpoints_kernel

    def num_compiled() -> int:
        return sum(len(cache[0]) for cache in kernel.device_caches.values())

    _warm_prefill_checkpoint_export_kernel(device, config)
    compiled = num_compiled()

    # Two prefills of 200 and 150 tokens behind a decode row, a checkpoint each.
    query_lens = [1, 200, 150]
    num_slots = config.conv_state.shape[0]
    conv_state = torch.zeros_like(config.conv_state)
    ssm_state = torch.zeros(
        num_slots, config.hv, config.v, config.k, dtype=torch.float32, device=device
    )
    raw_qkv = torch.randn(
        sum(query_lens), config.conv_dim, dtype=config.conv_dtype, device=device
    )
    states = torch.randn(4, config.hv, config.v, config.k, device=device)
    cu_seqlens = torch.tensor([0, 1, 201, 351], dtype=torch.int32, device=device)
    plan = torch.tensor([0, 64, 128, 0, 2, 1], dtype=torch.int64, device=device)
    exporter.export(
        checkpoint_ops.MambaPrefillCheckpointMetadata(
            checkpoint_offsets=torch.tensor(
                [0, 128, 64], dtype=torch.int32, device=device
            ),
            state_indices=torch.tensor(
                [NULL_BLOCK_ID, 5, 3], dtype=torch.int32, device=device
            ),
        ),
        raw_qkv=raw_qkv,
        conv_state=conv_state,
        cu_seqlens=cu_seqlens,
        recurrent_checkpoint=states,
        recurrent_state=ssm_state,
        recurrent_rows=plan[3:] if recurrent_rows else None,
    )
    torch.accelerator.synchronize(device)
    assert num_compiled() == compiled
    rows = [0, 2, 1] if recurrent_rows else [0, 1, 2]
    for row, slot, end in ((1, 5, 1 + 128), (2, 3, 201 + 64)):
        torch.testing.assert_close(ssm_state[slot], states[rows[row]])
        torch.testing.assert_close(conv_state[slot], raw_qkv[end - 3 : end].t())
    assert not ssm_state[NULL_BLOCK_ID].any()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA grouped norm path")
@pytest.mark.parametrize("tp_size", [1, 2])
def test_gated_rms_norm_warmup_covers_strided_gate(tp_size: int) -> None:
    """RMSNormGated reads Flash-Next's gate from packed QKVZ without compiling
    after the warmup."""
    import vllm.model_executor.layers.layernorm  # noqa: F401
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
        layer_norm_fwd_kernel,
    )

    device = torch.device("cuda")
    h, hv, v, max_num_tokens = 16 // tp_size, 48 // tp_size, 128, 64
    config = replace(
        _cuda_gdn_config(), h=h, hv=hv, k=128, v=v, norm_activation="sigmoid"
    )
    kernel = layer_norm_fwd_kernel.fn

    def num_compiled() -> int:
        return sum(len(cache[0]) for cache in kernel.device_caches.values())

    kernel.device_caches.clear()
    _warm_gated_rms_norm_kernel(device, config, max_num_tokens, config.conv_dtype)
    warmed = num_compiled()
    assert warmed > 0

    weight = torch.ones(v, dtype=config.norm_weight_dtype, device=device)
    for n in (1, 4, 8, 16, 33, max_num_tokens):
        qkvz = torch.zeros(
            n, config.conv_dim + hv * v, dtype=config.conv_dtype, device=device
        )
        gate = qkvz[:, config.conv_dim :].view(n, hv, v)
        torch.ops.vllm.fla_rms_norm_gated(
            torch.zeros_like(gate, memory_format=torch.contiguous_format),
            gate,
            weight,
            1e-6,
            None,
            config.norm_before_gate,
            config.norm_activation,
        )
    torch.accelerator.synchronize(device)
    assert num_compiled() == warmed


def _num_compiled_replayssm_kernels() -> int:
    kernel = replayssm_ops.fused_recurrent_gated_delta_rule_replayssm_kernel
    return sum(len(cache[0]) for cache in kernel.device_caches.values())


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA is required")
@pytest.mark.parametrize("ring_dtype", [torch.float32, torch.float16])
def test_qwen_gdn_replayssm_warmup_covers_serving_launches(
    ring_dtype: torch.dtype,
) -> None:
    """After the warmup, ReplaySSM decode at any request count with either
    `mixed_qkv` layout (packed QKVZ view or contiguous slice) and contiguous or
    strided state indices compiles nothing: the launch config follows the
    request count."""
    h, hv, k, v, ring_len, max_num_reqs = 2, 32, 128, 128, 16, 128
    device = torch.device("cuda")
    state = torch.zeros(2, hv, v, k, dtype=torch.float32, device=device)
    cache = (
        state,
        torch.zeros(2, hv, ring_len, v, dtype=ring_dtype, device=device),
        torch.zeros(2, h, ring_len, k, dtype=ring_dtype, device=device),
        torch.zeros(2, hv, ring_len, dtype=torch.float32, device=device),
    )
    config = replace(
        _cuda_gdn_config(),
        h=h,
        hv=hv,
        k=k,
        v=v,
        a_log=torch.zeros(hv, dtype=torch.float32, device=device),
        dt_bias=torch.zeros(hv, dtype=torch.float32, device=device),
        state_stride_token=state.stride(0),
        replayssm_cache=cache,
    )
    _warm_replayssm_decode_kernel(device, config, torch.bfloat16, max_num_reqs)
    num_compiled = _num_compiled_replayssm_kernels()

    for num_reqs in (1, 2, 6, 7, 64, 96, 97, max_num_reqs):
        qkvz = torch.zeros(
            num_reqs, config.conv_dim + hv * v, dtype=torch.bfloat16, device=device
        )
        ba = torch.zeros(num_reqs, 2 * hv, dtype=torch.bfloat16, device=device)
        b, a = ba.chunk(2, dim=-1)
        packed_qkv = qkvz[:, : config.conv_dim]
        block_table = torch.zeros(num_reqs, 4, dtype=torch.int32, device=device)
        for mixed_qkv, indices in (
            (packed_qkv, block_table[:, 0].contiguous()),
            (packed_qkv.contiguous(), block_table[:, 0]),
        ):
            replayssm_ops.fused_recurrent_gated_delta_rule_replayssm(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=config.a_log,
                dt_bias=config.dt_bias,
                scale=k**-0.5,
                initial_state=state,
                d_cache=cache[1],
                k_cache=cache[2],
                g_cache=cache[3],
                out=torch.empty(
                    num_reqs, 1, hv, v, dtype=torch.bfloat16, device=device
                ),
                ssm_state_indices=indices,
                write_pos=torch.zeros(num_reqs, dtype=torch.int32, device=device),
                is_flush=torch.zeros(num_reqs, dtype=torch.int8, device=device),
                use_qk_l2norm_in_kernel=True,
            )
    torch.accelerator.synchronize(device)
    assert _num_compiled_replayssm_kernels() == num_compiled


def _num_compiled_gdn_verify_kernels() -> int:
    return sum(
        len(cache[0])
        for kernel in (
            gdn_replayssm._gdn_replayssm_verify_kernel,
            gdn_replayssm._gdn_replayssm_verify_fp32_kernel,
        )
        for cache in kernel.device_caches.values()
    )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA is required")
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("num_spec_tokens", [3, 7])
def test_qwen_gdn_replayssm_verify_warmup_covers_every_variant(
    state_dtype: torch.dtype, num_spec_tokens: int
) -> None:
    """After the warmup, ReplaySSM verify at any request count with either
    `mixed_qkv` layout and contiguous or strided slot indices compiles nothing:
    the warmup compiles every kernel and launch config
    `gdn_replayssm_verify_variant` selects."""
    h, hv, k, v, window, max_num_reqs = 16, 32, 128, 128, 16, 64
    tokens_per_req = num_spec_tokens + 1
    ring_len = window + tokens_per_req
    device = torch.device("cuda")
    state = torch.zeros(2, hv, v, k, dtype=state_dtype, device=device)
    trackers = torch.zeros(2, 6, dtype=torch.int32, device=device)
    verify_cache = (
        state,
        torch.zeros(2, hv, ring_len, v, dtype=state_dtype, device=device),
        torch.zeros(2, h, ring_len, k, dtype=state_dtype, device=device),
        torch.zeros(2, hv, ring_len, dtype=torch.float32, device=device),
        trackers[:, 0],
        trackers[:, 1],
    )
    config = replace(
        _cuda_gdn_config(),
        h=h,
        hv=hv,
        k=k,
        v=v,
        a_log=torch.zeros(hv, dtype=torch.float32, device=device),
        dt_bias=torch.zeros(hv, dtype=torch.float32, device=device),
        state_stride_token=state.stride(0),
        state_dtype=state_dtype,
        replayssm_verify=verify_cache,
        replayssm_buffer_len=window,
    )
    _warm_gdn_replayssm_verify_kernel(
        device, config, torch.bfloat16, num_spec_tokens, max_num_reqs
    )
    num_compiled = _num_compiled_gdn_verify_kernels()

    for num_reqs in range(1, max_num_reqs + 1):
        num_tokens = num_reqs * tokens_per_req
        qkvz = torch.zeros(
            num_tokens, config.conv_dim + hv * v, dtype=torch.bfloat16, device=device
        )
        ba = torch.zeros(num_tokens, 2 * hv, dtype=torch.bfloat16, device=device)
        b, a = ba.chunk(2, dim=-1)
        packed_qkv = qkvz[:, : config.conv_dim]
        # Serving passes a column of the spec state indices.
        block_table = torch.full(
            (num_reqs, tokens_per_req), NULL_BLOCK_ID, dtype=torch.int32, device=device
        )
        for mixed_qkv, a_rows, b_rows, indices in (
            (packed_qkv, a, b, block_table[:, 0]),
            (
                packed_qkv.contiguous(),
                a.contiguous(),
                b.contiguous(),
                block_table[:, 0].contiguous(),
            ),
        ):
            gdn_replayssm.gdn_replayssm_verify(
                mixed_qkv,
                a_rows,
                b_rows,
                config.a_log,
                config.dt_bias,
                *verify_cache,
                indices,
                torch.arange(
                    0,
                    num_tokens + 1,
                    tokens_per_req,
                    dtype=torch.int32,
                    device=device,
                ),
                torch.empty(num_tokens, hv, v, dtype=torch.bfloat16, device=device),
                max_query_len=tokens_per_req,
                logical_window=window,
                scale=k**-0.5,
            )
    torch.accelerator.synchronize(device)
    assert _num_compiled_gdn_verify_kernels() == num_compiled
