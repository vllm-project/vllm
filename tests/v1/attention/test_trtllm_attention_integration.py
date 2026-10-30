# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integration tests for TRTLLM gen-full attention through FlashInfer."""

import dataclasses
import math
import unittest.mock
from functools import partial

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from tests.kernels.attention.test_trtllm_kvfp8_dequant import make_random_kv_cache
from tests.v1.attention.test_attention_backends import create_and_prepopulate_kv_cache
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import (
    AttentionConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_nvfp4_kv_head_dim_512
from vllm.utils.torch_utils import (
    is_strictly_contiguous,
    nvfp4_kv_cache_full_dim,
    set_random_seed,
)
from vllm.v1.attention.backends.utils import PerLayerParameters
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout, KVQuantMode

if not current_platform.is_device_capability_family(100):
    pytest.skip(
        "TRTLLM integration tests require NVIDIA Blackwell (SM100).",
        allow_module_level=True,
    )

from vllm.v1.attention.backends.flashinfer import (  # noqa: E402
    FlashInferDecodeKernel,
    FlashInferImpl,
    FlashInferMetadata,
    FlashInferMetadataBuilder,
    FlashInferTrtllmAPIDecode,
    TRTLLMPrefill,
    trtllm_prefill_attn_kvfp8_dequant,
)


class MockAttentionLayer(torch.nn.Module):
    """Minimal mock of an attention layer for testing."""

    def __init__(self, device: torch.device):
        super().__init__()
        self._q_scale = torch.tensor(2.0, device=device)
        self._k_scale = torch.tensor(3.0, device=device)
        self._v_scale = torch.tensor(4.0, device=device)
        self._q_scale_float = 2.0
        self._k_scale_float = 3.0
        self._v_scale_float = 4.0
        self._o_scale_float = None


MODEL = "Qwen/Qwen2.5-0.5B"
MODEL_NVFP4 = "Qwen/Qwen3-4B"  # nvfp4 needs head_dim >= 128 (or 80)
BLOCK_SIZE = 16
NUM_GPU_BLOCKS = 8192
# Relative L2 error of the head_dim 512 NVFP4 path against the BF16 reference:
# 0.138-0.143 measured on B300 (NVFP4 K/V and FP8 Q); zeroed output gives 1.0.
NVFP4_HEAD_DIM_512_MAX_REL_ERR = 0.2
DEVICE_TYPE = current_platform.device_type

BATCH_SPECS = {
    "decode_only": BatchSpec(
        seq_lens=[128, 256, 512],
        query_lens=[1, 1, 1],
    ),
    "prefill_only": BatchSpec(
        seq_lens=[64, 128, 256],
        query_lens=[16, 32, 16],
    ),
    "mixed": BatchSpec(
        seq_lens=[128, 256, 512, 128],
        query_lens=[1, 1, 8, 16],
    ),
}


def _mock_get_per_layer_parameters(
    vllm_config, layer_names, impl_cls, head_size=None, window_left=-1
):
    head_size = head_size or vllm_config.model_config.get_head_size()
    return {
        name: PerLayerParameters(
            window_left=window_left,
            logits_soft_cap=0.0,
            sm_scale=1.0 / (head_size**0.5),
        )
        for name in layer_names
    }


@pytest.mark.parametrize(
    "block_size,num_prefills,has_host_lengths,quantize_query",
    [
        (16, 1, True, False),
        (64, 2, True, False),
        (128, 2, True, False),
        (16, 2, False, False),
        (16, 2, True, True),
    ],
)
@torch.inference_mode()
def test_prefill_dequant_scratch_ignores_unused_capacity(
    block_size, num_prefills, has_host_lengths, quantize_query, monkeypatch
):
    """Bound scratch by attended prefill KV, including cached prefixes."""
    device = torch.device("cuda")
    config = create_vllm_config(model_name=MODEL, max_model_len=32768)
    config.cache_config.cache_dtype = "fp8"
    config.cache_config.kv_cache_layout = "LBHNC"
    config.attention_config.use_trtllm_attention = True
    config.attention_config.disable_flashinfer_q_quantization = not quantize_query
    monkeypatch.setattr(
        "vllm.v1.attention.backends.flashinfer.get_per_layer_parameters",
        _mock_get_per_layer_parameters,
    )
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    kv_cache, scale = make_random_kv_cache(32, 2, block_size, 64)
    batch = BatchSpec(
        seq_lens=[1024] + [17, 65][-num_prefills:],
        query_lens=[1] + [2, 8][-num_prefills:],
    )
    common = create_common_attn_metadata(batch, block_size, device)
    if not has_host_lengths:
        common.seq_lens_cpu_upper_bound = None
    live_pages = ((65 if has_host_lengths else 1024) + block_size - 1) // block_size
    with set_current_vllm_config(config):
        builder = FlashInferMetadataBuilder(spec, ["layer.0"], config, device)
        for capacity in (64, 256):
            # Unused columns can contain nonzero page IDs.
            common.block_table_tensor = torch.randint(
                1, 32, (batch.batch_size, capacity), dtype=torch.int32, device=device
            )
            metadata = builder.build(0, common)
            assert isinstance(metadata.prefill, TRTLLMPrefill)
            table = metadata.prefill.block_tables
            assert is_strictly_contiguous(table)
            assert (metadata.q_data_type_prefill == current_platform.fp8_dtype()) == (
                quantize_query
            )
            if not quantize_query:
                converted, _ = trtllm_prefill_attn_kvfp8_dequant(
                    kv_cache, table, scale, scale, metadata.q_data_type_prefill
                )
                assert converted.shape[0] == num_prefills * live_pages + 1
            width = capacity if quantize_query else live_pages
            torch.testing.assert_close(table, common.block_table_tensor[1:, :width])


def _create_nvfp4_hnd_kv_cache(
    k_contexts,
    v_contexts,
    block_size,
    num_kv_heads,
    head_size,
    dtype,
    device,
    num_blocks,
    common_attn_metadata,
    kv_scale_val,
):
    """Create an nvfp4 KV cache by quantizing bf16 context via
    reshape_and_cache_flash, using the same block-table layout as
    create_and_prepopulate_kv_cache.

    The returned tensor is dtype `uint8` with head-group layout
      `(num_blocks, 2 * num_kv_heads, block_size, full_dim)`
    where K heads occupy the first `num_kv_heads` heads and V heads the second.
    Each `full_dim = head_size // 2 + head_size // 16` block packs two regions:
      - **FP4 data** (`head_size // 2` bytes): pairs of E2M1 values,
        two per byte.
      - **FP8 block scales** (`head_size // 16` bytes): one E4M3
        scale per 16-element block.

    Args:
        k_contexts: List of key context tensors, one per sequence.
        v_contexts: List of value context tensors, one per sequence.
        block_size: Number of tokens per cache block.
        num_kv_heads: Number of key/value heads.
        head_size: Head dimension (must be divisible by 16).
        dtype: Source data type for the bf16 intermediate cache.
        device: Target device.
        num_blocks: Total number of blocks to allocate.
        common_attn_metadata: Metadata containing block tables and
            sequence lengths.
        kv_scale_val: Scalar float used as both k_scale and v_scale
            during quantization.

    Returns:
        `torch.Tensor`: The nvfp4 kv_cache tensor (uint8, LBHNC-strided).

    """
    # First create a bf16 cache so block tables are populated.
    bf16_cache = create_and_prepopulate_kv_cache(
        k_contexts,
        v_contexts,
        block_size,
        num_kv_heads,
        head_size,
        dtype,
        device,
        num_blocks,
        common_attn_metadata,
        layout=KVCacheLayout.LBHNC,
    )

    # (num_blocks, 2 * num_kv_heads, block_size, full_dim) — K heads first, then V heads
    full_dim = nvfp4_kv_cache_full_dim(head_size)
    nvfp4_cache = torch.zeros(
        (num_blocks, 2 * num_kv_heads, block_size, full_dim),
        dtype=torch.uint8,
        device=device,
    )
    k_cache, v_cache = nvfp4_cache.split(num_kv_heads, dim=1)

    # Flatten bf16 context into tokens and quantize via reshape_and_cache_flash.
    # bf16_cache is (B, H, N, 2*hs); split K/V on the content dim.
    block_table = common_attn_metadata.block_table_tensor
    seq_lens = common_attn_metadata.seq_lens.cpu()
    query_lens = (
        common_attn_metadata.query_start_loc_cpu[1:]
        - common_attn_metadata.query_start_loc_cpu[:-1]
    )
    kv_scale_t = torch.tensor(kv_scale_val, dtype=torch.float32, device=device)

    for i in range(len(k_contexts)):
        ctx_len = int(seq_lens[i]) - int(query_lens[i])
        if ctx_len == 0:
            continue
        # Gather context tokens from the bf16 cache using block table.
        n_ctx_blocks = (ctx_len + block_size - 1) // block_size
        blocks = block_table[i, :n_ctx_blocks]
        k_ctx = (
            bf16_cache[blocks, :, :, :head_size]
            .transpose(1, 2)
            .reshape(-1, num_kv_heads, head_size)[:ctx_len]
            .contiguous()
        )
        v_ctx = (
            bf16_cache[blocks, :, :, head_size:]
            .transpose(1, 2)
            .reshape(-1, num_kv_heads, head_size)[:ctx_len]
            .contiguous()
        )
        # Build slot mapping for these context tokens.
        token_offsets = torch.arange(ctx_len, device=device)
        block_indices = token_offsets // block_size
        intra_offsets = token_offsets % block_size
        slots = block_table[i, block_indices] * block_size + intra_offsets
        # reshape_and_cache_flash expects (B, N, H, D) cache views.
        torch.ops._C_cache_ops.reshape_and_cache_flash(
            k_ctx,
            v_ctx,
            k_cache.transpose(1, 2),
            v_cache.transpose(1, 2),
            slots,
            "nvfp4",
            kv_scale_t,
            kv_scale_t,
        )

    return nvfp4_cache


def _run_trtllm_integration(
    batch_spec,
    kv_cache_dtype="auto",
    model_name=MODEL,
    head_size=None,
    block_size=BLOCK_SIZE,
    num_spec_tokens=0,
    sliding_window=None,
):
    """Run TRTLLM attention through the full FlashInfer pipeline
    and compare against an SDPA reference. Returns the output."""
    set_random_seed(42)
    device = torch.device(f"{DEVICE_TYPE}:0")

    vllm_config = create_vllm_config(
        model_name=model_name,
        max_model_len=max(batch_spec.seq_lens),
        block_size=block_size,
        num_gpu_blocks=NUM_GPU_BLOCKS,
    )
    vllm_config.attention_config.use_trtllm_attention = True
    vllm_config.cache_config.cache_dtype = kv_cache_dtype
    if num_spec_tokens:
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=num_spec_tokens
        )

    num_q_heads = vllm_config.model_config.get_num_attention_heads(
        vllm_config.parallel_config
    )
    num_kv_heads = vllm_config.model_config.get_num_kv_heads(
        vllm_config.parallel_config
    )
    head_size = head_size or vllm_config.model_config.get_head_size()
    dtype = vllm_config.model_config.dtype
    scale = 1.0 / (head_size**0.5)

    # 1. Generate data and compute SDPA reference
    all_q, all_k, all_v = [], [], []
    all_sdpa_out = []
    k_contexts, v_contexts = [], []

    for i in range(batch_spec.batch_size):
        s_len = batch_spec.seq_lens[i]
        q_len = batch_spec.query_lens[i]
        ctx_len = s_len - q_len

        q = torch.randn(q_len, num_q_heads, head_size, dtype=dtype, device=device)
        k_full = torch.randn(s_len, num_kv_heads, head_size, dtype=dtype, device=device)
        v_full = torch.randn(s_len, num_kv_heads, head_size, dtype=dtype, device=device)

        # SDPA reference (N=1, H, L, D)
        q_sdpa = q.unsqueeze(0).transpose(1, 2)
        k_sdpa = k_full.unsqueeze(0).transpose(1, 2)
        v_sdpa = v_full.unsqueeze(0).transpose(1, 2)

        if num_q_heads != num_kv_heads:
            repeats = num_q_heads // num_kv_heads
            k_sdpa = k_sdpa.repeat_interleave(repeats, dim=1)
            v_sdpa = v_sdpa.repeat_interleave(repeats, dim=1)

        def causal_mask_mod(b, h, q_idx, kv_idx, *, context_len):
            causal = (q_idx + context_len) >= kv_idx
            if sliding_window is None:
                return causal
            return causal & ((q_idx + context_len - kv_idx) < sliding_window)

        mask_fn = partial(causal_mask_mod, context_len=ctx_len)
        block_mask = create_block_mask(
            mask_fn, B=None, H=None, Q_LEN=q_len, KV_LEN=s_len, device=device
        )
        sdpa_out = flex_attention(
            q_sdpa,
            k_sdpa,
            v_sdpa,
            block_mask=block_mask,
            scale=scale,
            enable_gqa=True,
        )
        all_sdpa_out.append(sdpa_out.transpose(1, 2).squeeze(0))

        all_q.append(q)
        all_k.append(k_full[ctx_len:])
        all_v.append(v_full[ctx_len:])
        k_contexts.append(k_full[:ctx_len])
        v_contexts.append(v_full[:ctx_len])

    query_vllm = torch.cat(all_q, dim=0)
    key_vllm = torch.cat(all_k, dim=0)
    value_vllm = torch.cat(all_v, dim=0)
    sdpa_output = torch.cat(all_sdpa_out, dim=0)

    common_attn_metadata = create_common_attn_metadata(batch_spec, block_size, device)

    # 2. Create HND KV cache
    is_nvfp4 = kv_cache_dtype == "nvfp4"
    if is_nvfp4:
        # Compute a global scale from the context data.
        all_ctx = torch.cat(k_contexts + v_contexts, dim=0)
        kv_scale_val = (all_ctx.abs().amax() / 448.0).item()
        kv_cache = _create_nvfp4_hnd_kv_cache(
            k_contexts,
            v_contexts,
            block_size,
            num_kv_heads,
            head_size,
            dtype,
            device,
            NUM_GPU_BLOCKS,
            common_attn_metadata,
            kv_scale_val,
        )
    else:
        kv_scale_val = 1.0
        kv_cache = create_and_prepopulate_kv_cache(
            k_contexts,
            v_contexts,
            block_size,
            num_kv_heads,
            head_size,
            dtype,
            device,
            NUM_GPU_BLOCKS,
            common_attn_metadata,
            layout=KVCacheLayout.LBHNC,
        )

    # 3. Run through FlashInfer with TRTLLM enabled
    vllm_config.cache_config.kv_cache_layout = "LBHNC"

    is_nvfp4 = kv_cache_dtype == "nvfp4"
    kv_quant_mode = KVQuantMode.NVFP4 if is_nvfp4 else KVQuantMode.NONE
    spec_dtype = torch.uint8 if is_nvfp4 else dtype
    spec_kwargs = dict(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=spec_dtype,
        kv_quant_mode=kv_quant_mode,
    )
    # The sliding window comes from the layers (mocked per-layer parameters),
    # not the spec, since the KV allocation policy moved out of KVCacheSpecs.
    kv_cache_spec = AttentionSpec(**spec_kwargs)
    # NVFP4 KV that decodes on PrimTS and prefills on an FP8 copy.
    prims_ts = is_nvfp4 and (head_size == 512 or sliding_window is not None)
    layer_names = ["test_layer_0"]

    with (
        set_current_vllm_config(vllm_config),
        unittest.mock.patch(
            "vllm.utils.flashinfer.supports_trtllm_attention",
            return_value=True,
        ),
        unittest.mock.patch(
            "vllm.v1.attention.backends.flashinfer.get_per_layer_parameters",
            partial(
                _mock_get_per_layer_parameters,
                head_size=head_size,
                window_left=-1 if sliding_window is None else sliding_window - 1,
            ),
        ),
    ):
        builder = FlashInferMetadataBuilder(
            kv_cache_spec, layer_names, vllm_config, device
        )
        attn_metadata = builder.build(
            common_prefix_len=0,
            common_attn_metadata=common_attn_metadata,
        )

        # Verify the correct TRTLLM metadata types were produced.
        decode_threshold = 1 + num_spec_tokens
        has_prefills = any(ql > decode_threshold for ql in batch_spec.query_lens)
        has_decodes = any(ql <= decode_threshold for ql in batch_spec.query_lens)

        if has_prefills:
            assert isinstance(attn_metadata.prefill, TRTLLMPrefill), (
                f"Expected TRTLLMPrefill, got {type(attn_metadata.prefill)}"
            )
        if has_decodes:
            assert isinstance(attn_metadata.decode, FlashInferTrtllmAPIDecode), (
                f"Expected FlashInferTrtllmAPIDecode, got {type(attn_metadata.decode)}"
            )
            expected_kernel = (
                FlashInferDecodeKernel.PRIMS_TS
                if prims_ts
                else FlashInferDecodeKernel.TRTLLM_GEN
            )
            assert attn_metadata.decode.kernel == expected_kernel

        impl = FlashInferImpl(
            num_heads=num_q_heads,
            head_size=head_size,
            scale=scale,
            num_kv_heads=num_kv_heads,
            alibi_slopes=None,
            sliding_window=sliding_window,
            kv_cache_dtype=kv_cache_dtype,
        )

        mock_layer = MockAttentionLayer(device)
        if is_nvfp4:
            # For nvfp4, k_scale/v_scale are the global quantization
            # scales (amax/448) used by reshape_and_cache_flash.
            kv_scale_t = torch.tensor(kv_scale_val, dtype=torch.float32, device=device)
            mock_layer._k_scale = kv_scale_t
            mock_layer._v_scale = kv_scale_t
            mock_layer._k_scale_float = kv_scale_val
            mock_layer._v_scale_float = kv_scale_val
        output = torch.empty_like(query_vllm)

        impl.do_kv_cache_update(
            mock_layer,
            key_vllm,
            value_vllm,
            kv_cache,
            common_attn_metadata.slot_mapping,
        )

        # nvfp4 trtllm kernel requires FP8 queries. In the real
        # pipeline the attention layer handles this; here we
        # quantize manually.
        if is_nvfp4:
            finfo = torch.finfo(torch.float8_e4m3fn)
            q_amax = query_vllm.abs().amax().clamp(min=1e-12)
            q_s = (finfo.max / q_amax * 0.1).item()
            query_vllm = (
                (query_vllm * q_s).clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn)
            )
            mock_layer._q_scale = torch.tensor(
                1.0 / q_s, dtype=torch.float32, device=device
            )
            mock_layer._q_scale_float = 1.0 / q_s

        output = impl.forward(
            mock_layer,
            query_vllm,
            key_vllm,
            value_vllm,
            kv_cache,
            attn_metadata,
            output=output,
        )

    # 4. Compare against SDPA reference
    if prims_ts:
        # Every reference value is below 1, so atol=1 would accept any output.
        ref = sdpa_output.float()
        rel_err = ((output.float() - ref).norm() / ref.norm()).item()
        assert rel_err < NVFP4_HEAD_DIM_512_MAX_REL_ERR, rel_err
        return output
    if is_nvfp4:
        atol, rtol = 1.0, 1.0  # nvfp4 has higher quantization error
    else:
        atol, rtol = 1e-2, 1e-2
    torch.testing.assert_close(output, sdpa_output, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "batch_spec_name",
    list(BATCH_SPECS.keys()),
)
@torch.inference_mode()
def test_trtllm_gen_full_attention_integration(batch_spec_name: str):
    """Test TRTLLM gen-full attention through the full FlashInfer
    MetadataBuilder.build() -> FlashInferImpl.forward() pipeline,
    with real TRTLLM kernels on Blackwell."""
    _run_trtllm_integration(BATCH_SPECS[batch_spec_name])


@torch.inference_mode()
def test_trtllm_gen_decode_uses_decode_query_scale() -> None:
    """Decode restores the FP8 Q scale when prefill Q uses BF16 as in DCP."""
    device = torch.device("cuda")
    num_heads, head_size = 8, 128
    scale = head_size**-0.5
    query = torch.zeros((1, num_heads, head_size), dtype=torch.bfloat16, device=device)
    query[..., 0] = 2.0
    cache = torch.zeros((2, 1, BLOCK_SIZE, 2 * head_size), device=device)
    cache[1, 0, 1, 0] = 2.0
    cache[1, 0, 1, head_size:] = 1.0
    cache = cache.to(torch.float8_e4m3fn)
    metadata = FlashInferMetadata(
        kv_cache_layout=KVCacheLayout.LBHNC,
        num_actual_tokens=1,
        q_data_type_prefill=torch.bfloat16,
        q_data_type_decode=torch.float8_e4m3fn,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=0,
        num_prefill_tokens=0,
        causal=True,
        prefill=None,
        decode=FlashInferTrtllmAPIDecode(
            kernel=FlashInferDecodeKernel.TRTLLM_GEN,
            block_tables=torch.tensor([[1]], dtype=torch.int32, device=device),
            seq_lens=torch.tensor([2], dtype=torch.int32, device=device),
            max_seq_len=2,
        ),
    )
    config = VllmConfig(
        attention_config=AttentionConfig(flashinfer_paged_backend="trtllm-gen"),
    )
    layer = MockAttentionLayer(device)
    with set_current_vllm_config(config):
        impl = FlashInferImpl(num_heads, head_size, scale, 1, None, None, "fp8")
        output = impl.forward(
            layer, query, None, None, cache, metadata, torch.empty_like(query)
        )

    # The two logits are 0 and (Q * dequantized K) * scale = 2 * (2 * 3) * scale.
    # Only the second token contributes a nonzero value (1 * 4).
    expected = torch.full_like(query, 4.0 / (1.0 + math.exp(-12.0 * scale)))
    torch.testing.assert_close(output, expected, atol=0.015625, rtol=0)


@pytest.mark.parametrize(
    "batch_spec_name",
    list(BATCH_SPECS.keys()),
)
@torch.inference_mode()
def test_trtllm_gen_nvfp4_kv_integration(batch_spec_name: str):
    """Test TRTLLM attention with nvfp4 KV cache through the full
    FlashInfer MetadataBuilder.build() -> FlashInferImpl.forward() pipeline."""
    _run_trtllm_integration(
        BATCH_SPECS[batch_spec_name],
        kv_cache_dtype="nvfp4",
        model_name=MODEL_NVFP4,
    )


needs_flashinfer_nvfp4_head_dim_512 = pytest.mark.skipif(
    not has_flashinfer_nvfp4_kv_head_dim_512(),
    reason="FlashInfer lacks PrimTS head_dim 512 decode or nvfp4_kv_materialize_fp8",
)


@needs_flashinfer_nvfp4_head_dim_512
@pytest.mark.parametrize(
    "batch_spec_name",
    list(BATCH_SPECS.keys()),
)
@pytest.mark.usefixtures("workspace_init")
@torch.inference_mode()
def test_trtllm_gen_nvfp4_kv_head_dim_512_integration(batch_spec_name: str):
    """head_dim 512 NVFP4 KV (Gemma 4 global layers): PrimTS decode and
    prefill on an FP8 copy of the active pages, through the full
    FlashInfer MetadataBuilder.build() -> FlashInferImpl.forward() pipeline."""
    _run_trtllm_integration(
        BATCH_SPECS[batch_spec_name],
        kv_cache_dtype="nvfp4",
        model_name=MODEL_NVFP4,
        head_size=512,
        block_size=64,  # Gemma 4 page size
    )


@needs_flashinfer_nvfp4_head_dim_512
@pytest.mark.usefixtures("workspace_init")
@torch.inference_mode()
def test_trtllm_gen_nvfp4_kv_head_dim_512_spec_decode():
    """PrimTS decodes uniform multi-token (MTP verification) queries."""
    _run_trtllm_integration(
        BatchSpec(seq_lens=[128, 256, 512], query_lens=[3, 3, 3]),
        kv_cache_dtype="nvfp4",
        model_name=MODEL_NVFP4,
        head_size=512,
        block_size=64,
        num_spec_tokens=2,
    )


@needs_flashinfer_nvfp4_head_dim_512
@pytest.mark.usefixtures("workspace_init")
@torch.inference_mode()
def test_trtllm_gen_nvfp4_kv_head_dim_256_sliding_window(monkeypatch):
    """Sliding-window head_dim 256 NVFP4 KV (Gemma 4 local layers): PrimTS
    decode and prefill on an FP8 copy of the pages inside the window. Starting
    the prefills at their first visible page (12, 4 and 8 here, which keeps the
    kernel's 128-token KV tiles in place) matches the copy of every page."""
    run = partial(
        _run_trtllm_integration,
        BatchSpec(seq_lens=[700, 1024, 464, 733], query_lens=[1, 100, 64, 33]),
        kv_cache_dtype="nvfp4",
        model_name=MODEL_NVFP4,
        head_size=256,
        block_size=64,
        sliding_window=128,
    )
    windowed = run()
    monkeypatch.setattr(
        FlashInferMetadataBuilder,
        "_window_nvfp4_prefill",
        lambda self, prefill, qo_indptr_cpu, page_counts: (prefill, page_counts),
    )
    torch.testing.assert_close(windowed, run(), atol=0, rtol=0)


@needs_flashinfer_nvfp4_head_dim_512
@torch.inference_mode()
def test_prims_ts_draft_decode_metadata_refreshes_seq_lens(monkeypatch):
    """Fused draft steps advance seq_lens in place; PrimTS reads a clamped copy
    that update_draft_decode_metadata() must refresh."""
    monkeypatch.setattr(
        "vllm.utils.flashinfer.supports_trtllm_attention",
        unittest.mock.Mock(return_value=True),
    )
    monkeypatch.setattr(
        "vllm.v1.attention.backends.flashinfer.get_per_layer_parameters",
        partial(_mock_get_per_layer_parameters, head_size=512),
    )
    vllm_config = create_vllm_config(
        model_name=MODEL_NVFP4, block_size=64, num_gpu_blocks=NUM_GPU_BLOCKS
    )
    vllm_config.cache_config.cache_dtype = "nvfp4"
    vllm_config.cache_config.kv_cache_layout = "LBHNC"
    kv_cache_spec = AttentionSpec(
        block_size=64,
        num_kv_heads=vllm_config.model_config.get_num_kv_heads(
            vllm_config.parallel_config
        ),
        head_size=512,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.NVFP4,
    )
    device = torch.device(f"{DEVICE_TYPE}:0")
    with set_current_vllm_config(vllm_config):
        builder = FlashInferMetadataBuilder(
            kv_cache_spec, ["test_layer_0"], vllm_config, device
        )
    assert builder.supports_draft_decode_metadata_update

    step = create_common_attn_metadata(BATCH_SPECS["decode_only"], 64, device)
    metadata = builder.build(common_prefix_len=0, common_attn_metadata=step)
    step.seq_lens.add_(1)
    builder.update_draft_decode_metadata(metadata)
    assert isinstance(metadata.decode, FlashInferTrtllmAPIDecode)
    assert torch.equal(metadata.decode.seq_lens, step.seq_lens)


@torch.inference_mode()
def test_trtllm_gen_draft_decode_metadata_tracks_in_place_seq_lens(
    monkeypatch: pytest.MonkeyPatch,
):
    """Fused draft steps reuse the step-1 build after advancing seq_lens in
    place, so its decode metadata must match the split path's step-2 rebuild."""
    monkeypatch.setattr(
        "vllm.utils.flashinfer.supports_trtllm_attention",
        unittest.mock.Mock(return_value=True),
    )
    monkeypatch.setattr(
        "vllm.v1.attention.backends.flashinfer.get_per_layer_parameters",
        _mock_get_per_layer_parameters,
    )
    vllm_config = create_vllm_config(
        model_name=MODEL, block_size=BLOCK_SIZE, num_gpu_blocks=NUM_GPU_BLOCKS
    )
    model_config = vllm_config.model_config
    kv_cache_spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=model_config.get_num_kv_heads(vllm_config.parallel_config),
        head_size=model_config.get_head_size(),
        dtype=model_config.dtype,
    )
    device = torch.device(f"{DEVICE_TYPE}:0")
    with set_current_vllm_config(vllm_config):
        builder = FlashInferMetadataBuilder(
            kv_cache_spec, ["test_layer_0"], vllm_config, device
        )
    assert builder.supports_draft_decode_metadata_update

    step1 = create_common_attn_metadata(BATCH_SPECS["decode_only"], BLOCK_SIZE, device)
    reused = builder.build(common_prefix_len=0, common_attn_metadata=step1)
    step1.seq_lens.add_(1)
    step2 = dataclasses.replace(step1, seq_lens_cpu_upper_bound=step1.seq_lens.cpu())
    rebuilt = builder.build(common_prefix_len=0, common_attn_metadata=step2)

    assert isinstance(reused.decode, FlashInferTrtllmAPIDecode)
    for field in dataclasses.fields(reused.decode):
        value = getattr(reused.decode, field.name)
        expected = getattr(rebuilt.decode, field.name)
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, expected), field.name
        else:
            assert value == expected, field.name
