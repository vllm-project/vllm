# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm kernel correctness tests for AITER unified attention.

Compares `aiter.ops.triton.unified_attention` against `ref_paged_attn` under
decode, prefill, and mixed batches with varied shapes.
"""

from typing import Any, Literal

import pytest
import torch

from tests.kernels.attention.test_triton_unified_attention import ref_paged_attn
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

# Hardware support is decided by `_require_aiter()`, which every test calls.
pytestmark = [
    pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm-specific tests"),
]

NUM_Q_HEADS = 8
NUM_KV_HEADS = 8
HEAD_SIZES = [128, 256]
BLOCK_SIZES = [16, 64]
DTYPES = [torch.bfloat16, torch.float16]
FP8_DTYPE = current_platform.fp8_dtype()

# (query_len, kv_len) per sequence
MIXED_SEQ_LENS = [
    [(1, 128), (5, 18), (129, 463)],
    [(10, 256), (5, 64), (32, 128)],
    [(1, 1024), (5, 18), (129, 1328)],
]
DECODE_SEQ_LENS = [
    [(1, 128), (1, 256), (1, 384), (1, 512)],
    [(1, 1024), (1, 1536), (1, 2048)],
]
PREFILL_SEQ_LENS = [
    [(256, 256), (128, 512)],
    [(64, 128), (32, 256), (16, 512)],
    [(256, 1024), (128, 2048)],
]

Fp8Variant = Literal["fp8_kv", "fp8_query", "fp8_query_kv"]

DEFAULT_ATOL, DEFAULT_RTOL = 1.5e-2, 1e-2
# fp8_kv: reference dequantizes the same KV, so error is bf16-scale (~2e-3).
# fp8_query / fp8_query_kv: query and/or KV e4m3 rounding dominates (~0.1-0.4).
FP8_TOL_BY_VARIANT: dict[Fp8Variant, tuple[float, float]] = {
    "fp8_kv": (2.5e-3, 1e-2),
    "fp8_query": (1.5e-1, 1.5e-1),
    "fp8_query_kv": (1.5e-1, 1.5e-1),
}
# Non-unity scale so q_descale handling is exercised explicitly.
Q_SCALE = 0.75
K_SCALE, V_SCALE = 0.5, 0.25

FP8_VARIANTS = [
    pytest.param("fp8_kv", id="fp8_kv"),
    pytest.param("fp8_query", id="fp8_query"),
    pytest.param("fp8_query_kv", id="fp8_query_kv"),
]

FP8_SEQ_LENS = [
    MIXED_SEQ_LENS[0],
    DECODE_SEQ_LENS[0],
    DECODE_SEQ_LENS[1],
    PREFILL_SEQ_LENS[0],
    PREFILL_SEQ_LENS[2],
]


def _require_aiter() -> None:
    from vllm._aiter_ops import (
        is_aiter_found_and_supported,
        is_aiter_found_and_supported_on_rdna,
    )

    if not (is_aiter_found_and_supported() or is_aiter_found_and_supported_on_rdna()):
        pytest.skip("aiter is required on supported ROCm hardware for this test")


def _make_case(
    *,
    seq_lens: list[tuple[int, int]],
    head_size: int,
    block_size: int,
    dtype: torch.dtype,
    num_blocks: int = 2048,
    kv_cache_dtype: torch.dtype | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    q_dtype: torch.dtype | None = None,
    q_scale: float = Q_SCALE,
) -> dict[str, Any]:
    torch.set_default_device("cuda")

    query_lens = [q for q, _ in seq_lens]
    kv_lens = [k for _, k in seq_lens]
    num_seqs = len(seq_lens)
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens), NUM_Q_HEADS, head_size, dtype=dtype)
    if kv_cache_dtype is None:
        key_cache = torch.randn(
            num_blocks, block_size, NUM_KV_HEADS, head_size, dtype=dtype
        )
        value_cache = torch.randn_like(key_cache)
    else:
        key_cache = torch.clamp(
            torch.randn(num_blocks, block_size, NUM_KV_HEADS, head_size),
            -1.0,
            1.0,
        ).to(kv_cache_dtype)
        value_cache = torch.clamp(
            torch.randn(num_blocks, block_size, NUM_KV_HEADS, head_size),
            -1.0,
            1.0,
        ).to(kv_cache_dtype)

    cu_seqlens_q = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    seq_lens_tensor = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks), dtype=torch.int32
    )

    descale_shape = (num_seqs, NUM_KV_HEADS)
    k_descale = torch.full(descale_shape, k_scale, dtype=torch.float32, device="cuda")
    v_descale = torch.full(descale_shape, v_scale, dtype=torch.float32, device="cuda")

    kernel_query = query
    q_descale = None
    if q_dtype is not None:
        q_descale = torch.tensor(q_scale, dtype=torch.float32, device="cuda")
        kernel_query = (query / q_scale).to(q_dtype)

    return {
        "query": query,
        "kernel_query": kernel_query,
        "key_cache": key_cache,
        "value_cache": value_cache,
        "block_tables": block_tables,
        "query_lens": query_lens,
        "kv_lens": kv_lens,
        "seq_lens_tensor": seq_lens_tensor,
        "cu_seqlens_q": cu_seqlens_q,
        "q_descale": q_descale,
        "k_descale": k_descale,
        "v_descale": v_descale,
        "scale": scale,
        "max_query_len": max_query_len,
        "max_kv_len": max_kv_len,
        "query_dtype": dtype,
        "k_scale": k_scale,
        "v_scale": v_scale,
    }


def _make_fp8_case(
    *,
    seq_lens: list[tuple[int, int]],
    head_size: int,
    block_size: int,
    variant: Fp8Variant,
) -> dict[str, Any]:
    use_fp8_kv = variant in ("fp8_kv", "fp8_query_kv")
    use_fp8_query = variant in ("fp8_query", "fp8_query_kv")
    return _make_case(
        seq_lens=seq_lens,
        head_size=head_size,
        block_size=block_size,
        dtype=torch.bfloat16,
        kv_cache_dtype=FP8_DTYPE if use_fp8_kv else None,
        k_scale=K_SCALE if use_fp8_kv else 1.0,
        v_scale=V_SCALE if use_fp8_kv else 1.0,
        q_dtype=FP8_DTYPE if use_fp8_query else None,
    )


def _run_aiter_unified_attention(case: dict[str, Any]) -> torch.Tensor:
    from aiter.ops.triton.unified_attention import unified_attention

    kernel_query = case["kernel_query"]
    # Kernel writes high-precision output even when Q is FP8 (matches vLLM usage).
    output = torch.empty_like(case["query"])
    unified_attention(
        q=kernel_query,
        k=case["key_cache"],
        v=case["value_cache"],
        out=output,
        cu_seqlens_q=case["cu_seqlens_q"],
        max_seqlen_q=case["max_query_len"],
        seqused_k=case["seq_lens_tensor"],
        max_seqlen_k=case["max_kv_len"],
        softmax_scale=case["scale"],
        causal=True,
        alibi_slopes=None,
        window_size=(-1, -1),
        block_table=case["block_tables"],
        softcap=0,
        q_descale=case["q_descale"],
        k_descale=case["k_descale"],
        v_descale=case["v_descale"],
        sinks=None,
        output_scale=None,
    )
    return output


def _ref_output(case: dict[str, Any]) -> torch.Tensor:
    key_cache = case["key_cache"]
    value_cache = case["value_cache"]
    if key_cache.dtype != case["query_dtype"]:
        key_cache = key_cache.to(case["query_dtype"]) * case["k_scale"]
        value_cache = value_cache.to(case["query_dtype"]) * case["v_scale"]

    return ref_paged_attn(
        query=case["query"],
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=case["query_lens"],
        kv_lens=case["kv_lens"],
        block_tables=case["block_tables"],
        scale=case["scale"],
    )


def _assert_matches_reference(
    case: dict[str, Any],
    *,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> None:
    output = _run_aiter_unified_attention(case)
    output_ref = _ref_output(case)
    torch.testing.assert_close(output, output_ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("seq_lens", MIXED_SEQ_LENS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_aiter_unified_attn_mixed_batch(
    seq_lens: list[tuple[int, int]],
    head_size: int,
    block_size: int,
    dtype: torch.dtype,
) -> None:
    """Decode + prefill sequences in one batch (native dtypes)."""
    _require_aiter()
    set_random_seed(0)

    case = _make_case(
        seq_lens=seq_lens,
        head_size=head_size,
        block_size=block_size,
        dtype=dtype,
    )
    _assert_matches_reference(case)


@pytest.mark.parametrize("seq_lens", DECODE_SEQ_LENS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@torch.inference_mode()
def test_aiter_unified_attn_decode(
    seq_lens: list[tuple[int, int]],
    head_size: int,
    block_size: int,
    dtype: torch.dtype,
) -> None:
    """Single-token decode (native dtypes)."""
    _require_aiter()
    set_random_seed(0)

    case = _make_case(
        seq_lens=seq_lens,
        head_size=head_size,
        block_size=block_size,
        dtype=dtype,
    )
    _assert_matches_reference(case)


@pytest.mark.parametrize("seq_lens", PREFILL_SEQ_LENS)
@pytest.mark.parametrize("head_size", [128])
@pytest.mark.parametrize("block_size", [16])
@torch.inference_mode()
def test_aiter_unified_attn_prefill(
    seq_lens: list[tuple[int, int]],
    head_size: int,
    block_size: int,
) -> None:
    """Prefill-only batches with query_len > 1 (native dtypes)."""
    _require_aiter()
    set_random_seed(0)

    case = _make_case(
        seq_lens=seq_lens,
        head_size=head_size,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    _assert_matches_reference(case)


@pytest.mark.skipif(
    not current_platform.supports_fp8(),
    reason="FP8 not supported on this hardware",
)
@pytest.mark.parametrize("variant", FP8_VARIANTS)
@pytest.mark.parametrize("seq_lens", FP8_SEQ_LENS)
@pytest.mark.parametrize("head_size", [128])
@pytest.mark.parametrize("block_size", [16, 64])
@torch.inference_mode()
def test_aiter_unified_attn_fp8(
    variant: Fp8Variant,
    seq_lens: list[tuple[int, int]],
    head_size: int,
    block_size: int,
) -> None:
    """FP8 KV cache, FP8 query, or both; compared at bf16 reference precision."""
    _require_aiter()
    set_random_seed(0)

    case = _make_fp8_case(
        seq_lens=seq_lens,
        head_size=head_size,
        block_size=block_size,
        variant=variant,
    )
    atol, rtol = FP8_TOL_BY_VARIANT[variant]
    _assert_matches_reference(case, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "num_kv_heads,threshold,fp8_q", [(1, 8192, False), (2, 6144, True)]
)
@torch.inference_mode()
def test_long_prefill_gather_matches_paged_attention(
    tmp_path, monkeypatch, num_kv_heads, threshold, fp8_q
):
    from dataclasses import replace

    from transformers import LlamaConfig

    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_vllm_config,
    )
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.attention.attention import set_default_quant_scales
    from vllm.platforms.rocm import on_gfx950
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionImpl,
        RocmAiterUnifiedAttentionMetadataBuilder,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

    if not on_gfx950():
        pytest.skip("AITER long-prefill kernels require gfx950")
    _require_aiter()
    import aiter

    set_random_seed(0)
    device = torch.device("cuda")
    block_size = 64
    # The decode and just-below-threshold prefill stay on paged attention.
    query_lens = [1, threshold - 1, threshold, threshold + 1]
    kv_lens = [131, threshold + 2, threshold + 3, threshold + 197]
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        num_hidden_layers=1,
        num_attention_heads=NUM_Q_HEADS,
        num_key_value_heads=num_kv_heads,
        hidden_size=NUM_Q_HEADS * 128,
        max_position_embeddings=32768,
    ).save_pretrained(tmp_path)
    config = create_vllm_config(
        model_name=str(tmp_path),
        dtype=torch.bfloat16,
        max_model_len=32768,
        max_num_batched_tokens=sum(query_lens),
        max_num_seqs=len(query_lens),
        block_size=block_size,
    )
    config.cache_config.cache_dtype = "fp8"
    config.attention_config.disable_flashinfer_q_quantization = not fp8_q
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=128,
        dtype=FP8_DTYPE,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    with set_current_vllm_config(config):
        builder = RocmAiterUnifiedAttentionMetadataBuilder(spec, [], config, device)
        impl = RocmAiterUnifiedAttentionImpl(
            NUM_Q_HEADS, 128, 128**-0.5, num_kv_heads, None, None, "fp8"
        )
    case = _make_case(
        seq_lens=list(zip(query_lens, kv_lens)),
        head_size=128,
        block_size=block_size,
        dtype=torch.bfloat16,
        kv_cache_dtype=FP8_DTYPE,
        q_dtype=FP8_DTYPE if fp8_q else None,
        num_blocks=137,
    )
    common = create_common_attn_metadata(
        BatchSpec(kv_lens, query_lens), block_size, device, max_block_idx=137
    )
    # A scheduler upper bound can exceed the device's true sequence length.
    assert common.seq_lens_cpu_upper_bound is not None
    common.seq_lens_cpu_upper_bound[2] += block_size
    metadata = builder.build(0, common)
    captured = builder.build_for_cudagraph_capture(
        replace(common, seq_lens=common.seq_lens.clone())
    )
    captured.seq_lens.copy_(common.seq_lens)
    layer = torch.nn.Module()
    set_default_quant_scales(layer, register_buffer=True)
    layer._q_scale.fill_(Q_SCALE)
    layer._k_scale.fill_(K_SCALE)
    layer._v_scale.fill_(V_SCALE)
    k = case["key_cache"][:, :, :num_kv_heads]
    v = case["value_cache"][:, :, :num_kv_heads]
    kv_cache = torch.cat((k, v), dim=-1).transpose(1, 2).contiguous()
    q = case["kernel_query"]
    key = value = q[:, :num_kv_heads]  # Decoder forward reads the paged cache.

    name = "flash_attn_varlen_fp8_pertensor_func" if fp8_q else "flash_attn_varlen_func"
    flash = getattr(aiter, name)
    gathered = []

    def observe(q, k, v, *args, **kwargs):
        gathered.append((len(q), len(k), len(v)))
        return flash(q, k, v, *args, **kwargs)

    monkeypatch.setattr(aiter, name, observe)

    def forward(md):
        out = torch.empty_like(case["query"])
        return impl.forward(layer, q, key, value, kv_cache, md, out)

    ref = forward(captured)
    assert not gathered
    output = forward(metadata)
    longest = threshold + 4 * block_size
    shorter = threshold + 2 * block_size
    assert gathered == [
        (threshold, shorter, shorter),
        (threshold + 1, longest, longest),
    ]
    assert impl.supports_quant_query_input == fp8_q
    # Both flash and paged kernels consume the same already-quantized inputs.
    atol, rtol = FP8_TOL_BY_VARIANT["fp8_kv"]
    torch.testing.assert_close(output, ref, atol=atol, rtol=rtol)
    gathered.clear()
    bounds = common.seq_lens_cpu_upper_bound.clone()
    bounds[2] = threshold - 1
    for unusable in (None, bounds):
        fallback = builder.build(0, replace(common, seq_lens_cpu_upper_bound=unusable))
        torch.testing.assert_close(forward(fallback), ref, atol=0, rtol=0)
        assert not gathered
