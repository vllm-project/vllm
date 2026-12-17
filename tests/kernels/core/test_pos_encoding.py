# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from itertools import product

import pytest
import torch

from vllm import _custom_ops as ops
from vllm import ir
from vllm.kernels.triton.fused_vit_rope import fused_vit_complex_rope
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding, get_rope
from vllm.model_executor.models.pixtral import (
    _apply_rotary_emb_vit_complex,
    precompute_freqs_cis_2d,
)
from vllm.utils.torch_utils import set_random_seed

IS_NEOX_STYLE = [True, False]
DTYPES = [torch.bfloat16, torch.float]
HEAD_SIZES = [64, 80, 120, 256]
ROTARY_DIMS = [None, 32]  # None means rotary dim == head size
NUM_HEADS = [17]  # Arbitrary values for testing
BATCH_SIZES = [5]  # Arbitrary values for testing
SEQ_LENS = [11, 8192]  # Arbitrary values for testing
SEEDS = [0]
CUDA_DEVICES = [
    f"cuda:{i}" for i in range(1 if torch.accelerator.device_count() == 1 else 2)
]
USE_KEY = [True, False]


def _get_flat_tensor_shape(
    batch_size: int, seq_len: int, num_heads: int, head_size: int
) -> tuple[int, ...]:
    return (batch_size, seq_len, num_heads * head_size)


# For testing sliced tensors
def _get_padded_tensor_shape(
    batch_size: int, seq_len: int, num_heads: int, head_size: int
) -> tuple[int, ...]:
    return (batch_size, seq_len, num_heads, head_size + 64)


def _get_batch_tensor_shape(
    batch_size: int, seq_len: int, num_heads: int, head_size: int
) -> tuple[int, ...]:
    return (batch_size, seq_len, num_heads, head_size)


TENSORS_SHAPES_FN = [
    _get_batch_tensor_shape,
    _get_flat_tensor_shape,
    _get_padded_tensor_shape,
]


@pytest.mark.parametrize("is_neox_style", IS_NEOX_STYLE)
@pytest.mark.parametrize("tensor_shape_fn", TENSORS_SHAPES_FN)
@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("rotary_dim", ROTARY_DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("use_key", USE_KEY)
@torch.inference_mode()
def test_rotary_embedding(
    default_vllm_config,
    is_neox_style: bool,
    tensor_shape_fn: Callable[[int, int, int, int], tuple[int, ...]],
    batch_size: int,
    seq_len: int,
    num_heads: int,
    head_size: int,
    rotary_dim: int | None,
    dtype: torch.dtype,
    seed: int,
    device: str,
    use_key: bool,
    max_position: int = 8192,
    rope_theta: float = 10000,
) -> None:
    if rotary_dim is None:
        rotary_dim = head_size

    set_random_seed(seed)
    torch.set_default_device(device)
    if rotary_dim is None:
        rotary_dim = head_size
    rope_parameters = {
        "rope_type": "default",
        "rope_theta": rope_theta,
        "partial_rotary_factor": rotary_dim / head_size,
    }
    rope = get_rope(head_size, max_position, is_neox_style, rope_parameters)
    rope = rope.to(dtype=dtype, device=torch.get_default_device())

    positions = torch.randint(0, max_position, (batch_size, seq_len))
    query_shape = tensor_shape_fn(batch_size, seq_len, num_heads, head_size)
    # slice tensor if required, noop otherwise
    query = torch.randn(query_shape, dtype=dtype)[..., :head_size]
    key = torch.randn_like(query)[..., :head_size] if use_key else None

    # NOTE(woosuk): The reference implementation should be executed first
    # because the custom kernel is in-place.
    with (
        ir.ops.rotary_embedding.set_priority(["native"]),
        ir.ops.rotary_embedding_query_only.set_priority(["native"]),
    ):
        ref_query, ref_key = rope.forward_native(positions, query, key)
    # Base RoPE dispatches through vLLM IR; select the kernel explicitly.
    with (
        ir.ops.rotary_embedding.set_priority(["vllm_c", "native"]),
        ir.ops.rotary_embedding_query_only.set_priority(["vllm_c", "native"]),
    ):
        out_query, out_key = rope.forward(positions, query, key)
    # The kernel computes in fp32 while native rounds every op, so compare
    # with the RoPE IR op tolerances.
    tol = ir.ops.rotary_embedding.get_tolerance(out_query.dtype)
    torch.testing.assert_close(out_query, ref_query, **tol)
    if use_key:
        torch.testing.assert_close(out_key, ref_key, **tol)
    else:
        assert ref_key is None and out_key is None, "expected returned key to be None"


@torch.inference_mode()
def test_rope_module_cache(default_vllm_config):
    MAX_POSITIONS = [123, 1234]
    ROPE_THETAS = [10000, 1000000]
    ROPE_PARAMETERS = (
        {"rope_type": "default"},
        {"rope_type": "linear", "factor": (1,)},
        {"rope_type": "dynamic", "factor": 1},
    )
    settings = (
        HEAD_SIZES,
        ROTARY_DIMS,
        MAX_POSITIONS,
        ROPE_THETAS,
        IS_NEOX_STYLE,
        ROPE_PARAMETERS,
        DTYPES,
    )
    rope_setting_id_map: dict[str, int] = {}
    for setting in product(*settings):
        (
            head_size,
            rotary_dim,
            max_position,
            rope_theta,
            is_neox_style,
            rope_parameters,
            dtype,
        ) = setting
        if rotary_dim is None:
            rotary_dim = head_size
        rope_parameters["rope_theta"] = rope_theta
        rope_parameters["partial_rotary_factor"] = rotary_dim / head_size
        rope = get_rope(
            head_size,
            max_position,
            is_neox_style,
            rope_parameters,
            dtype,
        )
        # different settings cannot share the same rope module
        assert id(rope) not in rope_setting_id_map.values()
        # The AITER bf16 cache copy is bf16 by design.
        assert all(
            x.dtype == dtype
            for name, x in rope.named_buffers()
            if name != "cos_sin_cache_bf16"
        )
        assert all(x.dtype == dtype for x in rope.parameters())
        rope_setting_id_map[str(setting)] = id(rope)

    for setting in product(*settings):
        (
            head_size,
            rotary_dim,
            max_position,
            rope_theta,
            is_neox_style,
            rope_parameters,
            dtype,
        ) = setting
        if rotary_dim is None:
            rotary_dim = head_size
        rope_parameters["rope_theta"] = rope_theta
        rope_parameters["partial_rotary_factor"] = rotary_dim / head_size
        rope = get_rope(
            head_size,
            max_position,
            is_neox_style,
            rope_parameters,
            dtype,
        )
        # check if cache take effect
        assert id(rope) == rope_setting_id_map[str(setting)]


def _assert_gptj_fp64_rotation(got, query, table, positions):
    cos, sin = table.double()[positions].chunk(2, dim=-1)
    cos, sin = cos[:, None], sin[:, None]
    x = query.double().view(query.shape[0], -1, 64)
    even, odd = x[..., 0::2], x[..., 1::2]
    ref = torch.stack([even * cos - odd * sin, odd * cos + even * sin], -1)
    ref = ref.flatten(-2)
    ulp = torch.ldexp(
        torch.ones_like(ref), torch.frexp(ref.abs().float())[1].double() - 8
    )
    slack = 2**-22 * (even.abs() + odd.abs()).repeat_interleave(2, dim=-1)
    got = got.reshape(query.shape[0], -1, 64)
    err = ((got.double() - ref).abs() / (ulp + slack)).max().item()
    assert err <= 1.0, f"rotation error is {err:.2f} bf16 ulp"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float32])
def test_rotary_embedding_fp32_cache_with_bf16_query(cache_dtype, default_vllm_config):
    """Preserve an FP32 table without changing the output dtype."""
    torch.manual_seed(0)
    rope = RotaryEmbedding(64, 64, 128, 10000.0, False, torch.float32)
    table = torch.randn(128, 64, dtype=cache_dtype, device="cuda")
    rope.cos_sin_cache = table
    saved_table = table.clone()
    positions = torch.arange(17, device="cuda")
    query = torch.randn(17, 128, dtype=torch.bfloat16, device="cuda")
    key = torch.randn(17, 64, dtype=torch.bfloat16, device="cuda")

    with ir.ops.rotary_embedding.set_priority(["vllm_c", "native"]):
        out_query, out_key = rope.forward_cuda(positions, query.clone(), key.clone())
    assert out_key is not None
    ref_query, ref_key = query.clone(), key.clone()
    ops.rotary_embedding(positions, ref_query, ref_key, 64, saved_table, False)
    torch.testing.assert_close(out_query, ref_query, atol=0, rtol=0)
    torch.testing.assert_close(out_key, ref_key, atol=0, rtol=0)
    assert out_query.dtype == query.dtype
    assert out_key.dtype == key.dtype
    assert rope.cos_sin_cache is table
    assert rope.cos_sin_cache.dtype == cache_dtype
    assert torch.equal(table, saved_table)

    if cache_dtype == torch.float32:
        _assert_gptj_fp64_rotation(out_query, query, saved_table, positions)
        _assert_gptj_fp64_rotation(out_key, key, saved_table, positions)


@pytest.mark.parametrize(
    ("batch", "h", "w", "h_q", "h_k", "head_dim", "strided_qkv"),
    [
        (1, 32, 32, 16, 16, 64, True),
        (2, 8, 6, 12, 12, 80, False),
        (1, 4, 4, 16, 4, 64, False),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float])
@torch.inference_mode()
def test_fused_vit_complex_rope(
    batch: int,
    h: int,
    w: int,
    h_q: int,
    h_k: int,
    head_dim: int,
    strided_qkv: bool,
    dtype: torch.dtype,
) -> None:
    set_random_seed(0)
    torch.set_default_device(CUDA_DEVICES[0])
    seq_len = h * w
    freqs = torch.view_as_real(
        precompute_freqs_cis_2d(head_dim, h, w, 1e4).reshape(seq_len, head_dim // 2)
    ).to(device=CUDA_DEVICES[0], dtype=torch.float32)
    if strided_qkv:
        qkv = torch.randn(batch, seq_len, 3 * h_q * head_dim, dtype=dtype)
        q, k, _ = qkv.chunk(3, dim=-1)
        q = q.view(batch, seq_len, h_q, head_dim)
        k = k.view(batch, seq_len, h_k, head_dim)
    else:
        q = torch.randn(batch, seq_len, h_q, head_dim, dtype=dtype)
        k = torch.randn(batch, seq_len, h_k, head_dim, dtype=dtype)

    ref_q, ref_k = _apply_rotary_emb_vit_complex(q, k, freqs)
    out_q, out_k = fused_vit_complex_rope(q, k, freqs)
    tol = ir.ops.rotary_embedding.get_tolerance(dtype)
    torch.testing.assert_close(out_q, ref_q, **tol)
    torch.testing.assert_close(out_k, ref_k, **tol)


@pytest.mark.parametrize("base", [10_000.0, 1_000_000.0, 10_000_000.0])
@torch.inference_mode()
def test_rotary_embedding_long_context_cache_precision(
    base: float, default_vllm_config
):
    """At 1M positions, cos_sin_cache stays accurate to float32 precision."""
    max_pos = 1_048_576
    rotary_dim = 128
    rope = RotaryEmbedding(
        head_size=rotary_dim,
        rotary_dim=rotary_dim,
        max_position_embeddings=max_pos,
        base=base,
        is_neox_style=True,
        dtype=torch.float32,
    )
    sample_pos = torch.tensor(
        [0, 65_536, 262_144, 524_288, max_pos - 1], dtype=torch.int64
    )
    inv_freq_ref = 1.0 / (
        base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim)
    )
    freqs_ref = torch.outer(sample_pos.to(torch.float64), inv_freq_ref)
    ref = torch.cat((freqs_ref.cos(), freqs_ref.sin()), dim=-1).to(torch.float32)

    got = rope.cos_sin_cache[sample_pos].cpu()
    torch.testing.assert_close(got, ref.cpu(), atol=1e-6, rtol=0)


@torch.inference_mode()
def test_yarn_long_context_cache_precision(default_vllm_config):
    """YaRN cos_sin_cache avoids float32 phase drift at 1M scaled positions."""
    from vllm.model_executor.layers.rotary_embedding.common import (
        yarn_find_correction_range,
        yarn_get_mscale,
        yarn_linear_ramp_mask,
    )
    from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import (
        YaRNScalingRotaryEmbedding,
    )

    rotary_dim = 128
    orig_max_pos = 262_144
    scaling_factor = 4.0
    base = 1_000_000.0
    rope = YaRNScalingRotaryEmbedding(
        head_size=rotary_dim,
        rotary_dim=rotary_dim,
        max_position_embeddings=orig_max_pos,
        base=base,
        is_neox_style=True,
        scaling_factor=scaling_factor,
        dtype=torch.float32,
    )
    sample_pos = torch.tensor(
        [0, 262_144, 524_288, int(orig_max_pos * scaling_factor) - 1],
        dtype=torch.int64,
    )
    pos_freqs = base ** (
        torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim
    )
    low, high = yarn_find_correction_range(
        32, 1, rotary_dim, base, orig_max_pos, truncate=True
    )
    mask = 1.0 - yarn_linear_ramp_mask(low, high, rotary_dim // 2, dtype=torch.float64)
    inv_freq_ref = (1.0 / (scaling_factor * pos_freqs)) * (1.0 - mask) + (
        1.0 / pos_freqs
    ) * mask
    freqs_ref = torch.outer(sample_pos.to(torch.float64), inv_freq_ref)
    mscale = yarn_get_mscale(scaling_factor)
    ref = torch.cat(
        (freqs_ref.cos() * mscale, freqs_ref.sin() * mscale), dim=-1
    ).to(torch.float32)

    got = rope.cos_sin_cache[sample_pos].cpu()
    torch.testing.assert_close(got, ref.cpu(), atol=1e-6, rtol=0)


@torch.inference_mode()
def test_mistral_long_context_cache_precision(default_vllm_config):
    """MistralRotaryEmbedding builds YaRN/LeRoPE caches without float32 phase drift."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.rotary_embedding.common import (
        yarn_find_correction_range,
        yarn_linear_ramp_mask,
    )
    from vllm.models.mistral.common.rope import MistralRotaryEmbedding

    rotary_dim = 128
    orig_max_pos = 262_144
    scaling_factor = 4.0
    base = 1_000_000.0
    config = SimpleNamespace(
        max_position_embeddings=int(orig_max_pos * scaling_factor),
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": base,
            "factor": scaling_factor,
            "original_max_position_embeddings": orig_max_pos,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1,
            "mscale_all_dim": 1,
            "attention_factor": 1.0,
        },
    )
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        rope = MistralRotaryEmbedding(config=config, rotary_dim=rotary_dim)
        sample_pos = torch.tensor(
            [0, 262_144, 524_288, int(orig_max_pos * scaling_factor) - 1],
            dtype=torch.int64,
        )

        pos_freqs = base ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim
        )
        low, high = yarn_find_correction_range(32, 1, rotary_dim, base, orig_max_pos)
        mask = 1.0 - yarn_linear_ramp_mask(
            low, high, rotary_dim // 2, dtype=torch.float64
        )

        def _ref_cache(lerope_alpha: torch.Tensor | None = None) -> torch.Tensor:
            inv_extrap = 1.0 / pos_freqs
            inv_interp = 1.0 / (scaling_factor * pos_freqs)
            if lerope_alpha is not None:
                scale = torch.exp(lerope_alpha.to(torch.float64))
                inv_extrap = inv_extrap * scale
                inv_interp = inv_interp * scale
            inv_freq_ref = inv_interp * (1.0 - mask) + inv_extrap * mask
            freqs_ref = torch.outer(sample_pos.to(torch.float64), inv_freq_ref)
            return torch.cat((freqs_ref.cos(), freqs_ref.sin()), dim=-1).to(
                torch.float32
            )

        torch.testing.assert_close(
            rope.cos_sin_cache[sample_pos].cpu(), _ref_cache(), atol=1e-6, rtol=0
        )

        lerope_alpha = torch.linspace(
            -0.25, 0.25, rotary_dim // 2, dtype=torch.float32
        )
        rope.set_lerope_alpha(lerope_alpha)
        torch.testing.assert_close(
            rope.cos_sin_cache[sample_pos].cpu(),
            _ref_cache(lerope_alpha),
            atol=1e-6,
            rtol=0,
        )
    finally:
        torch.set_default_dtype(old_dtype)
