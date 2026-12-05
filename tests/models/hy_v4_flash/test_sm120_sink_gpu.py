# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashSM120Impl's sparse MLA decode on the GPU against a softmax-with-sink reference.

Contributed by hclsys in #68387; it fails when the learnable sink is dropped.
"""

import itertools

import pytest
import torch

from vllm.config import CacheConfig, HiSparseConfig
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.models.hy_v4_flash.nvidia.attention import HYV4FlashMLAAttention
from vllm.models.hy_v4_flash.nvidia.sm120 import (
    FlashSM120Impl,
    FlashSM120SparseBackend,
    FlashSM120SWABackend,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
    SparseMLAIndexGroup,
)
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")


def _pack_fp8_ds_mla(kv: torch.Tensor) -> torch.Tensor:
    """bf16 [n, 576] -> 656-byte rows.

    512 fp8 values (4 tiles of 128), 4 pow2 fp32 scales, then 64 bf16 rope values.
    """
    n = kv.shape[0]
    rows = torch.zeros(n, 656, dtype=torch.uint8, device=kv.device)
    for t in range(4):
        tile = kv[:, t * 128 : (t + 1) * 128].float()
        amax = tile.abs().amax(-1).clamp(min=1e-4)
        scale = torch.pow(2, (amax / 448.0).log2().ceil())
        fp8 = (tile / scale[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        rows[:, t * 128 : (t + 1) * 128] = fp8.view(torch.uint8)
        rows[:, 512 + t * 4 : 516 + t * 4] = scale.view(torch.uint8).view(n, 4)
    rows[:, 528:] = kv[:, 512:].contiguous().view(torch.uint8).view(n, 128)
    return rows


def _unpack_fp8_ds_mla(rows: torch.Tensor) -> torch.Tensor:
    n = rows.shape[0]
    out = torch.empty(n, 576, dtype=torch.float32, device=rows.device)
    for t in range(4):
        fp8 = rows[:, t * 128 : (t + 1) * 128].contiguous().view(torch.float8_e4m3fn)
        scale = rows[:, 512 + t * 4 : 516 + t * 4].contiguous().view(torch.float32)
        out[:, t * 128 : (t + 1) * 128] = fp8.float() * scale
    out[:, 512:] = rows[:, 528:].contiguous().view(torch.bfloat16).float()
    return out


def _sm120_layer(
    heads: int,
    topk: int,
    sinks: torch.Tensor,
    prefix: str,
    sliding_window: int | None = None,
) -> HYV4FlashMLAAttention:
    """Build a Hy4-flash sparse layer with Hy4-flash's MLA dimensions."""
    nope, rope, v_dim, kv_lora_rank = 192, 64, 256, 512
    layer = HYV4FlashMLAAttention(
        num_heads=heads,
        scale=(kv_lora_rank + rope) ** -0.5,
        qk_nope_head_dim=nope,
        qk_rope_head_dim=rope,
        v_head_dim=v_dim,
        q_lora_rank=None,
        kv_lora_rank=kv_lora_rank,
        kv_b_proj=ColumnParallelLinear(
            kv_lora_rank, heads * (nope + v_dim), bias=False
        ),
        cache_config=CacheConfig(cache_dtype="fp8_ds_mla"),
        attn_backend=(
            FlashSM120SWABackend
            if sliding_window is not None
            else FlashSM120SparseBackend
        ),
        use_sparse=True,
        topk_indices_buffer=torch.empty(64, topk, dtype=torch.int32, device="cuda"),
        sinks=sinks,
        sliding_window=sliding_window,
        prefix=prefix,
    )
    assert isinstance(layer.impl, FlashSM120Impl)
    assert not layer.impl.supports_dense_mha_prefill
    return layer


def _check_sink(heads: int, topk: int, num_tokens: int) -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda")
    num_blocks, block_size = 64, 64
    kv = (torch.randn(num_blocks * block_size, 576, device=dev) / 10).clamp(-1, 1)
    rows = _pack_fp8_ds_mla(kv.to(torch.bfloat16))
    kv_ref = _unpack_fp8_ds_mla(rows)
    q = (torch.randn(num_tokens, heads, 576, device=dev) / 10).clamp(-1, 1)
    q = q.to(torch.bfloat16)
    indices = torch.randint(
        0, num_blocks * block_size, (num_tokens, topk), device=dev, dtype=torch.int32
    )
    indices[:, topk // 2 :] = -1
    # Large enough to move the output well past the tolerance.
    sinks = torch.randn(heads, device=dev) * 2.0 + 6.0

    # One layer per shape, each under its own name in the forward context.
    impl = _sm120_layer(heads, topk, sinks, f"sink.{heads}.{topk}.{num_tokens}").impl
    assert isinstance(impl, FlashSM120Impl)
    out = impl._run_mqa_kernel(q, rows.view(num_blocks, block_size, 656), indices)

    # Reference: softmax over the selected keys plus one sink logit per head.
    keys = kv_ref[indices.clamp(min=0).long()]  # [t, k, 576]
    logits = torch.einsum("thd,tkd->thk", q.float(), keys) * impl.scale
    logits = logits.masked_fill((indices < 0)[:, None, :], float("-inf"))
    sink_col = sinks[None, :, None].expand(num_tokens, heads, 1)
    probs = torch.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[..., :-1]
    ref = torch.einsum("thk,tkd->thd", probs, keys[..., :512])
    no_sink = torch.einsum("thk,tkd->thd", logits.softmax(-1), keys[..., :512])

    shape = f"heads={heads} topk={topk} num_tokens={num_tokens}"
    err = (out.float() - ref).abs().max().item()
    assert err < 5e-3, shape
    assert (out.float() - no_sink).abs().max().item() > 5 * err, shape


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(120),
    reason="FlashInfer SM120 sparse MLA kernel",
)
def test_sm120_flash_impl_applies_the_sink_on_gpu(
    dist_init, default_vllm_config
) -> None:
    # One distributed setup for every shape: each dist_init costs about 40 s.
    for heads, topk, num_tokens in itertools.product(
        [4, 16, 64, 128], [512, 2048], [1, 32, 128]
    ):
        _check_sink(heads, topk, num_tokens)


def test_sm120_swa_does_not_register_an_unbound_hisparse_cache(
    dist_init, default_vllm_config
) -> None:
    default_vllm_config.attention_config.hisparse_config = HiSparseConfig()
    sinks = torch.zeros(4, dtype=torch.float32, device="cuda")
    swa = _sm120_layer(4, 512, sinks, "swa", sliding_window=512)

    assert isinstance(swa.impl, FlashSM120Impl)
    assert type(swa.impl.index_group) is SparseMLAIndexGroup
    assert swa.hisparse_cache is None
    assert swa.sliding_window == 512
    assert issubclass(
        swa.get_kv_cache_config(default_vllm_config).manager_cls, SlidingWindowManager
    )

    sparse = _sm120_layer(4, 2048, sinks, "sparse")
    assert isinstance(sparse.impl, FlashSM120Impl)
    assert isinstance(sparse.impl.index_group, HiSparseMLAIndexGroup)
    assert sparse.hisparse_cache is not None
