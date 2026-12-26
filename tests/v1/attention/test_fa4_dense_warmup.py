# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FA4's dense JIT warmup on SM90 at head size 512 compiles the SplitKV combine
kernel that a split-key call of the layer then runs."""

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(90),
    reason="FA4's SplitKV warmup covers head size 512 on SM90",
)


def _config():
    """The parts of a VllmConfig the dense FA4 warmup reads."""
    return SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            max_model_len=8192,
            rswa_window=None,
            hf_text_config=SimpleNamespace(attn_logit_softcapping=None),
        ),
    )


@pytest.mark.parametrize("num_heads,num_kv_heads", [(8, 1), (16, 2)])
def test_warmup_compiles_the_combine_of_split_calls(num_heads, num_kv_heads):
    """From an empty combine cache, the warmup's compiles cover the combine of
    a split-key decode over a long context, which keys on the query heads, and
    every width the combine picks from the split and row counts."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm.utils.math_utils import cdiv
    from vllm.v1.attention.backends.fa_utils import is_fa_version_supported
    from vllm.v1.attention.backends.flash_attn import _FA4_DENSE_ATTENTION_KERNEL
    from vllm.v1.kv_cache_interface import AttentionSpec
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    if not is_fa_version_supported(4):
        pytest.skip("FA4 is not available")
    from vllm.vllm_flash_attn.cute import interface
    from vllm.vllm_flash_attn.cute.cute_dsl_utils import get_num_sms_for_selection
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd_combine

    head_size, page_size, num_keys = 512, 64, 8192
    spec = AttentionSpec(
        block_size=page_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.bfloat16,
    )
    cache = cast(Any, _flash_attn_fwd_combine).compile_cache
    saved = dict(cache.cache)
    try:
        cache.cache.clear()
        _FA4_DENSE_ATTENTION_KERNEL.warmup(
            vllm_config=_config(),
            kv_cache_spec=spec,
            num_qo_heads=num_heads,
            window_size=(-1, -1),
        )
        compiled = set(cache.cache)
        assert compiled

        torch.manual_seed(0)
        num_blocks = num_keys // page_size
        k = torch.randn(
            num_blocks, page_size, num_kv_heads, head_size, dtype=torch.bfloat16
        ).cuda()
        v = torch.randn_like(k)
        q = torch.randn(1, num_heads, head_size, dtype=torch.bfloat16).cuda()
        args = dict(
            q=q,
            k=k,
            v=v,
            max_seqlen_q=1,
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32).cuda(),
            max_seqlen_k=num_keys,
            seqused_k=torch.tensor([num_keys], dtype=torch.int32).cuda(),
            block_table=torch.arange(num_blocks, dtype=torch.int32).cuda()[None],
            softmax_scale=head_size**-0.5,
            causal=True,
            fa_version=4,
        )
        # A decode over 8K keys splits the keys (the kernel's own count), so it
        # runs the combine, which reads its cache through the module's name.
        combines: list[int] = []

        def counted(*a, **kw):
            combines.append(1)
            return _flash_attn_fwd_combine(*a, **kw)

        counted.compile_cache = cache  # type: ignore[attr-defined]
        with patch.object(interface, "_flash_attn_fwd_combine", counted):
            split = flash_attn_varlen_func(**args, num_splits=0)

        # The combine calls of split calls with more rows, at split counts on
        # each edge of the standard, one-wave and two-wave combines, up to past
        # the most rows two waves take.
        capability = current_platform.get_device_capability()
        assert capability is not None
        num_sms = get_num_sms_for_selection(
            torch.accelerator.current_device_index(), capability.to_int()
        )
        with FakeTensorMode():
            for num_splits in (2, 8, 9, 32, 33, 64, 65, 99, 100, 128, 129, 256):
                for rows in range(1, cdiv((num_sms // 4 + 2) * 8, num_heads)):
                    _flash_attn_fwd_combine(
                        torch.empty(
                            (num_splits, rows, num_heads, head_size),
                            dtype=torch.float32,
                            device="cuda",
                        ),
                        torch.empty(
                            (num_splits, rows, num_heads),
                            dtype=torch.float32,
                            device="cuda",
                        ),
                        torch.empty(
                            (rows, num_heads, head_size),
                            dtype=torch.bfloat16,
                            device="cuda",
                        ),
                        cu_seqlens=torch.empty((2,), dtype=torch.int32, device="cuda"),
                        hd512_combine=True,
                    )
        new = set(cache.cache) - compiled
    finally:
        cache.cache.clear()
        cache.cache.update(saved)
    assert combines == [1]
    assert new == set()
    unsplit = flash_attn_varlen_func(**args, num_splits=1)
    torch.testing.assert_close(split, unsplit, atol=1e-2, rtol=1e-2)


def test_warmup_covers_sm90_fp8_kv_prefill(tmp_path):
    """A causal BF16 query over a paged FP8 cache hits the warmed forward."""
    from transformers import LlamaConfig

    from tests.v1.attention.utils import create_vllm_config
    from vllm.v1.attention.backends.fa_utils import is_fa_version_supported
    from vllm.v1.attention.backends.flash_attn import _FA4_DENSE_ATTENTION_KERNEL
    from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    if not is_fa_version_supported(4):
        pytest.skip("FA4 is not available")
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

    LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
    config = create_vllm_config(model_name=str(tmp_path), dtype=torch.bfloat16)
    spec = AttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    cache = _flash_attn_fwd.compile_cache.cache
    saved = dict(cache)
    try:
        cache.clear()
        _FA4_DENSE_ATTENTION_KERNEL.warmup(
            vllm_config=config,
            kv_cache_spec=spec,
            num_qo_heads=8,
            window_size=(-1, -1),
        )
        compiled = set(cache)
        kv = torch.zeros((1, 64, 1, 1024), device="cuda", dtype=torch.uint8)
        k, v = kv.view(torch.float8_e4m3fn).split(512, dim=-1)
        q = torch.ones((32, 8, 512), device="cuda", dtype=torch.bfloat16)
        flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=torch.tensor([0, 32], device="cuda", dtype=torch.int32),
            seqused_k=torch.tensor([32], device="cuda", dtype=torch.int32),
            block_table=torch.zeros((1, 1), device="cuda", dtype=torch.int32),
            max_seqlen_q=32,
            max_seqlen_k=32,
            causal=True,
            fa_version=4,
        )
        torch.accelerator.synchronize()
        assert not set(cache) - compiled
    finally:
        cache.clear()
        cache.update(saved)
