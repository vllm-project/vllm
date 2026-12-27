# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for deterministic startup `--prefix-match-unit auto` resolution."""

import logging

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.config import CacheConfig, KVTransferConfig, ParallelConfig, VllmConfig
from vllm.v1.core.kv_cache_utils import (
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.prefix_match_tuning import (
    auto_tune_prefix_match_unit,
    get_prefix_match_unit_candidates,
    select_prefix_match_unit,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    HiSparseHostManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    MLAAttentionSpec,
)


def _glm5_hybrid_kv_cache_config(
    *,
    block_size: int = 1024,
    index_kpool: int = 4,
    ckpt_alignment: int | None = 32,
    tail_ring: int = 8,
    with_hisparse: bool = False,
    with_swa: bool = False,
) -> KVCacheConfig:
    """Build a GLM-5.3-Flash-like hybrid KV cache config (MLA + kpool + KDA + tail)."""
    mla_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.float8_e4m3fn,
        tokens_per_state=index_kpool,
    )
    mla_group = (
        new_kv_cache_group(["mla"], mla_spec, HiSparseHostManager.config())
        if with_hisparse
        else new_kv_cache_group(["mla"], mla_spec)
    )
    mamba_group = new_kv_cache_group(
        ["kda"],
        MambaSpec(
            block_size=block_size,
            shapes=((4, 128), (8, 128, 128)),
            dtypes=(torch.bfloat16, torch.float32),
        ),
        MambaManager.config(
            enable_prefix_caching=True,
            num_prefill_checkpoint_blocks=int(ckpt_alignment is not None),
            prefill_checkpoint_alignment=ckpt_alignment,
        ),
    )
    tail_group = new_kv_cache_group(
        ["kpool_tail"],
        AttentionSpec(
            block_size=tail_ring,
            num_kv_heads=2,
            head_size=128,
            head_size_v=0,
            dtype=torch.bfloat16,
            dcp_sharded=False,
        ),
        CircularBufferManager.config(),
    )
    groups = [mla_group, mamba_group, tail_group]
    if with_swa:
        groups.append(
            new_kv_cache_group(
                ["swa"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.bfloat16,
                ),
                SlidingWindowManager.config(sliding_window=block_size),
            )
        )
    return KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)


@pytest.mark.parametrize(
    ("block_size", "ckpt_alignment", "expected"),
    [
        (640, 16, [16, 32, 64, 80, 128, 160, 320]),
        (1024, 32, [32, 64, 128, 256, 512]),
        (1280, 64, [64, 128, 256, 320, 640]),
        (1152, 64, [64, 128, 192, 384, 576]),
        # Sparse-divisor hybrid block sizes (e.g. 2112 = 64 * 33, 1920, 2304).
        (2112, 64, [64, 192, 704]),
        (1920, 64, [64, 128, 192, 320, 384, 640, 960]),
        (2304, 64, [64, 128, 192, 256, 384, 576, 768, 1152]),
    ],
)
def test_glm5_hybrid_candidate_enumeration(
    block_size: int, ckpt_alignment: int, expected: list[int]
):
    kv_config = _glm5_hybrid_kv_cache_config(
        block_size=block_size, index_kpool=4, ckpt_alignment=ckpt_alignment
    )
    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            block_size=block_size,
            enable_prefix_caching=True,
            prefix_match_unit="auto",
        )
    )
    candidates, target, reason = get_prefix_match_unit_candidates(
        kv_config, vllm_config
    )
    assert reason is None
    assert candidates == expected
    assert min(candidates) >= ckpt_alignment
    assert max(candidates) < block_size
    assert target == max(ckpt_alignment, 64)


def test_no_internal_prefill_checkpoints_falls_back_to_none(
    caplog: pytest.LogCaptureFixture,
):
    kv_config = _glm5_hybrid_kv_cache_config(block_size=1024, ckpt_alignment=None)
    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            block_size=1024,
            enable_prefix_caching=True,
            prefix_match_unit="auto",
        )
    )
    candidates, target, reason = get_prefix_match_unit_candidates(
        kv_config, vllm_config
    )
    assert candidates == []
    assert target == 0
    assert reason is not None
    assert "no internal prefill checkpoints" in reason

    with caplog.at_level(logging.INFO):
        selected = auto_tune_prefix_match_unit(kv_config, vllm_config)
    assert selected is None
    assert vllm_config.cache_config.prefix_match_unit is None
    assert "falling back to None" in caplog.text
    assert "no internal prefill checkpoints" in caplog.text


@pytest.mark.parametrize(
    ("block_size", "index_kpool", "ckpt_alignment"),
    [
        # Strictly never drops below prefill_checkpoint_alignment.
        (64, 4, 64),
        # Sparse-divisor block_size=2112 is divisible by kpool=4, but has no
        # divisor multiple of ckpt_alignment=128.
        (2112, 4, 128),
        # Non-divisible checkpoint alignment falls back smoothly instead of splitting.
        (96, 4, 64),
    ],
)
def test_strict_checkpoint_floor_and_sparse_divisors_fall_back_smoothly(
    block_size: int,
    index_kpool: int,
    ckpt_alignment: int,
    caplog: pytest.LogCaptureFixture,
):
    kv_config = _glm5_hybrid_kv_cache_config(
        block_size=block_size,
        index_kpool=index_kpool,
        ckpt_alignment=ckpt_alignment,
        tail_ring=4,
    )
    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            block_size=block_size,
            enable_prefix_caching=True,
            prefix_match_unit="auto",
        )
    )
    candidates, target, reason = get_prefix_match_unit_candidates(
        kv_config, vllm_config
    )
    assert candidates == []
    assert target == 0
    assert reason is not None
    assert "no supported sub-block" in reason

    with caplog.at_level(logging.INFO):
        selected = auto_tune_prefix_match_unit(kv_config, vllm_config)
    assert selected is None
    assert vllm_config.cache_config.prefix_match_unit is None
    assert "falling back to None" in caplog.text
    assert "no supported sub-block" in caplog.text


@pytest.mark.parametrize(
    ("kwargs", "enable_prefix_caching"),
    [
        ({"with_hisparse": True}, True),
        ({"with_swa": True}, True),
        ({}, False),
    ],
)
def test_auto_falls_back_to_none_when_subblock_hits_unsupported(
    kwargs: dict[str, bool], enable_prefix_caching: bool
):
    kv_config = _glm5_hybrid_kv_cache_config(block_size=1024, **kwargs)
    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            block_size=1024,
            enable_prefix_caching=enable_prefix_caching,
            prefix_match_unit="auto",
        )
    )
    selected = auto_tune_prefix_match_unit(kv_config, vllm_config)
    assert selected is None
    assert vllm_config.cache_config.prefix_match_unit is None
    resolve_kv_cache_block_sizes(kv_config, vllm_config)


def test_auto_falls_back_to_none_for_single_group():
    single = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=64, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
                ),
            )
        ],
    )
    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            block_size=64, enable_prefix_caching=True, prefix_match_unit="auto"
        )
    )
    assert auto_tune_prefix_match_unit(single, vllm_config) is None
    assert vllm_config.cache_config.prefix_match_unit is None
    assert resolve_kv_cache_block_sizes(single, vllm_config) == (64, 64)


@pytest.mark.parametrize(
    ("block_size", "ckpt_alignment", "expected"),
    [
        (640, 16, 64),
        (1024, 32, 64),
        (1088, 64, 64),
        (2112, 64, 64),
        (1280, 128, 128),
        # When no sub-block candidate reaches target=64 (only 32 < 96), pick 32.
        (96, 32, 32),
    ],
)
def test_select_prefix_match_unit_picks_knee_point_or_closest_valid(
    block_size: int, ckpt_alignment: int, expected: int
):
    kv_config = _glm5_hybrid_kv_cache_config(
        block_size=block_size, ckpt_alignment=ckpt_alignment, tail_ring=4
    )
    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            block_size=block_size,
            enable_prefix_caching=True,
            prefix_match_unit="auto",
        )
    )
    candidates, target, _ = get_prefix_match_unit_candidates(kv_config, vllm_config)
    assert candidates
    assert select_prefix_match_unit(candidates, target) == expected


def test_auto_tune_end_to_end_and_logs_observability(
    caplog: pytest.LogCaptureFixture,
):
    kv_config = _glm5_hybrid_kv_cache_config(block_size=640, ckpt_alignment=16)
    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            block_size=640,
            enable_prefix_caching=True,
            prefix_match_unit="auto",
        )
    )

    with caplog.at_level(logging.INFO):
        selected = auto_tune_prefix_match_unit(kv_config, vllm_config)
    assert selected == 64
    assert vllm_config.cache_config.prefix_match_unit == 64
    assert "selected 64" in caplog.text
    assert "candidates=[16, 32, 64, 80, 128, 160, 320]" in caplog.text

    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_config, vllm_config)
    hit_align = resolve_cache_hit_alignment_tokens(
        kv_config, vllm_config, sched_bs, hash_bs
    )
    assert hash_bs == 64
    assert hit_align == 64


def test_auto_consistent_across_hash_algos_kv_connector_and_dp():
    kv_config = _glm5_hybrid_kv_cache_config(block_size=1024, ckpt_alignment=32)
    configs = [
        VllmConfig(
            cache_config=CacheConfig(
                block_size=1024,
                enable_prefix_caching=True,
                prefix_match_unit="auto",
                prefix_caching_hash_algo=algo,
            )
        )
        for algo in ("sha256", "sha256_cbor", "xxhash", "xxhash_cbor")
    ]
    configs.append(
        VllmConfig(
            cache_config=CacheConfig(
                block_size=1024, enable_prefix_caching=True, prefix_match_unit="auto"
            ),
            parallel_config=ParallelConfig(data_parallel_size=4, data_parallel_rank=3),
        )
    )
    configs.append(
        VllmConfig(
            cache_config=CacheConfig(
                block_size=1024, enable_prefix_caching=True, prefix_match_unit="auto"
            ),
            kv_transfer_config=KVTransferConfig(
                kv_connector="ExampleConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"store_chunk_size": 128},
            ),
        )
    )
    results = [auto_tune_prefix_match_unit(kv_config, cfg) for cfg in configs]
    assert results == [64] * len(configs)


def test_resolve_kv_cache_block_sizes_rejects_unresolved_auto():
    kv_config = _glm5_hybrid_kv_cache_config(block_size=1024, ckpt_alignment=32)
    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            block_size=1024, enable_prefix_caching=True, prefix_match_unit="auto"
        )
    )
    with pytest.raises(ValueError, match="prefix_match_unit='auto' must be resolved"):
        resolve_kv_cache_block_sizes(kv_config, vllm_config)
