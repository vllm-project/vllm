# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import PreTrainedConfig

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.models.deepseek_v4.attention import DeepseekV4IndexerCache
from vllm.models.nex_n3.nvidia.attention import build_nex_n3_rope
from vllm.models.nex_n3.nvidia.indexer import NexN3BF16IndexerCache, indexer_topk
from vllm.models.nex_n3.nvidia.sparse_mla import (
    NexN3BF16SparseMLABackend,
    gather_decode_bf16,
    native_bf16_mla_sparse_interface,
    pack_decode_indices,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.indexer import DeepseekV4IndexerBackend
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

pytestmark = pytest.mark.cpu_test


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
def test_indexer_returns_causal_logical_ids_with_padded_rows():
    dtype = torch.bfloat16
    device = torch.device("cuda")
    cache = torch.tensor([[[5], [9]], [[1], [3]]], dtype=dtype, device=device)
    out = torch.empty((4, 2), dtype=torch.int32, device=device)
    selected = indexer_topk(
        torch.ones((3, 1, 1), dtype=dtype, device=device),
        cache,
        torch.ones((3, 1), dtype=dtype, device=device),
        torch.tensor([7, 31, 31], device=device),
        torch.tensor([0, 0, -1], device=device),
        torch.tensor([[1, 0]], dtype=torch.int32, device=device),
        topk=2,
        max_keys=8,
        out=out,
    )
    assert selected is out
    assert out.tolist() == [[0, 1], [2, 3], [-1, -1], [-1, -1]]


@pytest.mark.parametrize(
    ("cache_cls", "dtype", "width", "backend"),
    [
        (NexN3BF16IndexerCache, torch.bfloat16, 128, NexN3BF16SparseMLABackend),
        (DeepseekV4IndexerCache, torch.uint8, 132, DeepseekV4IndexerBackend),
    ],
)
def test_indexer_cache_selects_backend_from_cache_class(
    cache_cls, dtype, width, backend
):
    cache_config = CacheConfig(block_size=256)
    config = VllmConfig(
        cache_config=cache_config, device_config=DeviceConfig(device="cpu")
    )
    with set_current_vllm_config(config):
        cache = cache_cls(width, dtype, "indexer", cache_config, 4)
        spec = cache.get_kv_cache_config(config).spec
    assert cache.get_attn_backend() is backend
    assert spec.num_states == 64
    element_size = torch.empty((), dtype=dtype).element_size()
    assert spec.state_content_size_bytes == width * element_size


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
def test_sparse_attention_ignores_unwritten_workspace_rows():
    device = torch.device("cuda")
    q = torch.ones((3, 1, 2), dtype=torch.bfloat16, device=device)
    kv = torch.tensor(
        [[[float("nan"), float("nan")]], [[2, 4]]], dtype=q.dtype, device=device
    )
    indices = torch.tensor(
        [[[1, 0]], [[-1, 1]], [[0, 0]]], dtype=torch.int32, device=device
    )
    out_buf = torch.empty_like(q)
    output = native_bf16_mla_sparse_interface(
        q,
        kv,
        indices,
        sm_scale=1.0,
        attn_sink=torch.tensor([6.0], dtype=torch.float32, device=device),
        indices_lens=torch.tensor([1, 2, 0], dtype=torch.int32, device=device),
        out=out_buf,
    )
    assert output is out_buf
    assert output.tolist() == [[[1, 2]], [[1, 2]], [[0, 0]]]


def test_prefill_plan_fits_live_compressed_and_swa_rows():
    metadata = DeepseekSparseSWAMetadata(
        block_table=torch.empty((3, 1), dtype=torch.int32),
        slot_mapping=torch.empty(12, dtype=torch.int64),
        block_size=256,
        num_prefills=3,
        prefill_seq_lens_cpu=torch.tensor([8, 128, 4]),
        prefill_query_lens_cpu=torch.tensor([4, 4, 4]),
        prefill_window_size=8,
        prefill_max_model_len=128,
        prefill_max_num_batched_tokens=12,
    )
    assert metadata.get_prefill_chunk_plan(4, 2) == [(0, 2, 32, 43), (2, 3, 1, 5)]
    assert metadata.get_prefill_chunk_plan(1, 2) == [(0, 3, 0, 11)]


def test_rope_keeps_native_yarn_coefficients_for_both_kernel_dtypes():
    rope_parameters = {
        "main": {"rope_type": "default", "rope_theta": 10000},
        "compress": {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 16,
            "beta_fast": 32,
            "beta_slow": 1,
            "rope_theta": 40000,
        },
    }
    common = dict(
        rope_theta=10000,
        compress_rope_theta=40000,
        rope_parameters=rope_parameters,
    )
    config = PreTrainedConfig(max_position_embeddings=128, **common)
    args = dict(
        head_dim=8, rope_head_dim=8, max_position_embeddings=8, compress_ratio=4
    )
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yarn = build_nex_n3_rope(config, **args)
        unscaled = build_nex_n3_rope(
            PreTrainedConfig(max_position_embeddings=16, **common), **args
        )
    assert yarn.cos_sin_cache.dtype == torch.float32
    assert yarn.nex_n3_cos_sin_cache_bf16.dtype == torch.bfloat16
    assert torch.equal(yarn.nex_n3_cos_sin_cache_bf16, yarn.cos_sin_cache.bfloat16())
    assert not torch.equal(yarn.cos_sin_cache, unscaled.cos_sin_cache)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
def test_gather_decode_bf16_active_lengths_matches_full_gather():
    """Active-length decode gather fills every prefix read by packed indices."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    rows, topk, window, dim = 3, 128, 32, 512
    kv_cache = torch.randn((4, 16, dim), dtype=torch.bfloat16, device=device)
    swa_cache = torch.randn((4, 16, dim), dtype=torch.bfloat16, device=device)
    topk_indices = torch.randint(0, 64, (rows, topk), dtype=torch.int32, device=device)
    swa_indices = torch.randint(0, 64, (rows, window), dtype=torch.int32, device=device)
    topk_lens = torch.tensor([0, 7, 128], dtype=torch.int32, device=device)
    swa_lens = torch.tensor([5, 0, 32], dtype=torch.int32, device=device)

    full = gather_decode_bf16(kv_cache, topk_indices, swa_cache, swa_indices)
    active = torch.full_like(full, float("nan"))
    gather_decode_bf16(
        kv_cache,
        topk_indices,
        swa_cache,
        swa_indices,
        lengths=(topk_lens, swa_lens),
        out=active,
    )
    packed = pack_decode_indices(topk_lens, topk, swa_lens, window)
    kv_flat = kv_cache.view(-1, dim)
    swa_flat = swa_cache.view(-1, dim)
    for r in range(rows):
        t_len, s_len = int(topk_lens[r]), int(swa_lens[r])
        expected_active = torch.cat(
            (
                kv_flat[topk_indices[r, :t_len].long()],
                swa_flat[swa_indices[r, :s_len].long()],
            ),
            dim=0,
        )
        expected_full = torch.cat(
            (kv_flat[topk_indices[r].long()], swa_flat[swa_indices[r].long()]),
            dim=0,
        )
        live_ids = packed[r, : t_len + s_len].long()
        torch.testing.assert_close(
            active.view(-1, dim)[live_ids], expected_active, atol=0, rtol=0
        )
        torch.testing.assert_close(full[r], expected_full, atol=0, rtol=0)


@pytest.mark.skipif(
    not (
        current_platform.is_cuda()
        and current_platform.is_device_capability(90)
        and hasattr(torch.ops._C, "cooperative_topk")
    ),
    reason="SM90 cooperative_topk CUDA only",
)
@pytest.mark.parametrize("max_keys", [32768, 32769])
@pytest.mark.parametrize("queries", [1, 5])
def test_indexer_active_only_decode_matches_full_scan(queries, max_keys):
    """Active-tile decode scoring (max_keys > 8192) matches full-scan top-k."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    heads, dim, block_size, pages, logical_pages = 16, 128, 64, 32, 513
    q = torch.randn((queries, heads, dim), dtype=torch.bfloat16, device=device)
    k_cache = torch.randn((pages, block_size, dim), dtype=torch.bfloat16, device=device)
    weights = torch.randn((queries, heads), dtype=torch.bfloat16, device=device)
    pos_pool = [6000, 0, 3, 511, 2400]
    positions = torch.tensor(pos_pool[:queries], dtype=torch.int64, device=device)
    token_to_req = torch.zeros((queries,), dtype=torch.int32, device=device)
    block_table = (
        torch.arange(logical_pages, dtype=torch.int32, device=device) % pages
    ).unsqueeze(0)

    ref = torch.empty((queries, 512), dtype=torch.int32, device=device)
    active = torch.empty((queries, 512), dtype=torch.int32, device=device)
    indexer_topk(
        q,
        k_cache,
        weights,
        positions,
        token_to_req,
        block_table,
        topk=512,
        compress_ratio=4,
        max_keys=4096,
        out=ref,
        is_decode=True,
    )
    indexer_topk(
        q,
        k_cache,
        weights,
        positions,
        token_to_req,
        block_table,
        topk=512,
        compress_ratio=4,
        max_keys=max_keys,
        out=active,
        is_decode=True,
    )
    assert torch.equal(active, ref)
