# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank a decode step with the FP8 indexer, then pack it by its row lengths."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-specific tests"
)

HEADS, DIM, PAGE, TOPK = 32, 128, 64, 512
MAX_MODEL_LEN = 1 << 16
PREFIX = "indexer"
ROWS = [0, 1, 300, TOPK, TOPK + 1, 5000]


@pytest.fixture(autouse=True)
def _aiter(monkeypatch):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import mqa_logits_module
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        is_workspace_manager_initialized,
    )

    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    if mqa_logits_module() is None:
        pytest.skip("AITER's MQA logits module is not installed")
    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device("cuda"))


def _metadata(lens, tables, **decode):
    from vllm.v1.attention.backends.mla.indexer import (
        DeepSeekV32IndexerDecodeMetadata,
        DeepseekV32IndexerMetadata,
    )

    n = len(lens)
    return DeepseekV32IndexerMetadata(
        seq_lens=torch.empty(0, device="cuda"),
        max_seq_len=max(lens),
        slot_mapping=torch.full((n,), -1, dtype=torch.int64, device="cuda"),
        num_decodes=n,
        num_decode_tokens=n,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=DeepSeekV32IndexerDecodeMetadata(
            tables,
            seq_lens=torch.tensor(lens, dtype=torch.int32, device="cuda")[:, None],
            decode_lens=torch.ones(n, dtype=torch.int32, device="cuda"),
            schedule_metadata=torch.empty(0, device="cuda"),
            **{"requires_padding": False, **decode},
        ),
    )


def _ranker(monkeypatch, ratio):
    from aiter import dtypes

    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse

    torch.manual_seed(ratio)
    n, pages = len(ROWS), (max(ROWS) + PAGE - 1) // PAGE
    tables = torch.randperm(n * pages, device="cuda").int().view(n, pages)
    kv = torch.zeros(n * pages, PAGE, DIM + 4, dtype=torch.uint8, device="cuda")
    rocm_aiter_mla_sparse.indexer_k_quant_and_cache_triton(
        torch.randn(n * pages * PAGE, DIM, dtype=torch.bfloat16, device="cuda"),
        kv,
        torch.arange(n * pages * PAGE, device="cuda"),
        128,
        "ue8m0",
    )
    context = SimpleNamespace(
        attn_metadata={PREFIX: _metadata(ROWS, tables)},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    monkeypatch.setattr(rocm_aiter_mla_sparse, "get_forward_context", lambda: context)
    topk = torch.randint(0, 999, (n, TOPK), dtype=torch.int32, device="cuda")
    q = (torch.randn(n, HEADS, DIM, device="cuda") * 0.5).to(dtypes.fp8)
    weights = torch.randn(n, HEADS, device="cuda")

    def rank(blocks=None, write=False):
        rocm_aiter_mla_sparse.rocm_aiter_sparse_attn_indexer(
            torch.empty(n, 1, device="cuda"),
            PREFIX,
            kv,
            q,
            None,
            weights,
            128,
            "ue8m0",
            TOPK,
            DIM,
            MAX_MODEL_LEN,
            max(ROWS),
            topk,
            skip_k_cache_insert=True,
            compress_ratio=ratio,
            candidate_blocks=blocks,
            candidate_block_size=0 if blocks is None else 8,
            candidate_write=write,
        )

    return context.attn_metadata, tables, topk, rank


@pytest.mark.parametrize("candidates", [False, True])
@pytest.mark.parametrize("ratio", [1, 2])
@torch.inference_mode()
def test_decode_step_ranks_and_packs(monkeypatch, ratio, candidates):
    from vllm.models.deepseek_v41.amd import rocm

    attn_metadata, tables, topk, rank = _ranker(monkeypatch, ratio)
    n, blocks = len(ROWS), None
    if candidates:
        blocks = torch.full((n, 128), -1, dtype=torch.int32, device="cuda")
    for write in [True, False] if candidates else [False]:
        rank(blocks, write)
    for keys, row in zip(ROWS, topk.tolist()):
        filled = min(TOPK, keys)
        assert len(set(row[:filled])) == filled
        assert all(0 <= key < keys for key in row[:filled])
        assert row[filled:] == [-1] * (TOPK - filled)
    if candidates:
        for allowed, row in zip(blocks.tolist(), topk.tolist()):
            assert {key // 8 for key in row if key >= 0} <= set(allowed)

    case = (
        topk,
        torch.arange(n, dtype=torch.int32, device="cuda"),
        tables,
        PAGE,
        torch.tensor([keys > 0 for keys in ROWS], device="cuda"),
    )
    want = rocm._compute_global_topk_ragged_indices_and_indptr_old(*case)
    row_lens = rocm._decode_row_lens(attn_metadata, PREFIX)
    got = rocm._pack_topk_ragged_from_lens(topk, row_lens, *case[1:])
    nnz = int(want[1][-1])
    assert nnz == sum(min(TOPK, keys) for keys in ROWS)
    assert torch.equal(got[2], want[2])
    assert torch.equal(got[1], want[1])
    assert torch.equal(got[0][:nnz], want[0][:nnz])


@pytest.mark.parametrize("enabled", [True, False])
@torch.inference_mode()
def test_mla_switch_keeps_the_separate_launches(monkeypatch, enabled):
    from torch.profiler import ProfilerActivity, profile

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.deepseek_v41.amd import rocm

    monkeypatch.setattr(rocm_aiter_ops, "_MLA_ENABLED", enabled)
    attn_metadata, tables, topk, rank = _ranker(monkeypatch, 1)
    rows = torch.arange(len(ROWS), dtype=torch.int32, device="cuda")

    def step():
        rank()
        rocm.compute_global_topk_ragged_indices_and_indptr(
            topk,
            rows,
            tables,
            PAGE,
            rows >= 0,
            row_lens=rocm._decode_row_lens(attn_metadata, PREFIX),
        )

    step()
    torch.accelerator.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        step()
    events = sorted(prof.events(), key=lambda e: e.time_range.start)
    launches = [e.name for e in events if ".kd" in e.name]
    fills_first = "FillFunctor<int>" in launches[0]
    packs = [name for name in launches if name.startswith("_pack_")]
    kernel = "from_lens" if enabled else "global_topk"
    assert fills_first != enabled, launches
    assert len(packs) == 1 and kernel in packs[0], launches


@pytest.mark.parametrize("why", ["padding", "dcp", "no decode", "no indexer"])
def test_decode_row_lens_needs_a_length_per_row(why):
    from vllm.models.deepseek_v41.amd.rocm import _decode_row_lens

    lens = torch.tensor([9, 9], dtype=torch.int32, device="cuda")
    decode = {
        "padding": {"requires_padding": True},
        "dcp": {"global_seq_lens": lens},
    }
    metadata = _metadata([4, 5], lens[:, None], **decode.get(why, {}))
    if why == "no decode":
        metadata.decode = None
    prefix = None if why == "no indexer" else PREFIX
    assert _decode_row_lens({PREFIX: metadata}, prefix) is None


def test_decode_row_lens_covers_every_row_of_a_sharded_mxfp4_step():
    from dataclasses import fields

    from vllm.models.deepseek_v41.amd.rocm import _decode_row_lens
    from vllm.v1.attention.backends.mla.rocm_paged_mxfp4_indexer import (
        RocmMxfp4IndexerMetadata,
    )

    step = torch.tensor([4, 5, 6, 7], dtype=torch.int32, device="cuda")
    base = _metadata([4, 5], step[:2, None])
    metadata = RocmMxfp4IndexerMetadata(
        **{f.name: getattr(base, f.name) for f in fields(base)},
        decode_step_row_lens=step,
    )
    assert _decode_row_lens({PREFIX: metadata}, PREFIX) is step
