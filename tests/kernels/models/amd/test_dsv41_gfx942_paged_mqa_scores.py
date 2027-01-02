# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ROCm decode indexer with AITER's joined gfx942 kernels and without them."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.platforms import current_platform


def _on_gfx942() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


pytestmark = pytest.mark.skipif(not _on_gfx942(), reason="the kernels need gfx942")

HEADS, DIM, PAGE, TOPK = 32, 128, 64, 512
CAND_BLOCKS, CAND_BLOCK = 2048, 8
MAX_MODEL_LEN = 1 << 17
PREFIX = "model.layers.24.attn.indexer.k_cache"


@pytest.fixture
def joined(monkeypatch):
    op = pytest.importorskip("aiter.ops.asm.paged_mqa_scores")
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as mod
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import _paged_mqa_scores_op
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    def switch(on: bool) -> None:
        monkeypatch.setattr(rocm_aiter_ops, "_MLA_ENABLED", on)
        _paged_mqa_scores_op.cache_clear()

    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    # Batches that would skip the joined scores for the one-launch top-k.
    monkeypatch.setattr(mod, "_PAGED_MQA_TOPK_ROWS", ())
    switch(True)
    spy = Mock(side_effect=op.paged_mqa_scores)
    spy.off = lambda: switch(False)
    monkeypatch.setattr(op, "paged_mqa_scores", spy)
    init_workspace_manager(torch.device("cuda"))
    yield spy
    reset_workspace_manager()
    _paged_mqa_scores_op.cache_clear()


def _make_step(rows: int, keys: int, seed: int = 0):
    torch.manual_seed(seed)
    fp8 = torch.float8_e4m3fnuz
    q = (torch.randn(rows, HEADS, DIM, device="cuda") * 24).to(fp8)
    weights = torch.rand(rows, HEADS, device="cuda")
    lens = torch.randint(1, keys + 1, (rows,), device="cuda", dtype=torch.int32)
    lens[-1] = keys
    used = -(-keys // PAGE)
    num_pages = used + 64
    tables = torch.zeros(rows, MAX_MODEL_LEN // PAGE, device="cuda", dtype=torch.int32)
    for row in range(rows):
        tables[row, :used] = torch.randperm(num_pages, device="cuda")[:used]
    vals = (torch.randn(num_pages, PAGE * DIM, device="cuda") * 24).to(fp8)
    scales = torch.rand(num_pages, PAGE, device="cuda") * 0.03 + 0.01
    kv = torch.cat([vals.view(torch.uint8), scales.view(torch.uint8)], dim=1)
    return q, weights, lens, tables, kv.view(num_pages, PAGE, DIM + 4)


def _listed_blocks(lens: torch.Tensor) -> torch.Tensor:
    blocks = torch.full((len(lens), CAND_BLOCKS), -1, dtype=torch.int32)
    for row, length in enumerate(lens.tolist()):
        picks = torch.randperm(-(-length // CAND_BLOCK))[:CAND_BLOCKS]
        blocks[row, : picks.numel()] = picks
    return blocks.cuda()


def _decode(monkeypatch, step, blocks: torch.Tensor, write: bool):
    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backends.mla.indexer import (
        DeepSeekV32IndexerDecodeMetadata,
        DeepseekV32IndexerMetadata,
    )
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as mod

    q, weights, lens, tables, kv = step
    rows = q.shape[0]
    decode = DeepSeekV32IndexerDecodeMetadata(
        block_table=tables,
        seq_lens=lens,
        decode_lens=torch.ones(rows, dtype=torch.int32, device="cuda"),
        requires_padding=False,
        schedule_metadata=torch.empty(0, dtype=torch.int32, device="cuda"),
    )
    meta = DeepseekV32IndexerMetadata(
        seq_lens=lens,
        max_seq_len=int(lens.max()),
        slot_mapping=torch.empty(0, dtype=torch.int64, device="cuda"),
        num_decodes=rows,
        num_decode_tokens=rows,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=decode,
    )
    context = SimpleNamespace(
        attn_metadata={PREFIX: meta}, cudagraph_runtime_mode=CUDAGraphMode.NONE
    )
    monkeypatch.setattr(mod, "get_forward_context", lambda: context)
    topk = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
    mod.rocm_aiter_sparse_attn_indexer(
        torch.empty(rows, 1, device="cuda"),
        PREFIX,
        kv,
        q,
        None,
        weights,
        DIM,
        "ue8m0",
        TOPK,
        DIM,
        MAX_MODEL_LEN,
        int(lens.sum()),
        topk,
        skip_k_cache_insert=True,
        candidate_blocks=blocks,
        candidate_block_size=CAND_BLOCK,
        candidate_write=write,
    )
    logits = mod._decode_logits_workspace(rows, MAX_MODEL_LEN).clone()
    return logits, topk.sort(dim=1).values


def _assert_same(got: torch.Tensor, want: torch.Tensor, lens: torch.Tensor) -> None:
    seen = torch.arange(got.shape[1], device="cuda") < lens[:, None]
    assert torch.equal(got[seen].view(torch.int32), want[seen].view(torch.int32))


@pytest.mark.parametrize("write", [True, False], ids=["select", "listed"])
@pytest.mark.parametrize(
    ("rows", "keys"), [(1, 1000), (3, 20000), (16, MAX_MODEL_LEN), (60, 5000)]
)
@torch.inference_mode()
def test_decode_step_matches_separate_launches(joined, monkeypatch, rows, keys, write):
    step = _make_step(rows, keys)
    lens = step[2]
    blocks = _listed_blocks(lens)
    if write:
        blocks.fill_(-7)
    expected_blocks = blocks.clone()
    logits, topk = _decode(monkeypatch, step, blocks, write)
    joined.assert_called_once()

    joined.off()
    expected, expected_topk = _decode(monkeypatch, step, expected_blocks, write)
    joined.assert_called_once()
    _assert_same(logits, expected, lens)
    assert torch.equal(blocks.sort(dim=1).values, expected_blocks.sort(dim=1).values)
    assert torch.equal(topk, expected_topk)


@pytest.mark.parametrize(
    ("rows", "write", "joins"),
    [(61, True, True), (61, False, False), (257, True, False)],
)
@torch.inference_mode()
def test_large_batches_keep_the_separate_launches(
    joined, monkeypatch, rows, write, joins
):
    step = _make_step(rows, 1000)
    _decode(monkeypatch, step, _listed_blocks(step[2]), write)
    assert joined.called == joins


@torch.inference_mode()
def test_mi325x_keeps_the_separate_launches(joined, monkeypatch):
    device = staticmethod(lambda device_id=0: "AMD_Instinct_MI325X")
    monkeypatch.setattr(type(current_platform), "get_device_name", device)
    step = _make_step(61, 1000)
    _decode(monkeypatch, step, _listed_blocks(step[2]), True)
    joined.assert_not_called()


@pytest.mark.parametrize(("draft_tokens", "joins"), [(0, True), (1, False), (3, True)])
@torch.inference_mode()
def test_one_draft_token_claims_no_workspace(joined, monkeypatch, draft_tokens, joins):
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import _paged_mqa_scores_workspace

    op = pytest.importorskip("aiter.ops.asm.paged_mqa_scores")
    monkeypatch.setattr(VllmConfig, "num_speculative_tokens", draft_tokens)
    with set_current_vllm_config(VllmConfig()):
        claimed = _paged_mqa_scores_workspace(op, 16, MAX_MODEL_LEN, "cuda")
    assert (claimed is not None) == joins
    step = _make_step(4, 1000)
    _decode(monkeypatch, step, _listed_blocks(step[2]), write=True)
    assert joined.called == joins


@pytest.mark.parametrize("write", [True, False], ids=["select", "listed"])
@torch.inference_mode()
def test_graph_replay_reads_new_inputs(joined, write):
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import _paged_mqa_scores

    def score(step, blocks):
        q, weights, lens, tables, kv = step
        return _paged_mqa_scores(
            q.unsqueeze(1),
            kv.unsqueeze(-2),
            weights,
            lens,
            tables,
            MAX_MODEL_LEN,
            blocks,
            CAND_BLOCK,
            write,
        )

    step, new = _make_step(4, 20000), _make_step(4, 20000, seed=1)
    blocks, new_blocks = _listed_blocks(step[2]), _listed_blocks(new[2])
    score(step, blocks)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = score(step, blocks)
    for captured, value in zip((*step, blocks), (*new, new_blocks), strict=True):
        captured.copy_(value)
    graph.replay()
    logits, got_blocks = out.clone(), blocks.clone()
    expected = score(new, new_blocks)
    _assert_same(logits, expected, new[2])
    assert torch.equal(got_blocks.sort(dim=1).values, new_blocks.sort(dim=1).values)
