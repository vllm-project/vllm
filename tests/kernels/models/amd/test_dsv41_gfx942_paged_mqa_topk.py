# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ROCm decode indexer with AITER's one-launch gfx942 top-k and without it."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.platforms import current_platform


def _on_gfx942() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


pytestmark = pytest.mark.skipif(not _on_gfx942(), reason="the kernels need gfx942")

HEADS, DIM, TOPK = 32, 128, 512
CAND_BLOCKS, CAND_BLOCK = 2048, 8
MAX_LEN = 1 << 17
PREFIX = "model.layers.24.attn.indexer.k_cache"
KINDS = {"select": (64, 1), "listed": (64, 1), "none": (32, 2)}


@pytest.fixture
def one_launch(monkeypatch):
    op = pytest.importorskip("aiter.ops.asm.paged_mqa_topk")
    if not op.paged_mqa_topk_supports(1, HEADS, 32, TOPK, 1000):
        pytest.skip("AITER has no kernel for this device")
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as mod

    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    monkeypatch.setattr(rocm_aiter_ops, "_MLA_ENABLED", True)
    mod._paged_mqa_topk_op.cache_clear()
    spy = Mock(side_effect=op.paged_mqa_topk)
    spy.off = lambda: monkeypatch.setattr(mod, "_PAGED_MQA_TOPK_ROWS", ())
    monkeypatch.setattr(op, "paged_mqa_topk", spy)
    init_workspace_manager(torch.device("cuda"))
    yield spy
    reset_workspace_manager()
    mod._paged_mqa_topk_op.cache_clear()


def _make_step(rows: int, keys: int, page: int, seed: int = 0):
    torch.manual_seed(seed)
    fp8 = torch.float8_e4m3fnuz
    q = (torch.randn(rows, HEADS, DIM, device="cuda") * 24).to(fp8)
    weights = torch.rand(rows, HEADS, device="cuda")
    lens = torch.randint(1, keys + 1, (rows,), device="cuda", dtype=torch.int32)
    lens[0] = keys
    if rows > 1:
        lens[-1] = 0
    used = -(-keys // page)
    pages = rows * used + 8
    tables = torch.zeros(rows, MAX_LEN // page, device="cuda", dtype=torch.int32)
    tables[:, :used] = torch.randperm(pages, device="cuda")[: rows * used].view(
        rows, -1
    )
    vals = (torch.randn(pages, page * DIM, device="cuda") * 24).to(fp8)
    scales = torch.rand(pages, page, device="cuda") * 0.03 + 0.01
    kv = torch.cat([vals.view(torch.uint8), scales.view(torch.uint8)], dim=1)
    return q, weights, lens, tables, kv.view(pages, page, DIM + 4)


def _blocks(kind: str, lens: torch.Tensor) -> torch.Tensor | None:
    if kind == "none":
        return None
    blocks = torch.full((len(lens), CAND_BLOCKS), -1, dtype=torch.int32)
    for row, length in enumerate(lens.tolist() if kind == "listed" else ()):
        picks = torch.randperm(-(-length // CAND_BLOCK))[:CAND_BLOCKS]
        blocks[row, : picks.numel()] = picks
    return blocks.cuda()


def _metadata(step, ratio: int, **decode):
    from vllm.v1.attention.backends.mla.indexer import (
        DeepSeekV32IndexerDecodeMetadata,
        DeepseekV32IndexerMetadata,
    )

    _, _, lens, tables, _ = step
    rows = len(lens)
    return DeepseekV32IndexerMetadata(
        seq_lens=lens,
        max_seq_len=int(lens.max()) * ratio,
        slot_mapping=torch.empty(0, dtype=torch.int64, device="cuda"),
        num_decodes=rows,
        num_decode_tokens=rows,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=DeepSeekV32IndexerDecodeMetadata(
            block_table=tables,
            seq_lens=lens,
            decode_lens=torch.ones(rows, dtype=torch.int32, device="cuda"),
            schedule_metadata=torch.empty(0, dtype=torch.int32, device="cuda"),
            **{"requires_padding": False, **decode},
        ),
    )


def _index(monkeypatch, metadata, step, kind: str, blocks, topk) -> None:
    from vllm.config import CUDAGraphMode

    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as mod

    q, weights, lens, _, kv = step
    context = SimpleNamespace(
        attn_metadata={PREFIX: metadata}, cudagraph_runtime_mode=CUDAGraphMode.NONE
    )
    monkeypatch.setattr(mod, "get_forward_context", lambda: context)
    mod.rocm_aiter_sparse_attn_indexer(
        torch.empty(len(lens), 1, device="cuda"),
        PREFIX,
        kv,
        q,
        None,
        weights,
        DIM,
        "ue8m0",
        TOPK,
        DIM,
        MAX_LEN * KINDS[kind][1],
        len(lens) * MAX_LEN,
        topk,
        skip_k_cache_insert=True,
        compress_ratio=KINDS[kind][1],
        candidate_blocks=blocks,
        candidate_block_size=0 if blocks is None else CAND_BLOCK,
        candidate_write=kind == "select",
    )


def _topk(rows: int) -> torch.Tensor:
    return torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")


def _sorted(t: torch.Tensor) -> torch.Tensor:
    return t.sort(dim=1).values


CASES = [(kind, rows, keys) for kind in KINDS for rows, keys in [(1, 1100), (4, 65536)]]


@pytest.mark.parametrize(("kind", "rows", "keys"), CASES)
@torch.inference_mode()
def test_matches_separate_launches(one_launch, monkeypatch, kind, rows, keys):
    from vllm.models.deepseek_v41.amd import rocm

    page, ratio = KINDS[kind]
    step = _make_step(rows, keys, page)
    lens, tables = step[2:4]
    blocks = _blocks(kind, lens)
    expected_blocks = None if blocks is None else blocks.clone()
    metadata, topk, expected = _metadata(step, ratio), _topk(rows), _topk(rows)
    _index(monkeypatch, metadata, step, kind, blocks, topk)
    one_launch.assert_called_once()
    published = ({PREFIX: metadata}, PREFIX, tables)
    assert rocm._indexer_topk_ragged(*published, page // 2, rows) is None
    other = ({PREFIX: metadata}, PREFIX, tables.clone())
    assert rocm._indexer_topk_ragged(*other, page, rows) is None
    got = rocm._indexer_topk_ragged(*published, page, rows)
    assert rocm._indexer_topk_ragged(*published, page, rows) is None
    want = rocm._compute_global_topk_ragged_indices_and_indptr_old(
        topk, torch.arange(rows, device="cuda").int(), tables, page, lens > 0
    )
    used = int(want[1][-1])
    assert used == int(lens.clamp(max=TOPK).sum())
    assert torch.equal(got[0][:used], want[0][:used])
    assert torch.equal(got[1], want[1])
    assert torch.equal(got[2], want[2])

    one_launch.off()
    metadata.decode.topk_ragged = (page, *got)
    _index(monkeypatch, metadata, step, kind, expected_blocks, expected)
    one_launch.assert_called_once()
    assert metadata.decode.topk_ragged is None
    assert torch.equal(_sorted(topk), _sorted(expected))
    if kind == "select":
        assert torch.equal(_sorted(blocks), _sorted(expected_blocks))


@pytest.mark.parametrize(
    "why",
    [
        "rows",
        "listed rows",
        "length",
        "listed length",
        "short",
        "long",
        "padding",
        "wide buffer",
        "switch",
        "MI325X",
    ],
)
@torch.inference_mode()
def test_keeps_the_separate_launches(one_launch, monkeypatch, why):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as mod

    kind = {"rows": "none", "long": "none", "length": "select"}.get(why, "listed")
    rows = {"rows": 16, "listed rows": 16, "length": 4, "listed length": 4}.get(why, 1)
    keys = {"length": 4096, "listed length": 40000, "short": 1000, "long": 66000}
    step = _make_step(rows, keys.get(why, 1100), KINDS[kind][0])
    metadata = _metadata(step, KINDS[kind][1], requires_padding=why == "padding")
    topk = _topk(rows)
    if why == "wide buffer":
        topk = torch.cat([topk, topk], dim=1)
    if why == "switch":
        monkeypatch.setattr(rocm_aiter_ops, "_MLA_ENABLED", False)
    if why == "MI325X":
        device = staticmethod(lambda device_id=0: "AMD_Instinct_MI325X")
        monkeypatch.setattr(type(current_platform), "get_device_name", device)
    mod._paged_mqa_topk_op.cache_clear()
    metadata.decode.topk_ragged = (KINDS[kind][0], topk, topk, topk)
    _index(monkeypatch, metadata, step, kind, _blocks(kind, step[2]), topk)
    one_launch.assert_not_called()
    assert metadata.decode.topk_ragged is None


@pytest.mark.parametrize(
    ("owner", "ratio", "wanted"),
    [(False, 2, True), (True, 2, True), (False, 1, False), (True, 1, False)],
)
def test_layers_that_decode_with_fp32_weights(owner, ratio, wanted):
    from vllm.models.deepseek_v41.amd import rocm

    source = SimpleNamespace(_topk_ragged_by_indexer={2}, compress_ratio=ratio)
    layer = source if owner else SimpleNamespace(compress_ratio=ratio)
    layer._static_forward_context = {PREFIX: source}
    layer._index_source_prefix = PREFIX
    wants = rocm.DeepseekV41ROCMAiterMLAAttention._wants_fp32_weights
    assert wants(layer) == wanted


@pytest.mark.parametrize("kind", KINDS)
@torch.inference_mode()
def test_graph_replay_reads_new_inputs(one_launch, monkeypatch, kind):
    page, ratio = KINDS[kind]
    step, new = (_make_step(4, 65536, page, seed) for seed in (0, 1))
    blocks, new_blocks = _blocks(kind, step[2]), _blocks(kind, new[2])
    metadata, topk, expected = _metadata(step, ratio), _topk(4), _topk(4)
    _index(monkeypatch, metadata, step, kind, blocks, topk)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _index(monkeypatch, metadata, step, kind, blocks, topk)
    for captured, value in zip(step, new, strict=True):
        captured.copy_(value)
    if kind == "listed":
        blocks.copy_(new_blocks)
    graph.replay()
    fresh = _metadata(new, ratio)
    _index(monkeypatch, fresh, new, kind, new_blocks, expected)
    assert torch.equal(topk, expected)
    used = int(new[2].clamp(max=TOPK).sum())
    _, slots, *rest = metadata.decode.topk_ragged
    _, new_slots, *new_rest = fresh.decode.topk_ragged
    assert torch.equal(slots[:used], new_slots[:used])
    assert all(torch.equal(a, b) for a, b in zip(rest, new_rest, strict=True))
