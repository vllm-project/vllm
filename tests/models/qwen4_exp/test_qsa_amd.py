# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
import itertools
import math
import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from vllm import _aiter_ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.warmup import qwen4_exp_qsa_warmup
from vllm.models.qwen4_exp.amd import (
    model as _qwen4_exp_model,  # noqa: F401
)
from vllm.models.qwen4_exp.amd import ple_layer as ple_layer_module
from vllm.models.qwen4_exp.amd import qsa as qsa_owner
from vllm.models.qwen4_exp.amd import qsa_indexer
from vllm.models.qwen4_exp.amd.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.amd.ops import qsa_flydsl_prefill as fly
from vllm.models.qwen4_exp.amd.ops.qsa_prepare import (
    qsa_prepare,
    supports_fused_pre_indexer,
)
from vllm.models.qwen4_exp.amd.qsa_indexer import (
    QSAIndexer,
    apply_qsa_rmsnorm,
    apply_qsa_rope,
)
from vllm.models.qwen4_exp.common.qsa import QSAPrefillLayout, host_prefill_layout
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import (
    canonicalize_singleton_dim_strides,
    set_random_seed,
)
from vllm.v1.attention.backend import CommonAttentionMetadata

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="AMD QSA requires ROCm",
)

requires_qsa_kernels = pytest.mark.skipif(
    not HAS_TRITON,
    reason="AMD QSA kernels require Triton",
)

# AITER's own answers (the cache's pool, the slot table, the op): older AITER
# builds lack them, so what depends on them is skipped there.
requires_aiter_qsa = pytest.mark.skipif(
    not rocm_aiter_ops._qsa_sparse_prefill_importable(),
    reason="needs an AITER with the QSA sparse prefill API (ROCm/aiter#7556)",
)


def test_ple_ngram_embedding_custom_op_uses_resident_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer_name = "model.layers.0.ple"
    layer = ple_layer_module.Qwen4ExpPLELayer.__new__(ple_layer_module.Qwen4ExpPLELayer)
    torch.nn.Module.__init__(layer)
    layer.ple_embedding = torch.nn.Module()
    layer.ple_embedding.ngram_embedding = torch.nn.Embedding(8, 3)
    context = SimpleNamespace(no_compile_layers={layer_name: layer})
    monkeypatch.setattr(ple_layer_module, "get_forward_context", lambda: context)

    ngram_ids = torch.tensor([[0, 1], [2, 3]])
    output = torch.empty(2, 6)
    ple_layer_module.qwen4_exp_amd_ple_ngram_embedding(
        ngram_ids,
        output,
        layer_name,
    )

    expected = layer.ple_embedding.ngram_embedding(ngram_ids).flatten(-2)
    torch.testing.assert_close(output, expected)


def _qsa_sparse_paged_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    output = torch.zeros_like(q)
    repeats = q.shape[1] // k_cache.shape[2]
    page_size = k_cache.shape[1]
    for row in range(q.shape[0]):
        logical = logical_indices[row]
        logical = logical[logical >= 0].long()
        if not logical.numel():
            continue
        request = token_to_req[row].long()
        pages = block_table[request, logical // page_size].long()
        offsets = logical % page_size
        keys = k_cache[pages, offsets].repeat_interleave(repeats, dim=1)
        values = v_cache[pages, offsets].repeat_interleave(repeats, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), keys.float())
        probabilities = torch.softmax(scores * softmax_scale, dim=-1)
        output[row] = torch.einsum("hk,khd->hd", probabilities, values.float()).to(
            q.dtype
        )
    return output


def test_qsa_rope_uses_platform_dispatch() -> None:
    tensor = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
    positions = torch.tensor([0, 1])
    calls = []

    def apply_rotary_emb(
        rotary_input: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        calls.append((rotary_input, cos, sin))
        return rotary_input + 1

    rotary_emb = SimpleNamespace(
        rotary_dim=2,
        apply_rotary_emb=apply_rotary_emb,
        _match_cos_sin_cache_dtype=lambda _: torch.zeros(2, 4),
    )

    output = apply_qsa_rope(rotary_emb, positions, tensor)

    assert len(calls) == 1
    torch.testing.assert_close(output[..., :2], tensor[..., :2] + 1)
    torch.testing.assert_close(output[..., 2:], tensor[..., 2:])


def test_qsa_rmsnorm_uses_portable_implementation(default_vllm_config) -> None:
    norm = GemmaRMSNorm(4, eps=1e-6)
    norm.weight.data.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))
    tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    output = apply_qsa_rmsnorm(norm, tensor)

    torch.testing.assert_close(output, norm.forward_native(tensor))


def _make_attn(*, use_fused: bool) -> SimpleNamespace:
    """The main-attention fields the fused QSA prepare reads from its owner."""
    return SimpleNamespace(
        use_fused_qsa_prepare=use_fused,
        kv_cache=torch.zeros(1, 2, 16, 8),
        kv_cache_dtype="auto",
        q_norm=GemmaRMSNorm(4, eps=1e-6),
        k_norm=GemmaRMSNorm(4, eps=1e-6),
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )


def _make_indexer(
    monkeypatch: pytest.MonkeyPatch, *, use_fused: bool, num_tokens: int = 2
) -> QSAIndexer:
    """A QSAIndexer whose unfused path runs for real, with no projection weights.

    Both branches have to be reachable: a fused-path test is only meaningful if
    the unfused one it replaces would otherwise have executed.
    """
    heads, head_dim = 2, 4
    indexer = QSAIndexer.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_n_heads = heads
    indexer.index_kv_heads = 1
    indexer.index_head_dim = head_dim
    indexer.compress_ratio = 2
    indexer.indexer_dtype = torch.bfloat16
    indexer.use_fused_pre_indexer = use_fused
    indexer.skip_topk = True
    indexer.index_qk_proj = lambda hidden_states: (
        torch.zeros(hidden_states.shape[0], (heads + 1) * head_dim),
        None,
    )
    indexer.q_layernorm = GemmaRMSNorm(head_dim, eps=1e-6)
    indexer.k_layernorm = GemmaRMSNorm(head_dim, eps=1e-6)
    indexer.rotary_emb = SimpleNamespace(
        cos_sin_cache=torch.zeros(16, head_dim),
        rotary_dim=head_dim // 2,
        apply_rotary_emb=lambda tensor, cos, sin: tensor,
        _match_cos_sin_cache_dtype=lambda _: torch.zeros(16, head_dim),
    )
    # The raw cache's full width carries the MRoPE position tail that the fused
    # kernel writes; key_cache is only the leading key columns.
    indexer.raw_key_cache = SimpleNamespace(
        kv_cache=torch.zeros(1, 4, 1, head_dim + 12),
        key_cache=torch.zeros(1, 4, 1, head_dim),
        cache_rope_positions=True,
        rope_position_offset=head_dim,
    )
    indexer.compressed_key_cache = SimpleNamespace(
        kv_cache=torch.zeros(1, 2, 1, head_dim)
    )
    raw_metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        slot_mapping=torch.arange(num_tokens),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
        logical_positions=torch.arange(num_tokens),
        token_to_req=torch.zeros(num_tokens, dtype=torch.int32),
    )
    compressed_metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        slot_mapping=torch.arange(num_tokens),
        k_work_metadata=torch.zeros(1, 2, dtype=torch.int32),
    )
    monkeypatch.setattr(
        indexer, "_metadata", lambda: (raw_metadata, compressed_metadata)
    )
    indexer.test_metadata = (raw_metadata, compressed_metadata)
    return indexer


@pytest.mark.usefixtures("default_vllm_config")
def test_qsa_fused_prepare_replaces_the_unfused_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    indexer = _make_indexer(monkeypatch, use_fused=True)
    attn = _make_attn(use_fused=True)
    calls = []
    main_outputs = (torch.empty(0), torch.empty(0))

    def fake_prepare(*args, **kwargs):
        calls.append((args, kwargs))
        return main_outputs

    monkeypatch.setattr(qsa_indexer, "qsa_prepare", fake_prepare)
    monkeypatch.setattr(
        QSAIndexer,
        "_update_and_compress",
        lambda *args, **kwargs: pytest.fail("fused path ran the unfused chain"),
    )
    rows = torch.tensor([[3, 1, -1], [5, 2, 0]], dtype=torch.int32)
    qkv = torch.zeros(4, 16)
    slot_mapping = torch.arange(4)
    gate_out = torch.empty(4, 1, 4)

    actual, actual_main = QSAIndexer.forward(
        indexer,
        torch.zeros(2, 8),
        torch.tensor([7, 8]),
        rows,
        attn=attn,
        qkv=qkv,
        slot_mapping=slot_mapping,
        gate_out=gate_out,
    )

    assert actual is rows
    assert actual_main is main_outputs
    assert len(calls) == 1
    args, kwargs = calls[0]
    passed = inspect.signature(qsa_prepare).bind(*args, **kwargs).arguments
    _, compressed_metadata = indexer.test_metadata
    # The kernel addresses the raw cache at its full width and writes the MRoPE
    # position tail itself, so it needs kv_cache, not the key_cache view.
    assert passed["state_cache"] is indexer.raw_key_cache.kv_cache
    assert passed["compressed_cache"] is indexer.compressed_key_cache.kv_cache
    assert passed["k_work_metadata"] is compressed_metadata.k_work_metadata
    assert passed["compress_ratio"] == indexer.compress_ratio
    assert passed["rope_pos_offset"] == indexer.index_head_dim
    # Main attention: only the real tokens, the vLLM cache viewed per token,
    # and the gate landing in the caller's buffer.
    assert passed["main_qkv"].shape[0] == 2
    assert passed["main_qkv"].data_ptr() == qkv.data_ptr()
    assert passed["main_slot_mapping"].shape == (2,)
    assert passed["main_kv_cache"].shape == (1, 16, 2, 8)
    assert passed["main_kv_cache"].data_ptr() == attn.kv_cache.data_ptr()
    assert passed["main_gate_out"].shape[0] == 2
    assert passed["main_gate_out"].data_ptr() == gate_out.data_ptr()
    assert passed["main_q_norm_weight"] is attn.q_norm.weight
    assert passed["main_k_norm_weight"] is attn.k_norm.weight


@pytest.mark.usefixtures("default_vllm_config")
def test_qsa_unsupported_config_keeps_the_unfused_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    indexer = _make_indexer(monkeypatch, use_fused=False)
    monkeypatch.setattr(
        qsa_indexer,
        "qsa_prepare",
        lambda *args, **kwargs: pytest.fail("unfused path ran the fused kernel"),
    )
    updates = []
    monkeypatch.setattr(
        QSAIndexer,
        "_update_and_compress",
        lambda *args, **kwargs: updates.append(args),
    )
    rows = torch.tensor([[3, 1, -1], [5, 2, 0]], dtype=torch.int32)

    actual, main_outputs = QSAIndexer.forward(
        indexer,
        torch.zeros(2, 8),
        torch.tensor([7, 8]),
        rows,
        attn=_make_attn(use_fused=False),
    )

    assert actual is rows
    assert main_outputs is None
    assert len(updates) == 1


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param({}, True, id="qwen3_8_flash_next"),
        pytest.param({"is_neox_style": False}, False, id="not-neox"),
        pytest.param({"rotary_dim": 128}, False, id="rotary-dim"),
        pytest.param({"mrope_interleaved": False}, False, id="mrope-not-interleaved"),
        pytest.param({"mrope_section": (11, 11, 10, 0)}, False, id="mrope-section-len"),
    ],
)
def test_fused_pre_indexer_gate_is_config_shaped(overrides, expected) -> None:
    # Qwen3.8-Flash-Next's indexer geometry, which both vendors satisfy.
    rotary = SimpleNamespace(
        rotary_dim=64,
        is_neox_style=True,
        mrope_section=(11, 11, 10),
        mrope_interleaved=True,
    )
    for name, value in overrides.items():
        setattr(rotary, name, value)

    assert (
        supports_fused_pre_indexer(
            rotary, head_dim=128, num_kv_heads=1, compress_ratio=4
        )
        is expected
    )


def test_qsa_selection_uses_portable_topk_on_rocm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = 2
    token_topk = 8
    compress_ratio = 4
    block_topk = token_topk // compress_ratio
    blocks = torch.empty((rows, block_topk), dtype=torch.int32)
    visible_blocks = torch.tensor([4, 6], dtype=torch.int32)
    logits = torch.empty((rows, 8), dtype=torch.float32)
    selection_output = torch.empty(
        (rows, token_topk + compress_ratio - 1), dtype=torch.int32
    )
    topk_call: dict[str, Any] = {}

    monkeypatch.setattr(
        qsa_ops,
        "qsa_mqa_paged",
        lambda *args, **kwargs: (logits, visible_blocks),
    )
    monkeypatch.setattr(qsa_ops.current_platform, "is_cuda", lambda: False)

    def top_k_per_row_decode(
        topk_logits,
        next_n,
        seq_lens,
        raw_topk_indices,
        num_rows,
        stride0,
        stride1,
        topk_tokens,
    ) -> None:
        topk_call.update(
            logits=topk_logits,
            next_n=next_n,
            seq_lens=seq_lens,
            raw_topk_indices=raw_topk_indices,
            num_rows=num_rows,
            strides=(stride0, stride1),
            topk_tokens=topk_tokens,
        )
        raw_topk_indices.zero_()

    def expand_qsa_block_indices(*args) -> None:
        args[-1].fill_(-1)

    monkeypatch.setattr(qsa_ops.ops, "top_k_per_row_decode", top_k_per_row_decode)
    monkeypatch.setattr(
        qsa_ops,
        "expand_qsa_block_indices_cuda",
        expand_qsa_block_indices,
    )

    output = qsa_ops.qsa_select_paged_tokens(
        torch.empty((rows, 1, 1)),
        torch.empty((1, 4, 1, 1)),
        torch.empty((1, 2), dtype=torch.int32),
        torch.zeros(rows, dtype=torch.int32),
        torch.arange(rows, dtype=torch.int32),
        torch.tensor([8], dtype=torch.int32),
        token_topk,
        compress_ratio,
        selection_output,
    )

    assert output is selection_output
    assert torch.all(output == -1)
    assert topk_call["logits"] is logits
    assert topk_call["next_n"] == 1
    assert topk_call["seq_lens"] is visible_blocks
    assert topk_call["raw_topk_indices"].shape == blocks.shape
    assert topk_call["num_rows"] == rows
    assert topk_call["strides"] == (logits.stride(0), logits.stride(1))
    assert topk_call["topk_tokens"] == block_topk


def _qsa_mqa_paged_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    visible_lengths: torch.Tensor,
) -> torch.Tensor:
    pages = page_table.index_select(0, token_to_req.long()).long()
    keys = k_cache[pages, :, 0, :].flatten(1, 2)
    scores = torch.einsum("rhd,rnd->rnh", q.float(), keys.float())
    logits = torch.relu(scores).sum(dim=-1) / math.sqrt(q.shape[-1])
    positions = torch.arange(keys.shape[1], device=q.device).unsqueeze(0)
    return logits.masked_fill(positions >= visible_lengths.unsqueeze(1), -torch.inf)


def _indexer_tensor(shape: tuple[int, ...], dtype: str) -> torch.Tensor:
    torch_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp8": current_platform.fp8_dtype(),
    }[dtype]
    return torch.randn(shape, device="cuda").to(torch_dtype)


class _KernelSpy:
    """Counts launches of a Triton kernel."""

    def __init__(self, kernel) -> None:
        self.kernel = kernel
        self.launches = 0

    def __getitem__(self, grid):
        self.launches += 1
        return self.kernel[grid]


@requires_qsa_kernels
@pytest.mark.parametrize(
    "num_rows,table_width",
    [
        pytest.param(1, 64, id="one_row"),
        pytest.param(32, 64, id="decode32"),
        pytest.param(128, 168, id="decode128_wide_table"),
        pytest.param(1024, 8, id="prefill_chunk"),
    ],
)
def test_qsa_mqa_paged_scores_visible_columns(num_rows: int, table_width: int) -> None:
    """The scores of each row's visible columns (the ones the top-k reads)
    match a reference whatever the page table's width; a padding row and
    unmapped pages are handled."""
    torch.manual_seed(3)
    heads, head_dim, page_size, compress_ratio = 4, 128, 64, 4
    num_requests = 3
    pages = num_requests * table_width + 1
    k_cache = torch.randn(
        pages, page_size, 1, head_dim, device="cuda", dtype=torch.bfloat16
    )
    page_table = (
        torch.randperm(pages - 1, device="cuda")[: num_requests * table_width] + 1
    ).to(torch.int32)
    page_table = page_table.view(num_requests, table_width).contiguous()
    page_table[2, table_width // 2 :] = -1  # a request whose late pages are unmapped
    q = torch.randn(num_rows, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    token_to_req = torch.arange(num_rows, device="cuda", dtype=torch.int32) % 3
    token_to_req[-1] = -1  # a padding row
    capacity = table_width * page_size * compress_ratio
    sequence_lengths = torch.tensor(
        [capacity, capacity // 3, capacity], device="cuda", dtype=torch.int32
    )
    query_positions = torch.randint(
        0, capacity, (num_rows,), device="cuda", dtype=torch.int32
    )

    logits, visible = qsa_ops.qsa_mqa_paged(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        compress_ratio,
    )

    request = token_to_req.clamp_min(0).long()
    expected_visible = torch.minimum(
        (query_positions + 1) // compress_ratio,
        sequence_lengths[request] // compress_ratio,
    )
    expected_visible = torch.where(token_to_req >= 0, expected_visible, 0)
    torch.testing.assert_close(visible, expected_visible.to(torch.int32))
    table = page_table[request].long()
    keys = k_cache[table.clamp_min(0), :, 0, :].flatten(1, 2).float()
    mapped = (table >= 0).repeat_interleave(page_size, dim=1)
    scores = torch.einsum("rhd,rnd->rnh", q.float(), keys).relu().sum(-1)
    reference = torch.where(mapped, scores / math.sqrt(head_dim), -torch.inf)
    for row in range(num_rows):
        n = int(visible[row])
        torch.testing.assert_close(
            logits[row, :n], reference[row, :n], rtol=1e-4, atol=1e-4
        )


@requires_qsa_kernels
@pytest.mark.parametrize("rows_profile", [3, 4], ids=["cdna3_rows", "cdna4_rows"])
@pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp8"])
@pytest.mark.parametrize("case", ["mixed", "decode1", "decode_max", "decode_over"])
def test_qsa_mqa_paged_matches_reference(
    monkeypatch: pytest.MonkeyPatch, rows_profile: int, dtype: str, case: str
) -> None:
    # mixed: a prefill chunk, a decode request and rows with nothing visible
    # share one 16-row block of the tiled kernel, whose widest row sees 257
    # columns (one past a 64-column block). decode*: one row per request,
    # lengths ending mid-page; up to the profile's max rows use the one-row
    # kernel with that profile's tile, one more uses the tiled kernel. The
    # profile is forced for this GPU's CDNA version, so the tiled kernel's
    # dot dtype still follows the hardware.
    profile = qsa_ops._ROWS_KERNEL_PROFILES[rows_profile]
    monkeypatch.setattr(
        qsa_ops, "_ROWS_KERNEL_PROFILES", {qsa_ops.get_cdna_version(): profile}
    )
    max_rows = profile[0]
    spy = _KernelSpy(qsa_ops._qsa_mqa_paged_rows_kernel)
    monkeypatch.setattr(qsa_ops, "_qsa_mqa_paged_rows_kernel", spy)
    set_random_seed(0)
    page_size, compress_ratio, table_width = 16, 4, 24
    if case == "mixed":
        positions = [range(986, 1029), range(159, 162), range(3)]
        lengths = torch.tensor([1029, 162, 3], device="cuda", dtype=torch.int32)
        token_to_req = torch.tensor(
            [r for r, p in enumerate(positions) for _ in p],
            device="cuda",
            dtype=torch.int32,
        )
        query_positions = torch.tensor(
            [i for p in positions for i in p], device="cuda", dtype=torch.int64
        )
    else:
        num_requests = {"decode1": 1, "decode_max": max_rows}.get(case, max_rows + 1)
        lengths = torch.randint(
            1,
            1500,
            (num_requests,),
            device="cuda",
            dtype=torch.int32,
        )
        token_to_req = torch.arange(num_requests, device="cuda", dtype=torch.int32)
        query_positions = (lengths - 1).to(torch.int64)
    num_requests = lengths.numel()
    num_pages = num_requests * table_width + 8
    q = _indexer_tensor((token_to_req.numel(), 2, 32), dtype)
    k_cache = _indexer_tensor((num_pages, page_size, 1, 32), dtype)
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32)[
        : num_requests * table_width
    ].view(num_requests, table_width)

    logits, visible_blocks = qsa_ops.qsa_mqa_paged(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        lengths,
        compress_ratio,
        single_row_decode=case != "mixed",
    )

    assert spy.launches == (case in ("decode1", "decode_max"))
    expected_visible = torch.minimum(
        (query_positions + 1) // compress_ratio,
        lengths[token_to_req.long()] // compress_ratio,
    ).to(torch.int32)
    torch.testing.assert_close(visible_blocks, expected_visible, rtol=0, atol=0)
    # Logits at or past visible_blocks are undefined.
    columns = torch.arange(logits.shape[1], device="cuda")
    logits = logits.masked_fill(columns >= expected_visible[:, None], -torch.inf)
    expected = _qsa_mqa_paged_reference(
        q, k_cache, page_table, token_to_req, expected_visible
    )
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)


# Qwen3.8-Flash-Next's indexer as served: 4 heads x 128, compressed pages of
# 1568 // 4 = 392 keys, a block top-k of 2048 // 4 = 512.
_INDEXER_HEADS, _INDEXER_DIM, _COMPRESSED_PAGE, _RATIO = 4, 128, 392, 4
_TOKEN_TOPK = 2048


def _served_scoring_inputs(
    requests: list[tuple[int, int]], table_width: int, device: str = "cuda"
) -> SimpleNamespace:
    """Scorer inputs in a served step's layout. `requests` lists (rows,
    sequence length) in batch order, and a request's rows are its last
    positions. Each request maps `table_width` shuffled pages except one
    (-1), the third, fourth or fifth by request; a padding row (request -1,
    position -1) ends the batch."""
    generator = torch.Generator(device=device).manual_seed(len(requests))
    num_pages = len(requests) * table_width + 1
    pages = torch.randperm(num_pages, generator=generator, device=device)
    page_table = pages[: len(requests) * table_width].view(-1, table_width)
    page_table = page_table.to(torch.int32)
    request_ids = torch.arange(len(requests), device=device)
    page_table[request_ids, 2 + request_ids % 3] = -1
    token_to_req = torch.cat(
        [torch.full((rows,), r) for r, (rows, _) in enumerate(requests)]
        + [torch.tensor([-1])]
    )
    positions = torch.cat(
        [torch.arange(length - rows, length) for rows, length in requests]
        + [torch.tensor([-1])]
    )

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, device=device).to(
            torch.bfloat16
        )

    return SimpleNamespace(
        q=randn(token_to_req.numel(), _INDEXER_HEADS, _INDEXER_DIM),
        k_cache=randn(num_pages, _COMPRESSED_PAGE, 1, _INDEXER_DIM),
        page_table=page_table,
        token_to_req=token_to_req.to(device=device, dtype=torch.int32),
        positions=positions.to(device),
        seq_lens=torch.tensor(
            [length for _, length in requests], dtype=torch.int32, device=device
        ),
    )


def _served_scores_fp64(
    inputs: SimpleNamespace, columns: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`visible` per row from its definition, the fp64 scores [rows,
    columns] (-inf at unmapped pages, NaN past `visible`), and the error
    bound of an fp32 kernel.

    A kernel that forms the bf16 products exactly in fp32 and sums each
    head's dot product in any order is within gamma(head_dim - 1) *
    sum_d |q k| of the exact dot (Higham, Accuracy and Stability, 3.1);
    the ReLU is exact, and summing the heads and dividing by an fp32
    sqrt(head_dim) add four roundings. Hence |score - fp64| <=
    (head_dim + 8) * 2**-24 * sum_h sum_d |q k| / sqrt(head_dim), whatever
    the summation order: the bound holds for the per-row kernel and the MFMA
    kernel alike, and an error from a wrong key, row, head or page exceeds it
    by orders of magnitude."""
    request = inputs.token_to_req.long()
    valid_request = request >= 0
    safe_request = request.clamp_min(0)
    visible = torch.minimum(
        (inputs.positions + 1) // _RATIO,
        torch.where(valid_request, inputs.seq_lens[safe_request], 0) // _RATIO,
    )
    rows = request.numel()
    scores = torch.full(
        (rows, columns), torch.nan, dtype=torch.float64, device=request.device
    )
    bound = torch.zeros_like(scores)
    column = torch.arange(columns, device=request.device)
    page = inputs.page_table.long()[:, column // _COMPRESSED_PAGE]
    for r in request[valid_request].unique().tolist():
        selected = (request == r).nonzero().flatten()
        keys = inputs.k_cache[
            page[r].clamp_min(0), column % _COMPRESSED_PAGE, 0
        ].double()
        q = inputs.q[selected].double()
        row_scores = sum((q[:, h] @ keys.T).relu() for h in range(q.shape[1]))
        row_scores /= math.sqrt(_INDEXER_DIM)
        magnitude = q.abs().sum(1) @ keys.abs().T
        row_scores[:, page[r] < 0] = -torch.inf
        seen = column[None, :] < visible[selected, None]
        scores[selected] = torch.where(seen, row_scores, torch.nan)
        bound[selected] = (
            (_INDEXER_DIM + 8) * 2.0**-24 * magnitude / math.sqrt(_INDEXER_DIM)
        )
    return visible.to(torch.int32), scores, bound


@requires_qsa_kernels
@pytest.mark.parametrize(
    "requests,table_width",
    [
        # the smallest call the MFMA kernel takes
        pytest.param([(767, 8192)], 6, id="gate768"),
        # a 128K prompt's last chunk in the sub-chunks a 128 MiB logits
        # workspace holds at 32832 columns; visible up to 32800 blocks
        pytest.param([(1021, 131200)], 84, id="chunk1022_128k"),
        # two prompts in one 16384-row step; a tile straddles them
        pytest.param([(8100, 8100), (8283, 8283)], 6, id="chunk16384"),
        # decode rows in the same call: a tile spans many requests
        pytest.param(
            [(1, 9000 - i) for i in range(40)] + [(800, 9000)], 6, id="decode40"
        ),
    ],
)
def test_qsa_mfma_scorer_matches_fp64(
    requests: list[tuple[int, int]],
    table_width: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefill calls of `qsa_mqa_paged` take the MFMA kernel, and its scores
    and the per-row kernel's stay within the fp32 rounding bound of fp64 on
    every visible column. The top-512 block sets the MFMA scores select equal
    the fp64 sets on >= 99.9 % of the blocks, and every block they differ in
    scores within twice the row's bound of the 512th fp64 score (a tie that
    rounding may break either way)."""
    inputs = _served_scoring_inputs(requests, table_width)
    max_seq_len = max(length for _, length in requests)
    columns = min(
        round_up(cdiv(max_seq_len, _RATIO), 64), table_width * _COMPRESSED_PAGE
    )
    visible, reference, bound = _served_scores_fp64(inputs, columns)
    launches: list[int] = []
    launch = qsa_ops.launch_qsa_mqa_paged_mfma

    def recorded(q: torch.Tensor, *args: Any) -> None:
        launches.append(q.shape[0])
        launch(q, *args)

    monkeypatch.setattr(qsa_ops, "launch_qsa_mqa_paged_mfma", recorded)
    seen = ~reference.isnan()
    finite = reference.isfinite()
    scored = {}
    for allow_mfma in (False, True):
        logits, kernel_visible = qsa_ops.qsa_mqa_paged(
            inputs.q,
            inputs.k_cache,
            inputs.page_table,
            inputs.token_to_req,
            inputs.positions,
            inputs.seq_lens,
            _RATIO,
            num_columns=columns,
            allow_mfma=allow_mfma,
        )
        torch.testing.assert_close(kernel_visible, visible, rtol=0, atol=0)
        logits = logits.double().where(seen, torch.nan)
        assert torch.equal(logits.isneginf(), reference.isneginf())
        error = (logits - reference).abs()[finite]
        assert bool((error <= bound[finite]).all()), (allow_mfma, error.max())
        scored[allow_mfma] = logits
    assert launches == [inputs.q.shape[0]]

    block_topk = _TOKEN_TOPK // _RATIO
    full = visible > block_topk
    reference = reference[full].masked_fill(~seen[full], -torch.inf)
    mfma = scored[True][full].masked_fill(~seen[full], -torch.inf)
    reference_sets = torch.zeros_like(reference, dtype=torch.bool).scatter_(
        1, reference.topk(block_topk).indices, True
    )
    mfma_sets = torch.zeros_like(reference_sets).scatter_(
        1, mfma.topk(block_topk).indices, True
    )
    assert int(full.sum()) > 0
    agreement = (reference_sets & mfma_sets).sum() / (full.sum() * block_topk)
    assert agreement >= 0.999, float(agreement)
    boundary = reference.topk(block_topk).values[:, -1:]
    band = 2 * bound[full].amax(dim=1, keepdim=True)
    differing = reference_sets ^ mfma_sets
    assert not bool((differing & ((reference - boundary).abs() > band)).any())


def test_mfma_scorer_gate() -> None:
    """Only bf16 or fp16 calls of at least 768 rows, cache and query alike."""

    def applies(rows: int, q_dtype: torch.dtype, k_dtype: torch.dtype) -> bool:
        q = torch.empty((rows, 4, 128), dtype=q_dtype, device="meta")
        k_cache = torch.empty((1, 392, 1, 128), dtype=k_dtype, device="meta")
        return qsa_ops.mfma_scorer_applies(q, k_cache)

    bf16, fp16, fp8 = torch.bfloat16, torch.float16, current_platform.fp8_dtype()
    assert applies(768, bf16, bf16) and applies(16384, fp16, fp16)
    assert not applies(767, bf16, bf16)
    assert not applies(768, fp8, fp8) and not applies(768, bf16, fp16)


@pytest.mark.parametrize("capturing", [False, True])
def test_qsa_selection_trims_width_and_splits_decode_rows(
    monkeypatch: pytest.MonkeyPatch, capturing: bool
) -> None:
    """Eager steps score at the width `max_seq_len` bounds, captured ones at
    the page table's; decode rows and prefill rows never share a chunk, and
    only prefill chunks may take the MFMA kernel."""
    table_width, compress_ratio, token_topk = 168, 4, 2048
    capacity = table_width * _COMPRESSED_PAGE
    calls: list[tuple[int, int, int | None, bool]] = []

    def qsa_mqa_paged(q, *args, num_columns=None, allow_mfma=False, **kwargs):
        calls.append((args[2].data_ptr(), q.shape[0], num_columns, allow_mfma))
        rows = q.shape[0]
        return torch.empty(rows, num_columns), torch.empty(rows, dtype=torch.int32)

    monkeypatch.setattr(qsa_ops, "qsa_mqa_paged", qsa_mqa_paged)
    monkeypatch.setattr(qsa_ops.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(qsa_ops.ops, "top_k_per_row_decode", lambda *args: None)
    monkeypatch.setattr(qsa_ops, "expand_qsa_block_indices_cuda", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)

    rows, num_decode_tokens = 3000, 60
    token_to_req = torch.zeros(rows, dtype=torch.int32)

    def select(**kwargs: Any) -> list[tuple[int, int, int | None, bool]]:
        calls.clear()
        qsa_ops.qsa_select_paged_tokens(
            torch.empty((rows, 1, 1)),
            torch.empty((1, _COMPRESSED_PAGE, 1, 1)),
            torch.empty((1, table_width), dtype=torch.int32),
            token_to_req,
            torch.zeros(rows, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int32),
            token_topk,
            compress_ratio,
            **kwargs,
        )
        return [(start - base, n, w, mfma) for start, n, w, mfma in calls]

    base = token_to_req.data_ptr()
    # 128 MiB of fp32 logits: 509 rows of 65856 columns, 1022 of 32832
    width, chunk = (capacity, 509) if capturing else (32832, 1022)
    expected = [(0, 60, width, False)] + [
        (start * token_to_req.element_size(), min(chunk, rows - start), width, True)
        for start in range(60, rows, chunk)
    ]
    assert select(max_seq_len=131200, num_decode_tokens=num_decode_tokens) == expected
    # without the decode count every row keeps the per-row kernel
    assert not any(mfma for *_, mfma in select(max_seq_len=131200))
    # without max_seq_len the full width, as before
    assert {w for _, _, w, _ in select()} == {capacity}


@requires_qsa_kernels
def test_qsa_selection_scores_prefill_chunks_with_mfma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 128K mixed step (8 decode rows, a 1500-row chunk) through the real
    selection: the trimmed width selects what the full width selects, the
    decode rows and the last 479 rows (below the gate) select exactly
    what the per-row kernel selects, and the 1022 rows of the MFMA chunk
    select >= 99.9 % of the same tokens."""
    requests = [(1, 131200 - i) for i in range(8)] + [(1500, 131200)]
    inputs = _served_scoring_inputs(requests, table_width=84)
    launches: list[tuple[int, int]] = []
    launch = qsa_ops.launch_qsa_mqa_paged_mfma
    base = inputs.token_to_req.data_ptr()

    def recorded(q, k_cache, page_table, token_to_req, *args: Any) -> None:
        launches.append((q.shape[0], (token_to_req.data_ptr() - base) // 4))
        launch(q, k_cache, page_table, token_to_req, *args)

    monkeypatch.setattr(qsa_ops, "launch_qsa_mqa_paged_mfma", recorded)

    def select(**kwargs: Any) -> torch.Tensor:
        out = qsa_ops.qsa_select_paged_tokens(
            inputs.q,
            inputs.k_cache,
            inputs.page_table,
            inputs.token_to_req,
            inputs.positions,
            inputs.seq_lens,
            _TOKEN_TOPK,
            _RATIO,
            **kwargs,
        )
        return out.sort(dim=1).values

    full_width = select()
    per_row = select(max_seq_len=131200)
    assert not launches
    mixed = select(max_seq_len=131200, num_decode_tokens=8)
    assert launches == [(1022, 8)]
    assert torch.equal(full_width, per_row)
    mfma_rows = slice(8, 8 + 1022)
    outside = torch.ones(mixed.shape[0], dtype=torch.bool, device=mixed.device)
    outside[mfma_rows] = False
    assert torch.equal(mixed[outside], per_row[outside])

    def tokens(rows: torch.Tensor) -> torch.Tensor:
        # column 0 collects the -1 padding
        selected = rows.new_zeros((rows.shape[0], 131200 + 1), dtype=torch.bool)
        return selected.scatter_(1, rows.long() + 1, True)[:, 1:]

    reference_tokens = tokens(per_row[mfma_rows])
    same = (tokens(mixed[mfma_rows]) & reference_tokens).sum()
    assert same >= 0.999 * reference_tokens.sum()


@requires_qsa_kernels
def test_qsa_mfma_scorer_warmup_covers_served_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After the warmup, MFMA launches at every decode-prefix offset and at
    both score widths compile nothing: the selection slices the request map
    and positions at the decode count, so their alignment varies by step."""
    from triton import knobs

    from vllm.models.qwen4_exp.amd.ops import qsa_mfma_scorer

    # A page-table width no other test uses: its kernel variant is new here.
    table_width = 13
    inputs = _served_scoring_inputs([(3, 4000), (2, 4100), (900, 4200)], table_width)
    compiles: list[object] = []
    monkeypatch.setattr(
        knobs.runtime,
        "jit_post_compile_hook",
        lambda *args, **kwargs: compiles.append(kwargs.get("fn")),
    )
    widths = qsa_mfma_scorer.warmup_qsa_mqa_paged_mfma(
        inputs.k_cache,
        inputs.page_table,
        num_heads=_INDEXER_HEADS,
        head_dim=_INDEXER_DIM,
        compress_ratio=_RATIO,
        max_num_batched_tokens=8192,
    )
    capacity = table_width * _COMPRESSED_PAGE
    assert widths == (64, capacity) and compiles
    compiles.clear()
    for offset in range(4):
        for columns in (1088, capacity):
            qsa_ops.qsa_mqa_paged(
                inputs.q[offset:],
                inputs.k_cache,
                inputs.page_table,
                inputs.token_to_req[offset:],
                inputs.positions[offset:],
                inputs.seq_lens,
                _RATIO,
                num_columns=columns,
                allow_mfma=True,
            )
    assert compiles == []


def _flydsl_scorer_unavailable() -> bool:
    if not current_platform.is_rocm() or qsa_ops.get_cdna_version() != 4:
        return True
    try:
        import aiter.ops.qsa  # noqa: F401
        from aiter.ops.flydsl.kernels.mqa_logits import (  # noqa: F401
            qsa_flydsl_layout,
        )
    except ImportError:
        return True
    return False


@requires_qsa_kernels
@pytest.mark.skipif(
    _flydsl_scorer_unavailable(), reason="needs gfx950 and AITER's FlyDSL QSA scorer"
)
@pytest.mark.parametrize("case", ["pool", "view", "bounded"])
def test_qsa_flydsl_layout_scores_match_reference(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """AITER's scorer with `allow_flydsl` over `_flydsl_layout`'s 16-row pages
    runs its FlyDSL kernel and matches the reference: for a contiguous cache
    pool, for a cache view it first gathers ("view", with invalid pages past a
    request's visible columns), and for a column bound below the page-table
    capacity ("bounded")."""
    import aiter.ops.qsa as aiter_qsa

    calls = []
    flydsl_scores = aiter_qsa.qsa_paged_mqa_logits_flydsl

    def counted_scores(*args, **kwargs):
        calls.append(1)
        return flydsl_scores(*args, **kwargs)

    monkeypatch.setattr(aiter_qsa, "qsa_paged_mqa_logits_flydsl", counted_scores)
    set_random_seed(0)
    # Qwen4MoE's indexer: 4 heads of 128, compress ratio 4. 32-row pages
    # are read as two of the scorer's 16-row pages.
    page_size, compress_ratio, table_width, head_dim = 32, 4, 16, 128
    positions = [range(1700, 2000), range(860, 900)]
    lengths = torch.tensor([2000, 900], device="cuda", dtype=torch.int32)
    token_to_req = torch.tensor(
        [r for r, p in enumerate(positions) for _ in p],
        device="cuda",
        dtype=torch.int32,
    )
    query_positions = torch.tensor(
        [i for p in positions for i in p], device="cuda", dtype=torch.int64
    )
    num_pages = lengths.numel() * table_width + 8
    q = _indexer_tensor((token_to_req.numel(), 4, head_dim), "bf16")
    k_cache = _indexer_tensor((num_pages, page_size, 1, 2 * head_dim), "bf16")
    k_cache = k_cache[..., head_dim:] if case == "view" else k_cache[..., :head_dim]
    if case != "view":
        k_cache = k_cache.contiguous()
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32)[
        : lengths.numel() * table_width
    ].view(lengths.numel(), table_width)
    reference_table = page_table.clone()
    if case == "view":
        # Request 1 sees 225 blocks (pages 0-7); the gather maps these to -1.
        page_table[1, 12] = -1
        page_table[1, 13] = num_pages + 5
    num_columns = 500 if case == "bounded" else table_width * page_size

    layout = qsa_ops._flydsl_layout(q, k_cache, page_table, compress_ratio)
    assert layout is not None
    logits, visible_blocks = aiter_qsa.qsa_paged_mqa_logits(
        q,
        *layout,
        token_to_req,
        query_positions,
        lengths,
        compress_ratio,
        max_columns=num_columns,
        stacked_decode=True,
        allow_flydsl=True,
    )

    assert calls == [1]
    expected_visible = torch.minimum(
        (query_positions + 1) // compress_ratio,
        lengths[token_to_req.long()] // compress_ratio,
    ).to(torch.int32)
    torch.testing.assert_close(visible_blocks, expected_visible, rtol=0, atol=0)
    columns = torch.arange(logits.shape[1], device="cuda")
    logits = logits.masked_fill(columns >= expected_visible[:, None], -torch.inf)
    expected = _qsa_mqa_paged_reference(
        q, k_cache, reference_table, token_to_req, expected_visible
    )[:, : logits.shape[1]]
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)


@requires_qsa_kernels
@pytest.mark.skipif(
    _flydsl_scorer_unavailable(), reason="needs gfx950 and AITER's QSA scorer"
)
@pytest.mark.parametrize("aiter_enabled", [True, False], ids=["aiter", "no_aiter"])
def test_qsa_select_takes_flydsl_layout_for_prefill_only(
    monkeypatch: pytest.MonkeyPatch, aiter_enabled: bool
) -> None:
    """Decode batches are scored without the FlyDSL layout however many rows
    they hold (large or MTP batches); prefill batches build it over only the
    pages the scored columns reach. With AITER disabled (the default), both
    score with the Triton kernel."""
    layouts = []
    triton_calls = []

    def record_layout(q, k_cache, page_table, compress_ratio):
        layouts.append(page_table.shape)
        return None

    real_mqa_paged = qsa_ops.qsa_mqa_paged

    def mqa_paged(*args, **kwargs):
        triton_calls.append(args[0].shape[0])
        return real_mqa_paged(*args, **kwargs)

    monkeypatch.setattr(qsa_ops, "_flydsl_layout", record_layout)
    monkeypatch.setattr(qsa_ops, "qsa_mqa_paged", mqa_paged)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", str(int(aiter_enabled)))
    rocm_aiter_ops.refresh_env_variables()
    try:
        set_random_seed(0)
        page_size, compress_ratio, table_width, rows = 16, 4, 64, 300
        lengths = torch.full((rows,), 100, device="cuda", dtype=torch.int32)
        num_pages = rows * table_width
        args = (
            _indexer_tensor((rows, 2, 32), "bf16"),
            _indexer_tensor((num_pages, page_size, 1, 32), "bf16"),
            torch.arange(num_pages, device="cuda", dtype=torch.int32).view(
                rows, table_width
            ),
            torch.arange(rows, device="cuda", dtype=torch.int32),
            (lengths - 1).long(),
            lengths,
            8,
            compress_ratio,
        )

        qsa_ops.qsa_select_paged_tokens(*args, max_seq_len=100, has_prefill=False)
        assert not layouts
        qsa_ops.qsa_select_paged_tokens(*args, max_seq_len=100, has_prefill=True)
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()
    if aiter_enabled:
        # 100 tokens are 25 compressed blocks: 2 pages of 16.
        assert layouts == [(rows, 2)]
        assert not triton_calls
    else:
        assert not layouts
        assert triton_calls == [rows, rows]


@requires_qsa_kernels
@pytest.mark.parametrize("single_row_decode", [False, True], ids=["tiled", "rows"])
@pytest.mark.parametrize(
    ("page_size", "compress_ratio", "table_width"),
    [(16, 4, 24), (8, 4, 24), (16, 8, 24)],
    ids=["p16_c4", "p8_c4", "p16_c8"],
)
@pytest.mark.parametrize("max_seq_len", [64, 48], ids=["covering", "short"])
def test_qsa_select_bounds_columns_to_max_seq_len(
    monkeypatch: pytest.MonkeyPatch,
    single_row_decode: bool,
    page_size: int,
    compress_ratio: int,
    table_width: int,
    max_seq_len: int,
) -> None:
    # The longest request (64 tokens) sees exactly cdiv(64, compress_ratio)
    # compressed blocks, and its last one gets the top score. A bound that
    # covers it keeps the selection; a shorter bound drops that block.
    monkeypatch.setattr(
        qsa_ops, "_ROWS_KERNEL_PROFILES", {qsa_ops.get_cdna_version(): (32, 32, 4)}
    )
    scored_columns = []
    real_mqa_paged = qsa_ops.qsa_mqa_paged

    def mqa_paged(*args, **kwargs):
        scored_columns.append(kwargs["num_columns"])
        return real_mqa_paged(*args, **kwargs)

    monkeypatch.setattr(qsa_ops, "qsa_mqa_paged", mqa_paged)
    # Where AITER's scorer is installed the scores come from its kernel, which
    # takes the column bound as `max_columns`.
    try:
        import aiter.ops.qsa as aiter_qsa
    except ImportError:
        aiter_qsa = None
    if aiter_qsa is not None:
        real_aiter_logits = aiter_qsa.qsa_paged_mqa_logits

        def aiter_logits(*args, **kwargs):
            scored_columns.append(kwargs["max_columns"])
            return real_aiter_logits(*args, **kwargs)

        monkeypatch.setattr(aiter_qsa, "qsa_paged_mqa_logits", aiter_logits)
    set_random_seed(0)
    token_topk = 8
    num_columns = -(-64 // compress_ratio)
    last_block = num_columns - 1
    lengths = torch.tensor([64, 5, 33, 8, 47, 12, 60], device="cuda", dtype=torch.int32)
    num_requests = lengths.numel()
    num_pages = num_requests * table_width + 8
    q = _indexer_tensor((num_requests, 2, 32), "bf16")
    k_cache = _indexer_tensor((num_pages, page_size, 1, 32), "bf16")
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32)[
        : num_requests * table_width
    ].view(num_requests, table_width)
    last_page = page_table[0, last_block // page_size]
    k_cache[last_page, last_block % page_size, 0] = 4 * q[0].sum(dim=0)
    args = (
        q,
        k_cache,
        page_table,
        torch.arange(num_requests, device="cuda", dtype=torch.int32),
        (lengths - 1).long(),
        lengths,
        token_topk,
        compress_ratio,
    )

    expected = qsa_ops.qsa_select_paged_tokens(
        *args, single_row_decode=single_row_decode
    )
    actual = qsa_ops.qsa_select_paged_tokens(
        *args, single_row_decode=single_row_decode, max_seq_len=max_seq_len
    )

    bounded_columns = -(-max_seq_len // compress_ratio)
    assert scored_columns == [table_width * page_size, bounded_columns]

    def top_block_selected(selection: torch.Tensor) -> bool:
        top = (selection >= last_block * compress_ratio) & (selection < 64)
        return bool(top.any())

    assert top_block_selected(expected[0])
    if max_seq_len >= 64:
        # top-k emits the selected blocks in unspecified order.
        torch.testing.assert_close(
            actual.sort(dim=1).values, expected.sort(dim=1).values, rtol=0, atol=0
        )
    else:
        assert not top_block_selected(actual[0])


@requires_qsa_kernels
@pytest.mark.parametrize("cdna_version", [3, 4])
@pytest.mark.parametrize("kv_dtype", ["bf16", "fp16", "fp8"])
@pytest.mark.parametrize(
    "num_rows,num_query_heads,num_kv_heads,page_size,flydsl",
    [
        # Ids give programs (rows x KV heads). BF16 on CDNA3/4 pads the head
        # group to 16 rows. From 32 programs it takes its splits from the
        # program count (on CDNA4, up to 128 programs use more splits and
        # four warps), and from 2048 programs one split writes the output
        # directly. FP8 keeps the shared profiles; past 512 programs it uses
        # one warp.
        pytest.param(1, 24, 2, 1792, None, id="tp1_p2"),
        pytest.param(257, 24, 2, 1792, None, id="tp1_p514"),
        pytest.param(16, 12, 1, 1792, None, id="tp2_p16"),
        pytest.param(513, 12, 1, 1792, None, id="tp2_p513"),
        pytest.param(8, 6, 1, 1024, None, id="tp4_p8"),
        pytest.param(32, 6, 1, 1024, None, id="tp4_p32"),
        pytest.param(128, 6, 1, 1024, None, id="tp4_p128"),
        pytest.param(129, 6, 1, 1024, None, id="tp4_p129"),
        pytest.param(257, 6, 1, 1024, None, id="tp4_p257"),
        pytest.param(513, 6, 1, 1024, None, id="tp4_p513"),
        pytest.param(2048, 6, 1, 1024, None, id="tp4_p2048"),
        pytest.param(1, 3, 1, 1024, None, id="tp8_p1"),
        pytest.param(513, 3, 1, 1024, None, id="tp8_p513"),
        # AITER's FlyDSL sparse prefill takes the prefilling requests' rows:
        # both requests (direct kernels), or the second one (union tiles from
        # 1536 rows) after rows left to the Triton kernel.
        pytest.param(1024, 12, 1, 1792, "both", id="tp2_flydsl_direct"),
        pytest.param(4096, 12, 1, 1792, "last", id="tp2_flydsl_union"),
    ],
)
def test_qsa_sparse_paged_attention_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    cdna_version: int,
    num_rows: int,
    num_query_heads: int,
    num_kv_heads: int,
    page_size: int,
    flydsl: str | None,
    kv_dtype: str,
) -> None:
    if flydsl is not None and (
        kv_dtype != "bf16" or not fly.flydsl_prefill_available()
    ):
        pytest.skip("AITER's FlyDSL sparse prefill takes bf16 caches on gfx950")
    # Every CDNA version's launch profile runs on any ROCm GPU.
    monkeypatch.setattr(qsa_ops, "get_cdna_version", lambda: cdna_version)
    torch.manual_seed(2)
    head_dim = 256
    num_requests = 2
    num_selected_pages = 64
    num_pages_per_request = num_selected_pages + 1
    rows_per_request = math.ceil(num_rows / num_requests)
    page_padding = 0
    if flydsl is not None:
        # The op takes causal selections only: the selected pages end before
        # the first query row. Its cache pages sit further apart than they
        # hold, as a layer's pages do in a served pool.
        num_pages_per_request += cdiv(rows_per_request, page_size)
        page_padding = 4
    num_cache_blocks = num_requests * num_pages_per_request
    indexer_budget = 2048
    indexer_compress_ratio = 4
    selection_width = indexer_budget + indexer_compress_ratio - 1
    dtype = torch.float16 if kv_dtype == "fp16" else torch.bfloat16
    q = torch.randn(num_rows, num_query_heads, head_dim, device="cuda", dtype=dtype)
    kv_cache = torch.randn(
        num_cache_blocks,
        page_size + page_padding,
        num_kv_heads,
        2 * head_dim,
        device="cuda",
        dtype=dtype,
    )[:, :page_size]
    if kv_dtype == "fp8":
        fp8_dtype = current_platform.fp8_dtype()
        # The kernel's contract is that the cache already holds values in
        # the attention dtype's numeric space; quantize the stored cache and
        # have the reference consume the stored (quantized) values upcast
        # to float, not the original bf16 — the fp8 cast is lossy.
        kv_stored = kv_cache.to(fp8_dtype)
        k_cache, v_cache = kv_stored.split(head_dim, dim=-1)
        ref_k, ref_v = k_cache.float(), v_cache.float()
    else:
        k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
        ref_k, ref_v = k_cache, v_cache
    block_table = (
        torch.randperm(num_cache_blocks, device="cuda")
        .reshape(num_requests, num_pages_per_request)
        .to(torch.int32)
    )
    row_indices = torch.arange(num_rows, device="cuda", dtype=torch.int32)
    token_to_req = row_indices // rows_per_request
    request_row_counts = torch.tensor(
        [rows_per_request, num_rows - rows_per_request],
        device="cuda",
        dtype=torch.int32,
    )

    context_length = num_pages_per_request * page_size - 1
    block_topk = indexer_budget // indexer_compress_ratio
    compressed_blocks_per_page = page_size // indexer_compress_ratio
    selection = torch.arange(block_topk, device="cuda")
    selected_pages = selection % num_selected_pages
    selected_offsets = selection // num_selected_pages
    row_shifts = 2 * row_indices.unsqueeze(1)
    selected_offsets = (selected_offsets + row_shifts) % compressed_blocks_per_page
    block_indices = (selected_pages * compressed_blocks_per_page + selected_offsets).to(
        torch.int32
    )
    rows_within_request = row_indices % rows_per_request
    query_positions = (
        context_length - request_row_counts[token_to_req.long()] + rows_within_request
    ).to(torch.int64)
    sequence_lengths = torch.full(
        (num_requests,), context_length, device="cuda", dtype=torch.int32
    )
    logical_indices = qsa_ops.expand_qsa_block_indices_cuda(
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        indexer_compress_ratio,
        indexer_budget,
    )
    assert logical_indices.shape == (num_rows, selection_width)

    prefill_layout = None
    flydsl_rows: list[int] = []
    if flydsl is not None:
        rows = (rows_per_request, num_rows - rows_per_request)
        first = 0 if flydsl == "both" else 1
        prefill_layout = QSAPrefillLayout(
            first,
            sum(rows[:first]),
            rows[first:],
            tuple(context_length - n for n in rows[first:]),
        )
        op = rocm_aiter_ops.qsa_sparse_prefill

        def counted(q, *args, **kwargs):
            flydsl_rows.append(q.shape[0])
            return op(q, *args, **kwargs)

        monkeypatch.setattr(rocm_aiter_ops, "qsa_sparse_prefill", counted)
    actual = qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        prefill_layout=prefill_layout,
    )
    if prefill_layout is not None:
        assert flydsl_rows == [prefill_layout.num_rows]
    expected = _qsa_sparse_paged_attention_reference(
        q,
        ref_k,
        ref_v,
        logical_indices,
        block_table,
        token_to_req,
        q.shape[-1] ** -0.5,
    )

    # Tight enough with the op that one wrong key in a row fails
    tolerance = 2e-2 if flydsl is None else 2e-3
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@requires_qsa_kernels
@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "fp8_e4m3"])
def test_qsa_impl_constructs_with_fp8_kv(kv_cache_dtype: str) -> None:
    """QSA accepts FP8 KV cache dtypes without probing FlashAttention."""
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAImpl

    impl = Qwen4ExpQSAImpl(
        num_heads=24,
        head_size=128,
        scale=0.088,
        num_kv_heads=2,
        kv_cache_dtype=kv_cache_dtype,
    )
    assert impl.kv_cache_dtype == kv_cache_dtype


# AITER's FlyDSL sparse prefill (gfx950): the host layout, the gate, the cache
# read in place, the hook and the warmup. The op itself runs in
# test_qsa_sparse_paged_attention_matches_reference.
_PAGE = 8  # tokens per page of the synthetic caches
_D = fly.HEAD_DIM
_WIDTH = 4 * 512 + 3  # the served selection width
_LAYOUTS = {
    # (first_req, first_row, query_lens, prefix_lens)
    "one short request": (0, 0, (5,), (0,)),
    "one token past a page": (1, 3, (1,), (_PAGE,)),
    "queries across pages": (2, 6, (_PAGE + 2, 3), (_PAGE - 1, 2 * _PAGE)),
    "ragged requests": (1, 3, (2 * _PAGE - 1, 1, 17), (0, 3 * _PAGE, 5)),
}


def _metadata(
    requests, *, pad_tokens=0, host_seq=True, prefilling=True, device_seq=None
) -> CommonAttentionMetadata:
    """A batch of (prefix, query, is_prefilling) requests. The device seq_lens
    are zeros unless given, so that nothing can read them."""
    query = [q for _, q, _ in requests]
    seq = [p + q for p, q, _ in requests]
    starts = torch.tensor([0, *itertools.accumulate(query)], dtype=torch.int32)
    tokens = sum(query) + pad_tokens
    return CommonAttentionMetadata(
        query_start_loc=starts.clone(),
        query_start_loc_cpu=starts,
        seq_lens=torch.zeros(len(seq), dtype=torch.int32)
        if device_seq is None
        else device_seq,
        num_reqs=len(requests),
        num_actual_tokens=tokens,
        max_query_len=max(query),
        max_seq_len=max(seq),
        block_table_tensor=torch.zeros(len(seq), 1, dtype=torch.int32),
        slot_mapping=torch.zeros(tokens, dtype=torch.int64),
        is_prefilling=torch.tensor([r[2] for r in requests]) if prefilling else None,
        seq_lens_cpu_upper_bound=torch.tensor(seq, dtype=torch.int32)
        if host_seq
        else None,
    )


def _interleaved_cache(num_pages, heads=1, per_page=None, base_rows=0):
    """K and V as the QSA owner views its cache: the two halves of one K|V
    record per token. With `per_page` the pages sit that many records apart,
    `base_rows` records into a larger allocation (a layer's pages among every
    layer's)."""
    g = torch.Generator().manual_seed(0)
    if per_page is None:
        raw = torch.randn(num_pages, heads, _PAGE, 2 * _D, generator=g)
    else:
        assert heads == 1
        flat = torch.randn(base_rows + num_pages * per_page, 2 * _D, generator=g)
        # bf16 before the view: a cast after it would pack the pages together
        raw = flat.to(torch.bfloat16).as_strided(
            (num_pages, 1, _PAGE, 2 * _D),
            (per_page * 2 * _D, 2 * _D, 2 * _D, 1),
            base_rows * 2 * _D,
        )
    k, v = raw.to(torch.bfloat16).transpose(1, 2).split(_D, dim=-1)
    return canonicalize_singleton_dim_strides(k), canonicalize_singleton_dim_strides(v)


def _planes(num_pages, heads, per_page, base_rows=0):
    """K and V in separate token pools viewed as pages `per_page` rows apart."""
    g = torch.Generator().manual_seed(0)
    shape = (num_pages, _PAGE, heads, _D)
    stride = (per_page * heads * _D, heads * _D, _D, 1)
    return tuple(
        torch.randn(base_rows + num_pages * per_page, heads, _D, generator=g)
        .to(torch.bfloat16)
        .as_strided(shape, stride, base_rows * heads * _D)
        for _ in range(2)
    )


def _block_table(lengths, num_pages=40, seed=0):
    """int32 [requests, width]: each request's pages, drawn without repeats."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(num_pages, generator=g).tolist()
    pages = [cdiv(n, _PAGE) for n in lengths]
    table = torch.zeros(len(pages), max(pages) + 1, dtype=torch.int32)
    for r, start in enumerate(itertools.accumulate([0, *pages[:-1]])):
        table[r, : pages[r]] = torch.tensor(perm[start : start + pages[r]])
    return table


def _layout_table(layout, seed=0):
    """A block table for the layout's requests, after a few short requests."""
    own = [q + p for q, p in zip(layout.query_lens, layout.prefix_lens)]
    return _block_table([3] * layout.first_req + own, seed=seed)


def _reference_kv(k_cache, v_cache, block_table, layout):
    """K and V of every key of the layout's requests, one token at a time."""
    tokens = [
        (int(block_table[layout.first_req + i, t // _PAGE]), t % _PAGE)
        for i, (q, p) in enumerate(zip(layout.query_lens, layout.prefix_lens))
        for t in range(q + p)
    ]
    return tuple(
        torch.stack([cache[page, offset] for page, offset in tokens])
        for cache in (k_cache, v_cache)
    )


_HOST_LAYOUTS = {
    # requests (prefix, query, prefilling) -> the layout, or None
    "one prompt": ([(0, 4096, True)], (0, 0, (4096,), (0,))),
    "a chunk of a long prompt": ([(8192, 8192, True)], (0, 0, (8192,), (8192,))),
    "decodes, then prefills": (
        [(70, 3, False), (90, 3, False), (0, 1000, True), (4096, 2048, True)],
        (2, 6, (1000, 2048), (0, 4096)),
    ),
    "a prefilling short extend starts the tail": (
        [(10, 3, False), (500, 5, True), (0, 300, True)],
        (1, 3, (5, 300), (500, 0)),
    ),
    "decodes only": ([(100, 3, False), (50, 3, False)], None),
    "a decode after a prefill": ([(0, 100, True), (10, 3, False)], None),
}


@pytest.mark.parametrize(
    "requests,expected",
    [pytest.param(r, e, id=name) for name, (r, e) in _HOST_LAYOUTS.items()],
)
def test_qsa_host_prefill_layout(requests, expected) -> None:
    layout = host_prefill_layout(_metadata(requests))
    assert layout == (None if expected is None else QSAPrefillLayout(*expected))


def test_qsa_host_prefill_layout_reads_host_data_only() -> None:
    junk = torch.full((3,), 99, dtype=torch.int32)
    batch = [(70, 3, False), (0, 1000, True), (4096, 2048, True)]
    layout = host_prefill_layout(_metadata(batch, device_seq=junk))
    assert layout == QSAPrefillLayout(1, 3, (1000, 2048), (0, 4096))


def _sequence_shorter_than_its_query() -> CommonAttentionMetadata:
    metadata = _metadata([(0, 100, True), (0, 50, True)])
    assert metadata.seq_lens_cpu_upper_bound is not None
    metadata.seq_lens_cpu_upper_bound[1] = 40
    return metadata


@pytest.mark.parametrize(
    "metadata",
    [
        pytest.param({"pad_tokens": 4}, id="rows past the requests"),
        pytest.param({"host_seq": False}, id="no host seq_lens"),
        pytest.param({"prefilling": False}, id="no is_prefilling"),
        pytest.param(_sequence_shorter_than_its_query, id="sequence below query"),
        pytest.param(
            lambda: _metadata([(0, 0, True), (0, 50, True)]),
            id="empty prefilling request",
        ),
    ],
)
def test_qsa_host_prefill_layout_declines_what_the_host_cannot_give(
    metadata,
) -> None:
    batch = [(70, 3, False), (0, 1000, True)]
    assert host_prefill_layout(_metadata(batch)) is not None
    if isinstance(metadata, dict):
        metadata = _metadata(batch, **metadata)
    else:
        metadata = metadata()
    assert host_prefill_layout(metadata) is None


@pytest.mark.parametrize(
    "available,dtype,prompt,collects",
    [
        (True, torch.bfloat16, 765, True),  # 768 rows with the decodes
        (True, torch.bfloat16, 764, False),
        (False, torch.bfloat16, 1000, False),
        (True, torch.uint8, 1000, False),  # fp8 or Octave storage
    ],
)
def test_qsa_rocm_builder_collects_layouts_when_the_op_runs(
    monkeypatch: pytest.MonkeyPatch, available, dtype, prompt, collects
) -> None:
    monkeypatch.setattr(fly, "flydsl_prefill_available", lambda: available)
    spec = SimpleNamespace(dtype=dtype, kv_quant_mode=SimpleNamespace(is_octave=False))
    builder = qsa_owner.Qwen4ExpROCmQSAMetadataBuilder(
        spec, [], None, torch.device("cpu")
    )
    metadata = builder.build(0, _metadata([(70, 3, False), (0, prompt, True)]))
    expected = QSAPrefillLayout(1, 3, (prompt,), (0,)) if collects else None
    assert metadata.prefill_layout == expected
    # the layout survives a block-table swap (hybrid cache groups)
    swapped = builder.update_block_table(
        metadata, torch.zeros(2, 3, dtype=torch.int32), metadata.slot_mapping
    )
    assert swapped.prefill_layout == expected


_IN_PLACE_CACHES = {
    "interleaved K|V records": lambda: _interleaved_cache(
        40, per_page=_PAGE + 4, base_rows=8
    ),
    "interleaved, pages back to back": lambda: _interleaved_cache(
        40, per_page=_PAGE, base_rows=8
    ),
    "two heads in separate planes": lambda: _planes(40, 2, _PAGE, base_rows=8),
}


def test_qsa_flydsl_needs_an_aiter_with_the_qsa_prefill_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = (
        "qsa_paged_kv_pool",
        "qsa_paged_kv_slots",
        "qsa_sparse_prefill",
        "qsa_sparse_prefill_available",
        "qsa_sparse_prefill_problem",
        "qsa_sparse_prefill_warmup",
    )
    probe = rocm_aiter_ops._qsa_sparse_prefill_importable
    # (names AITER has, whether its FlyDSL backend imports, expected)
    cases = [(names, True, True), ((), True, False), (names, False, False)]
    cases += [(tuple(n for n in names if n != gone), True, False) for gone in names]
    try:
        for present, backend, expected in cases:
            probe.cache_clear()
            fake = SimpleNamespace(**dict.fromkeys(present))
            if "qsa_sparse_prefill_available" in present:
                fake.qsa_sparse_prefill_available = lambda backend=backend: backend
            monkeypatch.setitem(sys.modules, "aiter.ops.qsa", fake)
            assert probe() is expected, (present, backend)
        probe.cache_clear()
        monkeypatch.setitem(sys.modules, "aiter.ops.qsa", None)  # not importable
        assert probe() is False
    finally:
        probe.cache_clear()


def test_qsa_flydsl_availability_follows_vllm_use_aiter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_aiter_ops, "is_aiter_found_and_supported", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "_qsa_sparse_prefill_importable", lambda: True)
    for enabled in (False, True):
        monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", enabled)
        assert rocm_aiter_ops.is_qsa_sparse_prefill_available() is enabled


def test_qsa_flydsl_wrappers_forward_to_aiters_functions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def function(name):
        def call(*args, **kwargs):
            calls.append((name, args, kwargs))
            return name

        return call

    names = (
        "qsa_paged_kv_pool",
        "qsa_paged_kv_slots",
        "qsa_sparse_prefill",
        "qsa_sparse_prefill_problem",
        "qsa_sparse_prefill_warmup",
    )
    monkeypatch.setitem(
        sys.modules, "aiter.ops.qsa", SimpleNamespace(**{n: function(n) for n in names})
    )
    for name in names:
        kwargs = {} if name == "qsa_paged_kv_pool" else {"key": 3}
        assert getattr(rocm_aiter_ops, name)(1, 2, **kwargs) == name
        assert calls[-1] == (name, (1, 2), kwargs)


def test_qsa_flydsl_prefill_runs_where_vllm_uses_aiter_on_gfx950(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    on = {"aiter": True, "gfx950": True}
    aiter_ops = SimpleNamespace(is_qsa_sparse_prefill_available=lambda: on["aiter"])
    monkeypatch.setattr(fly, "rocm_aiter_ops", aiter_ops)
    monkeypatch.setattr(fly, "_on_gfx950", lambda: on["gfx950"])
    # AITER's availability is None where AITER is unsupported
    for values in itertools.product((False, None, True), (False, True)):
        on.update(zip(on, values))
        assert fly.flydsl_prefill_available() is all(values)


class _FakeAiter:
    """Stands for `rocm_aiter_ops` as far as the QSA prefill goes: answers like
    AITER's helpers where that takes no logic (the pool is the cache's views,
    the slots count the keys) and records every call it gets."""

    def __init__(self, declines: str | None = None, readable: bool = True):
        self.declines, self.readable = declines, readable
        self.slots: list[torch.Tensor] = []
        self.slot_calls: list[SimpleNamespace] = []
        self.problems: list[SimpleNamespace] = []
        self.ops: list[SimpleNamespace] = []
        self.warmup: Callable[..., Any] | None = None

    def is_qsa_sparse_prefill_available(self):
        return True

    def qsa_paged_kv_pool(self, k_cache, v_cache):
        if not self.readable:
            return None
        return SimpleNamespace(
            k=k_cache, v=v_cache, page_size=_PAGE, rows_per_page=_PAGE + 4
        )

    def qsa_paged_kv_slots(
        self, query_lens, prefix_lens, block_table, page_size, rows_per_page
    ):
        self.slot_calls.append(
            SimpleNamespace(
                query_lens=query_lens,
                prefix_lens=prefix_lens,
                block_table=block_table,
                page_size=page_size,
                rows_per_page=rows_per_page,
            )
        )
        self.slots.append(torch.zeros(sum(query_lens) + sum(prefix_lens)).int())
        return self.slots[-1]

    def qsa_sparse_prefill_problem(self, q, k, v, indices, **kwargs):
        self.problems.append(SimpleNamespace(q=q, k=k, v=v, indices=indices, **kwargs))
        return self.declines

    def qsa_sparse_prefill(self, q, k, v, indices, **kwargs):
        self.ops.append(SimpleNamespace(q=q, k=k, v=v, indices=indices, **kwargs))
        kwargs["out"].fill_(1)

    def qsa_sparse_prefill_warmup(self, run, **kwargs):
        assert self.warmup is not None
        return self.warmup(run, **kwargs)


@pytest.fixture
def aiter(monkeypatch: pytest.MonkeyPatch) -> _FakeAiter:
    """A fake AITER where vLLM uses it on gfx950, outside graph capture."""
    fake = _FakeAiter()
    monkeypatch.setattr(fly, "rocm_aiter_ops", fake)
    monkeypatch.setattr(fly, "_on_gfx950", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return fake


def _step_inputs(layout, heads=12):
    rows = layout.first_row + layout.num_rows
    g = torch.Generator().manual_seed(1)
    q = torch.randn(rows, heads, _D, generator=g).to(torch.bfloat16)
    indices = torch.randint(0, 50, (rows, _WIDTH), generator=g, dtype=torch.int32)
    return q, indices, torch.zeros(rows, heads, _D, dtype=torch.bfloat16)


@pytest.mark.parametrize("strided_q", [False, True])
def test_qsa_flydsl_takes_the_prefill_rows_with_the_hosts_lengths(
    monkeypatch: pytest.MonkeyPatch, aiter: _FakeAiter, strided_q: bool
) -> None:
    monkeypatch.setattr(fly, "FLYDSL_PREFILL_MIN_ROWS", 1)
    layout = QSAPrefillLayout(*_LAYOUTS["ragged requests"])
    k_cache, v_cache = _interleaved_cache(40, per_page=_PAGE + 4, base_rows=8)
    table = _layout_table(layout)
    q, indices, out = _step_inputs(layout)
    if strided_q:
        wide = torch.zeros(*q.shape[:2], 2 * _D, dtype=q.dtype)
        wide[..., :_D] = q
        q = wide[..., :_D]
    first = layout.first_row
    args = (q, k_cache, v_cache, indices, table, out, layout)
    assert fly.try_flydsl_prefill(*args) == first
    (call,) = aiter.ops
    assert call.q.is_contiguous() and torch.equal(call.q, q[first:])
    assert torch.equal(call.indices, indices[first:])
    # the pools AITER made of the cache, and the slots it made of the layout's
    # requests: the block table's rows from the layout's first request
    assert call.k is k_cache and call.v is v_cache
    (slots,) = aiter.slot_calls
    assert call.kv_slots is aiter.slots[0]
    assert (slots.query_lens, slots.prefix_lens) == (
        layout.query_lens,
        layout.prefix_lens,
    )
    assert torch.equal(
        slots.block_table, table[layout.first_req : layout.first_req + 3]
    )
    assert (slots.page_size, slots.rows_per_page) == (_PAGE, _PAGE + 4)
    assert (call.query_lens, call.prefix_lens) == (
        layout.query_lens,
        layout.prefix_lens,
    )
    assert call.softmax_scale == _D**-0.5
    # the op wrote the prefill rows of the output and nothing else
    assert call.out.data_ptr() == out[first:].data_ptr()
    assert not out[:first].any() and out[first:].eq(1).all()
    # AITER was asked about exactly this call
    (asked,) = aiter.problems
    for name in ("q", "k", "v", "indices", "kv_slots", "out", "softmax_scale"):
        assert getattr(asked, name) is getattr(call, name), name
    assert (asked.query_lens, asked.prefix_lens) == (call.query_lens, call.prefix_lens)


def test_qsa_flydsl_leaves_a_step_it_declines_untouched(
    monkeypatch: pytest.MonkeyPatch, aiter: _FakeAiter
) -> None:
    layout = QSAPrefillLayout(*_LAYOUTS["ragged requests"])
    k_cache, v_cache = _interleaved_cache(40, per_page=_PAGE + 4, base_rows=8)
    table = _layout_table(layout)
    q, indices, out = _step_inputs(layout)
    args = (q, k_cache, v_cache, indices, table, out, layout)

    def declined() -> bool:
        taken = fly.try_flydsl_prefill(*args) is None
        assert not aiter.ops and not out.any()
        return taken

    monkeypatch.setattr(fly, "FLYDSL_PREFILL_MIN_ROWS", layout.num_rows + 1)
    assert declined()
    monkeypatch.setattr(fly, "FLYDSL_PREFILL_MIN_ROWS", layout.num_rows)
    # rows that do not match the layout (a sliced micro-batch)
    sliced = (q[:-1], k_cache, v_cache, indices[:-1], table, out[:-1], layout)
    assert fly.try_flydsl_prefill(*sliced) is None
    # graph capture
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert declined()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # a device that does not run the op
    monkeypatch.setattr(fly, "_on_gfx950", lambda: False)
    assert declined()
    monkeypatch.setattr(fly, "_on_gfx950", lambda: True)
    # a cache AITER cannot read in place, and a call AITER's rules decline
    aiter.readable = False
    assert declined()
    aiter.readable, aiter.declines = True, "a rule the call breaks"
    assert declined()
    assert aiter.problems, "AITER is asked, not second-guessed"
    aiter.declines = None
    assert fly.try_flydsl_prefill(*args) == layout.first_row


def test_qsa_flydsl_slots_are_built_once_per_step_and_block_table(
    aiter: _FakeAiter,
) -> None:
    layout = QSAPrefillLayout(*_LAYOUTS["queries across pages"])
    pool = SimpleNamespace(page_size=_PAGE, rows_per_page=_PAGE + 4)
    table = _layout_table(layout)
    first = fly._kv_slots(layout, table, pool)
    assert fly._kv_slots(layout, table, pool) is first
    assert len(aiter.slot_calls) == 1
    # another block table (another KV cache group) gets its own slots
    assert fly._kv_slots(layout, _layout_table(layout, 5), pool) is not first
    assert len(aiter.slot_calls) == 2


@requires_aiter_qsa
@pytest.mark.parametrize("cache", _IN_PLACE_CACHES.values(), ids=_IN_PLACE_CACHES)
@pytest.mark.parametrize("layout", _LAYOUTS.values(), ids=_LAYOUTS)
def test_qsa_flydsl_reads_the_cache_in_place(layout, cache) -> None:
    """What the owner's cache views give AITER's helpers, end to end: pools on
    the cache's own memory, and slots that address the keys of the layout's
    requests (not the requests before them)."""
    layout = QSAPrefillLayout(*layout)
    k_cache, v_cache = cache()
    table = _layout_table(layout)
    expected = _reference_kv(k_cache, v_cache, table, layout)
    # the requests before the layout's are not read
    table[: layout.first_req] = 10**6
    pool = rocm_aiter_ops.qsa_paged_kv_pool(k_cache, v_cache)
    assert pool is not None
    slots = fly._kv_slots(layout, table, pool)
    lengths = [q + p for q, p in zip(layout.query_lens, layout.prefix_lens)]
    assert slots.dtype == torch.int32 and slots.shape == (sum(lengths),)
    # what the op does with a slot: row ``slot`` of each pool
    assert torch.equal(pool.k[slots.long()], expected[0])
    assert torch.equal(pool.v[slots.long()], expected[1])
    # in place: each pool starts where its cache starts, a token row apart
    assert pool.k.data_ptr() == k_cache.data_ptr()
    assert pool.v.data_ptr() == v_cache.data_ptr()
    assert pool.k.stride(0) == pool.v.stride(0) == k_cache.stride(1)


@requires_aiter_qsa
def test_qsa_flydsl_reads_the_served_cache_in_place() -> None:
    # K and V of one QSA layer in the served pool (Qwen3.8-Flash-Next, TP2,
    # bf16): 1568-token pages 10,235,904 elements apart, a 512-element K|V
    # record per token
    pool = torch.empty(10175 * 10235904, dtype=torch.bfloat16, device="meta")
    shape, stride = (10175, 1568, 1, 256), (10235904, 512, 256, 1)
    k, v = pool.as_strided(shape, stride), pool.as_strided(shape, stride, 256)
    pools = rocm_aiter_ops.qsa_paged_kv_pool(k, v)
    assert pools is not None and pools.rows_per_page == 19992
    assert pools.page_size == 1568
    for view, cache in zip((pools.k, pools.v), (k, v)):
        assert view.shape == (10174 * 19992 + 1568, 1, 256)
        assert view.stride() == (512, 256, 1)
        assert view.storage_offset() == cache.storage_offset()


class _Launches:
    """Stands for a Triton kernel: records the grid of each launch."""

    def __init__(self):
        self.grids: list[tuple] = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.grids.append(grid)


@requires_qsa_kernels
@pytest.mark.parametrize(
    "taken,launched",
    [("no layout", [12]), (None, [12]), (3, [3]), (0, [])],
    ids=["no layout", "declined", "decodes left to Triton", "no rows left"],
)
def test_qsa_sparse_paged_attention_runs_triton_on_the_rows_the_op_leaves(
    monkeypatch: pytest.MonkeyPatch, taken, launched
) -> None:
    launches = _Launches()
    monkeypatch.setattr(qsa_ops, "_qsa_sparse_paged_gqa_splitk_kernel", launches)
    monkeypatch.setattr(qsa_ops, "_qsa_merge_splitk_kernel", _Launches())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    layout = None if taken == "no layout" else QSAPrefillLayout(1, 3, (9,), (0,))
    seen = []

    def try_flydsl_prefill(q, k, v, indices, table, out, prefill_layout):
        seen.append(prefill_layout)
        return taken

    monkeypatch.setattr(fly, "try_flydsl_prefill", try_flydsl_prefill)
    k_cache, v_cache = _interleaved_cache(4)
    q = torch.zeros(12, 12, _D, dtype=torch.bfloat16)
    indices = torch.zeros(12, _WIDTH, dtype=torch.int32)
    table, token_to_req = (
        torch.zeros(3, 2, dtype=torch.int32),
        torch.zeros(12, dtype=torch.int32),
    )
    out = torch.zeros_like(q)
    result = qsa_ops.qsa_sparse_paged_attention(
        q, k_cache, v_cache, indices, table, token_to_req, out, prefill_layout=layout
    )
    assert result is out and seen == ([] if layout is None else [layout])
    # the Triton kernel's rows (the entry checks every input against q's rows)
    assert [grid[0] for grid in launches.grids] == launched


def test_qsa_owner_passes_the_metadata_layout_to_the_op(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    monkeypatch.setattr(
        qsa_ops,
        "qsa_sparse_paged_attention",
        lambda *args, **kwargs: calls.append(kwargs),
    )
    impl = qsa_owner.Qwen4ExpQSAImpl.__new__(qsa_owner.Qwen4ExpQSAImpl)
    impl.octave_fmt, impl.head_size, impl.kv_cache_dtype = None, _D, "auto"
    rows = 12
    layer = SimpleNamespace(
        topk_indices_buffer=torch.zeros(rows, _WIDTH, dtype=torch.int32),
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    layout = QSAPrefillLayout(1, 3, (9,), (0,))
    for prefill_layout in (None, layout):
        metadata = SimpleNamespace(
            num_actual_tokens=rows,
            block_table=torch.zeros(3, 2, dtype=torch.int32),
            prefill_layout=prefill_layout,
        )
        impl.forward(
            layer,
            torch.zeros(rows, 12, _D, dtype=torch.bfloat16),
            torch.zeros(4, 1, _PAGE, 2 * _D, dtype=torch.bfloat16),
            metadata,
            torch.zeros(rows, 12, _D, dtype=torch.bfloat16),
            token_to_req=torch.zeros(rows, dtype=torch.int32),
        )
    assert calls == [{"prefill_layout": None}, {"prefill_layout": layout}]


@pytest.mark.parametrize(
    "cache,kv_heads",
    [
        pytest.param(
            lambda: _interleaved_cache(3, per_page=_PAGE + 4, base_rows=8),
            1,
            id="interleaved K|V records",
        ),
        pytest.param(
            lambda: _planes(3, 2, _PAGE + 4, base_rows=8), 2, id="two heads in planes"
        ),
    ],
)
def test_qsa_flydsl_warmup_runs_the_served_call_through_aiters_warmup(
    aiter: _FakeAiter, cache, kv_heads: int
) -> None:
    k_cache, v_cache = cache()
    seen = {}
    layouts = ((768,), (8, 8))

    def warmup(run, **kwargs):
        seen.update(kwargs)
        ran = []
        for query_lens in layouts:
            q = torch.zeros(sum(query_lens), 12, _D, dtype=torch.bfloat16)
            indices = torch.zeros(sum(query_lens), _WIDTH, dtype=torch.int32)
            if run(q, indices, query_lens, (0,) * len(query_lens)):
                ran.append(query_lens)
        return tuple(ran)

    aiter.warmup = warmup
    assert fly.warmup_flydsl_qsa_prefill(12, k_cache, v_cache, _WIDTH) == layouts
    assert seen == {
        "num_q_heads": 12,
        "num_kv_heads": kv_heads,
        "selection_width": _WIDTH,
        "device": k_cache.device,
    }
    assert [call.query_lens for call in aiter.ops] == list(layouts)
    for call, slots, table_slots in zip(aiter.ops, aiter.slot_calls, aiter.slots):
        # the layer's own cache, read in place at its record pitch: the row
        # stride and pool span the served steps compile for
        assert call.k is k_cache and call.v is v_cache
        assert (slots.page_size, slots.rows_per_page) == (_PAGE, _PAGE + 4)
        # every key on block 0, the one block an extensible cache has mapped
        pages = cdiv(max(call.query_lens), _PAGE)
        assert slots.block_table.shape == (len(call.query_lens), pages)
        assert slots.block_table.dtype == torch.int32 and not slots.block_table.any()
        assert call.kv_slots is table_slots
        assert call.prefix_lens == (0,) * len(call.query_lens)
        assert call.softmax_scale == _D**-0.5
        # a scratch output, not an input of the call
        assert call.out.shape == call.q.shape and call.out is not call.q


@pytest.mark.parametrize(
    "readable,declines",
    [
        pytest.param(False, None, id="a cache AITER cannot read in place"),
        pytest.param(True, "a rule the call breaks", id="a call AITER declines"),
    ],
)
def test_qsa_flydsl_warmup_skips_what_aiter_does_not_take(
    aiter: _FakeAiter, readable: bool, declines: str | None
) -> None:
    aiter.readable, aiter.declines = readable, declines
    asked = []

    def warmup(run, **kwargs):
        asked.append(kwargs)
        q = torch.zeros(768, 12, _D, dtype=torch.bfloat16)
        indices = torch.zeros(768, _WIDTH, dtype=torch.int32)
        return () if run(q, indices, (768,), (0,)) is False else ((768,),)

    aiter.warmup = warmup
    k_cache, v_cache = _interleaved_cache(3, per_page=_PAGE + 4, base_rows=8)
    assert fly.warmup_flydsl_qsa_prefill(12, k_cache, v_cache, _WIDTH) == ()
    assert not aiter.ops
    # a cache with no pool never reaches AITER's warmup
    assert bool(asked) is readable


@pytest.mark.parametrize(
    "dtype,available,warms",
    [
        (torch.bfloat16, True, True),
        (torch.bfloat16, False, False),
        # fp8 and Octave storage: an Octave cache does not split into K and V
        (torch.uint8, True, False),
    ],
)
def test_qsa_server_warmup_compiles_flydsl_on_the_owners_cache(
    monkeypatch: pytest.MonkeyPatch, dtype, available, warms
) -> None:
    layer = qsa_owner.Qwen4ExpQSAAttention.__new__(qsa_owner.Qwen4ExpQSAAttention)
    nn.Module.__init__(layer)
    layer.num_heads = 12
    layer.kv_cache = torch.empty(0, dtype=dtype)
    layer.indexer = SimpleNamespace(output_width=_WIDTH)
    views = []

    def kv_cache_views(kv_cache):
        views.append(kv_cache)
        return "k", "v"

    layer.impl = SimpleNamespace(kv_cache_views=kv_cache_views)
    model = nn.Module()
    model.add_module("layer", layer)
    calls = []

    def warmup(*args):
        calls.append(args)
        return ()

    monkeypatch.setattr(fly, "flydsl_prefill_available", lambda: available)
    monkeypatch.setattr(fly, "warmup_flydsl_qsa_prefill", warmup)
    monkeypatch.setattr(qwen4_exp_qsa_warmup, "_amd_qsa_triton_warmup", lambda w: None)
    qwen4_exp_qsa_warmup.qwen4_exp_qsa_triton_warmup(
        SimpleNamespace(get_model=lambda: model)
    )
    assert views == ([layer.kv_cache] if warms else [])
    assert calls == ([(12, "k", "v", _WIDTH)] if warms else [])
