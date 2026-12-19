# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
import itertools
import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.models.qwen4_exp.amd import (
    model as _qwen4_exp_model,  # noqa: F401
)
from vllm.models.qwen4_exp.amd import qsa_indexer
from vllm.models.qwen4_exp.amd.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.amd.ops.qsa_prepare import (
    qsa_prepare,
    supports_fused_pre_indexer,
)
from vllm.models.qwen4_exp.amd.qsa_indexer import (
    QSAIndexer,
    apply_qsa_rmsnorm,
    apply_qsa_rope,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import set_random_seed

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="AMD QSA requires ROCm",
)

requires_qsa_kernels = pytest.mark.skipif(
    not HAS_TRITON,
    reason="AMD QSA kernels require Triton",
)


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


@pytest.mark.parametrize(
    "cdna_version,num_cus,base_programs,expected",
    [
        # MI350P: one (block_n, splits, warps) per program band.
        (4, 128, 15, None),
        (4, 128, 16, (128, 16, 2)),
        (4, 128, 24, (32, 16, 4)),
        (4, 128, 47, (64, 16, 1)),
        (4, 128, 64, (64, 8, 1)),
        (4, 128, 383, (32, 4, 1)),
        (4, 128, 384, (128, 1, 1)),
        (4, 128, 544, None),
        (4, 128, 768, (128, 2, 1)),
        (4, 128, 1 << 20, (128, 1, 1)),
        (4, 80, 64, (64, 8, 1)),
        # MI355X and gfx942 keep the shared FP8 rule.
        (4, 256, 64, None),
        (3, 128, 64, None),
        (3, 304, 64, None),
    ],
)
def test_qsa_fp8_few_cus_profile(
    monkeypatch: pytest.MonkeyPatch,
    cdna_version: int,
    num_cus: int,
    base_programs: int,
    expected: tuple[int, int, int] | None,
) -> None:
    monkeypatch.setattr(qsa_ops, "num_compute_units", lambda: num_cus)
    assert qsa_ops._fp8_few_cus_profile(base_programs, cdna_version) == expected


@requires_qsa_kernels
@pytest.mark.parametrize("cdna_version", [3, 4])
# FP8 on 128-CU CDNA4 takes the MI350P launch table, at 256 CUs the shared rule.
@pytest.mark.parametrize(
    "kv_dtype,num_cus", [("bf16", 256), ("fp16", 256), ("fp8", 128), ("fp8", 256)]
)
@pytest.mark.parametrize(
    "num_rows,num_query_heads,num_kv_heads,page_size,first_chunk",
    [
        # Ids give programs (rows x KV heads). BF16 on CDNA3/4 pads the head
        # group to 16 rows. From 32 programs it takes its splits from the
        # program count (on CDNA4, up to 128 programs use more splits and
        # four warps), and from 2048 programs one split writes the output
        # directly. FP8 pads the same way and runs FP8 dots: 32-wide tiles
        # under 32 programs, then 64-wide on CDNA3, and on CDNA4 32-wide up
        # to 128 programs and 64-wide past them. CDNA3 widens K/V instead for
        # a full head group under 32 programs (tp1_p2, tp2_p16).
        pytest.param(1, 24, 2, 1792, False, id="tp1_p2"),
        pytest.param(257, 24, 2, 1792, False, id="tp1_p514"),
        pytest.param(16, 12, 1, 1792, False, id="tp2_p16"),
        pytest.param(513, 12, 1, 1792, False, id="tp2_p513"),
        pytest.param(8, 6, 1, 1024, False, id="tp4_p8"),
        pytest.param(32, 6, 1, 1024, False, id="tp4_p32"),
        pytest.param(128, 6, 1, 1024, False, id="tp4_p128"),
        pytest.param(129, 6, 1, 1024, False, id="tp4_p129"),
        pytest.param(257, 6, 1, 1024, False, id="tp4_p257"),
        pytest.param(513, 6, 1, 1024, False, id="tp4_p513"),
        pytest.param(2048, 6, 1, 1024, False, id="tp4_p2048"),
        pytest.param(1, 3, 1, 1024, False, id="tp8_p1"),
        pytest.param(513, 3, 1, 1024, False, id="tp8_p513"),
        # A first prefill chunk: positions start at 0, so a row selects fewer
        # tokens than the selection width and -1 pads the rest. The kernel
        # stops at the last valid index, in split-K and in one-split launches.
        pytest.param(8, 16, 2, 1792, True, id="tp1_p16_first_chunk"),
        pytest.param(300, 16, 2, 1792, True, id="tp1_p600_first_chunk"),
        pytest.param(2100, 8, 1, 1024, True, id="tp2_p2100_first_chunk"),
    ],
)
def test_qsa_sparse_paged_attention_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    cdna_version: int,
    num_rows: int,
    num_query_heads: int,
    num_kv_heads: int,
    page_size: int,
    first_chunk: bool,
    kv_dtype: str,
    num_cus: int,
    query_gain: float = 1.0,
) -> None:
    # Every CDNA version's launch profile runs on any ROCm GPU.
    monkeypatch.setattr(qsa_ops, "get_cdna_version", lambda: cdna_version)
    monkeypatch.setattr(qsa_ops, "num_compute_units", lambda: num_cus)
    torch.manual_seed(2)
    head_dim = 256
    num_requests = 2
    num_selected_pages = 64
    num_pages_per_request = num_selected_pages + 1
    num_cache_blocks = num_requests * num_pages_per_request
    indexer_budget = 2048
    indexer_compress_ratio = 4
    selection_width = indexer_budget + indexer_compress_ratio - 1
    dtype = torch.float16 if kv_dtype == "fp16" else torch.bfloat16
    q = (
        torch.randn(num_rows, num_query_heads, head_dim, device="cuda") * query_gain
    ).to(dtype)
    kv_cache = torch.randn(
        num_cache_blocks,
        page_size,
        num_kv_heads,
        2 * head_dim,
        device="cuda",
        dtype=dtype,
    )
    kv_cache[..., :head_dim] /= query_gain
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
    rows_per_request = math.ceil(num_rows / num_requests)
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
    if first_chunk:
        query_positions = rows_within_request.to(torch.int64)
        sequence_lengths = request_row_counts
        # Each row selects the complete blocks it sees, in a rotated order.
        visible = ((query_positions + 1) // indexer_compress_ratio).clamp(min=1)
        ranks = torch.arange(block_topk, device="cuda")
        block_indices = (
            (ranks.unsqueeze(0) + row_indices.unsqueeze(1)) % visible.unsqueeze(1)
        ).to(torch.int32)
    logical_indices = qsa_ops.expand_qsa_block_indices_cuda(
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        indexer_compress_ratio,
        indexer_budget,
    )
    assert logical_indices.shape == (num_rows, selection_width)

    actual = qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
    )
    expected = _qsa_sparse_paged_attention_reference(
        q,
        ref_k,
        ref_v,
        logical_indices,
        block_table,
        token_to_req,
        q.shape[-1] ** -0.5,
    )

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    # The elementwise bound misses a dropped hi/lo half of the FP8 dots
    # (rel L2 about 2e-2); the kernel stays under 2.5e-3 here.
    diff = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert diff < 5e-3, f"rel L2 {diff:.2e}"


@requires_qsa_kernels
@pytest.mark.parametrize("cdna_version", [3, 4])
@pytest.mark.parametrize(
    "num_rows,num_query_heads,num_kv_heads,page_size",
    [
        pytest.param(8, 6, 1, 1024, id="tp4_p8"),
        pytest.param(513, 6, 1, 1024, id="tp4_p513"),
    ],
)
def test_qsa_sparse_paged_attention_fp8_large_queries(
    monkeypatch: pytest.MonkeyPatch,
    cdna_version: int,
    num_rows: int,
    num_query_heads: int,
    num_kv_heads: int,
    page_size: int,
) -> None:
    # Query row maxima of about 900 exceed both e4m3 maxima (240 fnuz, 448 fn);
    # the keys shrink by the same gain, so the scores are as at gain 1. Fails
    # if the query is cast to e4m3 unscaled.
    test_qsa_sparse_paged_attention_matches_reference(
        monkeypatch,
        cdna_version,
        num_rows,
        num_query_heads,
        num_kv_heads,
        page_size,
        False,
        kv_dtype="fp8",
        num_cus=num_compute_units(),
        query_gain=256.0,
    )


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


@requires_qsa_kernels
def test_qsa_selection_within_budget_keeps_every_causal_key() -> None:
    # The premise of skipping scoring: a row that sees at most 2048 // 4
    # complete groups gets them all from top-k, so its expanded selection is
    # every key at or before it. Sequences of 2051 tokens sit on the bound; the
    # 2052nd token is past it.
    set_random_seed(0)
    page_size, seq_lens, query_lens = 1088, [600, 2051, 2052], [4, 2051, 2052]
    width = -(-max(seq_lens) // page_size)
    table = torch.arange(1, 1 + 3 * width, device="cuda", dtype=torch.int32)
    token_to_req = torch.repeat_interleave(
        torch.arange(3, device="cuda", dtype=torch.int32),
        torch.tensor(query_lens, device="cuda"),
    )
    positions = torch.cat(
        [torch.arange(s - q, s, device="cuda") for q, s in zip(query_lens, seq_lens)]
    )
    selection = qsa_ops.qsa_select_paged_tokens(
        _indexer_tensor((sum(query_lens), 4, 128), "bf16"),
        _indexer_tensor((3 * width + 1, page_size // 4, 1, 128), "bf16"),
        table.view(3, width),
        token_to_req,
        positions,
        torch.tensor(seq_lens, device="cuda", dtype=torch.int32),
        2048,
        4,
        max_seq_len=max(seq_lens),
        has_prefill=True,
    )
    pad = torch.iinfo(torch.int32).max
    columns = torch.arange(selection.shape[1], device="cuda", dtype=torch.int32)
    causal = torch.where(columns <= positions[:, None], columns, pad)
    sorted_selection = torch.where(selection >= 0, selection, pad).sort(dim=1).values
    within_budget = (positions + 1) // 4 <= 2048 // 4
    assert int(within_budget.sum()) == selection.shape[0] - 1
    assert torch.equal(sorted_selection[within_budget], causal[within_budget])
    # The last row of the 2052-token prompt drops one complete group.
    assert int((selection[-1] >= 0).sum()) == 2048


def _assert_matches_up_to_order(
    actual: torch.Tensor, expected: torch.Tensor, ulps: int = 2
) -> None:
    """Same keys summed in another order: within `ulps` BF16 ulps of each head's
    largest output (absolute ulps blow up where outputs cancel to zero)."""
    scale = expected.float().abs().amax(dim=-1, keepdim=True).clamp_min(2**-100)
    ulp = torch.exp2(torch.floor(torch.log2(scale)) - 7)
    error = (actual.float() - expected.float()).abs()
    assert bool((error <= ulps * ulp).all()), float((error / ulp).max())


def _qwen4_qsa_config(
    tmp_path, dtype: torch.dtype, num_heads: int = 8, num_kv_heads: int = 1
) -> tuple[Any, Any]:
    """Qwen4-35B-A3B's attention at TP2 under a small hidden size, with an MTP
    layer and 3 speculative tokens: 64-token pages, 2,560 tokens, 2 requests."""
    from transformers import Qwen4ExpTextConfig

    from vllm.engine.arg_utils import EngineArgs

    config = Qwen4ExpTextConfig(
        architectures=["Qwen4ExpForCausalLM"],
        hidden_size=256,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=256,
        partial_rotary_factor=0.25,
        num_experts=4,
        num_experts_per_tok=2,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        indexer_budget=2048,
        num_hidden_layers=2,
        layer_types=["full_attention"] * 2,
        intermediate_size=512,
        ple_layer_ids=[],
        mtp_num_hidden_layers=1,
    )
    config.save_pretrained(tmp_path)
    vllm_config = EngineArgs(
        model=str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype=str(dtype).removeprefix("torch."),
        block_size=64,
        max_model_len=2560,
        max_num_batched_tokens=2560,
        max_num_seqs=2,
        enforce_eager=True,
        enable_prefix_caching=False,
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    ).create_engine_config()
    return config, vllm_config


@requires_qsa_kernels
@pytest.mark.parametrize(
    "dtype,prompt_len,mtp,num_heads,num_kv_heads",
    [
        pytest.param(torch.bfloat16, 1500, False, 8, 1, id="bf16_1500"),
        pytest.param(torch.bfloat16, 2051, False, 8, 1, id="bf16_2051"),
        pytest.param(torch.bfloat16, 2052, False, 8, 1, id="bf16_2052"),
        # The MTP predictor's layer keeps selecting for later draft steps,
        # within the budget and past it.
        pytest.param(torch.bfloat16, 1500, True, 8, 1, id="bf16_1500_mtp"),
        pytest.param(torch.bfloat16, 2051, True, 8, 1, id="bf16_2051_mtp"),
        # Head groups that unified_attention splits across programs, or that
        # do not divide, keep the sparse path.
        pytest.param(torch.bfloat16, 1500, False, 12, 1, id="bf16_12_heads"),
        pytest.param(torch.bfloat16, 1500, False, 8, 3, id="bf16_8_heads_3_kv"),
        # FP16 models keep the sparse path on RDNA4.
        pytest.param(torch.float16, 1500, False, 8, 1, id="fp16_1500"),
    ],
)
def test_qsa_rdna4_owner_matches_portable_owner(
    tmp_path,
    dist_init,
    workspace_init,
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    prompt_len: int,
    mtp: bool,
    num_heads: int,
    num_kv_heads: int,
) -> None:
    """The RDNA4 owner, which runs causal attention for steps with a prefill
    whose sequences fit the top-k budget, against the owner every other GPU
    runs, with 3 speculative tokens: same attention and caches over a prefill,
    a [5]-token step and a decode-only [4, 1] step replayed from one CUDA graph,
    a verify step beside a prefill with graph padding rows, an MTP draft step
    that reuses saved indices, and a prefill chunk after cached context."""
    from dataclasses import replace

    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config import CUDAGraphMode, set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.qwen4_exp.amd import qsa
    from vllm.models.qwen4_exp.amd.mtp import Qwen4ExpMultiTokenPredictor
    from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerMetadataBuilder
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backend import CommonAttentionMetadata

    config, vllm_config = _qwen4_qsa_config(tmp_path, dtype, num_heads, num_kv_heads)
    block_size, max_len = 64, 2560
    num_blocks = 2 * max_len // block_size + 1
    # Page 0 stays unused, like vLLM's null block. Two requests.
    table = torch.arange(1, num_blocks, device="cuda", dtype=torch.int32).view(2, -1)
    ring_table = torch.tensor([[1], [2]], device="cuda", dtype=torch.int32)

    owners, predictors = [], []
    for layer_id, rdna4 in enumerate((False, True)):
        monkeypatch.setattr(qsa, "_on_rdna4_device", lambda rdna4=rdna4: rdna4)
        with (
            set_current_vllm_config(vllm_config),
            set_default_torch_dtype(dtype),
            torch.device("cuda"),
        ):
            if mtp:
                predictors.append(
                    Qwen4ExpMultiTokenPredictor(
                        vllm_config=vllm_config, prefix=f"mtp{layer_id}"
                    )
                )
                (owner,) = predictors[-1]._iter_qsa_attentions()
            else:
                owner = qsa.Qwen4ExpQSAAttention(
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=layer_id,
                    prefix=f"model.layers.{layer_id}.self_attn",
                )
        owner.bind_kv_cache(
            torch.zeros(
                num_blocks, block_size, num_kv_heads, 512, device="cuda", dtype=dtype
            ).transpose(1, 2)
        )
        for cache in (owner.indexer.raw_key_cache, owner.indexer.compressed_key_cache):
            spec = cache.get_kv_cache_config(vllm_config).spec
            cache.bind_kv_cache(
                torch.zeros(
                    num_blocks,
                    1,
                    spec.num_states,
                    cache.head_size,
                    device="cuda",
                    dtype=spec.dtype,
                )
            )
        owners.append(owner)
    portable, rdna4_owner = owners
    # 8 query heads per KV head, as Qwen4-35B-A3B has at TP 1 and 2.
    eligible = dtype == torch.bfloat16 and num_heads == 8 * num_kv_heads
    assert rdna4_owner.impl.dense_prefill == eligible
    assert not portable.impl.dense_prefill
    set_random_seed(0)
    with torch.no_grad():
        for parameter in portable.parameters():
            parameter.normal_(std=0.05)
    rdna4_owner.load_state_dict(portable.state_dict())
    for owner in owners:
        owner.process_weights_after_loading()

    # Launches of unified_attention, of scoring (qsa_select_paged_tokens) and
    # of the index expansion that ends a selection.
    calls = {"unified_attention": 0, "scoring": 0}

    def counted(name, fn):
        def call(*args, **kwargs):
            calls[name] += 1
            return fn(*args, **kwargs)

        return call

    monkeypatch.setattr(
        qsa, "unified_attention", counted("unified_attention", qsa.unified_attention)
    )
    monkeypatch.setattr(
        qsa_ops,
        "qsa_select_paged_tokens",
        counted("scoring", qsa_ops.qsa_select_paged_tokens),
    )
    expand = _KernelSpy(qsa_ops._expand_qsa_indices_kernel)
    monkeypatch.setattr(qsa_ops, "_expand_qsa_indices_kernel", expand)

    def launches() -> tuple[int, int, int]:
        counts = (calls["unified_attention"], calls["scoring"], expand.launches)
        calls["unified_attention"] = calls["scoring"] = expand.launches = 0
        return counts

    def caches(owner) -> list[torch.Tensor]:
        indexer = owner.indexer
        return [
            cache.kv_cache.clone()
            for cache in (owner, indexer.raw_key_cache, indexer.compressed_key_cache)
        ]

    hidden = torch.randn(2, max_len, 256, device="cuda", dtype=dtype)

    def batch(owner, spans: list[tuple[int, int, int]], pad: int):
        """Metadata and inputs of (request, start, end) spans, decodes first,
        plus `pad` graph padding rows."""
        requests = [request for request, _, _ in spans]
        positions = [torch.arange(s, e, device="cuda") for _, s, e in spans]
        lengths = [e - s for _, s, e in spans]
        starts = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32)
        seq_lens = torch.tensor([e for _, _, e in spans], dtype=torch.int32)
        tables = table[requests]
        slots = [
            tables[i, p // block_size].long() * block_size + p % block_size
            for i, p in enumerate(positions)
        ]
        n = sum(lengths)
        common = CommonAttentionMetadata(
            num_actual_tokens=n,
            num_reqs=len(spans),
            max_query_len=max(lengths),
            query_start_loc=starts.cuda(),
            query_start_loc_cpu=starts,
            max_seq_len=int(seq_lens.max()),
            seq_lens=seq_lens.cuda(),
            seq_lens_cpu_upper_bound=seq_lens,
            block_table_tensor=tables,
            slot_mapping=torch.cat(slots),
        )
        builder = owner.get_attn_backend().get_builder_cls()(
            owner.get_kv_cache_config(vllm_config).spec,
            [owner.layer_name],
            vllm_config,
            torch.device("cuda"),
        )
        metadata = {owner.layer_name: builder.build(0, common)}
        for cache, cache_table in (
            (owner.indexer.raw_key_cache, ring_table[requests]),
            (owner.indexer.compressed_key_cache, tables),
        ):
            metadata[cache.prefix] = QSAIndexerMetadataBuilder(
                cache.get_kv_cache_config(vllm_config).spec,
                [cache.prefix],
                vllm_config,
                torch.device("cuda"),
            ).build(0, replace(common, block_table_tensor=cache_table))
        x = torch.cat([hidden[r, s:e] for r, s, e in spans] + [hidden[0, :pad]])
        pos = torch.cat([*positions, torch.zeros(pad, device="cuda", dtype=torch.long)])
        return metadata, x, pos

    def step(owner, spans, pad=0) -> dict[str, Any]:
        metadata, x, pos = batch(owner, spans, pad)
        launches()
        with (
            torch.inference_mode(),
            set_current_vllm_config(vllm_config),
            set_forward_context(metadata, vllm_config, num_tokens=x.shape[0]),
        ):
            output = owner(pos, x)
            result = dict(
                output=output,
                launches=launches(),
                indices=owner.topk_indices_buffer[: x.shape[0] - pad].clone(),
                caches=caches(owner),
                positions=pos,
            )
            attention, gate = owner.attend_gated(pos, x)
        result["gated"] = (attention * torch.sigmoid(gate)).view(-1, num_heads, 256)
        return result

    def compare(spans, expected, actual, pad=0, reuse=False) -> None:
        # Steps with a query longer than a verify request's 4 tokens.
        has_prefill = any(end - start > 4 for _, start, end in spans)
        dense = eligible and has_prefill and max(e for _, _, e in spans) <= 2051
        select = int(not reuse and (not dense or mtp))
        assert expected["launches"] == (0, int(not reuse), int(not reuse))
        assert actual["launches"] == (int(dense), select, select)
        for actual_cache, expected_cache in zip(actual["caches"], expected["caches"]):
            assert torch.equal(actual_cache, expected_cache)
        # Values are compared on rows that see at most 512 groups, which
        # select all of them. Past that, random weights give many scores of
        # exactly 0, and when the cut falls among them top-k may keep other
        # groups on each run.
        rows = (expected["positions"] + 1) // 4 <= 2048 // 4
        if dense:
            # unified_attention adds the same keys in other tiles than the
            # sparse kernel, so its sums round differently.
            _assert_matches_up_to_order(
                actual["gated"][rows], expected["gated"][rows], ulps=3
            )
        else:
            assert torch.equal(actual["gated"][rows], expected["gated"][rows])
        if "output" in actual:
            torch.testing.assert_close(
                actual["output"][rows],
                expected["output"][rows],
                **({"rtol": 2e-2, "atol": 2e-2} if dense else {"rtol": 0, "atol": 0}),
            )
        if pad:
            assert actual["gated"][-pad:].eq(0).all()
        if mtp:
            n = actual["indices"].shape[0]
            assert torch.equal(
                actual["indices"][rows[:n]].sort(dim=1).values,
                expected["indices"][rows[:n]].sort(dim=1).values,
            )

    def check(spans, pad=0, reuse=False) -> None:
        expected = step(portable, spans, pad)
        compare(spans, expected, step(rdna4_owner, spans, pad), pad, reuse)

    def replay(first, second) -> None:
        """Capture the RDNA4 owner's attention on `first` in a breakable CUDA
        graph and replay it for `first` and then `second`, a step of as many
        tokens, as the runner replays one piecewise graph for both."""
        x = torch.empty(
            sum(e - s for _, s, e in first), 256, device="cuda", dtype=dtype
        )
        pos = torch.empty(x.shape[0], device="cuda", dtype=torch.long)
        graph = BreakableCUDAGraphCapture()
        stream = torch.cuda.Stream()
        for spans in (first, second):
            expected = step(portable, spans)
            metadata, inputs, positions = batch(rdna4_owner, spans, 0)
            x.copy_(inputs)
            pos.copy_(positions)
            stream.wait_stream(torch.cuda.current_stream())
            with (
                torch.inference_mode(),
                torch.cuda.stream(stream),
                set_current_vllm_config(vllm_config),
                set_forward_context(
                    metadata,
                    vllm_config,
                    num_tokens=x.shape[0],
                    cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
                ),
            ):
                if spans is first:
                    with graph:
                        attention, gate = rdna4_owner.attend_gated(pos, x)
                launches()
                graph.replay()
                actual = dict(
                    launches=launches(),
                    caches=caches(rdna4_owner),
                    indices=rdna4_owner.topk_indices_buffer[: x.shape[0]].clone(),
                    gated=(attention * torch.sigmoid(gate)).view(-1, num_heads, 256),
                    positions=pos.clone(),
                )
            torch.cuda.current_stream().wait_stream(stream)
            compare(spans, expected, actual)

    p = prompt_len
    if num_heads % num_kv_heads:
        # Both owners reject the uneven head groups on the sparse path.
        for owner in owners:
            with pytest.raises(ValueError, match="grouped-query heads"):
                step(owner, [(0, 0, p)])
        return
    check([(0, 0, p)])
    # Request 1's first 5 tokens, then a decode-only step of as many tokens in
    # which request 1 verifies 4 and request 0 1 (the scheduler trims drafts
    # near max_model_len): one graph, causal attention, then the sparse path.
    replay([(1, 0, 5)], [(1, 5, 9), (0, p, p + 1)])
    check([(0, p + 1, p + 5), (1, 9, 300)], 3)
    if mtp:
        # Draft steps after the first reuse each request's last row of it,
        # without selecting again.
        for predictor in predictors:
            predictor.compact_topk_indices(torch.tensor([3, 294], device="cuda"))
            predictor.set_skip_topk(True)
        check([(0, p + 5, p + 6), (1, 300, 301)], reuse=True)
        for predictor in predictors:
            predictor.set_skip_topk(False)
    check([(1, 300, 1200)])


@requires_qsa_kernels
@pytest.mark.parametrize(
    "target,draft",
    [(True, True), (True, False), (False, True), (False, False)],
    ids=["both", "target_only", "draft_only", "neither"],
)
def test_qsa_warmup_compiles_causal_prefill_of_target_and_draft(
    tmp_path,
    dist_init,
    workspace_init,
    monkeypatch: pytest.MonkeyPatch,
    target: bool,
    draft: bool,
) -> None:
    """The QSA warm-up compiles the causal prefill launches when the target's
    or the drafter's layers take them (for example, an FP8 target K/V cache and
    a BF16 draft one), once for layers whose launches match, and none when no
    layer takes them."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.warmup.qwen4_exp_qsa_warmup import (
        qwen4_exp_qsa_triton_warmup,
    )
    from vllm.models.qwen4_exp.amd import qsa
    from vllm.utils.torch_utils import set_default_torch_dtype

    config, vllm_config = _qwen4_qsa_config(tmp_path, torch.bfloat16)
    models = []
    for layer_id, dense in enumerate((target, draft)):
        monkeypatch.setattr(qsa, "_on_rdna4_device", lambda dense=dense: dense)
        with (
            set_current_vllm_config(vllm_config),
            set_default_torch_dtype(torch.bfloat16),
            torch.device("cuda"),
        ):
            owner = qsa.Qwen4ExpQSAAttention(
                vllm_config=vllm_config,
                config=config,
                layer_id=layer_id,
                prefix=f"model.layers.{layer_id}.self_attn",
            )
        owner.bind_kv_cache(
            torch.zeros(5, 64, 1, 512, device="cuda", dtype=torch.bfloat16).transpose(
                1, 2
            )
        )
        models.append(torch.nn.ModuleList([owner]))
    # The worker's model runner: both layers in one KV cache group.
    layer_names = [model[0].layer_name for model in models]
    block_table = torch.arange(1, 5, device="cuda", dtype=torch.int32).view(2, 2)
    runner = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=layer_names)]
        ),
        block_tables=SimpleNamespace(input_block_tables=[block_table]),
    )
    worker = SimpleNamespace(
        model_runner=runner,
        get_model=lambda: models[0],
        get_draft_model=lambda: models[1],
    )
    launches = []
    unified_attention = qsa.unified_attention

    def counted_unified_attention(**kwargs):
        launches.append(kwargs["max_seqlen_q"])
        return unified_attention(**kwargs)

    monkeypatch.setattr(qsa, "unified_attention", counted_unified_attention)
    qwen4_exp_qsa_triton_warmup(worker)
    # 16 and 128 query rows, for 1 and 2 sequences.
    assert launches == ([16, 16, 128, 128] if target or draft else [])
