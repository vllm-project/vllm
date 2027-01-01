# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the FlashInfer SM90 sparse MLA backend wiring and index packing.

The FlashInfer wrapper and top-k conversion are replaced by CPU recorders;
the tests pin the contract between the impl and the kernel API: page_size=1
varlen rows, reserved-buffer refresh, plan parameters (dims, NoPE/rope scale,
causality), ckv/kpe cache splitting, and the backend's model-shape gates.
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

import vllm.utils.gpu_sync_debug as gsd
from vllm.config import ParallelGroup

# isort: off
import vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm90 as sm90_mod
from vllm.v1.attention.backends.mla.sparse_utils import SparseMLAPrefillRoute
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm90 import (
    FlashInferMLASparseSM90Backend,
    FlashInferMLASparseSM90Builder,
    FlashInferMLASparseSM90Impl,
)
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.kv_cache_interface import MLAAttentionSpec
# isort: on

BLOCK_SIZE = 64
HEAD = 512
TOPK = 128  # triton convert requires width % 128 == 0


def ref_convert(req_id, block_table, token_indices, BLOCK_SIZE=64, **kw):
    out = torch.full_like(token_indices, -1)
    counts = torch.zeros(token_indices.shape[0], dtype=torch.int32)
    for t in range(token_indices.shape[0]):
        vals = []
        for j in range(token_indices.shape[1]):
            pos = int(token_indices[t, j])
            if pos == -1:
                continue
            blk = int(block_table[int(req_id[t]), pos // BLOCK_SIZE])
            if blk < 0:
                continue
            vals.append(
                blk * kw.get("BLOCK_STRIDE_ROWS", BLOCK_SIZE) + pos % BLOCK_SIZE
            )
        out[t, : len(vals)] = torch.tensor(vals, dtype=out.dtype)
        counts[t] = len(vals)
    return out, counts


class FakeWrapper:
    def __init__(self):
        self.plan_args = None
        self.run_args = None
        self._plan_info: Any = None
        self._planned_backend: Any = None

    def plan(self, *args, **kwargs):
        self.plan_args = (args, kwargs)

    def run(self, *args, **kwargs):
        q_nope, q_pe, ckv, kpe = args
        self.run_args = (q_nope, q_pe, ckv, kpe, kwargs)
        return torch.zeros(
            q_nope.shape[0], q_nope.shape[1], ckv.shape[-1], dtype=torch.bfloat16
        )


class FakeState:
    def __init__(self, width, max_tokens=64):
        self.kv_indices = torch.zeros(max_tokens * width, dtype=torch.int32)
        self.kv_len_arr = torch.zeros(max_tokens, dtype=torch.int32)
        self.kv_indptr = torch.zeros(max_tokens + 1, dtype=torch.int32)
        self.wrapper = FakeWrapper()
        self.plan_calls = []
        self.index_topk = 2048
        self.index_kpool = 4
        self.max_valid = 2051

    def plan(self, num_tokens, kv_lens, cam, req_id_per_token, row_ids=None):
        self.plan_calls.append((num_tokens, kv_lens))
        self.row_ids = row_ids

    def pack_indices(self, slots):
        for row in range(slots.shape[0]):
            start, end = self.kv_indptr[row : row + 2].tolist()
            self.kv_indices[start:end] = slots[row, : end - start].clamp(min=0)


def make_impl(qk_rope, kv_dtype="fp8_e4m3", num_heads=2, topk_width=TOPK):
    impl = object.__new__(FlashInferMLASparseSM90Impl)
    impl.num_heads = num_heads
    impl.use_shardq = False
    impl.head_size = HEAD + qk_rope
    impl.scale = (HEAD + qk_rope) ** -0.5
    impl.kv_lora_rank = HEAD
    impl.qk_rope_head_dim = qk_rope
    impl.kv_cache_dtype = kv_dtype
    impl.use_fp8_kv_cache = kv_dtype in ("fp8", "fp8_e4m3")
    impl.index_group = None
    rows = 4
    impl.topk_indices_buffer = torch.full((rows, topk_width), -1, dtype=torch.int32)
    return impl, rows


def make_batch(rows, topk_rows, own_blocks):
    req_id = torch.tensor([0] * rows, dtype=torch.int32)
    block_table = torch.zeros(1, 16, dtype=torch.int32)
    block_table[:, 0] = own_blocks[0]
    topk = torch.full((rows, TOPK), -1, dtype=torch.int32)
    for t, row in enumerate(topk_rows):
        topk[t, : len(row)] = torch.tensor(row, dtype=torch.int32)
    return SimpleNamespace(
        req_id_per_token=req_id,
        block_table=block_table,
        block_size=BLOCK_SIZE,
        topk_start=0,
    )


@pytest.mark.parametrize("qk_rope,kv_dtype", [(0, "fp8_e4m3"), (64, "auto")])
def test_forward_wiring(monkeypatch, qk_rope, kv_dtype):
    impl, rows = make_impl(qk_rope, kv_dtype)
    state = FakeState(TOPK)
    monkeypatch.setattr(
        sm90_mod, "triton_convert_req_index_to_global_index", ref_convert
    )

    # req with context 10 < topk: 8 valid + -1 padding.
    topk_rows = [
        [7, 3, 1, 9, 0, 2, 5, 8] + [-1] * (TOPK - 8),
        [4, 0, 2, 3, 1] + [-1] * (TOPK - 5),
        [6, 5, 4] + [-1] * (TOPK - 3),
        [2] + [-1] * (TOPK - 1),
    ]
    impl.topk_indices_buffer.copy_(torch.tensor(topk_rows, dtype=torch.int32))
    state.kv_indptr[1:5] = torch.tensor([8, 13, 16, 17], dtype=torch.int32)
    state.kv_indptr[5:] = 17
    meta = make_batch(rows, topk_rows, [3])
    meta.state = state
    q_nope = torch.randn(rows, impl.num_heads, HEAD)
    q_rope = torch.randn(rows, impl.num_heads, qk_rope)
    dtype = torch.uint8 if impl.use_fp8_kv_cache else torch.bfloat16
    cache = torch.zeros(8, 2, BLOCK_SIZE, impl.head_size, dtype=dtype)[:, 0]

    out, lse = impl.forward_mqa(
        (q_nope, q_rope), cache, meta, SimpleNamespace(_k_scale_float=0.5)
    )
    assert lse is None and out.shape == (rows, impl.num_heads, HEAD)

    # Reserved buffers carry this step's slots; lengths are NOT refreshed
    # here (the builder plans them host-side before capture/replay).
    ref_slots, ref_counts = ref_convert(
        meta.req_id_per_token,
        meta.block_table,
        impl.topk_indices_buffer,
        BLOCK_STRIDE_ROWS=2 * BLOCK_SIZE,
    )
    offset = 0
    for t in range(rows):
        k = int(ref_counts[t])
        assert (
            state.kv_indices[offset : offset + k].tolist() == ref_slots[t, :k].tolist()
        )
        offset += k
    assert state.plan_calls == []

    assert state.wrapper.run_args is not None
    q_pe, ckv, kpe, kwargs = state.wrapper.run_args[1:]
    assert q_pe.shape == (rows, impl.num_heads, qk_rope)
    assert ckv.shape == ((8 - 1) * 2 * BLOCK_SIZE + BLOCK_SIZE, 1, HEAD)
    assert kpe.shape[-1] == qk_rope
    if impl.use_fp8_kv_cache:
        assert kwargs["ckv_scale"] == 0.5 and kwargs["kpe_scale"] == 1.0
    else:
        assert kwargs == {}


@pytest.mark.parametrize("route", list(SparseMLAPrefillRoute))
@pytest.mark.parametrize("num_decodes", [0, 1])
def test_builder_plans_only_rows_dispatched_to_mqa(monkeypatch, route, num_decodes):
    """MHA prefill rows must not make the MQA kernel read beyond its query."""
    builder = object.__new__(FlashInferMLASparseSM90Builder)
    builder._adaptive_verification = False
    state = FakeState(TOPK)
    builder.state = state
    builder.prefill_state = None
    metadata = object.__new__(sm90_mod.FlashInferMLASparseSM90Metadata)
    metadata.prefill = SimpleNamespace(route=route)
    metadata.state = None
    metadata.req_id_per_token = None
    metadata.num_prefills = 1
    metadata.num_decode_tokens = num_decodes
    monkeypatch.setattr(
        sm90_mod.FlashInferMLASparseMetadataBuilder,
        "build",
        lambda *_args, **_kwargs: metadata,
    )
    cam = SimpleNamespace(
        num_reqs=num_decodes + 1,
        query_start_loc_cpu=torch.tensor(
            [0, 1, 6] if num_decodes else [0, 5], dtype=torch.int32
        ),
        seq_lens_cpu_upper_bound=torch.tensor(
            [1402, 5] if num_decodes else [5], dtype=torch.int32
        ),
        positions=None,
    )

    result = builder.build(0, cam)

    assert result.state is builder.state
    expected_lens = [1402] if num_decodes else []
    if route is SparseMLAPrefillRoute.SPARSE_MQA:
        expected_lens += [1, 2, 3, 4, 5]
    assert state.plan_calls[0][0] == len(expected_lens)
    assert state.plan_calls[0][1].tolist() == expected_lens


@pytest.mark.parametrize(
    "num_decodes,num_tokens,on_device",
    [(4, 4, False), (0, 4, True), (0, 4, False), (1, 4, False), (1, 4, True)],
    ids=["decode", "device_prefill", "staged_prefill", "mixed", "device_mixed"],
)
def test_hisparse_forward_reads_physical_caches(
    monkeypatch, num_decodes, num_tokens, on_device
):
    """With HiSparse the layer's paged KV holds stale rows for offloaded
    pages: decode and device-prefill rows must read the hot cache through
    HiSparse's physical indices, staged prefill rows the staging workspace,
    each through the state planned for those rows."""
    impl, _ = make_impl(0, "auto")
    monkeypatch.setattr(
        sm90_mod, "triton_convert_req_index_to_global_index", ref_convert
    )
    num_prefill = num_tokens - num_decodes
    hot = torch.zeros(2, BLOCK_SIZE, HEAD, dtype=torch.bfloat16)
    staged = torch.zeros(3, BLOCK_SIZE, HEAD, dtype=torch.bfloat16)
    paged = torch.zeros(5, BLOCK_SIZE, HEAD, dtype=torch.bfloat16)
    index_group = object.__new__(HiSparseMLAIndexGroup)
    mocks = {
        "convert_logical_to_physical_topk": MagicMock(
            side_effect=lambda _i, topk, *_a, **_k: (
                torch.full_like(topk, 7),
                torch.zeros(topk.shape[0], dtype=torch.int32),
            )
        ),
        "physical_kv_cache": MagicMock(return_value=hot),
        "cache": MagicMock(
            return_value=SimpleNamespace(all_context_pages_on_device=on_device)
        ),
        "stage_prefill_rows": MagicMock(
            return_value=(
                staged,
                torch.tensor([[2]], dtype=torch.int32),
                torch.zeros(num_prefill, dtype=torch.int32),
            )
        ),
    }
    for name, mock in mocks.items():
        monkeypatch.setattr(index_group, name, mock)
    impl.index_group = index_group
    impl.index_group_index = 0
    impl.topk_indices_buffer[:, :1] = 3
    state, prefill_state = FakeState(TOPK), FakeState(TOPK)
    for fake, rows in ((state, num_decodes or num_tokens), (prefill_state, 4)):
        fake.kv_indptr.copy_(torch.arange(fake.kv_indptr.numel()).clamp(max=rows))
    meta = SimpleNamespace(
        num_decode_tokens=num_decodes,
        topk_start=0,
        block_size=BLOCK_SIZE,
        state=state,
        prefill_state=prefill_state if num_decodes else state,
    )
    q_nope = torch.randn(num_tokens, impl.num_heads, HEAD)
    q_rope = q_nope[..., :0]

    out, _ = impl.forward_mqa((q_nope, q_rope), paged, meta, SimpleNamespace())

    assert out.shape == (num_tokens, impl.num_heads, HEAD)
    expected_runs = []
    if num_decodes:
        expected_runs.append((state, hot, 7, num_decodes))
    if num_prefill:
        prefill_runs_on = prefill_state if num_decodes else state
        if on_device:
            expected_runs.append((prefill_runs_on, hot, 7, num_prefill))
        else:
            expected_runs.append(
                (prefill_runs_on, staged, 2 * BLOCK_SIZE + 3, num_prefill)
            )
    if num_decodes == 0:
        assert prefill_state.wrapper.run_args is None
    for fake, cache, slot, rows in expected_runs:
        assert fake.wrapper.run_args is not None
        q, _, ckv, _, _ = fake.wrapper.run_args
        assert q.shape[0] == rows
        assert ckv.untyped_storage().data_ptr() == cache.untyped_storage().data_ptr()
        assert fake.kv_indices[:rows].tolist() == [slot] * rows
    if num_prefill:
        assert mocks["stage_prefill_rows"].called == (not on_device)


@pytest.mark.parametrize(
    "num_decodes,num_tokens",
    [(2, 5), (0, 5)],
    ids=["mixed", "prefill"],
)
def test_builder_plans_hisparse_prefill_rows_separately(
    monkeypatch, num_decodes, num_tokens
):
    """HiSparse runs staged prefill rows of a mixed batch as a second kernel
    call over another cache, so they need their own plan whose device clamp
    addresses batch rows from the first prefill row."""
    builder = object.__new__(FlashInferMLASparseSM90Builder)
    builder._adaptive_verification = False
    state, prefill_state = FakeState(TOPK), FakeState(TOPK)
    builder.state = state
    builder.prefill_state = prefill_state
    builder._batch_rows = torch.arange(16, dtype=torch.int32)
    metadata = object.__new__(sm90_mod.FlashInferMLASparseSM90Metadata)
    metadata.prefill = (
        SimpleNamespace(route=SparseMLAPrefillRoute.SPARSE_MQA)
        if num_decodes < num_tokens
        else None
    )
    metadata.req_id_per_token = None
    metadata.num_prefills = int(num_decodes < num_tokens)
    metadata.num_decode_tokens = num_decodes
    monkeypatch.setattr(
        sm90_mod.FlashInferMLASparseMetadataBuilder,
        "build",
        lambda *_args, **_kwargs: metadata,
    )
    lens = list(range(10, 10 + num_tokens))
    cam = SimpleNamespace(num_reqs=num_tokens, query_start_loc_cpu=None)
    monkeypatch.setattr(
        builder,
        "_kv_lens_host",
        lambda _: (num_tokens, torch.tensor(lens, dtype=torch.int32), False),
    )

    result = builder.build(0, cam)

    split = 0 < num_decodes < num_tokens
    first = lens[:num_decodes] if split else lens
    assert [c[1].tolist() for c in state.plan_calls] == [first]
    assert state.row_ids is None
    assert result.state is state
    if split:
        assert [c[1].tolist() for c in prefill_state.plan_calls] == [lens[num_decodes:]]
        assert prefill_state.row_ids[: num_tokens - num_decodes].tolist() == list(
            range(num_decodes, num_tokens)
        )
        assert result.prefill_state is prefill_state
    else:
        assert prefill_state.plan_calls == []
        assert result.prefill_state is state


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_plan_uses_state_params(monkeypatch, kv_dtype):
    """The NoPE/rope dims and scale live on the builder state, not the layer.

    Without a device batch layout plan() takes exact per-row KV lengths and
    rebuilds the schedule on every call; the indptrs are always full-size
    with zero-query padding rows past num_tokens. An fp8 cache plans as
    float8_e4m3fn.
    """
    wrapper = FakeWrapper()
    plan_info = [0] * sm90_mod._PLAN_INFO_LEN
    plan_info[sm90_mod._PI_KV_INDPTR] = 64 * 4
    wrapper._plan_info = torch.tensor(plan_info)
    wrapper._planned_backend = SimpleNamespace(
        _int_workspace_buffer=torch.zeros(64, dtype=torch.int32)
    )
    state = sm90_mod._SM90State.__new__(sm90_mod._SM90State)
    state.device = torch.device("cpu")
    state.wrapper = wrapper
    state.num_heads = 4
    state.kv_dtype = kv_dtype
    state.kv_lora_rank = HEAD
    state.qk_rope_head_dim = 64
    state.sm_scale = 576**-0.5
    state.max_tokens = 4
    state._arange_cpu = torch.arange(5, dtype=torch.int32)
    state._zero_indices_cpu = None
    state._saved_kv_end = torch.empty(0, dtype=torch.int32)

    state.plan(3, torch.tensor([2, 5, 7], dtype=torch.int32), None, None)
    assert wrapper.plan_args is not None
    args, kwargs = wrapper.plan_args
    (qo, kv, indices, kv_len, heads, ckv, kpe, page, causal, scale) = args
    assert qo.tolist() == [0, 1, 2, 3, 3]  # clamp: rows past 3 have no queries
    assert kv.tolist() == [0, 2, 7, 14, 14]
    assert indices.tolist() == [0] * 14
    assert kv_len.tolist() == [2, 5, 7, 0]
    assert (heads, ckv, kpe, page, causal) == (4, HEAD, 64, 1, False)
    assert scale == 576**-0.5
    assert kwargs["q_data_type"] == torch.bfloat16
    assert kwargs["kv_data_type"] == kv_dtype

    # Replanning a smaller batch must clear the previous rows' lengths.
    state.plan(1, torch.tensor([TOPK], dtype=torch.int32), None, None)
    assert wrapper.plan_args[0][1].tolist() == [0, TOPK, TOPK, TOPK, TOPK]
    assert state._lens_cpu.tolist() == [TOPK, 0, 0, 0]
    assert kv_len.tolist() == [2, 5, 7, 0]
    state.plan(0, torch.empty(0, dtype=torch.int32), None, None)
    assert wrapper.plan_args[0][1].tolist() == [0, 0, 0, 0, 0]
    assert state._lens_cpu.tolist() == [0, 0, 0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("width", [128, 2048, 2176])
def test_pack_indices_replays_with_updated_offsets(width):
    """Graph replay packs exact prefixes after row lengths and slots change."""
    state = sm90_mod._SM90State.__new__(sm90_mod._SM90State)
    state.kv_indptr = torch.zeros(5, dtype=torch.int32, device="cuda")
    state.kv_indices = torch.full((4 * width,), -99, dtype=torch.int32, device="cuda")
    # Exercise a contiguous view with an unaligned starting address.
    slots = torch.arange(4 * width + 1, dtype=torch.int32, device="cuda")[1:]
    slots = slots.view(4, width)
    state.kv_indptr.copy_(torch.tensor([0, 1, 4, 4, 4]))
    state.pack_indices(slots)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        state.pack_indices(slots)

    for lengths in ([1, 3, 0, 0], [width, 0, 17, width - 1], [0, 0, 0, 0]):
        offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
        state.kv_indptr.copy_(offsets)
        state.kv_indices.fill_(-99)
        slots.add_(1)
        graph.replay()
        expected = torch.cat(
            [slots[row, :length] for row, length in enumerate(lengths)]
        )
        torch.testing.assert_close(state.kv_indices[: expected.numel()], expected)
        assert (state.kv_indices[expected.numel() :] == -99).all()


@pytest.mark.parametrize("adaptive", [False, True])
def test_kv_lens_host_formula(adaptive):
    """Per-row host lengths: context == position + 1; capped at
    index_topk + trailing-pool remainder past the sparse threshold.

    Exact (synced) without a host upper bound; with one, a sync-free bound
    capped at the largest valid count, which the plan clamps on device.
    """
    builder = object.__new__(FlashInferMLASparseSM90Builder)
    builder.state = FakeState(TOPK)
    builder._adaptive_verification = adaptive
    seq_lens = torch.tensor([100, 9, 3000], dtype=torch.int32)
    cam = SimpleNamespace(
        num_reqs=3,
        query_start_loc_cpu=torch.tensor([0, 5, 7, 10], dtype=torch.int32),
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=None,
    )
    num_rows, lens, exact = builder._kv_lens_host(cam)
    assert num_rows == 10 and exact
    # req0: positions 95..99 -> ctx 96..100 (all <= 2048: full context)
    # req1: positions 7,8 -> ctx 8,9
    # req2: positions 2997..2999 -> ctx 2998..3000 (> 2048: topk + ctx%4)
    assert lens.tolist() == [96, 97, 98, 99, 100, 8, 9, 2050, 2051, 2048]

    cam.seq_lens_cpu_upper_bound = seq_lens
    num_rows, lens, exact = builder._kv_lens_host(cam)
    assert num_rows == 10 and not exact
    if adaptive:
        # Host query split may differ from the device one: batch-wide bound.
        assert lens.tolist() == [2051] * 10
    else:
        assert lens.tolist() == [96, 97, 98, 99, 100, 8, 9, 2051, 2051, 2051]


def test_kv_lens_host_empty():
    builder = object.__new__(FlashInferMLASparseSM90Builder)
    cam = SimpleNamespace(
        num_reqs=0,
        query_start_loc_cpu=torch.tensor([0], dtype=torch.int32),
        seq_lens=torch.zeros(0, dtype=torch.int32),
    )
    num_rows, lens, _ = builder._kv_lens_host(cam)
    assert num_rows == 0 and lens.numel() == 0


_NO_KPOOL = object()


@pytest.mark.parametrize(
    "spec_dtype,expected_kv_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.uint8, torch.float8_e4m3fn),
    ],
    ids=["bf16", "fp8"],
)
@pytest.mark.parametrize(
    "index_kpool,prefill_lens",
    [
        (4, [2048, 2049, 2050, 2051]),
        (None, [2048] * 4),
        (_NO_KPOOL, [2048] * 4),
    ],
    ids=["kpool4", "kpool_none", "no_kpool_attr"],
)
def test_builder_kpool_from_model_config(
    monkeypatch, index_kpool, prefill_lens, spec_dtype, expected_kv_dtype
):
    """The builder took kpool from the KV cache spec, whose tokens_per_state is
    1, so the tail pool was never read. The state plans the cache's logical
    dtype: uint8 fp8 storage becomes float8_e4m3fn."""
    monkeypatch.setattr(
        sm90_mod.FlashInferMLASparseMetadataBuilder,
        "__init__",
        lambda *_args, **_kwargs: None,
    )

    class _RecordingState:
        def __init__(self, *args, **kwargs):
            self.kv_dtype = args[2]
            self.index_topk = kwargs["index_topk"]
            self.index_kpool = kwargs["index_kpool"]

    monkeypatch.setattr(sm90_mod, "_SM90State", _RecordingState)
    impl, _ = make_impl(64)
    spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=576, dtype=spec_dtype
    )
    assert spec.tokens_per_state == 1
    hf_config = SimpleNamespace(index_topk=2048)
    if index_kpool is not _NO_KPOOL:
        hf_config.index_kpool = index_kpool
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            static_forward_context={"attn": SimpleNamespace(impl=impl)}
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=64, async_scheduling=False
        ),
        model_config=SimpleNamespace(hf_text_config=hf_config),
        attention_config=SimpleNamespace(hisparse_config=None),
        speculative_config=None,
    )
    builder = FlashInferMLASparseSM90Builder(
        spec, ["attn"], vllm_config, torch.device("cpu")
    )
    assert builder.state.kv_dtype == expected_kv_dtype
    # req0: prefill chunk ending at context 42295; req1: context <= topk.
    cam = SimpleNamespace(
        num_reqs=2,
        query_start_loc_cpu=torch.tensor([0, 4, 6], dtype=torch.int32),
        seq_lens=torch.tensor([42295, 100], dtype=torch.int32),
        seq_lens_cpu_upper_bound=None,
    )
    num_rows, lens, exact = builder._kv_lens_host(cam)
    assert num_rows == 6 and exact
    assert lens.tolist() == prefill_lens + [99, 100]


def _sm90_flashinfer_available():
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 9
        and sm90_mod.has_flashinfer_sm90_nope_mla()
    )


SM90_HEADS, SM90_TOPK, SM90_KPOOL, SM90_WIDTH = 16, 2048, 4, 2176


def _real_state(rows, kv_dtype=torch.bfloat16):
    return sm90_mod._SM90State(
        torch.device("cuda"),
        SM90_HEADS,
        kv_dtype,
        rows,
        SM90_WIDTH,
        HEAD,
        0,
        HEAD**-0.5,
        SM90_TOPK,
        SM90_KPOOL,
    )


def _clamp_batch(num_reqs, q_per_req, lo, hi, topk, kpool, width):
    """Random batch: per-row contexts, device layout, and top-k slots."""
    last = torch.randint(lo + q_per_req, hi, (num_reqs,))
    ctx = (last[:, None] + torch.arange(1 - q_per_req, 1)).reshape(-1)
    valid = torch.where(ctx <= topk, ctx, topk + ctx % kpool)
    cam = SimpleNamespace(
        seq_lens=last.to(torch.int32).cuda(),
        query_start_loc=(torch.arange(num_reqs + 1) * q_per_req).to(torch.int32).cuda(),
    )
    req_id = torch.arange(num_reqs, dtype=torch.int32).repeat_interleave(q_per_req)
    slots = torch.randint(0, 1 << 16, (ctx.numel(), width), dtype=torch.int32)
    slots[torch.arange(width) >= valid[:, None]] = -1
    return ctx, valid.to(torch.int32), cam, req_id.cuda(), slots.cuda()


@pytest.mark.skipif(
    not _sm90_flashinfer_available(), reason="Requires SM90 FlashInfer MLA"
)
@pytest.mark.parametrize(
    "num_reqs,q_per_req,lo,hi,row_offset",
    [
        (64, 1, 1, 3000, 0),
        (16, 6, 2030, 2070, 0),  # MTP-style rows straddling index_topk
        (4096, 1, 1, 3000, 0),  # clamp spans several program blocks
        (64, 1, 1, 3000, 13),  # HiSparse prefill rows after the decodes
    ],
)
def test_upper_bound_plan_matches_exact(num_reqs, q_per_req, lo, hi, row_offset):
    """Sync-free planning from optimistic host bounds (async spec decode)
    must match exact planning: the device clamp trims every work item back
    to its row's valid count, so no -1 slot is read. A plan covering only
    the batch rows from `row_offset` clamps against those rows via `row_ids`."""
    torch.manual_seed(0)
    heads, topk, kpool, width = SM90_HEADS, SM90_TOPK, SM90_KPOOL, SM90_WIDTH
    ctx, valid, cam, req_id, slots = _clamp_batch(
        num_reqs, q_per_req, lo, hi, topk, kpool, width
    )
    ctx, valid, slots = ctx[row_offset:], valid[row_offset:], slots[row_offset:]
    rows = ctx.numel()

    kv = torch.randn(1 << 16, 1, HEAD, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(rows, heads, HEAD, device="cuda", dtype=torch.bfloat16)
    q_pe = q.new_empty(rows, heads, 0)

    def run(state):
        state.pack_indices(slots)
        return state.wrapper.run(q, q_pe, kv, kv[..., :0])

    exact = _real_state(rows)
    exact.plan(rows, valid, None, None)
    ub = _real_state(rows)
    host_bound = torch.clamp(ctx + torch.randint(0, 7, (rows,)), max=ub.max_valid)
    row_ids = torch.arange(row_offset, row_offset + rows, dtype=torch.int32).cuda()
    ub.plan(rows, host_bound, cam, req_id, row_ids if row_offset else None)
    out = run(ub)
    assert not out.isnan().any()
    torch.testing.assert_close(out, run(exact), atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not _sm90_flashinfer_available(), reason="Requires SM90 FlashInfer MLA"
)
def test_upper_bound_plan_reused_across_steps(monkeypatch):
    """Growing contexts (draft/decode steps) reuse the padded plan and only
    re-clamp on device, matching an exact replan every step."""
    torch.manual_seed(0)
    heads, topk, kpool, width = SM90_HEADS, SM90_TOPK, SM90_KPOOL, SM90_WIDTH
    rows = 48
    ctx, _, _, req_id, _ = _clamp_batch(rows, 1, 1, 3000, topk, kpool, width)

    exact, ub = _real_state(rows), _real_state(rows)
    replans: list[int] = []
    plan_fn = ub._plan

    def counting_plan(num_tokens, kv_lens):
        replans.append(num_tokens)
        plan_fn(num_tokens, kv_lens)

    monkeypatch.setattr(ub, "_plan", counting_plan)
    kv = torch.randn(1 << 16, 1, HEAD, device="cuda", dtype=torch.bfloat16)
    for step in range(5):
        step_ctx = ctx + step
        valid = torch.where(step_ctx <= topk, step_ctx, topk + step_ctx % kpool)
        slots = torch.randint(0, 1 << 16, (rows, width), dtype=torch.int32)
        slots[torch.arange(width) >= valid[:, None]] = -1
        slots = slots.cuda()
        cam = SimpleNamespace(
            seq_lens=step_ctx.to(torch.int32).cuda(),
            query_start_loc=torch.arange(rows + 1, dtype=torch.int32).cuda(),
        )
        num_plans = len(replans)
        ub.plan(rows, torch.clamp(step_ctx + 5, max=ub.max_valid), cam, req_id)
        assert len(replans) - num_plans == (1 if step == 0 else 0)
        exact.plan(rows, valid.to(torch.int32), None, None)
        q = torch.randn(rows, heads, HEAD, device="cuda", dtype=torch.bfloat16)
        outs = []
        for state in (ub, exact):
            state.pack_indices(slots)
            outs.append(state.wrapper.run(q, q[..., :0], kv, kv[..., :0]))
        torch.testing.assert_close(outs[0], outs[1], atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not _sm90_flashinfer_available(), reason="Requires SM90 FlashInfer MLA"
)
def test_plan_admits_cache_smaller_than_stale_indices(monkeypatch):
    """The plan runs before the forward writes kv_indices, so slots left from
    a step over a large cache must not reject this step's smaller cache (the
    HiSparse staging workspace)."""
    torch.manual_seed(0)
    rows, width = 8, SM90_WIDTH
    state = _real_state(rows)
    lens = torch.full((rows,), 4, dtype=torch.int32)
    monkeypatch.setattr(gsd, "_SYNC_CHECK_MODE", "error")
    monkeypatch.setattr(gsd, "_sync_check_enabled", True)
    gsd._install_copy_checkers()
    plan = gsd.with_gpu_sync_check(state.plan)
    plan(rows, lens, None, None)
    stale_page = (1 << 16) - 1
    state.kv_indices.fill_(stale_page)
    rows -= 1
    plan(rows, lens[:rows], None, None)
    backend = state.wrapper._planned_backend
    if hasattr(
        getattr(backend, "_cached_module", None), "plan_with_staged_workspace_bytes"
    ):
        assert state.kv_indices[0].item() == stale_page
    small = torch.randn(16, 1, HEAD, device="cuda", dtype=torch.bfloat16)
    slots = torch.full((rows, width), -1, dtype=torch.int32)
    slots[:, :4] = torch.randint(0, 16, (rows, 4), dtype=torch.int32)
    state.pack_indices(slots.cuda())
    q = torch.randn(rows, SM90_HEADS, HEAD, device="cuda", dtype=torch.bfloat16)

    out = state.wrapper.run(q, q[..., :0], small, small[..., :0])

    assert not out.isnan().any()


def test_supports_combination_gates(monkeypatch, default_vllm_config):
    monkeypatch.setattr(sm90_mod, "has_flashinfer_sm90_nope_mla", lambda: True)
    call = lambda **kw: FlashInferMLASparseSM90Backend.supports_combination(
        head_size=576,
        dtype=torch.bfloat16,
        kv_cache_dtype="fp8_e4m3",
        block_size=64,
        use_mla=True,
        has_sink=False,
        use_sparse=True,
        use_mm_prefix=False,
        device_capability=SimpleNamespace(major=9),
        **kw,
    )
    assert call() is None  # no model config: only the feature gate applies

    import vllm.config as cfg

    monkeypatch.setattr(
        cfg,
        "get_current_vllm_config",
        lambda: SimpleNamespace(model_config=None),
    )
    assert call() is None
    monkeypatch.setattr(sm90_mod, "has_flashinfer_sm90_nope_mla", lambda: False)
    assert "requires FlashInfer" in (call() or "")


@pytest.mark.parametrize(
    ("kv_dtype", "rope_dim", "enabled", "expected"),
    [
        ("auto", 0, True, True),
        ("bfloat16", 0, True, True),
        ("fp8", 0, True, True),
        ("fp8_e4m3", 0, True, True),
        ("auto", 64, True, False),
        ("auto", 0, False, False),
    ],
)
def test_shardq_impl_eligibility(
    monkeypatch, default_vllm_config, kv_dtype, rope_dim, enabled, expected
):
    """Only eligible NoPE layers can opt into the shared ShardQ path."""
    config = default_vllm_config
    config.parallel_config.tensor_parallel_size = 8
    config.parallel_config.prefill_context_parallel_group_sizes = (
        {ParallelGroup.ATTENTION: 8} if enabled else {}
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.attention.sparse_mla_attention."
        "get_tensor_model_parallel_world_size",
        lambda: 8,
    )
    impl = FlashInferMLASparseSM90Impl(
        num_heads=8,
        head_size=HEAD + rope_dim,
        scale=256**-0.5,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype=kv_dtype,
        logits_soft_cap=None,
        attn_type="decoder",
        kv_sharing_target_layer_name=None,
        topk_indices_buffer=torch.empty((1, TOPK), dtype=torch.int32),
        q_lora_rank=None,
        kv_lora_rank=HEAD,
        qk_nope_head_dim=256 - rope_dim,
        qk_rope_head_dim=rope_dim,
        qk_head_dim=256,
        v_head_dim=256,
        kv_b_proj=None,
    )
    assert impl.use_shardq is expected


def test_shardq_reads_rank_local_topk_after_decodes(monkeypatch):
    """All heads attend the rank's compact indices after the decode prefix."""
    monkeypatch.setattr(
        sm90_mod, "triton_convert_req_index_to_global_index", ref_convert
    )
    impl, _ = make_impl(0, kv_dtype="auto", num_heads=2)
    impl.topk_indices_buffer[:, 0] = torch.tensor([1, 7, 13, 3])
    meta = make_batch(2, [[7], [13]], [3])
    meta.topk_start = 1
    meta.state = FakeState(TOPK)
    meta.state.kv_indptr[1:3] = torch.tensor([1, 2])
    q = torch.randn(2, 8, HEAD, dtype=torch.bfloat16)
    cache = torch.zeros(4, BLOCK_SIZE, HEAD, dtype=torch.bfloat16)
    out, _ = impl.forward_mqa(q, cache, meta, SimpleNamespace())
    assert out.shape == q.shape
    assert meta.state.wrapper.run_args[1].shape == (2, 8, 0)
    assert meta.state.kv_indices[:2].tolist() == [
        3 * BLOCK_SIZE + 7,
        3 * BLOCK_SIZE + 13,
    ]


@pytest.mark.parametrize("num_decode", [0, 1])
def test_shardq_plans_rank_local_rows_and_preserves_decode(monkeypatch, num_decode):
    """Rank-local host bounds and device row IDs refer to the same original queries."""
    builder = object.__new__(FlashInferMLASparseSM90Builder)
    decode_state = FakeState(TOPK)
    builder.state = decode_state
    builder.prefill_state = None
    builder._adaptive_verification = False
    plan_calls = []
    builder.shardq_state = SimpleNamespace(plan=lambda *args: plan_calls.append(args))
    meta_cls = sm90_mod.FlashInferMLASparseSM90Metadata
    meta = object.__new__(meta_cls)
    local = object.__new__(meta_cls)
    rows = torch.tensor([0, 2, 5], dtype=torch.int64)
    meta.shardq = SimpleNamespace(
        num_decode_tokens=num_decode,
        local_token_ids=rows,
        local_token_ids_cpu=rows.numpy(),
        attn_metadata=local,
    )
    meta.prefill = None
    meta.num_decode_tokens = num_decode
    meta.req_id_per_token = torch.tensor(
        ([0] if num_decode else []) + [num_decode] * 3 + [num_decode + 1] * 3
    )
    monkeypatch.setattr(
        sm90_mod.FlashInferMLASparseMetadataBuilder, "build", lambda *_: meta
    )
    cam = SimpleNamespace(
        num_reqs=2 + num_decode,
        query_start_loc_cpu=torch.tensor([0, 1, 4, 7] if num_decode else [0, 3, 6]),
        seq_lens_cpu_upper_bound=torch.tensor(([1] if num_decode else []) + [10, 20]),
    )
    result = builder.build(0, cam)
    ((n, lens, original, reqs, positions),) = plan_calls
    assert result.shardq is not None
    assert result.shardq.attn_metadata is local
    assert local.state is builder.shardq_state
    assert n == 3 and lens.tolist() == [8, 10, 20]
    assert original is cam and reqs is meta.req_id_per_token
    assert torch.equal(positions, rows + num_decode)
    assert len(decode_state.plan_calls) == num_decode
    if num_decode:
        assert decode_state.plan_calls[0][1].tolist() == [1]


@pytest.mark.skipif(
    not _sm90_flashinfer_available(), reason="Requires SM90 FlashInfer MLA"
)
@pytest.mark.parametrize(
    "kv_dtype,kv_scale", [(torch.bfloat16, 1.0), (torch.float8_e4m3fn, 0.5)]
)
def test_shardq_clamps_with_original_noncontiguous_query_rows(kv_dtype, kv_scale):
    """A strided subset across requests must match an exact FA3 plan."""
    torch.manual_seed(124)
    ctx, valid, cam, req_id, slots = _clamp_batch(
        12, 8, 16, 2160, SM90_TOPK, SM90_KPOOL, SM90_WIDTH
    )
    picked = torch.tensor([3, 7, 8, 16, 39, 62, 79, 92])
    rows = len(picked)
    actual = _real_state(rows, kv_dtype)
    exact = _real_state(rows)
    bounds = torch.clamp(ctx[picked] + 10, max=actual.max_valid)
    device_rows = picked.cuda()
    actual.plan(rows, bounds, cam, req_id, device_rows)
    exact.plan(rows, valid[picked], None, None)
    q = torch.randn(rows, SM90_HEADS, HEAD, dtype=torch.bfloat16, device="cuda")
    kv = torch.randn(1 << 16, 1, HEAD, dtype=torch.bfloat16, device="cuda")
    kv = kv.to(kv_dtype)
    local_slots = slots[device_rows]
    actual.pack_indices(local_slots)
    exact.pack_indices(local_slots)
    scale_args = (
        {"ckv_scale": kv_scale, "kpe_scale": 1.0}
        if kv_dtype == torch.float8_e4m3fn
        else {}
    )
    out = actual.wrapper.run(q, q[..., :0], kv, kv[..., :0], **scale_args)
    reference_kv = kv.to(torch.bfloat16) * kv_scale
    ref = exact.wrapper.run(q, q[..., :0], reference_kv, reference_kv[..., :0])
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


def test_h20_shared_builder_skips_draft_layers():
    """A mixed target and MTP group keeps only its target names eligible."""
    target = "language_model.model.layers.3.self_attn.attn"
    draft = "model.layers.45.self_attn.attn"
    group = [target, draft, "no_layer_number"]
    assert sm90_mod._h20_target_layers(group, 45) == {target}
    assert not sm90_mod._h20_target_layers([draft], 45)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_h20_topk_graph_reuses_slack_without_reading_it():
    """An adaptive graph must clamp slots again when its device batch changes."""
    rows, width = 24, 2176
    lengths = torch.empty(rows, device="cuda", dtype=torch.int32)
    table = torch.empty((rows, width), device="cuda", dtype=torch.int32)
    slots = (
        torch.arange(width, device="cuda", dtype=torch.int32)
        .expand(rows, width)
        .clone()
    )
    slots[:, 0] = 91
    slots[:, 1] = -1
    ptr = torch.arange(rows + 1, device="cuda", dtype=torch.int32) * 2051
    seq = torch.tensor(
        [24, 2048, 2049, 2050, 2051, 8192], device="cuda", dtype=torch.int32
    )
    req = torch.arange(6, dtype=torch.int32, device="cuda").repeat_interleave(4)
    ends = torch.arange(7, dtype=torch.int32, device="cuda") * 4

    def prepare():
        sm90_mod._prepare_h20_topk[(rows, 9)](
            slots, ptr, req, seq, ends, table, lengths, width, width, 6
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prepare()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            prepare()
        for step in (0, 3):
            seq.add_(step)
            graph.replay()
            ctx = (
                seq[req.long()]
                - ends[req.long() + 1]
                + torch.arange(rows, device="cuda")
                + 1
            )
            valid = torch.where(ctx <= 2048, ctx, 2048 + ctx % 4)
            torch.testing.assert_close(lengths, valid.to(torch.int32))
            filled = torch.where(slots < 0, slots[:, :1], slots)
            expected = torch.where(
                torch.arange(width, device="cuda") < valid[:, None], filled, -1
            )
            torch.testing.assert_close(table, expected)
    torch.cuda.current_stream().wait_stream(stream)
