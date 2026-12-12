# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-runnable regression tests for:
- DFlash/DSpark 1M context bounds (no clamping onto the last live block) and
  Scheduler._drafts_unused at max_model_len.
- DFlash FULL CUDA graph padded _num_rejected zeroing.
- BlockTables overwrite-shrink and gather tail zeroing.
- DSpark draft SWA replay_start propagation (eager and FULL CUDA graph).
"""

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.v1.attention.backends.mla.sparse_swa import (
    ComputeDSparkNoncausalSWAIndicesKernel,
    DeepseekSparseSWAMetadata,
    DeepseekSparseSWAMetadataBuilder,
)
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    DFlashSpeculator,
    _DraftReplayAttnMetadata,
    _prepare_dflash_inputs_kernel,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator


def test_scheduler_drafts_unused_at_max_model_len():
    """_drafts_unused must stop proposing drafts once max_model_len is reached."""
    sched = SimpleNamespace(
        max_model_len=1_048_576,
        num_sampled_tokens_per_step=1,
    )
    sched._min_in_flight_output_tokens = Scheduler._min_in_flight_output_tokens.__get__(
        sched, SimpleNamespace
    )

    def make_req(
        prompt_len: int,
        output_len: int,
        max_tokens: int = 1024,
        placeholders: int = 0,
        placeholder_steps: int = 0,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            num_prompt_tokens=prompt_len,
            num_output_tokens=output_len,
            num_tokens=prompt_len + output_len,
            max_tokens=max_tokens,
            num_output_placeholders=placeholders,
            num_output_placeholder_steps=placeholder_steps,
        )

    # Non-final prefill chunk still skips drafts.
    prefill_req = make_req(prompt_len=1_048_570, output_len=0)
    assert Scheduler._drafts_unused(sched, prefill_req, 0, 8192)

    # Active decode near 1M: 1_048_570 + 4 + 1 = 1_048_575 < 1_048_576 -> usable.
    req_near = make_req(prompt_len=1_048_570, output_len=4)
    assert not Scheduler._drafts_unused(sched, req_near, 1_048_573, 1)

    # Sync decode hitting exact 1M: 1_048_570 + 5 + 1 = 1_048_576 -> unused.
    req_exact = make_req(prompt_len=1_048_570, output_len=5)
    assert Scheduler._drafts_unused(sched, req_exact, 1_048_574, 1)

    # Async scheduling: 4 verified + 1 in-flight + 1 this step = 6 -> hits 1M.
    req_async_hit = make_req(
        prompt_len=1_048_570, output_len=4, placeholders=6, placeholder_steps=1
    )
    assert Scheduler._drafts_unused(sched, req_async_hit, 1_048_573, 6)

    # Async scheduling one token short: worst case (all rejected) reaches 1M - 1.
    req_async_short = make_req(
        prompt_len=1_048_570, output_len=3, placeholders=6, placeholder_steps=1
    )
    assert not Scheduler._drafts_unused(sched, req_async_short, 1_048_572, 6)


def test_prepare_dflash_inputs_kernel_bounds_without_clamping():
    """_prepare_dflash_inputs_kernel must gate OOB blocks instead of clamping."""
    fn = getattr(_prepare_dflash_inputs_kernel, "fn", _prepare_dflash_inputs_kernel)
    src = inspect.getsource(fn)
    assert "tl.minimum(ctx_block_num, block_table_stride - 1)" not in src
    assert "tl.minimum(q_block_num, block_table_stride - 1)" not in src
    assert "ctx_block_num < block_table_stride" in src
    assert "q_block_num < block_table_stride" in src
    assert "ctx_pos < max_model_len" in src
    assert "query_pos < max_model_len" in src
    assert "ctx_block_id > 0" in src
    assert "q_block_id > 0" in src
    assert "req_idx.to(tl.int64) * block_table_stride" in src
    assert "tl.maximum(tl.minimum(query_pos, max_model_len - 1), 0)" in src


def test_dflash_prepare_graph_replay_zeroes_padded_num_rejected():
    """FULL CUDA graph replay must clear stale _num_rejected in padded rows."""
    num_graph_reqs = 4
    num_context = 12
    spec = SimpleNamespace(
        _num_graph_context_tokens=lambda n: num_context,
        _store_hidden_states=MagicMock(),
        _precompute_context_kv=MagicMock(),
        _num_rejected=torch.tensor([9, 8, 7, 6], dtype=torch.int32),
        _context_slot_mappings=torch.zeros((1, num_context), dtype=torch.int64),
    )
    input_batch = SimpleNamespace(num_reqs=2, num_tokens=5)
    num_rejected = torch.tensor([1, 2], dtype=torch.int32)
    hidden = torch.zeros((5, 4))

    DFlashSpeculator._prepare_graph_replay(
        spec,
        input_batch,
        num_graph_reqs,
        hidden,
        None,
        num_rejected,
        dummy_run=False,
    )

    assert spec._num_rejected.tolist() == [1, 2, 0, 0]
    assert (spec._context_slot_mappings[:, 5:num_context] == PAD_SLOT_ID).all()

    # Full graph batch (no padding) copies all 4 entries verbatim.
    spec._num_rejected.fill_(99)
    full_batch = SimpleNamespace(num_reqs=4, num_tokens=12)
    DFlashSpeculator._prepare_graph_replay(
        spec,
        full_batch,
        num_graph_reqs,
        torch.zeros((12, 4)),
        None,
        torch.tensor([3, 1, 0, 2], dtype=torch.int32),
        dummy_run=False,
    )
    assert spec._num_rejected.tolist() == [3, 1, 0, 2]


def test_block_tables_overwrite_shrink_and_gather_high_water_cpu(monkeypatch):
    """Verify BlockTables tail clearing on overwrite=True shrink and gather."""
    max_num_reqs = 4
    max_num_blocks = [16, 16]

    class _FakeStagedTable:
        def __init__(self, shape):
            self.gpu = torch.zeros(shape, dtype=torch.int32)
            self.staged: list[tuple[int, int, list[int]]] = []

        def stage_write(self, index: int, start: int, x) -> None:
            vals = list(x)
            if not vals:
                return
            self.staged.append((index, start, vals))
            self.gpu[index, start : start + len(vals)] = torch.tensor(
                vals, dtype=torch.int32
            )

    tables = object.__new__(BlockTables)
    tables.block_sizes = [16, 32]
    tables.max_num_reqs = max_num_reqs
    tables.max_num_batched_tokens = 64
    tables.device = torch.device("cpu")
    tables.num_kv_cache_groups = 2
    tables.has_sliding_window_groups = False
    tables.redirect_writes_to_null_block = False
    tables.block_tables = [_FakeStagedTable((max_num_reqs, m)) for m in max_num_blocks]
    tables.input_block_tables = [torch.zeros_like(b.gpu) for b in tables.block_tables]
    tables._input_row_num_blocks = torch.zeros(
        (2, max_num_reqs), dtype=torch.int32, device="cpu"
    )
    tables._zero_pad_np = np.zeros(max(max_num_blocks), dtype=np.int32)
    tables._zero_pad_np.flags.writeable = False
    tables._num_dirty_rows = 0
    num_blocks_t = torch.zeros((2, max_num_reqs), dtype=torch.int32)
    tables.num_blocks = SimpleNamespace(np=num_blocks_t.numpy(), gpu=num_blocks_t)
    tables.block_table_ptrs = torch.zeros(2, dtype=torch.uint64)
    tables.input_block_table_ptrs = torch.zeros(2, dtype=torch.uint64)
    tables.block_table_strides = torch.tensor(max_num_blocks, dtype=torch.int64)
    tables.sliding_window_reach = torch.zeros(2, dtype=torch.int32)
    tables.block_sizes_tensor = torch.tensor(tables.block_sizes, dtype=torch.int32)

    # 1. Populate req 0 with 10 blocks, then shrink to 3 with overwrite=True.
    tables.append_block_ids(
        0, (list(range(1, 11)), list(range(101, 111))), overwrite=True
    )
    assert len(tables.block_tables[0].staged) == 1
    tables.block_tables[0].staged.clear()
    tables.block_tables[1].staged.clear()

    tables.append_block_ids(0, ([50, 51, 52], [60, 61]), overwrite=True)
    # Second write zeroes [3, 10) for group 0 and [2, 10) for group 1.
    assert tables.block_tables[0].staged == [
        (0, 0, [50, 51, 52]),
        (0, 3, [0] * 7),
    ]
    assert tables.block_tables[1].staged == [
        (0, 0, [60, 61]),
        (0, 2, [0] * 8),
    ]
    assert tables.block_tables[0].gpu[0, :3].tolist() == [50, 51, 52]
    assert tables.block_tables[0].gpu[0, 3:].count_nonzero().item() == 0
    assert tables.block_tables[1].gpu[0, :2].tolist() == [60, 61]
    assert tables.block_tables[1].gpu[0, 2:].count_nonzero().item() == 0

    # Growing overwrite stages only a single write (no zero tail needed).
    tables.block_tables[0].staged.clear()
    tables.block_tables[1].staged.clear()
    tables.append_block_ids(0, ([70, 71, 72, 73], [80, 81]), overwrite=True)
    assert len(tables.block_tables[0].staged) == 1
    assert len(tables.block_tables[1].staged) == 1

    # 2. Verify gather_block_tables passes TRACK_PREV_NUM_BLOCKS & high-water buf.
    calls: list[dict] = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                calls.append({"grid": grid, "args": args, "kwargs": kwargs})

            return _launch

    monkeypatch.setattr(
        "vllm.v1.worker.gpu.block_table._gather_block_tables_kernel", _FakeKernel()
    )

    idx = torch.tensor([0], dtype=torch.int32)
    tables.gather_block_tables(idx, num_reqs_padded=2)
    assert calls[-1]["kwargs"]["TRACK_PREV_NUM_BLOCKS"] is True
    assert calls[-1]["args"][6] is tables._input_row_num_blocks

    ext = tuple(torch.zeros((2, m), dtype=torch.int32) for m in max_num_blocks)
    tables.gather_block_tables(
        idx, num_reqs_padded=2, out=ext, out_ptrs=torch.zeros(2, dtype=torch.uint64)
    )
    assert calls[-1]["kwargs"]["TRACK_PREV_NUM_BLOCKS"] is False

    # 3. Verify get_dummy_block_tables marks [:num_reqs] full-width and zeroes tail.
    tables.input_block_tables[0][:3].fill_(42)
    tables._input_row_num_blocks[:, :3] = 7
    tables._num_dirty_rows = 3
    dummy = tables.get_dummy_block_tables(num_reqs=2)
    assert (dummy[0] == 0).all()
    assert (tables.input_block_tables[0][2] == 0).all()
    assert tables._input_row_num_blocks[:, :2].tolist() == [[16, 16], [16, 16]]
    assert tables._input_row_num_blocks[:, 2].tolist() == [0, 0]

    tables.get_dummy_block_tables(num_reqs=0)
    assert tables._input_row_num_blocks.count_nonzero().item() == 0


def test_model_state_get_draft_replay_start():
    """ModelState default returns None; DeepseekV41ModelState gathers replay_start."""
    assert (
        ModelState.get_draft_replay_start(
            SimpleNamespace(), SimpleNamespace(), num_reqs=2
        )
        is None
    )

    state = object.__new__(DeepseekV41ModelState)
    state._replay_start_np = np.array([0, 1_046_400, 0, 512], dtype=np.int32)
    state._replay_start = torch.full((4,), -1, dtype=torch.int32)
    state._draft_replay_start = torch.full((4,), -2, dtype=torch.int32)

    class _CpuStaging:
        def copy_to_gpu(self, values: np.ndarray, out: torch.Tensor) -> torch.Tensor:
            out.copy_(torch.from_numpy(values))
            return out

    state._draft_replay_start_staging = _CpuStaging()
    batch = SimpleNamespace(idx_mapping_np=np.array([1, 3, 0], dtype=np.intp))

    # Replay disabled / uninitialized -> None.
    state._replay = None
    assert state.get_draft_replay_start(batch, num_reqs=3) is None
    state._replay = (0, torch.empty(0, dtype=torch.int32))
    assert state.get_draft_replay_start(batch, num_reqs=3) is None

    # Replay enabled -> gathers per-request replay_start into dedicated buffer.
    state._replay = (2048, torch.tensor([0], dtype=torch.int32))
    res = state.get_draft_replay_start(batch, num_reqs=3, dummy_run=False)
    assert res is not None
    assert res.tolist() == [1_046_400, 512, 0]
    assert res.data_ptr() == state._draft_replay_start.data_ptr()
    # Target replay_start buffer must remain untouched.
    assert (state._replay_start == -1).all()

    # Dummy run zeroes [:num_reqs].
    dummy_res = state.get_draft_replay_start(batch, num_reqs=2, dummy_run=True)
    assert dummy_res is not None
    assert dummy_res.tolist() == [0, 0]

    # num_reqs == 0 returns empty slice.
    empty_res = state.get_draft_replay_start(batch, num_reqs=0, dummy_run=False)
    assert empty_res is not None
    assert empty_res.numel() == 0


def test_draft_model_speculator_threads_model_specific_attn_metadata(monkeypatch):
    """_build_uniform_attn_metadata forwards model_specific_attn_metadata."""
    captured: dict = {}

    def fake_build_attn_metadata(**kwargs):
        captured.update(kwargs)
        return {"layer": "meta"}

    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.speculator.build_attn_metadata",
        fake_build_attn_metadata,
    )
    spec = SimpleNamespace(
        arange_np=np.arange(8, dtype=np.int32),
        max_model_len=1024,
        draft_max_seq_len=1024,
        dcp_size=1,
        attn_groups=[],
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
        block_tables=SimpleNamespace(
            input_block_tables=[torch.zeros((4, 8), dtype=torch.int32)],
            slot_mappings=torch.zeros((1, 16), dtype=torch.int64),
        ),
        input_buffers=SimpleNamespace(
            query_start_loc=torch.tensor([0, 2, 4, 4, 4], dtype=torch.int32),
            seq_lens=torch.tensor([10, 20, 0, 0], dtype=torch.int32),
            positions=torch.zeros(16, dtype=torch.int64),
        ),
        draft_is_prefilling=torch.zeros(4, dtype=torch.bool),
    )
    spec._build_attn_metadata = DraftModelSpeculator._build_attn_metadata.__get__(
        spec, SimpleNamespace
    )
    replay_meta = _DraftReplayAttnMetadata(
        torch.tensor([1024, 0, 0, 0], dtype=torch.int32)
    )
    batch_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=4, num_reqs=2
    )
    out = DraftModelSpeculator._build_uniform_attn_metadata(
        spec,
        batch_desc=batch_desc,
        num_reqs=2,
        num_query_per_req=2,
        seq_lens_cpu_upper_bound=torch.tensor([8, 18], dtype=torch.int32),
        step=2,
        causal=False,
        model_specific_attn_metadata=replay_meta,
    )
    assert out == {"layer": "meta"}
    assert captured["model_specific_attn_metadata"] is replay_meta


@pytest.mark.parametrize("full_cg", [False, True])
def test_dflash_propose_propagates_replay_start(monkeypatch, full_cg):
    """DFlashSpeculator.propose propagates replay_start in eager & FULL CG."""
    swa_builder = object.__new__(DeepseekSparseSWAMetadataBuilder)
    swa_builder.draft_replay_start = torch.full((6,), 999, dtype=torch.int32)
    other_builder = SimpleNamespace()

    # Check _DraftReplayAttnMetadata filtering directly.
    meta_helper = _DraftReplayAttnMetadata(
        torch.tensor([1_046_400, 0, 0, 0], dtype=torch.int32)
    )
    extra = meta_helper.get_extra_attn_kwargs(swa_builder, 4)
    assert extra["replay_start"].tolist() == [1_046_400, 0, 0, 0]
    assert meta_helper.get_extra_attn_kwargs(other_builder, 4) == {}

    replay_values = torch.tensor([1_046_400, 256], dtype=torch.int32)
    replay_holder = {"val": replay_values}
    cg_mode = CUDAGraphMode.FULL if full_cg else CUDAGraphMode.NONE
    batch_desc = BatchExecutionDescriptor(
        cg_mode=cg_mode, num_tokens=16, num_reqs=4 if full_cg else 2
    )

    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.dflash.speculator.prepare_dflash_inputs",
        MagicMock(),
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.dflash.speculator.dispatch_cg_and_sync_dp",
        lambda *args, **kwargs: (batch_desc, None),
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.dflash.speculator.build_slot_mappings_by_layer",
        lambda *args, **kwargs: {},
    )

    call_order: list[str] = []
    build_uniform_kwargs: dict = {}

    def fake_build_uniform(**kwargs):
        build_uniform_kwargs.update(kwargs)
        return {}

    def fake_run_fullgraph(desc):
        call_order.append(
            f"run_fullgraph:{swa_builder.draft_replay_start[:4].tolist()}"
        )

    swa_group = SimpleNamespace(
        kernel_block_stride=0,
        metadata_builders=[swa_builder],
        get_metadata_builder=lambda: swa_builder,
    )
    other_group = SimpleNamespace(
        kernel_block_stride=0,
        metadata_builders=[other_builder],
        get_metadata_builder=lambda: other_builder,
    )

    spec = SimpleNamespace(
        vllm_config=SimpleNamespace(parallel_config=None),
        context_kv_only=False,
        pcp_manager=None,
        draft_kv_cache_group_id=0,
        draft_kv_cache_group_ids=[0],
        attn_groups=[[swa_group, other_group]],
        block_tables=SimpleNamespace(
            slot_mappings=torch.zeros((1, 16), dtype=torch.int64),
            input_block_tables=[torch.zeros((4, 8), dtype=torch.int32)],
            block_sizes=[32],
            cp_rank=0,
            cp_interleave=1,
        ),
        input_buffers=SimpleNamespace(),
        context_positions=torch.zeros(16, dtype=torch.int64),
        _context_slot_mappings=torch.zeros((1, 16), dtype=torch.int64),
        sample_indices=torch.zeros(8, dtype=torch.int64),
        sample_pos=torch.zeros(8, dtype=torch.int64),
        sample_idx_mapping=torch.full((8,), -1, dtype=torch.int64),
        temperature=torch.zeros(4),
        seeds=torch.zeros(4, dtype=torch.int64),
        dcp_size=1,
        parallel_drafting_token_id=123,
        num_query_per_req=4,
        num_speculative_steps=4,
        max_num_reqs=4,
        max_num_tokens=16,
        max_model_len=1_048_576,
        sample_from_anchor=False,
        dp_size=1,
        dp_rank=0,
        supports_decode_metadata_update=True,
        _group_causal={0: False},
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
        draft_tokens=torch.zeros((4, 4), dtype=torch.int32),
        _replay_start=torch.full((4,), 777, dtype=torch.int32),
        model_state=SimpleNamespace(
            get_draft_replay_start=lambda ib, n, dummy_run=False: replay_holder["val"]
        ),
        _prepare_graph_replay=MagicMock(),
        _store_hidden_states=MagicMock(),
        prepare_context_anchor=MagicMock(),
        _precompute_context_kv=MagicMock(),
        _build_uniform_attn_metadata=fake_build_uniform,
        _map_kernel_block_tables=MagicMock(),
        _prepare_eplb_forward=MagicMock(),
        _generate_draft=MagicMock(),
        query_cudagraph_manager=SimpleNamespace(run_fullgraph=fake_run_fullgraph),
    )

    input_batch = SimpleNamespace(
        num_reqs=2,
        num_tokens=6,
        query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([1_048_448, 512], dtype=torch.int32),
    )
    orig_ptr = swa_builder.draft_replay_start.data_ptr()

    DFlashSpeculator.propose(
        spec,
        input_batch,
        {},
        {},
        torch.zeros((6, 4)),
        None,
        torch.tensor([1, 1], dtype=torch.int32),
        torch.tensor([0, 0], dtype=torch.int32),
        torch.zeros(4, dtype=torch.int64),
        torch.zeros(4, dtype=torch.int64),
        torch.zeros(4),
        torch.zeros(4, dtype=torch.int64),
    )

    if full_cg:
        assert swa_builder.draft_replay_start.data_ptr() == orig_ptr
        assert swa_builder.draft_replay_start[:4].tolist() == [1_046_400, 256, 0, 0]
        assert call_order == ["run_fullgraph:[1046400, 256, 0, 0]"]

        # Subsequent step with replay_start=None clears graph buffer in place.
        replay_holder["val"] = None
        DFlashSpeculator.propose(
            spec,
            input_batch,
            {},
            {},
            torch.zeros((6, 4)),
            None,
            torch.tensor([1, 1], dtype=torch.int32),
            torch.tensor([0, 0], dtype=torch.int32),
            torch.zeros(4, dtype=torch.int64),
            torch.zeros(4, dtype=torch.int64),
            torch.zeros(4),
            torch.zeros(4, dtype=torch.int64),
        )
        assert swa_builder.draft_replay_start.data_ptr() == orig_ptr
        assert swa_builder.draft_replay_start[:4].tolist() == [0, 0, 0, 0]
    else:
        meta = build_uniform_kwargs["model_specific_attn_metadata"]
        assert isinstance(meta, _DraftReplayAttnMetadata)
        assert meta.get_extra_attn_kwargs(swa_builder, 2)["replay_start"].tolist() == [
            1_046_400,
            256,
        ]


def test_sparse_swa_builder_draft_replay_start_and_noncausal_kernel(monkeypatch):
    """DeepseekSparseSWAMetadataBuilder binds & passes replay_start to DSpark."""
    builder = object.__new__(DeepseekSparseSWAMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.window_size = 2048
    builder.block_size = 32
    builder.decode_threshold = 6
    builder.is_dspark = True
    builder.noncausal_index_width = 2064
    builder._max_tokens = 16
    builder.max_image_tokens = 0
    builder.decode_swa_indices = torch.zeros((16, 1, 2048), dtype=torch.int32)
    builder.decode_swa_indices_noncausal = None
    builder.decode_swa_lens = torch.zeros(16, dtype=torch.int32)
    builder.is_valid_token = torch.zeros(16, dtype=torch.bool)
    builder.token_to_req_indices = torch.zeros(16, dtype=torch.int32)
    builder.no_replay_start = torch.zeros(5, dtype=torch.int32)
    builder.draft_replay_start = torch.zeros(5, dtype=torch.int32)
    builder._layer_types = set()
    builder.build_tile_scheduler = lambda n: {
        "swaonly": None,
        "c4a": None,
        "c128a": None,
        "c1a": None,
        "c2a": None,
    }
    builder._build_deepseek_v4_metadata = lambda *args: {}

    # 1. set_draft_replay_start updates in-place and zeroes padded tail.
    ptr = builder.draft_replay_start.data_ptr()
    builder.set_draft_replay_start(
        torch.tensor([1_046_400, 128], dtype=torch.int32), num_reqs=2, num_graph_reqs=4
    )
    assert builder.draft_replay_start.data_ptr() == ptr
    assert builder.draft_replay_start[:4].tolist() == [1_046_400, 128, 0, 0]

    # 2. build_for_cudagraph_capture binds metadata.replay_start to fixed buffer.
    kernel_calls: list[tuple] = []
    monkeypatch.setattr(
        "vllm.v1.attention.backends.mla.sparse_swa._COMPUTE_DSPARK_NONCAUSAL_SWA_INDICES_KERNEL",
        lambda *args, **kwargs: kernel_calls.append((args, kwargs)),
    )
    monkeypatch.setattr(
        "vllm.v1.attention.backends.mla.sparse_swa.compute_token_to_req_indices",
        MagicMock(),
    )

    qsl = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32)
    cam = SimpleNamespace(
        num_reqs=4,
        num_actual_tokens=16,
        max_query_len=4,
        causal=False,
        seq_lens=torch.tensor([1_048_452, 512, 4, 4], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor(
            [1_048_452, 512, 4, 4], dtype=torch.int32
        ),
        query_start_loc=qsl,
        query_start_loc_cpu=qsl,
        block_table_tensor=torch.ones((4, 8), dtype=torch.int32),
        slot_mapping=torch.arange(16, dtype=torch.int64),
        mm_req_doc_ranges=None,
        token_to_req_indices=lambda buf: buf[:16],
    )
    meta = builder.build_for_cudagraph_capture(cam)
    assert isinstance(meta, DeepseekSparseSWAMetadata)
    assert meta.replay_start is not None
    assert meta.replay_start.data_ptr() == ptr
    assert meta.replay_start.tolist() == [1_046_400, 128, 0, 0]
    assert builder.decode_swa_indices_noncausal is not None
    assert (builder.decode_swa_indices_noncausal == -1).all()
    # 11th positional arg (index 10) is replay_start.
    assert len(kernel_calls) == 1
    assert kernel_calls[0][0][10].data_ptr() == ptr

    # 3. update_draft_decode_metadata forwards metadata.replay_start.
    builder.set_draft_replay_start(
        torch.tensor([2048], dtype=torch.int32), num_reqs=1, num_graph_reqs=4
    )
    builder.update_draft_decode_metadata(meta)
    assert len(kernel_calls) == 2
    assert kernel_calls[1][0][10].data_ptr() == ptr
    assert kernel_calls[1][0][10].tolist() == [2048, 0, 0, 0]

    # 4. Warmup inputs cover replay_start and kernel clamps against replay_start.
    kernel = ComputeDSparkNoncausalSWAIndicesKernel()
    key = kernel.dispatch(window_size=2048, num_speculative_tokens=5, block_size=32)
    assert "replay_start" in kernel.warmup_inputs(key)
    kernel_fn = getattr(kernel.kernel, "fn", kernel.kernel)
    kernel_src = inspect.getsource(kernel_fn)
    assert "tl.load(replay_start_ptr + req_idx)" in kernel_src
    assert "tl.maximum(end_pos - start_pos, 0)" in kernel_src
