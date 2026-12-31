# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
from collections.abc import Generator
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import vllm.distributed.aux_output_connector.worker as aux_output_worker
import vllm.v1.worker.gpu.model_runner as model_runner_module
from tests.distributed.aux_output_connector.utils import DictObjectStore
from tests.utils import create_new_process_for_each_test
from tests.v1.core.utils import new_kv_cache_group
from vllm.config import (
    AttentionConfig,
    AuxOutputConfig,
    CacheConfig,
    DeviceConfig,
    KernelConfig,
    LoadConfig,
    LoRAConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.aux_output_connector.object_store import (
    read_aux_tensors,
    verify_aux_rows,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.sampling_params import SamplingParams
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
)
from vllm.v1.worker.gpu.async_utils import StepTimingCollector, async_copy_to_np
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.ec_connector import NO_OP_EC_CONNECTOR
from vllm.v1.worker.gpu.eplb_utils import EPLBController
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_runner import ExecuteModelState, GPUModelRunner
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.spec_decode.standalone_ar import speculator as ar_module
from vllm.v1.worker.gpu.spec_decode.utils import get_drafter_hidden_states


@pytest.mark.parametrize("eligible,expected_bound", [(True, 8), (False, None)])
def test_prompt_tail_keeps_decode_graph_bound(monkeypatch, eligible, expected_bound):
    """A decode-eligible prompt tail must not lose its varlen graph bound."""
    runner = Mock(
        lora_config=None,
        aux_output_connector=None,
        encoder_cache=None,
        pcp_manager=None,
        is_encoder_decoder=False,
    )
    runner.gather_batch_req_state.return_value = (
        SimpleNamespace(num_tokens=8, has_prefill=True, decode_graph_eligible=eligible),
        None,
    )
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"request": 8}
    scheduler_output.total_num_scheduled_tokens = 8
    dispatch = Mock(side_effect=RuntimeError("stop before forward"))
    monkeypatch.setattr(model_runner_module, "dispatch_cg_and_sync_dp", dispatch)

    with pytest.raises(RuntimeError, match="stop before forward"):
        GPUModelRunner.execute_model(runner, scheduler_output)

    assert dispatch.call_args.kwargs["max_query_len"] == expected_bound


class _StopAfterDummyBatch(Exception):
    pass


def _build_dummy_batch(
    monkeypatch, batch_desc, tokens_per_req, max_model_len, max_num_reqs, **kwargs
):
    runner = Mock(
        lora_config=None,
        is_encoder_decoder=False,
        pcp_manager=None,
        max_model_len=max_model_len,
        max_num_reqs=max_num_reqs,
        input_buffers=InputBuffers(
            max_num_reqs=max_num_reqs,
            max_num_tokens=batch_desc.num_tokens,
            device=torch.device("cpu"),
        ),
    )
    runner.gather_batch_req_state = partial(
        GPUModelRunner.gather_batch_req_state, runner
    )
    dummy_batches = []

    def stop(input_batch, *args):
        dummy_batches.append(input_batch)
        raise _StopAfterDummyBatch

    runner.prepare_dummy_attn.side_effect = stop
    monkeypatch.setattr(
        model_runner_module,
        "dispatch_cg_and_sync_dp",
        Mock(return_value=(batch_desc, None)),
    )
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {
        f"_dummy_req_{i}": n for i, n in enumerate(tokens_per_req)
    }
    scheduler_output.total_num_scheduled_tokens = sum(tokens_per_req)

    with pytest.raises(_StopAfterDummyBatch):
        GPUModelRunner.execute_model(runner, scheduler_output, dummy_run=True, **kwargs)

    (batch,) = dummy_batches
    return batch


@pytest.mark.parametrize(
    "padded_tokens,max_model_len,max_num_reqs,expected_num_reqs",
    [
        (1024, 1024, 8, 1),
        (1025, 1024, 8, 2),
        (8190, 1536, 32, 6),
        # max_num_batched_tokens > max_num_seqs * max_model_len, which
        # SchedulerConfig only warns about: stay within the request buffers.
        (16384, 2048, 4, 4),
    ],
)
def test_idle_dp_dummy_batch_respects_max_model_len(
    monkeypatch, padded_tokens, max_model_len, max_num_reqs, expected_num_reqs
):
    """An idle DP rank schedules one dummy request, which the DP sync pads to
    the token count its peers agreed on. Kept as one request past
    max_model_len, its attention reads past its block-table row."""
    # A PIECEWISE descriptor leaves num_reqs to the caller.
    padded_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=padded_tokens, num_reqs=None
    )
    # What GPUWorker.execute_dummy_batch schedules: one request, one token.
    batch = _build_dummy_batch(
        monkeypatch, padded_desc, [1], max_model_len, max_num_reqs
    )
    seq_lens = batch.seq_lens.tolist()
    assert sum(seq_lens) == padded_tokens
    assert max(seq_lens) <= max(max_model_len, -(-padded_tokens // max_num_reqs))
    assert batch.num_reqs == len(seq_lens) == expected_num_reqs


@pytest.mark.parametrize("tokens_per_req", [[2], [3, 4], [4, 4]])
def test_dummy_batch_covers_full_graph_rows(monkeypatch, tokens_per_req):
    """Adaptive verification times a FULL graph with fewer requests than it was
    captured with. The replay still reads every captured row, so a row left out
    of the batch keeps its capture-time length and indexes past the tokens."""
    num_tokens = sum(tokens_per_req)
    graph_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=num_tokens,
        num_reqs=num_tokens,
        max_query_len=4,
    )
    batch = _build_dummy_batch(
        monkeypatch,
        graph_desc,
        tokens_per_req,
        max_model_len=1024,
        max_num_reqs=8,
        num_dummy_reqs=len(tokens_per_req),
    )
    padding = [0] * (num_tokens - len(tokens_per_req))
    assert batch.num_reqs == len(tokens_per_req)
    assert batch.seq_lens.tolist() == tokens_per_req + padding


def test_non_last_pp_rank_uses_global_batch_for_sample_feedback(monkeypatch):
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.is_last_pp_rank = False
    local_batch = object()
    global_batch = SimpleNamespace(idx_mapping=object())
    # Keep handles on the mocks: the runner's attributes are typed as the real
    # PCPManager / PPHandler / ModelState, which have no assert_* methods.
    restore_for_sampling = Mock()
    runner.pcp_manager = SimpleNamespace(
        global_batch=global_batch,
        restore_for_sampling=restore_for_sampling,
    )
    pp_receive = Mock(return_value=False)
    runner.pp_handler = SimpleNamespace(receive=pp_receive)
    postprocess_num_computed_tokens = Mock()
    monkeypatch.setattr(
        runner, "postprocess_num_computed_tokens", postprocess_num_computed_tokens
    )
    postprocess_state = Mock()
    runner.model_state = SimpleNamespace(postprocess_state=postprocess_state)
    runner.kv_connector = SimpleNamespace(
        post_forward=Mock(return_value=None),
        add_kv_checksums=lambda output: output,
    )
    runner.eplb = SimpleNamespace(step=Mock())
    runner.execute_model_state = ExecuteModelState(
        input_batch=local_batch,
        attn_metadata=None,
        slot_mappings_by_layer=None,
        hidden_states=None,
        aux_hidden_states=None,
        dp_sync_state=None,
        finished_req_ids=set(),
        ec_connector_output=None,
        cudagraph_stats=None,
        num_spec_tokens_to_schedule=0,
    )

    runner.sample_tokens(None)

    pp_receive.assert_called_once_with(global_batch, recv_drafts=False)
    postprocess_num_computed_tokens.assert_called_once_with(global_batch)
    postprocess_state.assert_called_once_with(global_batch.idx_mapping, 0)
    restore_for_sampling.assert_not_called()


@pytest.mark.parametrize(
    "enabled,expected_events",
    [
        (True, ["allocate", "bind", "dummy_run"]),
        (False, ["dummy_run"]),
    ],
    ids=["aux-output-enabled", "aux-output-disabled"],
)
def test_profile_run_creates_aux_output_connector_before_forward(
    monkeypatch, enabled, expected_events
):
    events = []
    capturer = object()
    model = torch.nn.Module()
    vllm_config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(enable_return_routed_experts=enabled),
        max_concurrent_batches=1,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
    )

    def allocate(**kwargs):
        assert kwargs == {"max_num_batched_tokens": 8, "vllm_config": vllm_config}
        events.append("allocate")
        return capturer

    def bind(bind_model, bind_capturer):
        assert bind_model is model and bind_capturer is capturer
        events.append("bind")

    def dummy_run(*args, **kwargs):
        events.append("dummy_run")
        return None, None

    monkeypatch.setattr(aux_output_worker, "RoutedExpertsCapturer", allocate)
    monkeypatch.setattr(aux_output_worker, "bind_routed_experts_capturer", bind)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.vllm_config = vllm_config
    runner.model = model
    runner.aux_output_connector = None
    runner.supports_mm_inputs = False
    runner.is_last_pp_rank = False
    runner.max_num_tokens = 8
    runner.encoder_cache = None
    runner.pooling_runner = None
    runner.ec_connector = NO_OP_EC_CONNECTOR
    monkeypatch.setattr(runner, "_dummy_run", dummy_run)

    runner.profile_run()

    assert events == expected_events
    connector = runner.aux_output_connector
    if enabled:
        assert connector is not None and connector._capturer is capturer
    else:
        assert connector is None


@pytest.mark.parametrize(
    "max_num_tokens,max_num_reqs,max_model_len,spec,expected",
    [
        # max_num_batched_tokens > max_num_reqs * max_model_len, as after
        # auto-fit (first case) or when set explicitly (second case).
        (2048, 1, 32, None, [32]),
        (8192, 2, 2048, None, [2048, 2048]),
        # No cap applies, so the split is unchanged.
        (2048, 4, 2048, None, [512] * 4),
        (10, 4, 2048, None, [2, 2, 3, 3]),
        # Draft model (num_query_per_req, draft_slots): each request also
        # reserves a draft slot, leaving one token per request.
        (256, 256, 256, (1, 1), [1] * 128),
        (256, 200, 256, (1, 1), [1] * 128),
        # DFlash-style query rows with no draft slots.
        (512, 512, 512, (4, 0), [4] * 128),
    ],
)
def test_dummy_run_requests_fit_in_budget(
    max_num_tokens, max_num_reqs, max_model_len, spec, expected
):
    """Dummy requests must fit in max_model_len (the block table row) and,
    with their draft slots, in max_num_batched_tokens."""
    scheduled = []
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.max_num_tokens = max_num_tokens
    runner.max_num_reqs = max_num_reqs
    runner.max_model_len = max_model_len
    runner.num_speculative_steps = 0
    runner.speculator = None
    if spec is not None:
        num_query_per_req, draft_slots = spec
        runner.speculator = SimpleNamespace(num_query_per_req=num_query_per_req)
        runner.speculative_config = SimpleNamespace(
            max_num_new_slots_for_drafting=draft_slots
        )
    runner.lora_config = None
    runner.is_first_pp_rank = True
    runner.is_last_pp_rank = False
    runner.kv_connector = Mock()
    runner.eplb = Mock()
    runner.execute_model = lambda scheduler_output, **kwargs: scheduled.append(
        list(scheduler_output.num_scheduled_tokens.values())
    )

    runner._dummy_run(max_num_tokens)

    assert scheduled == [expected]


def test_dummy_run_profile_without_block_tables():
    """Profiling dummy runs execute before initialize_kv_cache() creates
    self.block_tables and must not raise AttributeError."""
    forward_modes: list[CUDAGraphMode] = []

    class _DummyModel(torch.nn.Module):
        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            intermediate_tensors=None,
            inputs_embeds=None,
        ) -> torch.Tensor:
            forward_modes.append(get_forward_context().cudagraph_runtime_mode)
            return torch.zeros((input_ids.shape[0], 8), dtype=torch.float32)

    vllm_config = VllmConfig(
        model_config=ModelConfig(model="facebook/opt-125m", dtype="float32"),
        device_config=DeviceConfig(device="cpu"),
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=8,
            max_model_len=32,
            is_encoder_decoder=False,
        ),
    )
    dev = torch.device("cpu")
    model = _DummyModel()
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.vllm_config = vllm_config
    runner.model_config = vllm_config.model_config
    runner.parallel_config = vllm_config.parallel_config
    runner.cache_config = vllm_config.cache_config
    runner.scheduler_config = vllm_config.scheduler_config
    runner.lora_config = None
    runner.speculative_config = None
    runner.device = dev
    runner.max_num_tokens = 8
    runner.max_num_reqs = 4
    runner.max_model_len = 32
    runner.decode_query_len = 1
    runner.num_speculative_steps = 0
    runner.is_encoder_decoder = False
    runner.is_first_pp_rank = True
    runner.is_last_pp_rank = True
    runner.dcp_size = 1
    runner.uses_inputs_embeds = False
    runner.use_aux_hidden_state_outputs = False
    runner.speculator = None
    runner.pcp_manager = None
    runner.pp_handler = None
    runner.cudagraph_manager = None
    runner.ubatch_runner = None
    runner.req_states = None  # type: ignore[assignment]
    runner.kv_connector = NO_OP_KV_CONNECTOR
    runner.input_buffers = InputBuffers(max_num_reqs=4, max_num_tokens=8, device=dev)
    runner.model = model
    runner.model_state = DefaultModelState(vllm_config, model, None, dev)
    runner.eplb = EPLBController(vllm_config.parallel_config, dev)
    runner.step_timing = StepTimingCollector()
    runner.execute_model_state = None
    assert not hasattr(runner, "block_tables")

    hidden_states, sample_hidden_states = runner._dummy_run(
        4, skip_attn=True, is_profile=True
    )

    assert forward_modes == [CUDAGraphMode.NONE]
    assert hidden_states is not None and hidden_states.shape == (4, 8)
    assert sample_hidden_states is not None and sample_hidden_states.shape == (4, 8)


def test_qsa_circular_group_uses_custom_slot_mapping(monkeypatch):
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.max_model_len = 262144
    runner.is_encoder_decoder = False
    runner.dcp_size = 1
    runner.dcp_rank = 0
    runner.cp_interleave = 1
    runner.cache_config = SimpleNamespace(enable_prefix_caching=True)
    parallel_config = SimpleNamespace(
        decode_context_parallel_size=1,
        max_dcp_size=1,
        cp_kv_cache_interleave_size=1,
    )
    runner.parallel_config = parallel_config
    runner.vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )
    runner.jit_warmup_registry = JitWarmupRegistry(runner.vllm_config)
    runner.model_state = SimpleNamespace(
        get_additional_cg_support=lambda: (),
        num_new_sampled_tokens_per_step=1,
    )
    runner.speculator = None
    runner.batch_sharder = None
    runner.req_states = []
    runner.input_buffers = SimpleNamespace(query_start_loc=None)
    runner.vocab_size = 1
    runner.max_num_reqs = 1
    runner.max_num_tokens = 2
    runner.device = torch.device("cuda")

    raw_layer = CircularBufferManager.layer_config(
        AttentionSpec(block_size=8, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    )
    compressed_spec = AttentionSpec(
        block_size=262144,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["raw"], raw_layer),
            new_kv_cache_group(["compressed"], compressed_spec),
        ],
    )

    class FakeAttnCGSupport:
        def narrow(self, *args):
            return self

    attn_cg_support = FakeAttnCGSupport()
    monkeypatch.setattr(
        model_runner_module,
        "init_attn_backend",
        lambda *args, **kwargs: ([], attn_cg_support, [8, 262144]),
    )
    monkeypatch.setattr(
        model_runner_module,
        "maybe_create_adaptive_verification_manager",
        lambda **kwargs: None,
    )

    captured = {}

    class BlockTablesCaptured(Exception):
        pass

    def capture_block_tables(**kwargs):
        captured.update(kwargs)
        raise BlockTablesCaptured

    monkeypatch.setattr(model_runner_module, "BlockTables", capture_block_tables)

    with pytest.raises(BlockTablesCaptured):
        runner.initialize_kv_cache(kv_cache_config)

    assert captured["max_num_blocks_per_group"] == [1, 1]
    assert captured["slot_mapping_enabled"] == [False, True]


@pytest.mark.parametrize(
    ("enable_prefix_caching", "num_speculative_blocks", "expected"),
    [
        pytest.param(True, 0, 65_536, id="prefix-cache"),
        pytest.param(False, 7, 8, id="no-prefix-cache-with-speculation"),
    ],
)
def test_initialize_kv_cache_does_not_dcp_shard_mamba_block_table(
    monkeypatch,
    enable_prefix_caching: bool,
    num_speculative_blocks: int,
    expected: int,
):
    """Mamba/GDN block-table rows index global positions, unlike DCP KV."""
    max_model_len = 1_048_576
    attention_block_size = 1_536
    mamba_block_size = 16
    dcp_size = 8
    full_attention_spec = AttentionSpec(
        block_size=attention_block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.bfloat16,
    )
    mamba_spec = MambaSpec(
        shapes=((1,),),
        dtypes=(torch.bfloat16,),
        block_size=mamba_block_size,
    )
    mamba_config = MambaManager.config(
        enable_prefix_caching=enable_prefix_caching,
        num_speculative_blocks=num_speculative_blocks,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["attention"], full_attention_spec),
            new_kv_cache_group(["kda"], mamba_spec, mamba_config),
        ],
    )
    parallel_config = SimpleNamespace(
        decode_context_parallel_size=dcp_size,
        max_dcp_size=dcp_size,
        cp_kv_cache_interleave_size=1,
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        cache_config=SimpleNamespace(enable_prefix_caching=enable_prefix_caching),
    )
    runner = SimpleNamespace(
        max_model_len=max_model_len,
        is_encoder_decoder=False,
        vllm_config=vllm_config,
        parallel_config=parallel_config,
    )

    class _CapturedWidths(Exception):
        pass

    captured: list[int] = []

    def capture_width(max_num_blocks: int, *_args, **_kwargs) -> int:
        captured.append(max_num_blocks)
        if len(captured) == 2:
            raise _CapturedWidths
        return max_num_blocks

    monkeypatch.setattr(
        "vllm.v1.kv_cache_interface.get_block_table_width", capture_width
    )

    with pytest.raises(_CapturedWidths):
        GPUModelRunner.initialize_kv_cache(runner, kv_cache_config)

    # Attention KV is local to one of eight DCP ranks; KDA state is replicated
    # and therefore needs one table entry for every global 16-token page.
    assert captured == [86, expected]


def test_append_block_ids_rejects_write_past_row_capacity():
    """Reject an oversized staged write before it can corrupt the next row."""

    class _BlockTable:
        gpu = torch.empty((2, 4), dtype=torch.int32)

        def stage_write(self, *_args):
            pytest.fail("an oversized write must not be staged")

    block_tables = BlockTables.__new__(BlockTables)
    block_tables.num_kv_cache_groups = 1
    # append_block_ids only touches .gpu and .stage_write on each table.
    block_tables.block_tables = [_BlockTable()]  # type: ignore[list-item]  # duck-typed stub
    block_tables.num_blocks = SimpleNamespace(
        np=torch.tensor([[0, 3]], dtype=torch.int32)
    )

    with pytest.raises(
        RuntimeError,
        match=r"request 1, group 0 exceeds row capacity \(5 > 4\)",
    ):
        block_tables.append_block_ids(
            req_index=1,
            new_block_ids=([4, 5],),
            overwrite=False,
        )

    assert block_tables.num_blocks.np[0, 1] == 3


@contextlib.contextmanager
def _no_dummy_loras(
    lora_config: LoRAConfig | None, remove_lora: bool = True
) -> Generator[None]:
    """No-op stand-in for LoRAModelRunnerMixin.maybe_setup_dummy_loras."""
    yield


def _make_capture_runner(
    monkeypatch: pytest.MonkeyPatch, captured: bool
) -> GPUModelRunner:
    """Minimal V2 runner for capture_model: fakes everything except the
    cudagraph_manager's needs_capture decision."""
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.model_state = SimpleNamespace(
        supports_mm_inputs=False, capture_inner_cudagraphs=Mock()
    )
    runner.cudagraph_manager = SimpleNamespace(
        needs_capture=lambda: captured,
        capture=lambda *args, **kwargs: None,
        capture_stream=object(),
    )
    runner.lora_config = None
    monkeypatch.setattr(runner, "maybe_setup_dummy_loras", _no_dummy_loras)
    runner.speculator = None
    runner.adaptive_verification = None
    runner.model = None
    runner.input_buffers = object()
    runner.pcp_manager = None
    runner.intermediate_tensors = None
    runner.pp_handler = None
    runner.block_tables = object()
    runner.attn_groups = object()
    runner.kv_cache_config = object()
    runner.use_aux_hidden_state_outputs = False
    runner.kv_connector = model_runner_module.NO_OP_KV_CONNECTOR
    return runner


def test_capture_model_locks_workspace_after_capture(monkeypatch):
    """A workspace resize after capture frees the buffer the captured graphs
    baked in, so capture_model must lock the workspace before returning
    (https://github.com/vllm-project/vllm/issues/55336)."""
    runner = _make_capture_runner(monkeypatch, captured=True)
    monkeypatch.setattr(
        model_runner_module, "freeze_gc_for_cudagraph_capture", contextlib.nullcontext
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda: (1 << 30, 1 << 30)
    )
    lock_calls = []
    monkeypatch.setattr(
        model_runner_module, "lock_workspace", lambda: lock_calls.append("lock")
    )

    runner.capture_model()

    assert lock_calls == ["lock"]
    assert runner.cudagraph_manager is not None
    capture_inner_cudagraphs = runner.model_state.capture_inner_cudagraphs
    assert isinstance(capture_inner_cudagraphs, Mock)
    capture_inner_cudagraphs.assert_called_once_with(
        runner.input_buffers,
        runner.block_tables,
        runner.attn_groups,
        runner.kv_cache_config,
        runner.cudagraph_manager.capture_stream,
    )


def test_capture_model_skips_lock_when_nothing_captured(monkeypatch):
    """With no graphs to capture (e.g. enforce_eager) there is nothing baked
    into the workspace, so the early return must not lock it."""
    runner = _make_capture_runner(monkeypatch, captured=False)
    lock_calls = []
    monkeypatch.setattr(
        model_runner_module, "lock_workspace", lambda: lock_calls.append("lock")
    )

    assert runner.capture_model() == 0
    assert lock_calls == []


def test_capture_model_profile_only_skips_lock(monkeypatch):
    """The memory-profiling capture pass runs before kernel warmup and the
    real capture; locking there would stop the warmup from growing the
    workspace to its scheduler-realistic size."""
    runner = _make_capture_runner(monkeypatch, captured=True)
    monkeypatch.setattr(
        model_runner_module, "freeze_gc_for_cudagraph_capture", contextlib.nullcontext
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda: (1 << 30, 1 << 30)
    )
    lock_calls = []
    monkeypatch.setattr(
        model_runner_module, "lock_workspace", lambda: lock_calls.append("lock")
    )

    runner.capture_model(profile_only=True)

    assert lock_calls == []


@pytest.mark.parametrize("profile_only", [False, True])
def test_capture_model_excludes_adaptive_verification_profiling_cache(
    monkeypatch, profile_only
):
    """Adaptive verification's cost-profiling dummy runs execute inside
    capture_model's free-memory window. The activations they leave in the
    allocator cache must not be counted as CUDA graph memory, which is taken
    from the KV cache. The memory-profiling pass skips them entirely: it runs
    on a throwaway KV cache and the real capture recalibrates."""
    runner = _make_capture_runner(monkeypatch, captured=True)
    monkeypatch.setattr(
        runner.cudagraph_manager, "captured_token_counts", lambda: [1, 2], raising=False
    )
    runner.step_timing = SimpleNamespace(collect=lambda: contextlib.nullcontext([]))
    curves: list[list] = []
    runner.adaptive_verification = SimpleNamespace(
        batches_to_profile=lambda sizes: [{"num_tokens": n} for n in sizes],
        set_initial_cost_curves=curves.append,
    )
    total, cached = 16 << 30, [0]

    def _dummy_run(num_tokens, **kwargs):
        cached[0] = 2 << 30

    monkeypatch.setattr(runner, "_dummy_run", _dummy_run)
    monkeypatch.setattr(
        model_runner_module, "freeze_gc_for_cudagraph_capture", contextlib.nullcontext
    )
    monkeypatch.setattr(
        torch.accelerator, "empty_cache", lambda: cached.__setitem__(0, 0)
    )
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda: (total - cached[0], total)
    )
    monkeypatch.setattr(model_runner_module, "lock_workspace", lambda: None)

    assert runner.capture_model(profile_only=profile_only) == 0
    assert curves == ([] if profile_only else [[]])


@pytest.mark.parametrize("target_buffer", ["absent", "none", "tensor"])
def test_get_drafter_hidden_states_tolerates_missing_target_buffer(target_buffer):
    """Targets allocate the MTP hidden buffer only for hidden-state drafters."""
    hidden_states = torch.zeros(4, 8)
    buffer = torch.arange(16 * 8, dtype=torch.float32).view(16, 8)
    if target_buffer == "absent":
        model = SimpleNamespace()
    else:
        returned = buffer if target_buffer == "tensor" else None
        model = SimpleNamespace(get_mtp_target_hidden_states=lambda: returned)

    out = get_drafter_hidden_states(model, hidden_states)

    if target_buffer == "tensor":
        assert torch.equal(out, buffer[:4])
    else:
        assert out is hidden_states


def test_async_copy_to_np_does_not_alias_reused_buffer():
    buffer = torch.zeros(4, dtype=torch.int64)

    snapshot = async_copy_to_np(buffer)
    buffer.fill_(1)

    assert snapshot.tolist() == [0, 0, 0, 0]


@pytest.mark.parametrize(
    ("draft_dtype", "expected_dtype"),
    [("auto", "auto"), ("bfloat16", "bfloat16"), (None, "fp8_e4m3")],
)
@pytest.mark.parametrize("data_parallel_index", [0, 3])
@pytest.mark.parametrize(
    ("draft_moe", "draft_attn"),
    [(None, None), ("triton", AttentionBackendEnum.TRITON_ATTN)],
)
def test_standalone_draft_kv_dtype_override(
    monkeypatch, draft_dtype, expected_dtype, data_parallel_index, draft_moe, draft_attn
):
    @dataclass(slots=True)
    class Config:
        cache_config: CacheConfig
        parallel_config: ParallelConfig
        model_config: object
        kernel_config: KernelConfig
        attention_config: AttentionConfig
        quant_config: object | None = None

    target = Config(
        CacheConfig(cache_dtype="fp8_e4m3"),
        ParallelConfig(),
        object(),
        KernelConfig(moe_backend="flashinfer_cutlass"),
        AttentionConfig(backend=AttentionBackendEnum.FLASHINFER),
    )
    target.parallel_config.data_parallel_index = data_parallel_index
    speculator = object.__new__(ar_module.StandaloneARSpeculator)
    speculator.vllm_config = target
    speculator.draft_model_config = object()
    spec = SimpleNamespace(
        kv_cache_dtype=draft_dtype,
        moe_backend=draft_moe,
        attention_backend=draft_attn,
        draft_enable_eplb=True,
        resolved_draft_num_redundant_experts=None,
        draft_parallel_config=ParallelConfig(),
    )
    spec.apply_draft_overrides = partial(SpeculativeConfig.apply_draft_overrides, spec)
    spec.apply_draft_eplb_overrides = partial(
        SpeculativeConfig.apply_draft_eplb_overrides, spec
    )
    speculator.speculative_config = spec
    get_model = Mock(return_value=object())
    monkeypatch.setattr(ar_module, "get_model", get_model)
    monkeypatch.setattr(ar_module, "set_model_tag", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(ar_module, "get_draft_load_config", lambda _: LoadConfig())

    speculator.load_draft_model(object(), set())

    draft_config = get_model.call_args.kwargs["vllm_config"]
    assert draft_config.cache_config.cache_dtype == expected_dtype
    assert speculator.attn_vllm_config.cache_config.cache_dtype == expected_dtype
    assert target.cache_config.cache_dtype == "fp8_e4m3"
    assert draft_config.parallel_config.data_parallel_index == data_parallel_index
    assert target.parallel_config.data_parallel_index == data_parallel_index
    assert draft_config.kernel_config.moe_backend == (draft_moe or "flashinfer_cutlass")
    assert draft_config.attention_config.backend == (
        draft_attn or AttentionBackendEnum.FLASHINFER
    )
    assert target.kernel_config.moe_backend == "flashinfer_cutlass"
    assert target.attention_config.backend == AttentionBackendEnum.FLASHINFER


class _EmbeddingModel(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)


@pytest.mark.parametrize("multimodal", [True, False])
def test_dummy_inputs_embeds_holds_random_input_id_embeddings(multimodal):
    """Models fed inputs_embeds must see the randomized dummy ids, not zeros."""
    model_config = ModelConfig(
        model="facebook/opt-125m", dtype="float32", enable_prompt_embeds=True
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=16,
            max_model_len=64,
            is_encoder_decoder=False,
        ),
    )
    model = _EmbeddingModel(32, model_config.get_inputs_embeds_size())
    encoder_cache = EncoderCache() if multimodal else None
    state = DefaultModelState(vllm_config, model, encoder_cache, torch.device("cpu"))
    input_ids = torch.tensor([3, 7, 7, 1, 30])

    with torch.inference_mode():
        inputs_embeds = state.dummy_inputs_embeds(6, input_ids)
        expected = model.embed_input_ids(input_ids)

    assert inputs_embeds.shape == (6, model_config.get_inputs_embeds_size())
    torch.testing.assert_close(inputs_embeds[:5], expected)
    torch.testing.assert_close(state.dummy_inputs_embeds(5), expected)


def test_speculator_request_hooks(gpu_model_runner_for_requests):
    runner = gpu_model_runner_for_requests
    slots = runner.req_states.req_id_to_index
    events: list[tuple[str, str]] = []

    class RecordingSpeculator:
        def add_request(self, req_index, new_req_data):
            events.append(("add", new_req_data.req_id))

        # A hook called after its slot is freed records nothing.
        def on_requests_finished(self, req_ids):
            events.extend(("finished", r) for r in req_ids if r in slots)

    runner.speculator = RecordingSpeculator()

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.scheduled_new_reqs = [
        NewRequestData(r, [1], [], None, None, ([0],), 0, None, prefill_token_ids=[1])
        for r in ("a", "b")
    ]
    runner.add_requests(scheduler_output)
    scheduler_output.finished_req_ids = {"a"}
    scheduler_output.preempted_req_ids = {"b"}
    runner.finish_requests(scheduler_output)

    assert events == [("add", "a"), ("add", "b"), ("finished", "a")]


@pytest.mark.parametrize("speculative", [False, True])
@pytest.mark.parametrize("cudagraph_mode", ["NONE", "FULL"])
def test_aux_output_window_through_llm(
    vllm_runner, monkeypatch, speculative, cudagraph_mode
):
    """Real async generation exports the same hidden rows through a window."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    # A one-token match in the alternating prompt proposes 1 after 2, which
    # the target rejects. Repeated generated 2s also supply accepted drafts.
    sampling = partial(
        SamplingParams,
        max_tokens=8,
        ignore_eos=True,
        temperature=0,
        allowed_token_ids=[2] if speculative else None,
    )
    prompt_tokens = [2, 1] * 20 if speculative else [1] * 40
    with vllm_runner(
        "Qwen/Qwen3-0.6B",
        max_model_len=128,
        disable_log_stats=False,
        speculative_config=(
            {
                "method": "ngram",
                "num_speculative_tokens": 3,
                "prompt_lookup_min": 1,
                "prompt_lookup_max": 1,
            }
            if speculative
            else None
        ),
        block_size=16,
        max_num_batched_tokens=16,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        async_scheduling=True,
        enforce_eager=cudagraph_mode == "NONE",
        compilation_config={"cudagraph_mode": cudagraph_mode},
        aux_output_config=AuxOutputConfig(
            enable_return_hidden_states=True,
            return_topk_logprobs=4,
            object_key_prefix="window-e2e",
            object_store="tests.distributed.aux_output_connector.utils.DictObjectStore",
        ),
    ) as runner:
        prompt = {"prompt_token_ids": prompt_tokens, "cache_salt": "trajectory"}
        full = runner.llm.generate(prompt, sampling())[0].outputs[0]
        runner.llm.llm_engine.step()
        store = DictObjectStore.created[-1]
        assert full.aux_objects is not None
        reference, _, _ = read_aux_tensors(store, full.aux_objects, "hidden_states")
        topk_reference = {
            name: read_aux_tensors(store, full.aux_objects, name)[0]
            for name in ("topk_token_ids", "topk_logprobs")
        }
        # A window changes the rows per step, and with them the last bits of the
        # logsumexp behind the logprobs.
        topk_atol = {"topk_token_ids": 0.0, "topk_logprobs": 1e-5}
        full_tokens = [*prompt_tokens, *full.token_ids]
        # Same batch size verifies bit-exact windowed export without global BI.
        solo_win = runner.llm.generate(
            {"prompt_token_ids": prompt_tokens, "cache_salt": "solo-window"},
            sampling(aux_output_start=5, aux_output_end=45),
        )[0].outputs[0]
        runner.llm.llm_engine.step()
        assert solo_win.token_ids == full.token_ids
        assert solo_win.aux_objects is not None
        assert len(solo_win.aux_objects) >= 3
        assert all(e - s <= 16 for _, s, e in solo_win.aux_objects)
        got, row_tokens, positions = read_aux_tensors(
            store, solo_win.aux_objects, "hidden_states"
        )
        assert positions.tolist() == list(range(5, 45))
        assert torch.equal(got, reference[5:45])
        verify_aux_rows(full_tokens[5:45], list(range(5, 45)), row_tokens, positions)
        for name, expected in topk_reference.items():
            actual, _, _ = read_aux_tensors(store, solo_win.aux_objects, name)
            torch.testing.assert_close(
                actual, expected[5:45], rtol=0.0, atol=topk_atol[name]
            )
        # Multi-block finite window supports CP-style partial range reads.
        cp_got, _, cp_pos = read_aux_tensors(
            store, solo_win.aux_objects, "hidden_states", token_ranges=[(16, 32)]
        )
        assert cp_pos.tolist() == list(range(16, 32))
        assert torch.equal(cp_got, reference[16:32])

        outputs = runner.llm.generate(
            [prompt, prompt, prompt, prompt],
            [
                sampling(aux_output_start=7, aux_output_end=19),
                sampling(aux_output_start=39, aux_output_end=43),
                sampling(aux_output_start=5, aux_output_end=45),
                sampling(aux_output_end=0),
            ],
        )
        runner.llm.llm_engine.step()
        window, rollout, long_win, off = [output.outputs[0] for output in outputs]
        assert off.aux_objects == []
        for obj_out, start, end in (
            (window, 7, 19),
            (rollout, 39, 43),
            (long_win, 5, 45),
        ):
            assert obj_out.aux_objects is not None
            assert all(e - s <= 16 for _, s, e in obj_out.aux_objects)
            got, row_tokens, positions = read_aux_tensors(
                store, obj_out.aux_objects, "hidden_states"
            )
            assert positions.tolist() == list(range(start, end))
            req_tokens = [*prompt_tokens, *obj_out.token_ids]
            verify_aux_rows(
                req_tokens[start:end], list(range(start, end)), row_tokens, positions
            )
            if obj_out.token_ids == full.token_ids:
                # solo_win checks bit-exactness; guard BS=4 vs BS=1 BF16 GEMM drift.
                cos = torch.nn.functional.cosine_similarity(
                    got.float(), reference[start:end].float(), dim=-1
                )
                assert cos.min().item() > 0.995, (
                    f"min row cosine similarity {cos.min().item():.6f} <= 0.995"
                )
                torch.testing.assert_close(
                    got, reference[start:end], atol=1.5, rtol=1e-1
                )
            for name, expected in topk_reference.items():
                actual, _, tok_pos = read_aux_tensors(store, obj_out.aux_objects, name)
                assert tok_pos.tolist() == list(range(start, end))
                assert actual.shape == expected[start:end].shape
                if name == "topk_logprobs" and obj_out.token_ids == full.token_ids:
                    torch.testing.assert_close(
                        actual, expected[start:end], atol=0.5, rtol=5e-2
                    )
        assert len(long_win.aux_objects) >= 3
        _, _, cp_pos = read_aux_tensors(
            store, long_win.aux_objects, "hidden_states", token_ranges=[(16, 32)]
        )
        assert cp_pos.tolist() == list(range(16, 32))

        # All-opt-out batch skips field capture cleanly.
        all_off = runner.llm.generate(
            [prompt, prompt],
            [sampling(aux_output_end=0), sampling(aux_output_end=0)],
        )
        runner.llm.llm_engine.step()
        assert all(
            o.outputs[0].aux_objects == [] and len(o.outputs[0].token_ids) == 8
            for o in all_off
        )

        def collect(salt, start=None):
            output = runner.llm.generate(
                {"prompt_token_ids": prompt_tokens, "cache_salt": salt},
                sampling(aux_output_start=start),
            )[0]
            runner.llm.llm_engine.step()
            completion = output.outputs[0]
            assert completion.token_ids == full.token_ids
            assert completion.aux_objects is not None
            return output, completion.aux_objects

        reused, shared = collect("trajectory", 19)
        assert reused.num_cached_tokens >= 32
        assert shared[0] == full.aux_objects[1]
        got, _, positions = read_aux_tensors(
            store, shared, "hidden_states", token_ranges=[(19, 47)]
        )
        assert positions.tolist() == list(range(19, 47))
        assert torch.equal(got, reference[19:47])
        for name, expected in topk_reference.items():
            actual, _, _ = read_aux_tensors(
                store, shared, name, token_ranges=[(19, 47)]
            )
            torch.testing.assert_close(
                actual, expected[19:47], rtol=0.0, atol=topk_atol[name]
            )

        # A start without an end still stores the rows before it.
        _, trimmed = collect("start-first", 35)
        assert trimmed[0][1] == 32
        reused, complete = collect("start-first")
        assert reused.num_cached_tokens >= 32
        got, _, positions = read_aux_tensors(store, complete, "hidden_states")
        assert positions.tolist() == list(range(47))
        assert torch.equal(got, reference)
        for name, expected in topk_reference.items():
            actual, _, _ = read_aux_tensors(store, complete, name)
            torch.testing.assert_close(actual, expected, rtol=0.0, atol=topk_atol[name])

        if speculative:
            counters = {metric.name: metric for metric in runner.llm.get_metrics()}
            assert counters["vllm:spec_decode_num_draft_tokens"].value > 0
            accepted = counters["vllm:spec_decode_num_accepted_tokens"].value
            verified = counters["vllm:spec_decode_num_verified_tokens"].value
            assert 0 < accepted < verified
        if cudagraph_mode == "FULL":
            assert any(
                metric.name == "vllm:cudagraph_step_tokens"
                and metric.labels.get("runtime_mode") == "FULL"
                and metric.count > 0
                for metric in runner.llm.get_metrics()
            )


def test_profile_run_enables_aux_hidden_outputs_via_connector(monkeypatch):
    from vllm.model_executor.models.interfaces import SupportsEagle3

    class _FakeEagle3(torch.nn.Module, SupportsEagle3):
        def __init__(self) -> None:
            super().__init__()
            self.layers: tuple[int, ...] = ()

        def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
            self.layers = layers

        def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
            return (1, 2)

    model = _FakeEagle3()
    vllm_config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(
            hidden_state_layer_ids=[1, 2], object_key_prefix="aux"
        ),
        max_concurrent_batches=1,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=4)
        ),
        speculative_config=None,
    )
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.vllm_config = vllm_config
    runner.model = model
    runner.aux_output_connector = None
    runner.use_aux_hidden_state_outputs = False
    runner.supports_mm_inputs = False
    runner.is_last_pp_rank = False
    runner.max_num_tokens = 8
    runner.encoder_cache = None
    runner.pooling_runner = None
    runner.ec_connector = NO_OP_EC_CONNECTOR
    monkeypatch.setattr(runner, "_dummy_run", lambda *a, **kw: (None, None))

    runner.profile_run()

    assert runner.aux_output_connector is not None
    assert runner.aux_output_connector.uses_aux_hidden_states is True
    assert runner.use_aux_hidden_state_outputs is True
    assert model.layers == (1, 2)


@pytest.mark.parametrize("block_size", [16, 64])
@create_new_process_for_each_test("spawn")
def test_aux_hidden_export_preserves_generation_and_cached_rows(
    vllm_runner, monkeypatch, block_size
):
    """Layer export keeps generation unchanged and reuses complete cached objects."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    num_prompt_tokens = 2 * block_size + 8
    prompt = {
        "prompt_token_ids": [1] * num_prompt_tokens,
        "cache_salt": "trajectory",
    }
    sampling = SamplingParams(max_tokens=8, ignore_eos=True, temperature=0)
    num_hidden_rows = num_prompt_tokens + sampling.max_tokens - 1
    for layers in (None, [1, 2, -1]):
        with vllm_runner(
            "Qwen/Qwen3-0.6B",
            block_size=block_size,
            max_model_len=256,
            max_num_batched_tokens=16,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            async_scheduling=True,
            enforce_eager=True,
            aux_output_config=AuxOutputConfig(
                enable_return_hidden_states=layers is None,
                hidden_state_layer_ids=layers,
                object_key_prefix="aux-e2e",
                object_store="tests.distributed.aux_output_connector.utils.DictObjectStore",
            ),
        ) as runner:
            output = runner.llm.generate(prompt, sampling)[0].outputs[0]
            runner.llm.llm_engine.step()
            store = DictObjectStore.created[-1]
            assert output.aux_objects
            hidden, _, positions = read_aux_tensors(
                store, output.aux_objects, "hidden_states"
            )
            assert positions.tolist() == list(range(num_hidden_rows))
            if layers is None:
                baseline_tokens, baseline_hidden = output.token_ids, hidden
                continue
            assert output.token_ids == baseline_tokens
            assert hidden.shape == (
                num_hidden_rows,
                len(layers),
                baseline_hidden.shape[-1],
            )
            assert hidden.dtype == baseline_hidden.dtype
            assert torch.equal(hidden[:, -1], baseline_hidden)
            repeated = runner.llm.generate(prompt, sampling)[0]
            runner.llm.llm_engine.step()
            assert repeated.num_cached_tokens >= 2 * block_size
            assert repeated.outputs[0].token_ids == output.token_ids
            cached, _, cached_positions = read_aux_tensors(
                store, repeated.outputs[0].aux_objects, "hidden_states"
            )
            assert cached_positions.tolist() == positions.tolist()
            assert torch.equal(cached, hidden)


def _make_cpu_block_tables(
    *,
    num_groups: int,
    max_num_reqs: int,
    max_num_tokens: int,
    max_num_blocks: int = 16,
    persistent_group_seq_lens_groups: tuple[int, ...] = (),
) -> BlockTables:
    """Create a CPU-testable BlockTables without UVA pinned-memory allocation."""
    dev = torch.device("cpu")
    bt = BlockTables.__new__(BlockTables)
    bt.block_sizes = [16] * num_groups
    bt.max_num_reqs = max_num_reqs
    bt.max_num_batched_tokens = max_num_tokens
    bt.device = dev
    bt.cp_size = 1
    bt.cp_rank = 0
    bt.cp_interleave = 1
    bt.num_kv_cache_groups = num_groups
    bt.kv_pos_skip = SimpleNamespace(
        np=np.zeros((num_groups, max_num_reqs), dtype=np.int32),
        gpu=torch.zeros((num_groups, max_num_reqs), dtype=torch.int32, device=dev),
    )
    bt.has_sparse_kv_skips = False
    bt._kv_pos_skip_dirty = False
    bt._active_skip_groups = frozenset()
    bt._persistent_group_seq_lens_groups = tuple(
        sorted(set(persistent_group_seq_lens_groups))
    )
    bt._persistent_group_seq_lens_set = frozenset(bt._persistent_group_seq_lens_groups)
    bt._group_seq_lens_buf = (
        torch.zeros((num_groups, max_num_reqs), dtype=torch.int32, device=dev)
        if bt._persistent_group_seq_lens_groups
        else None
    )
    bt._persistent_group_ids_tensor = (
        torch.tensor(
            bt._persistent_group_seq_lens_groups, dtype=torch.int32, device=dev
        )
        if bt._persistent_group_seq_lens_groups
        else None
    )
    bt.input_block_tables = [
        torch.zeros((max_num_reqs, max_num_blocks), dtype=torch.int32, device=dev)
        for _ in range(num_groups)
    ]
    bt._num_dirty_rows = 0
    bt.slot_mappings = torch.zeros((num_groups, max_num_tokens), dtype=torch.int64)
    return bt


def test_persistent_group_seq_lens_eligibility_and_capture_refresh():
    """Verify persistent group_seq_lens:
    1) Fail-closed eligibility: TRITON_ATTN ordinary causal compact-SWA enabled;
       excludes no-KV-connector, RSWA, ROCM_AITER_FA, FLASHINFER, and DCP/PCP.
    2) Pre-allocated persistent buffer keeps identical data_ptr across
       prepare_inputs_to_capture (including FULL seq_lens.fill_(1)) and runtime
       steps.
    3) prepare_group_seq_lens computes max(seq_lens - skip, 0), zeroes padding
       rows, and refreshes ordinary-only batches after sparse requests finish.
    """
    from vllm.config import KVTransferConfig
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
    from vllm.v1.core.single_type_kv_cache_manager import (
        DFlashSlidingWindowManager,
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheGroup,
        KVCacheLayerConfig,
    )
    from vllm.v1.worker.gpu.attn_utils import (
        build_attn_metadata,
        get_persistent_group_seq_lens_groups,
    )
    from vllm.v1.worker.gpu.cudagraph_utils import prepare_inputs_to_capture
    from vllm.v1.worker.utils import AttentionGroup

    def _make_hybrid_groups(swa_backend_cls):
        global_spec = AttentionSpec(
            block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
        )
        swa_spec = AttentionSpec(
            block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
        )
        g_global = KVCacheGroup.from_layers(
            {"layer.0": KVCacheLayerConfig(FullAttentionManager.config(), global_spec)}
        )
        g_swa = KVCacheGroup.from_layers(
            {
                "layer.1": KVCacheLayerConfig(
                    SlidingWindowManager.config(sliding_window=128), swa_spec
                )
            }
        )
        kv_cfg = KVCacheConfig(
            num_blocks=32, kv_cache_tensors=[], kv_cache_groups=[g_global, g_swa]
        )

        class _FakeBuilder:
            supports_update_block_table = False

            def __init__(self):
                self.captured_seq_lens: list[torch.Tensor] = []

            def build_for_cudagraph_capture(self, common_attn_metadata):
                # Mirrors TritonAttentionMetadataBuilder.build_for_cudagraph_capture
                common_attn_metadata.seq_lens.fill_(1)
                self.captured_seq_lens.append(common_attn_metadata.seq_lens)
                return common_attn_metadata

            def build(self, _common_prefix_len, common_attn_metadata, **_kwargs):
                return common_attn_metadata

        ag_global = AttentionGroup(TritonAttentionBackend, ["layer.0"], global_spec, 0)
        ag_global.metadata_builders = [_FakeBuilder()]
        ag_swa = AttentionGroup(swa_backend_cls, ["layer.1"], swa_spec, 1)
        ag_swa.metadata_builders = [_FakeBuilder()]
        return kv_cfg, [[ag_global], [ag_swa]]

    base_vllm_cfg = VllmConfig(
        model_config=ModelConfig(model="facebook/opt-125m", dtype="float32"),
        device_config=DeviceConfig(device="cpu"),
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=64,
            max_model_len=1024,
            is_encoder_decoder=False,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MongrelKVConnector", kv_role="kv_both"
        ),
    )

    kv_cfg, attn_groups = _make_hybrid_groups(TritonAttentionBackend)
    assert get_persistent_group_seq_lens_groups(kv_cfg, attn_groups, base_vllm_cfg) == (
        1,
    )

    # DFlash draft SWA and draft-only SWA groups must be excluded from persistent
    # target group_seq_lens eligibility.
    draft_swa_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    g_dflash = KVCacheGroup.from_layers(
        {
            "draft.layers.0": KVCacheLayerConfig(
                DFlashSlidingWindowManager.config(sliding_window=128),
                draft_swa_spec,
                is_draft=True,
            )
        }
    )
    g_draft_only_swa = KVCacheGroup.from_layers(
        {
            "draft.layers.1": KVCacheLayerConfig(
                SlidingWindowManager.config(sliding_window=128),
                draft_swa_spec,
                is_draft=True,
            )
        }
    )
    kv_cfg_with_draft = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            *kv_cfg.kv_cache_groups,
            g_dflash,
            g_draft_only_swa,
        ],
    )
    ag_dflash = AttentionGroup(
        TritonAttentionBackend, ["draft.layers.0"], draft_swa_spec, 2
    )
    ag_dflash.metadata_builders = [attn_groups[1][0].metadata_builders[0]]
    ag_draft_swa = AttentionGroup(
        TritonAttentionBackend, ["draft.layers.1"], draft_swa_spec, 3
    )
    ag_draft_swa.metadata_builders = [attn_groups[1][0].metadata_builders[0]]
    assert get_persistent_group_seq_lens_groups(
        kv_cfg_with_draft,
        [*attn_groups, [ag_dflash], [ag_draft_swa]],
        base_vllm_cfg,
    ) == (1,)

    # No KV connector -> disabled
    no_conn_cfg = VllmConfig(
        model_config=ModelConfig(model="facebook/opt-125m", dtype="float32"),
        device_config=DeviceConfig(device="cpu"),
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=64,
            max_model_len=1024,
            is_encoder_decoder=False,
        ),
    )
    assert get_persistent_group_seq_lens_groups(kv_cfg, attn_groups, no_conn_cfg) == ()

    # Unverified backends (FLASHINFER, ROCM_AITER_FA) -> fail-closed ()
    for bad_name in ("FLASHINFER", "ROCM_AITER_FA"):

        class _UnverifiedBackend:
            @staticmethod
            def get_name(name: str = bad_name) -> str:
                return name

        _, bad_groups = _make_hybrid_groups(_UnverifiedBackend)
        assert (
            get_persistent_group_seq_lens_groups(kv_cfg, bad_groups, base_vllm_cfg)
            == ()
        )

    # RSWA -> fail-closed ()
    rswa_cfg = SimpleNamespace(
        kv_transfer_config=base_vllm_cfg.kv_transfer_config,
        parallel_config=ParallelConfig(),
        model_config=SimpleNamespace(
            rswa_window=256, is_encoder_decoder=False, is_mm_prefix_lm=False
        ),
    )
    assert get_persistent_group_seq_lens_groups(kv_cfg, attn_groups, rswa_cfg) == ()

    # is_mm_prefix_lm=True (e.g. Gemma 4) -> eligible for verified TRITON_ATTN
    # compact SWA groups; runtime execute_model fail-closes active MM batches.
    mm_prefix_cfg = SimpleNamespace(
        kv_transfer_config=base_vllm_cfg.kv_transfer_config,
        parallel_config=ParallelConfig(),
        model_config=SimpleNamespace(
            rswa_window=None, is_encoder_decoder=False, is_mm_prefix_lm=True
        ),
    )
    assert get_persistent_group_seq_lens_groups(kv_cfg, attn_groups, mm_prefix_cfg) == (
        1,
    )

    # Pre-allocated persistent buffer + capture binding + FULL fill_(1) isolation
    dev = torch.device("cpu")
    bt = _make_cpu_block_tables(
        num_groups=2,
        max_num_reqs=8,
        max_num_tokens=64,
        persistent_group_seq_lens_groups=(1,),
    )
    assert bt.has_persistent_group_seq_lens
    assert bt._group_seq_lens_buf is not None
    orig_ptr = bt._group_seq_lens_buf.data_ptr()

    # Fake model_state forwarding to build_attn_metadata
    class _StubModelState:
        max_model_len = 1024

        def prepare_attn(
            self,
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=False,
        ):
            num_reqs = (
                input_batch.num_reqs_after_padding
                if cudagraph_mode == CUDAGraphMode.FULL
                else input_batch.num_reqs
            )
            return build_attn_metadata(
                attn_groups=attn_groups,
                num_reqs=num_reqs,
                num_tokens=input_batch.num_tokens,
                query_start_loc_gpu=input_batch.query_start_loc[: num_reqs + 1],
                query_start_loc_cpu=torch.from_numpy(
                    input_batch.query_start_loc_np[: num_reqs + 1]
                ),
                max_query_len=input_batch.max_query_len or 1,
                seq_lens=input_batch.seq_lens,
                max_seq_len=self.max_model_len if for_capture else 16,
                block_tables=block_tables,
                slot_mappings=slot_mappings,
                kv_cache_config=kv_cache_config,
                seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
                for_cudagraph_capture=for_capture,
                group_seq_lens=input_batch.group_seq_lens,
            )

    input_buffers = InputBuffers(max_num_reqs=8, max_num_tokens=64, device=dev)
    attn_state_full = prepare_inputs_to_capture(
        num_reqs=4,
        num_tokens=4,
        model_state=_StubModelState(),  # type: ignore[arg-type]
        input_buffers=input_buffers,
        block_tables=bt,
        attn_groups=attn_groups,
        kv_cache_config=kv_cfg,
        full_cudagraph=True,
    )
    swa_meta = attn_state_full.attn_metadata["layer.1"]
    global_meta = attn_state_full.attn_metadata["layer.0"]
    assert swa_meta.seq_lens.data_ptr() == bt._group_seq_lens_buf[1, :4].data_ptr()
    assert global_meta.seq_lens.data_ptr() == input_buffers.seq_lens[:4].data_ptr()
    assert swa_meta.seq_lens.tolist() == [1, 1, 1, 1]

    # Sparse step: req 0 has skip=64 on SWA group 1, req 1 has skip=0; pad to 4 rows
    bt.set_kv_pos_skip(0, {1: 64})
    assert bt.has_sparse_kv_skips
    assert not bt.has_uncaptured_sparse_kv_skips()

    idx_np = np.array([0, 1], dtype=np.int64)
    idx_t = torch.from_numpy(idx_np)
    seq_lens = torch.tensor([100, 50, 999, 999], dtype=torch.int32)
    seq_ub = torch.tensor([100, 50, 0, 0], dtype=torch.int32)
    out_sparse = bt.prepare_group_seq_lens(
        idx_t, idx_np, seq_lens, seq_ub, num_reqs=2, num_reqs_padded=4
    )
    assert out_sparse is not None
    g_seq, g_ub, g_max = out_sparse[1]
    assert bt._group_seq_lens_buf.data_ptr() == orig_ptr
    assert g_seq.data_ptr() == swa_meta.seq_lens.data_ptr()
    assert g_seq.tolist() == [36, 50, 0, 0]
    assert g_ub is not None and g_ub.tolist() == [36, 50, 0, 0]
    assert g_max == 50

    # Ordinary-only batch AFTER sparse request finishes MUST still refresh buffer!
    bt.set_kv_pos_skip(0, None)
    assert not bt.has_sparse_kv_skips
    seq_ord = torch.tensor([12, 24, 0, 0], dtype=torch.int32)
    out_ord = bt.prepare_group_seq_lens(
        idx_t, idx_np, seq_ord, seq_ord, num_reqs=2, num_reqs_padded=4
    )
    assert out_ord is not None
    assert out_ord[1][0].tolist() == [12, 24, 0, 0]
    assert out_ord[1][2] == 24

    # Uncaptured group (group 0) with skip -> has_uncaptured_sparse_kv_skips() True!
    bt.set_kv_pos_skip(1, {0: 32})
    assert bt.has_uncaptured_sparse_kv_skips()


def test_sparse_kv_skips_dispatch_allows_full_cudagraph_for_captured_swa(monkeypatch):
    """GPUModelRunner.execute_model passes need_eager=False (enabling FULL &
    PIECEWISE CUDA/HIP graphs) when sparse KV skips target only captured
    persistent SWA groups, keeps allow_ubatching=False, and falls back to
    need_eager=True when an uncaptured group has skips."""
    import vllm.v1.worker.gpu.model_runner as mr_mod

    captured_calls: list[dict[str, object]] = []

    def _fake_dispatch(*_args, **kwargs):
        captured_calls.append(dict(kwargs))
        # Return 0 tokens so execute_model returns immediately after dispatch.
        return (
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE, num_tokens=0, num_reqs=0
            ),
            None,
        )

    monkeypatch.setattr(mr_mod, "dispatch_cg_and_sync_dp", _fake_dispatch)

    bt = _make_cpu_block_tables(
        num_groups=2,
        max_num_reqs=4,
        max_num_tokens=16,
        max_num_blocks=8,
        persistent_group_seq_lens_groups=(1,),
    )
    bt.apply_staged_writes = lambda: None
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.kv_connector = NO_OP_KV_CONNECTOR
    runner.draft_tokens_handler = SimpleNamespace(begin_step=lambda _so: None)
    runner.update_pp_decode_requests = lambda _has: None
    runner.finish_requests = lambda _so: None
    runner.free_states = lambda _so: None
    runner.add_requests = lambda _so: None
    runner.update_requests = lambda _so: None
    runner.encoder_cache = None
    runner.aux_output_connector = None
    runner.ec_connector = NO_OP_EC_CONNECTOR
    runner.block_tables = bt
    runner.gather_batch_req_state = lambda _so, _dummy: (
        SimpleNamespace(num_tokens=1, decode_graph_eligible=True),
        1,
    )
    runner.pcp_manager = None
    runner.lora_config = None
    runner.is_encoder_decoder = False
    runner.cudagraph_manager = None
    runner.parallel_config = ParallelConfig()
    runner.ubatch_runner = object()
    runner.decode_query_len = 1

    so = SchedulerOutput.make_empty()
    so.num_scheduled_tokens = {"r0": 1}
    so.total_num_scheduled_tokens = 1

    # Captured SWA group 1 skip -> need_eager=False, allow_ubatching=False
    bt.set_kv_pos_skip(0, {1: 64})
    runner.execute_model(so)
    assert len(captured_calls) == 1
    assert captured_calls[-1]["need_eager"] is False
    assert captured_calls[-1]["allow_ubatching"] is False

    # Uncaptured group 0 skip -> fail-closed need_eager=True
    bt.set_kv_pos_skip(0, {0: 64})
    runner.execute_model(so)
    assert len(captured_calls) == 2
    assert captured_calls[-1]["need_eager"] is True
    assert captured_calls[-1]["allow_ubatching"] is False


def test_rocm_aiter_prefix_prefill_warmup_shapes_and_dispatch(monkeypatch):
    """Verify generic ROCm AITER unified prefix-prefill warmup generates
    bounded shapes covering aligned/unaligned query bands and multi-req batches,
    respects backend/config gates, and coordinates PP ranks."""
    import vllm.distributed.parallel_state as ps_mod
    from vllm.model_executor.warmup.attention_warmup import (
        build_rocm_aiter_prefix_prefill_warmup_shapes,
    )
    from vllm.model_executor.warmup.kernel_warmup import (
        _warmup_rocm_aiter_unified_attention,
    )

    shapes = build_rocm_aiter_prefix_prefill_warmup_shapes(
        block_size=64,
        max_num_batched_tokens=2048,
        max_model_len=8192,
        max_num_reqs=16,
    )
    assert len(shapes) == 25
    # Covers 2D aligned & unaligned query_len across <=16, <=64, >64, >128,
    # >=256 plus multi-req, AND 3D split-KV + reduce_segments cached-prefix
    # bands (max_seqlen_k > 512 across ctx 512/1024/2048/4096, ALL_DECODE
    # False & True, single- & multi-req).
    per_req_qs = {n_tok // n_req for n_tok, _ctx, n_req in shapes}
    assert any(q <= 16 and q % 16 == 0 for q in per_req_qs)
    assert any(q > 64 and q % 16 != 0 for q in per_req_qs)
    assert any(q >= 256 for q in per_req_qs)
    assert any(n_req > 1 for _n_tok, _ctx, n_req in shapes)
    seg_prefill_1 = [
        (n_tok, ctx)
        for n_tok, ctx, n_req in shapes
        if n_req == 1 and n_tok > 1 and (n_tok + ctx) > 512
    ]
    seg_prefill_multi = [
        (n_tok // n_req, ctx)
        for n_tok, ctx, n_req in shapes
        if n_req > 1 and (n_tok // n_req) > 1 and ((n_tok // n_req) + ctx) > 512
    ]
    seg_decode = [
        (n_req, ctx)
        for n_tok, ctx, n_req in shapes
        if (n_tok // n_req) == 1 and (1 + ctx) > 512
    ]
    assert {ctx for _q, ctx in seg_prefill_1} >= {512, 1024, 2048, 4096}
    assert {ctx for _q, ctx in seg_prefill_multi} >= {512, 1024, 2048, 4096}
    assert {(r, c) for r, c in seg_decode} >= {
        (1, 512),
        (1, 1024),
        (1, 2048),
        (1, 4096),
        (2, 512),
        (2, 1024),
        (2, 2048),
        (2, 4096),
    }
    for n_tok, ctx, n_req in shapes:
        assert n_tok <= 2048
        assert n_req <= 16
        assert ctx >= 64
        assert (n_tok // n_req) + ctx <= 8192

    # Tiny bounds fall back cleanly to a single valid shape (or empty if <=1)
    tiny = build_rocm_aiter_prefix_prefill_warmup_shapes(
        block_size=64,
        max_num_batched_tokens=8,
        max_model_len=12,
        max_num_reqs=1,
    )
    assert tiny == ((8, 4, 1),)
    assert (
        build_rocm_aiter_prefix_prefill_warmup_shapes(
            block_size=64,
            max_num_batched_tokens=8,
            max_model_len=1,
            max_num_reqs=1,
        )
        == ()
    )

    # Dispatch checks: uses real SchedulerConfig (max_num_seqs), invokes
    # _dummy_run with context_len > 0 for ROCM_AITER_UNIFIED_ATTN, skips for
    # other backends / disabled JIT warmup / pooling / encoder-decoder /
    # 0 KV blocks, and verifies 2-rank PP collective consensus.
    dummy_calls: list[dict] = []

    def _make_worker(
        backend_name: str | None = "ROCM_AITER_UNIFIED_ATTN",
        *,
        enable_jit: bool = True,
        is_pooling: bool = False,
        is_enc_dec: bool = False,
        num_blocks: int = 32,
        extensible_committed: int | None = None,
    ):
        dummy_calls.clear()
        attn_groups = (
            [[SimpleNamespace(backend=SimpleNamespace(get_name=lambda: backend_name))]]
            if backend_name is not None
            else []
        )
        ext_kv = (
            SimpleNamespace(num_committed_blocks=extensible_committed)
            if extensible_committed is not None
            else None
        )
        runner = SimpleNamespace(
            attn_groups=attn_groups,
            extensible_kv_cache=ext_kv,
            kv_cache_config=SimpleNamespace(num_blocks=num_blocks),
            is_pooling_model=is_pooling,
            max_num_reqs=4,
            _dummy_run=lambda **kw: dummy_calls.append(dict(kw)),
        )
        sched_cfg = SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=4096,
            max_model_len=4096,
            is_encoder_decoder=is_enc_dec,
        )
        return SimpleNamespace(
            model_runner=runner,
            vllm_config=SimpleNamespace(
                kernel_config=SimpleNamespace(enable_jit_warmup=enable_jit),
                cache_config=SimpleNamespace(block_size=64),
            ),
            scheduler_config=sched_cfg,
            model_config=SimpleNamespace(
                max_model_len=4096,
                is_encoder_decoder=is_enc_dec,
            ),
        )

    monkeypatch.setattr(ps_mod, "get_pp_group", lambda: SimpleNamespace(world_size=1))

    _warmup_rocm_aiter_unified_attention(_make_worker())
    expected_worker_shapes = build_rocm_aiter_prefix_prefill_warmup_shapes(
        block_size=64,
        max_num_batched_tokens=4096,
        max_model_len=4096,
        max_num_reqs=4,
    )
    assert len(dummy_calls) == len(expected_worker_shapes)
    assert len(dummy_calls) > 8
    for call in dummy_calls:
        assert call["skip_eplb"] is True
        assert call["allow_skip_drafts"] is True
        assert call["context_len"] > 0

    for bad_kwargs in (
        {"backend_name": "TRITON_ATTN"},
        {"enable_jit": False},
        {"is_pooling": True},
        {"is_enc_dec": True},
        {"num_blocks": 0},
        {"extensible_committed": 0},
    ):
        _warmup_rocm_aiter_unified_attention(_make_worker(**bad_kwargs))
        assert dummy_calls == []

    # 2-rank PP consensus: rank 0 has ROCM_AITER_UNIFIED_ATTN, rank 1 has no
    # attention groups (asymmetric layers), both have KV blocks -> BOTH run!
    def _run_two_rank_pp(w0, w1):
        # Collect per-rank flags from first pass, then supply summed reduction.
        rank_flags: list[torch.Tensor] = []

        class _MockPPGroup:
            world_size = 2

            def __init__(self, sum_vec: torch.Tensor | None):
                self._sum = sum_vec

            def cpu_all_reduce_(self, tensor: torch.Tensor):
                if self._sum is None:
                    rank_flags.append(tensor.clone())
                    # Prevent execution during probe pass.
                    tensor.zero_()
                else:
                    tensor.copy_(self._sum)

        # Probe each rank's local flags
        for w in (w0, w1):
            monkeypatch.setattr(ps_mod, "get_pp_group", lambda: _MockPPGroup(None))
            _warmup_rocm_aiter_unified_attention(w)
        total = rank_flags[0] + rank_flags[1]

        ran: list[int] = []
        for w in (w0, w1):
            calls: list[dict] = []
            w.model_runner._dummy_run = lambda c=calls, **kw: c.append(dict(kw))
            monkeypatch.setattr(ps_mod, "get_pp_group", lambda t=total: _MockPPGroup(t))
            _warmup_rocm_aiter_unified_attention(w)
            ran.append(len(calls))
        return ran

    w0_ok = _make_worker(backend_name="ROCM_AITER_UNIFIED_ATTN", num_blocks=32)
    w1_no_attn = _make_worker(backend_name=None, num_blocks=32)
    assert _run_two_rank_pp(w0_ok, w1_no_attn) == [
        len(expected_worker_shapes),
        len(expected_worker_shapes),
    ]

    # If rank 1 has 0 committed extensible KV blocks, NEITHER rank runs (no hang).
    w0_ok2 = _make_worker(
        backend_name="ROCM_AITER_UNIFIED_ATTN", extensible_committed=16
    )
    w1_empty = _make_worker(backend_name=None, extensible_committed=0)
    assert _run_two_rank_pp(w0_ok2, w1_empty) == [0, 0]

    # Verify TRITON_ATTN prefix-prefill warmup covers 2D + short-tail (1 & 2
    # reqs) + decode + 64-to-16 softmax-segment threshold crossings and skips
    # non-TRITON_ATTN backends cleanly.
    from vllm.model_executor.warmup.kernel_warmup import (
        _warmup_triton_attn_prefix_prefill,
    )

    monkeypatch.setattr(ps_mod, "get_pp_group", lambda: SimpleNamespace(world_size=1))
    w_triton = _make_worker(backend_name="TRITON_ATTN")
    w_triton.scheduler_config.max_num_seqs = 8
    w_triton.model_runner.attn_groups[0][0].metadata_builders = [
        SimpleNamespace(
            max_seqs_64_segments=4,
            softmax_segm_max=SimpleNamespace(shape=(4, 16, 64)),
        )
    ]
    _warmup_triton_attn_prefix_prefill(w_triton)
    assert len(dummy_calls) == 10
    assert {c["num_tokens"] // c["num_reqs"] for c in dummy_calls} == {1, 2, 5, 17}
    assert any(
        c["num_reqs"] == 2 and (c["num_tokens"] // c["num_reqs"]) == 2
        for c in dummy_calls
    )
    assert any(c["num_reqs"] == 5 and c["num_tokens"] == 5 for c in dummy_calls)
    assert any(c["num_reqs"] == 5 and c["num_tokens"] == 10 for c in dummy_calls)
    # Scratch-row crossing when max_num_seqs == max_seqs_64_segments == 4:
    # req-count crossing (5) is filtered out, yet multi-req (6 tok / 3 reqs) and
    # single-req (5 tok / 1 req) still cross scratch_rows=4 into 16 segments!
    w_scratch = _make_worker(backend_name="TRITON_ATTN")
    w_scratch.scheduler_config.max_num_seqs = 4
    w_scratch.model_runner.attn_groups[0][0].metadata_builders = [
        SimpleNamespace(
            max_seqs_64_segments=4,
            softmax_segm_max=SimpleNamespace(shape=(4, 16, 64)),
        )
    ]
    _warmup_triton_attn_prefix_prefill(w_scratch)
    assert any(c["num_reqs"] == 3 and c["num_tokens"] == 6 for c in dummy_calls)
    assert any(c["num_reqs"] == 1 and c["num_tokens"] == 5 for c in dummy_calls)
    # Tight token-budget scratch crossing: scratch_rows=32, max_num_seqs=32,
    # max_num_batched_tokens=33 -> (q=2, r=17 -> 34 > 33) skipped, finds
    # (q=3, r=11 -> 33 tokens); prime budget (scratch=36, max_tok=37) uses
    # non-uniform 37 tokens across 5 reqs (max_q=8 <= MAX_3D_QUERY_LEN).
    from vllm.model_executor.warmup.attention_warmup import (
        build_triton_attn_prefix_prefill_warmup_shapes,
    )

    tight_shapes = build_triton_attn_prefix_prefill_warmup_shapes(
        block_size=64,
        max_num_batched_tokens=33,
        max_model_len=4096,
        max_num_reqs=32,
        segment_switch_thresholds=((37, 32),),
    )
    assert (33, 64, 11) in tight_shapes
    prime_shapes = build_triton_attn_prefix_prefill_warmup_shapes(
        block_size=64,
        max_num_batched_tokens=37,
        max_model_len=4096,
        max_num_reqs=32,
        segment_switch_thresholds=((37, 36),),
    )
    assert (37, 64, 5) in prime_shapes
    short_ctx_shapes = build_triton_attn_prefix_prefill_warmup_shapes(
        block_size=64,
        max_num_batched_tokens=37,
        max_model_len=7,
        max_num_reqs=36,
        segment_switch_thresholds=((37, 36),),
    )
    assert (37, 1, 7) in short_ctx_shapes
    tiny_scratch_shapes = build_triton_attn_prefix_prefill_warmup_shapes(
        block_size=16,
        max_num_batched_tokens=3,
        max_model_len=4096,
        max_num_reqs=2,
        segment_switch_thresholds=((1, 1),),
    )
    assert (3, 16, 2) in tiny_scratch_shapes
    assert all(c["context_len"] > 0 for c in dummy_calls)
    _warmup_triton_attn_prefix_prefill(
        _make_worker(backend_name="ROCM_AITER_UNIFIED_ATTN")
    )
    assert dummy_calls == []

    # 2-rank PP union: asymmetric builders across PP ranks execute the EXACT
    # same _dummy_run count (including scratch-row crossings) so PP collectives
    # never diverge/hang.
    w_pp0 = _make_worker(backend_name="TRITON_ATTN")
    w_pp0.scheduler_config.max_num_seqs = 8
    w_pp0.model_runner.attn_groups[0][0].metadata_builders = [
        SimpleNamespace(
            max_seqs_64_segments=4,
            softmax_segm_max=SimpleNamespace(shape=(4, 16, 64)),
        )
    ]
    w_pp1 = _make_worker(backend_name=None)
    w_pp1.scheduler_config.max_num_seqs = 8

    gathered_union = [((4, 4),), ()]
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, _obj, group=None: out.__setitem__(slice(None), gathered_union),
    )

    class _MockPPUnionGroup:
        world_size = 2
        cpu_group = object()

        def cpu_all_reduce_(self, tensor: torch.Tensor):
            tensor[0] = 1
            tensor[1] = 2

    pp_counts: list[int] = []
    for w in (w_pp0, w_pp1):
        calls: list[dict] = []
        w.model_runner._dummy_run = lambda c=calls, **kw: c.append(dict(kw))
        monkeypatch.setattr(ps_mod, "get_pp_group", lambda: _MockPPUnionGroup())
        _warmup_triton_attn_prefix_prefill(w)
        pp_counts.append(len(calls))
    assert pp_counts == [10, 10]


def test_sparse_kv_uncaptured_group_ids_tensor_reused_across_steps():
    """Repeated eager sparse batches with unchanged uncaptured group membership
    reuse the cached group-ID tensor instead of allocating a new one every step."""
    bt = _make_cpu_block_tables(
        num_groups=3,
        max_num_reqs=4,
        max_num_tokens=16,
        max_num_blocks=8,
        persistent_group_seq_lens_groups=(1,),
    )
    dev = torch.device("cpu")
    # Persistent-only uses preallocated persistent tensor
    t_pers = bt._get_group_ids_tensor((1,), (1,), dev)
    assert t_pers is bt._persistent_group_ids_tensor

    # Uncaptured superset caches tensor across repeated calls
    t1 = bt._get_group_ids_tensor((0, 1), (1,), dev)
    t2 = bt._get_group_ids_tensor((0, 1), (1,), dev)
    assert t1 is t2
    assert t1.data_ptr() == t2.data_ptr()
    assert t1.tolist() == [0, 1]

    # Changing group membership refreshes the cached tensor cleanly
    t3 = bt._get_group_ids_tensor((0, 1, 2), (1,), dev)
    assert t3 is not t1
    assert t3.tolist() == [0, 1, 2]
    assert bt._get_group_ids_tensor((0, 1, 2), (1,), dev) is t3


def test_is_mm_prefix_lm_pure_text_keeps_cudagraph_and_active_mm_forces_eager(
    monkeypatch,
):
    """For is_mm_prefix_lm=True models (e.g. Gemma 4) with captured persistent
    SWA group_seq_lens:
    - Capture uses strictly causal dummy inputs (mm_prefix_range_tensor is None)
      while binding persistent _group_seq_lens_buf.
    - Pure-text batches with sparse KV skips keep FULL/PIECEWISE CUDA/HIP
      graphs (need_eager=False).
    - Any active multimodal / bidirectional prefix state in the batch
      (mm_prefix_ranges, scheduled_encoder_inputs, encoder_cache.mm_features,
      PrefixLM blocks, or uninspectable model_state) fail-closes to eager
      (need_eager=True).
    """
    import vllm.v1.worker.gpu.model_runner as mr_mod
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
    from vllm.v1.attention.backends.utils import compute_mm_prefix_range_tensor
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheGroup,
        KVCacheLayerConfig,
    )
    from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
    from vllm.v1.worker.gpu.cudagraph_utils import prepare_inputs_to_capture
    from vllm.v1.worker.utils import AttentionGroup

    # Verify causal pure-text dummy capture even with mm_prefix_ranges active
    # on unrelated serving requests.
    dev = torch.device("cpu")
    spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    kv_cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers(
                {"layer.0": KVCacheLayerConfig(FullAttentionManager.config(), spec)}
            ),
            KVCacheGroup.from_layers(
                {
                    "layer.1": KVCacheLayerConfig(
                        SlidingWindowManager.config(sliding_window=128), spec
                    )
                }
            ),
        ],
    )

    class _CausalCaptureBuilder:
        supports_update_block_table = False

        def build_for_cudagraph_capture(self, common_attn_metadata):
            common_attn_metadata.seq_lens.fill_(1)
            mm_t = compute_mm_prefix_range_tensor(
                common_attn_metadata.mm_req_doc_ranges,
                common_attn_metadata.num_reqs,
                common_attn_metadata.seq_lens.device,
            )
            return SimpleNamespace(
                seq_lens=common_attn_metadata.seq_lens,
                mm_prefix_range_tensor=mm_t,
            )

        def build(self, _prefix, common_attn_metadata, **_kw):
            return self.build_for_cudagraph_capture(common_attn_metadata)

    ag0 = AttentionGroup(TritonAttentionBackend, ["layer.0"], spec, 0)
    ag0.metadata_builders = [_CausalCaptureBuilder()]
    ag1 = AttentionGroup(TritonAttentionBackend, ["layer.1"], spec, 1)
    ag1.metadata_builders = [_CausalCaptureBuilder()]
    bt_cap = _make_cpu_block_tables(
        num_groups=2,
        max_num_reqs=4,
        max_num_tokens=16,
        max_num_blocks=8,
        persistent_group_seq_lens_groups=(1,),
    )

    class _MMModelState:
        max_model_len = 1024
        mm_prefix_ranges = {"live_mm_req": [(4, 32)]}

        def prepare_attn(
            self,
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=False,
        ):
            num_reqs = (
                input_batch.num_reqs_after_padding
                if cudagraph_mode == CUDAGraphMode.FULL
                else input_batch.num_reqs
            )
            req_doc_ranges = {
                i: self.mm_prefix_ranges.get(req_id, [])
                for i, req_id in enumerate(input_batch.req_ids)
            }
            return build_attn_metadata(
                attn_groups=attn_groups,
                num_reqs=num_reqs,
                num_tokens=input_batch.num_tokens,
                query_start_loc_gpu=input_batch.query_start_loc[: num_reqs + 1],
                query_start_loc_cpu=torch.from_numpy(
                    input_batch.query_start_loc_np[: num_reqs + 1]
                ),
                max_query_len=input_batch.max_query_len or 1,
                seq_lens=input_batch.seq_lens,
                max_seq_len=self.max_model_len if for_capture else 16,
                block_tables=block_tables,
                slot_mappings=slot_mappings,
                kv_cache_config=kv_cache_config,
                seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
                mm_req_doc_ranges=req_doc_ranges,
                for_cudagraph_capture=for_capture,
                group_seq_lens=input_batch.group_seq_lens,
            )

    cap_state = prepare_inputs_to_capture(
        num_reqs=2,
        num_tokens=2,
        model_state=_MMModelState(),  # type: ignore[arg-type]
        input_buffers=InputBuffers(max_num_reqs=4, max_num_tokens=16, device=dev),
        block_tables=bt_cap,
        attn_groups=[[ag0], [ag1]],
        kv_cache_config=kv_cfg,
        full_cudagraph=True,
    )
    assert cap_state.attn_metadata is not None
    assert cap_state.attn_metadata["layer.1"].mm_prefix_range_tensor is None
    assert (
        cap_state.attn_metadata["layer.1"].seq_lens.data_ptr()
        == bt_cap._group_seq_lens_buf[1, :2].data_ptr()
    )

    captured_calls: list[dict[str, object]] = []

    def _fake_dispatch(*_args, **kwargs):
        captured_calls.append(dict(kwargs))
        return (
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE, num_tokens=0, num_reqs=0
            ),
            None,
        )

    monkeypatch.setattr(mr_mod, "dispatch_cg_and_sync_dp", _fake_dispatch)

    bt = _make_cpu_block_tables(
        num_groups=2,
        max_num_reqs=4,
        max_num_tokens=16,
        max_num_blocks=8,
        persistent_group_seq_lens_groups=(1,),
    )
    bt.apply_staged_writes = lambda: None
    bt.set_kv_pos_skip(0, {1: 64})

    def _make_runner(
        *,
        is_mm_prefix_lm: bool = True,
        supports_mm: bool = True,
        model_state=None,
        encoder_cache=None,
        mm_req_ids: set[str] | None = None,
    ):
        runner = GPUModelRunner.__new__(GPUModelRunner)
        runner.kv_connector = NO_OP_KV_CONNECTOR
        runner.draft_tokens_handler = SimpleNamespace(begin_step=lambda _so: None)
        runner.update_pp_decode_requests = lambda _has: None
        runner.finish_requests = lambda _so: None
        runner.free_states = lambda _so: None
        runner.add_requests = lambda _so: None
        runner.update_requests = lambda _so: None
        runner.encoder_cache = encoder_cache
        runner._mm_req_ids = mm_req_ids
        runner.aux_output_connector = None
        runner.ec_connector = NO_OP_EC_CONNECTOR
        runner.block_tables = bt
        runner.gather_batch_req_state = lambda _so, _dummy: (
            SimpleNamespace(
                req_ids=["r0"],
                num_tokens=1,
                decode_graph_eligible=True,
            ),
            1,
        )
        runner.pcp_manager = None
        runner.lora_config = None
        runner.is_encoder_decoder = False
        runner.cudagraph_manager = None
        runner.parallel_config = ParallelConfig()
        runner.ubatch_runner = object()
        runner.decode_query_len = 1
        runner.model_config = SimpleNamespace(
            is_mm_prefix_lm=is_mm_prefix_lm,
            supports_multimodal_inputs=supports_mm,
        )
        runner.model_state = model_state
        return runner

    so = SchedulerOutput.make_empty()
    so.num_scheduled_tokens = {"r0": 1}
    so.total_num_scheduled_tokens = 1

    # 1. Pure-text batch on is_mm_prefix_lm=True -> FULL/PIECEWISE allowed!
    pure_text_runner = _make_runner(
        model_state=SimpleNamespace(mm_prefix_ranges={"r0": [], "other_mm": [(0, 16)]}),
        encoder_cache=SimpleNamespace(
            mm_features={"r0": [], "other_mm": [object()]},
            update_encoder_inputs=lambda *_a: None,
        ),
        mm_req_ids={"other_mm"},
    )
    pure_text_runner.execute_model(so)
    assert captured_calls[-1]["need_eager"] is False
    assert captured_calls[-1]["allow_ubatching"] is False

    # 2. Active bidirectional mm_prefix_ranges in current batch -> eager!
    active_ranges_runner = _make_runner(
        model_state=SimpleNamespace(mm_prefix_ranges={"r0": [(4, 20)]}),
        mm_req_ids=set(),
    )
    active_ranges_runner.execute_model(so)
    assert captured_calls[-1]["need_eager"] is True

    # 3. Active scheduled_encoder_inputs -> eager!
    so_enc = SchedulerOutput.make_empty()
    so_enc.num_scheduled_tokens = {"r0": 1}
    so_enc.total_num_scheduled_tokens = 1
    so_enc.scheduled_encoder_inputs = {"r0": [0]}
    pure_text_runner.execute_model(so_enc)
    assert captured_calls[-1]["need_eager"] is True

    # 4. Active non-vision multimodal request tracked in _mm_req_ids on EVERY
    # PP rank (even when encoder_cache is None on non-first PP rank!) -> eager!
    active_pp_mm_runner = _make_runner(
        model_state=SimpleNamespace(mm_prefix_ranges={"r0": []}),
        encoder_cache=None,
        mm_req_ids={"r0"},
    )
    active_pp_mm_runner.execute_model(so)
    assert captured_calls[-1]["need_eager"] is True

    # 5. Active PrefixLMMixin blocks -> eager!
    active_blocks_runner = _make_runner(
        model_state=SimpleNamespace(
            mm_prefix_ranges={"r0": []}, blocks={"r0": [(0, 8)]}
        ),
        mm_req_ids=set(),
    )
    active_blocks_runner.execute_model(so)
    assert captured_calls[-1]["need_eager"] is True

    # 6. Fail-closed when req_id is missing or malformed (e.g. None) in
    # mm_prefix_ranges, or model_state / mm_prefix_ranges / _mm_req_ids is
    # uninspectable!
    missing_req_runner = _make_runner(
        model_state=SimpleNamespace(mm_prefix_ranges={}),
        mm_req_ids=set(),
    )
    missing_req_runner.execute_model(so)
    assert captured_calls[-1]["need_eager"] is True

    malformed_none_runner = _make_runner(
        model_state=SimpleNamespace(mm_prefix_ranges={"r0": None}),
        mm_req_ids=set(),
    )
    malformed_none_runner.execute_model(so)
    assert captured_calls[-1]["need_eager"] is True

    uninspectable_runner = _make_runner(model_state=None, mm_req_ids=set())
    uninspectable_runner.execute_model(so)
    assert captured_calls[-1]["need_eager"] is True

    custom_state_runner = _make_runner(model_state=SimpleNamespace(), mm_req_ids=set())
    custom_state_runner.execute_model(so)
    assert captured_calls[-1]["need_eager"] is True

    missing_mm_set_runner = _make_runner(
        model_state=SimpleNamespace(mm_prefix_ranges={"r0": []}),
        mm_req_ids=None,
    )
    missing_mm_set_runner.execute_model(so)
    assert captured_calls[-1]["need_eager"] is True

    # 7. Non-mm_prefix_lm model stays fast even without model_state
    non_mm_runner = _make_runner(is_mm_prefix_lm=False, model_state=None)
    non_mm_runner.execute_model(so)
    assert captured_calls[-1]["need_eager"] is False


def test_block_tables_warmup_sparse_kv_kernels_cpu_and_launch_coverage(monkeypatch):
    """BlockTables.warmup_sparse_kv_kernels skips cleanly on CPU and, when on
    CUDA/ROCm, pre-compiles _prepare_group_seq_lens_kernel,
    _gather_block_tables_kernel, and _compute_slot_mappings_kernel for both
    HAS_KV_POS_SKIP=False and HAS_KV_POS_SKIP=True."""
    import vllm.v1.worker.gpu.block_table as bt_mod

    bt = _make_cpu_block_tables(
        num_groups=2,
        max_num_reqs=4,
        max_num_tokens=32,
        max_num_blocks=8,
        persistent_group_seq_lens_groups=(1,),
    )
    # CPU device -> clean 0-launch no-op
    assert bt.warmup_sparse_kv_kernels() == 0

    # Verify do_not_specialize on _prepare_group_seq_lens_kernel covers strides
    # (inspect decorator source when Triton placeholder is active on CPU-only host).
    if bt_mod.HAS_TRITON:
        dns = set(
            getattr(bt_mod._prepare_group_seq_lens_kernel, "do_not_specialize", ())
        )
        assert {
            "num_reqs",
            "num_reqs_padded",
            "kv_pos_skip_stride",
            "out_stride",
        } <= dns
    else:
        import inspect

        src = inspect.getsource(bt_mod._prepare_group_seq_lens_kernel)
        for param in (
            "num_reqs",
            "num_reqs_padded",
            "kv_pos_skip_stride",
            "out_stride",
        ):
            assert f'"{param}"' in src

    # Exercise GPU launch matrix via fake CUDA tensors + recording Triton stubs
    launches: list[tuple[str, tuple[int, ...], dict[str, object]]] = []

    def _make_stub(name: str):
        class _Stub:
            def __getitem__(self, grid):
                def _call(*_args, **kwargs):
                    launches.append((name, grid, dict(kwargs)))

                return _call

        return _Stub()

    monkeypatch.setattr(bt_mod, "HAS_TRITON", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        bt_mod, "_prepare_group_seq_lens_kernel", _make_stub("prepare_gsl")
    )
    monkeypatch.setattr(bt_mod, "_gather_block_tables_kernel", _make_stub("gather_bt"))
    monkeypatch.setattr(
        bt_mod, "_compute_slot_mappings_kernel", _make_stub("compute_slots")
    )

    bt.has_sliding_window_groups = True
    bt.block_tables = [
        SimpleNamespace(gpu=torch.zeros((4, 8), dtype=torch.int32)) for _ in range(2)
    ]
    bt.block_table_ptrs = torch.zeros((2,), dtype=torch.uint64)
    bt.block_table_strides = torch.tensor([8, 8], dtype=torch.int64)
    bt.num_blocks = SimpleNamespace(gpu=torch.zeros((2, 4), dtype=torch.int32))
    bt.sliding_window_reach = torch.tensor([0, 128], dtype=torch.int32)
    bt.block_sizes_tensor = torch.tensor([16, 16], dtype=torch.int32)
    bt.slot_mapping_enabled = torch.tensor([True, True], dtype=torch.bool)
    bt.dcp_sharded = torch.tensor([True, True], dtype=torch.bool)
    bt.device = SimpleNamespace(type="cuda")  # type: ignore[assignment]
    orig_zeros = torch.zeros
    orig_ones = torch.ones
    orig_tensor = torch.tensor
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda *a, device=None, **kw: orig_zeros(*a, device="cpu", **kw),
    )
    monkeypatch.setattr(
        torch,
        "ones",
        lambda *a, device=None, **kw: orig_ones(*a, device="cpu", **kw),
    )
    monkeypatch.setattr(
        torch,
        "tensor",
        lambda *a, device=None, **kw: orig_tensor(*a, device="cpu", **kw),
    )
    monkeypatch.setattr(
        bt_mod,
        "make_slot_mappings",
        lambda ng, nt, _dev: orig_zeros((ng, nt), dtype=torch.int64, device="cpu"),
    )

    count = bt.warmup_sparse_kv_kernels()
    assert count == 8
    assert len(launches) == 8
    assert {
        kw["HAS_KV_POS_SKIP"] for name, _g, kw in launches if name == "prepare_gsl"
    } == {False, True}
    assert {
        (kw["MASK_SLIDING_WINDOW"], kw["HAS_KV_POS_SKIP"])
        for name, _g, kw in launches
        if name == "gather_bt"
    } == {(False, False), (False, True), (True, False), (True, True)}
    assert {
        kw["HAS_KV_POS_SKIP"] for name, _g, kw in launches if name == "compute_slots"
    } == {False, True}
