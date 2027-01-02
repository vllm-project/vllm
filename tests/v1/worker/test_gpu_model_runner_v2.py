# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
from collections.abc import Generator
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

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
from vllm.v1.worker.gpu.async_utils import async_copy_to_np
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.ec_connector import NO_OP_EC_CONNECTOR
from vllm.v1.worker.gpu.input_batch import InputBuffers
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
    monkeypatch,
    batch_desc,
    tokens_per_req,
    max_model_len,
    max_num_reqs,
    *,
    av_calibration_depth: int = 0,
    input_buffers: InputBuffers | None = None,
    **kwargs,
):
    runner = Mock(
        lora_config=None,
        is_encoder_decoder=False,
        pcp_manager=None,
        max_model_len=max_model_len,
        max_num_reqs=max_num_reqs,
        vocab_size=32,
        _av_calibration_depth=av_calibration_depth,
        input_buffers=input_buffers
        if input_buffers is not None
        else InputBuffers(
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


def test_av_calibration_padding_mask_contract(monkeypatch):
    """AV calibration activates logical target tokens while preserving genuine
    graph padding, without affecting runtime idle DP runs (even when
    randomize_inputs=True) or memory profiling."""
    # Uniform decode graph whose capacity (10) leaves 2 genuine padding tokens
    # beyond 2 uniform requests x 4 tokens = 8 logical tokens.
    uniform_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=10,
        num_reqs=10,
        uniform_token_count=4,
        max_query_len=4,
    )
    shared_buffers = InputBuffers(
        max_num_reqs=12, max_num_tokens=12, device=torch.device("cpu")
    )

    # 1. AV calibration activates only logical prefix [:8] on the static buffer,
    #    keeping the 2 genuine graph padding rows masked as True.
    cal_batch = _build_dummy_batch(
        monkeypatch,
        uniform_desc,
        [4, 4],
        max_model_len=1024,
        max_num_reqs=12,
        av_calibration_depth=1,
        input_buffers=shared_buffers,
        num_dummy_reqs=2,
    )
    assert cal_batch.num_tokens == 8
    assert cal_batch.num_tokens_after_padding == 10
    assert cal_batch.is_padding.data_ptr() == shared_buffers.is_padding.data_ptr()
    assert cal_batch.is_padding.tolist() == [False] * 8 + [True] * 2

    # 1b. Varlen FULL graph (num_tokens=8, num_dummy_reqs=2, num_reqs=8):
    #     all 8 logical tokens active while preserving padded request count.
    varlen_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=8,
        num_reqs=8,
        max_query_len=4,
    )
    varlen_batch = _build_dummy_batch(
        monkeypatch,
        varlen_desc,
        [4, 4],
        max_model_len=1024,
        max_num_reqs=12,
        av_calibration_depth=1,
        input_buffers=shared_buffers,
        num_dummy_reqs=2,
    )
    assert varlen_batch.num_reqs == 2
    assert varlen_batch.num_reqs_after_padding == 8
    assert varlen_batch.is_padding.data_ptr() == shared_buffers.is_padding.data_ptr()
    assert varlen_batch.is_padding.tolist() == [False] * 8

    # 2. Runtime idle DP run on the same static buffer keeps every row masked
    #    both with and without randomize_inputs=True.
    for randomize in (False, True):
        idle_batch = _build_dummy_batch(
            monkeypatch,
            uniform_desc,
            [4],
            max_model_len=1024,
            max_num_reqs=12,
            av_calibration_depth=0,
            input_buffers=shared_buffers,
            randomize_inputs=randomize,
        )
        assert idle_batch.is_padding.data_ptr() == shared_buffers.is_padding.data_ptr()
        assert idle_batch.is_padding.tolist() == [True] * 10

    # 3. Second AV calibration (e.g. extensible-KV recalibration) flips the
    #    same buffer back to logical-active without recapturing.
    recalibrated_batch = _build_dummy_batch(
        monkeypatch,
        uniform_desc,
        [4, 4],
        max_model_len=1024,
        max_num_reqs=12,
        av_calibration_depth=1,
        input_buffers=shared_buffers,
        num_dummy_reqs=2,
    )
    assert (
        recalibrated_batch.is_padding.data_ptr() == shared_buffers.is_padding.data_ptr()
    )
    assert recalibrated_batch.is_padding.tolist() == [False] * 8 + [True] * 2

    # 4. Memory profiling (is_profile=True) preserves all-False behavior.
    prof_batch = _build_dummy_batch(
        monkeypatch,
        uniform_desc,
        [4, 4],
        max_model_len=1024,
        max_num_reqs=12,
        av_calibration_depth=0,
        input_buffers=shared_buffers,
        is_profile=True,
    )
    assert prof_batch.is_padding.tolist() == [False] * 10

    # 5. Bare Mock runner without integer _av_calibration_depth must NOT
    #    evaluate truthy and leak AV routing into unrelated dummy runs.
    bare_runner = Mock(
        lora_config=None,
        is_encoder_decoder=False,
        pcp_manager=None,
        max_model_len=1024,
        max_num_reqs=12,
        input_buffers=shared_buffers,
    )
    bare_runner.gather_batch_req_state = partial(
        GPUModelRunner.gather_batch_req_state, bare_runner
    )
    bare_seen = []

    def stop_bare(input_batch, *args):
        bare_seen.append(input_batch)
        raise _StopAfterDummyBatch

    bare_runner.prepare_dummy_attn.side_effect = stop_bare
    monkeypatch.setattr(
        model_runner_module,
        "dispatch_cg_and_sync_dp",
        Mock(return_value=(uniform_desc, None)),
    )
    sched = SchedulerOutput.make_empty()
    sched.num_scheduled_tokens = {"_dummy_req_0": 4}
    sched.total_num_scheduled_tokens = 4
    with pytest.raises(_StopAfterDummyBatch):
        GPUModelRunner.execute_model(bare_runner, sched, dummy_run=True)
    assert bare_seen[0].is_padding.tolist() == [True] * 10


def test_profile_adaptive_verification_context_scoping_and_unwind():
    """profile_adaptive_verification scopes _in_av_calibration across all
    profiled batches, restores depth on nested calls/exceptions, and preserves
    batch kwargs without setting randomize_inputs."""
    runner = GPUModelRunner.__new__(GPUModelRunner)
    assert runner._in_av_calibration is False

    # Nested context & exception unwinding.
    with runner._adaptive_verification_profile_context():
        assert runner._in_av_calibration is True
        with runner._adaptive_verification_profile_context():
            assert runner._in_av_calibration is True
        assert runner._in_av_calibration is True
    assert runner._in_av_calibration is False

    with (
        pytest.raises(RuntimeError, match="boom"),
        runner._adaptive_verification_profile_context(),
    ):
        assert runner._in_av_calibration is True
        raise RuntimeError("boom")
    assert runner._in_av_calibration is False

    # End-to-end profile_adaptive_verification scoping across initial and
    # second (recalibration) invocations.
    batches = [
        {"num_tokens": 8, "num_reqs": 2, "context_len": 1024},
        {"num_tokens": 8, "num_reqs": 2, "context_len": 8192},
    ]
    recorded: list[tuple[bool, dict]] = []
    timings_obj = [object()]
    runner.cudagraph_manager = Mock(captured_token_counts=Mock(return_value=[8]))
    runner.adaptive_verification = Mock(
        batches_to_profile=Mock(return_value=batches),
        set_initial_cost_curves=Mock(),
    )
    runner.step_timing = Mock()
    runner.step_timing.collect.side_effect = [
        contextlib.nullcontext(timings_obj),
        contextlib.nullcontext(timings_obj),
    ]

    def fake_dummy_run(**kwargs):
        recorded.append((runner._in_av_calibration, kwargs))

    runner._dummy_run = fake_dummy_run  # type: ignore[method-assign]

    for _ in range(2):
        runner.profile_adaptive_verification()
        assert runner._in_av_calibration is False

    assert recorded == [
        (
            True,
            {"num_tokens": 8, "num_reqs": 2, "context_len": 1024, "skip_eplb": True},
        ),
        (
            True,
            {"num_tokens": 8, "num_reqs": 2, "context_len": 8192, "skip_eplb": True},
        ),
        (
            True,
            {"num_tokens": 8, "num_reqs": 2, "context_len": 1024, "skip_eplb": True},
        ),
        (
            True,
            {"num_tokens": 8, "num_reqs": 2, "context_len": 8192, "skip_eplb": True},
        ),
    ]
    assert runner.adaptive_verification.set_initial_cost_curves.call_count == 2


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
