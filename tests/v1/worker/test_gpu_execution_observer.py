# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import vllm.v1.worker.gpu.model_runner as model_runner_module
import vllm.v1.worker.gpu.spec_decode.autoregressive.speculator as ar_spec_module
import vllm.v1.worker.gpu.spec_decode.dflash.speculator as dflash_spec_module
import vllm.v1.worker.gpu.spec_decode.extract_hidden_states as extract_hs_module
import vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator as mm_mtp_module
import vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator as standalone_ar_module
import vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator as td_ar_module
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.execution_observer import (
    ExecutionEvent,
    ExecutionObserverManager,
    ForwardBeginMetadata,
    ProposalEndMetadata,
    VerificationEndMetadata,
)
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.extract_hidden_states import (
    ExtractHiddenStatesSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (
    MultiModuleMTPSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import (
    StandaloneARSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)
from vllm.v1.worker.gpu_worker import Worker


def _make_input_batch(
    req_ids: list[str],
    token_ids: list[int],
    positions: list[int],
    query_lens: list[int],
    seq_lens: list[int],
    *,
    num_tokens_after_padding: int | None = None,
    num_reqs_after_padding: int | None = None,
    num_draft_tokens_per_req: list[int] | None = None,
    idx_mapping: list[int] | None = None,
) -> InputBatch:
    num_reqs = len(req_ids)
    num_tokens = len(token_ids)
    num_tokens_padded = max(num_tokens, num_tokens_after_padding or num_tokens)
    num_reqs_padded = max(num_reqs, num_reqs_after_padding or num_reqs)

    buffers = InputBuffers(
        max_num_reqs=max(num_reqs_padded, 4),
        max_num_tokens=max(num_tokens_padded, 16),
        device=torch.device("cpu"),
    )
    buffers.input_ids[:num_tokens] = torch.tensor(token_ids, dtype=torch.int32)
    buffers.positions[:num_tokens] = torch.tensor(positions, dtype=torch.int64)
    buffers.is_padding[:num_tokens].fill_(False)
    buffers.is_padding[num_tokens:num_tokens_padded].fill_(True)

    qsl_np = np.zeros(num_reqs_padded + 1, dtype=np.int32)
    np.cumsum(np.array(query_lens, dtype=np.int32), out=qsl_np[1 : num_reqs + 1])
    qsl_np[num_reqs + 1 :] = num_tokens
    buffers.query_start_loc[: num_reqs_padded + 1].copy_(torch.from_numpy(qsl_np))

    buffers.seq_lens[:num_reqs] = torch.tensor(seq_lens, dtype=torch.int32)
    buffers.seq_lens[num_reqs:num_reqs_padded].zero_()

    idx_list = idx_mapping if idx_mapping is not None else list(range(num_reqs))
    idx_mapping_np = np.array(idx_list, dtype=np.intp)
    idx_mapping_t = torch.tensor(idx_list, dtype=torch.int64)

    drafts_np = (
        np.array(num_draft_tokens_per_req, dtype=np.int32)
        if num_draft_tokens_per_req is not None
        else None
    )
    total_drafts = int(drafts_np.sum()) if drafts_np is not None else 0
    num_logits_per_req = (
        drafts_np + 1 if drafts_np is not None else np.ones(num_reqs, dtype=np.int32)
    )
    cu_num_logits_np = np.zeros(num_reqs + 1, dtype=np.int32)
    np.cumsum(num_logits_per_req, out=cu_num_logits_np[1:])
    cu_num_logits = torch.from_numpy(cu_num_logits_np.copy())

    seq_lens_upper = torch.zeros(num_reqs_padded, dtype=torch.int32)
    seq_lens_upper[:num_reqs] = torch.tensor(seq_lens, dtype=torch.int32)

    return InputBatch(
        req_ids=list(req_ids),
        num_reqs=num_reqs,
        num_reqs_after_padding=num_reqs_padded,
        idx_mapping=idx_mapping_t,
        idx_mapping_np=idx_mapping_np,
        expanded_idx_mapping=idx_mapping_t,
        expanded_local_pos=torch.zeros(int(cu_num_logits_np[-1]), dtype=torch.int32),
        num_scheduled_tokens=np.array(query_lens, dtype=np.int32),
        num_tokens=num_tokens,
        num_tokens_after_padding=num_tokens_padded,
        num_draft_tokens=total_drafts,
        num_draft_tokens_per_req=drafts_np,
        query_start_loc=buffers.query_start_loc[: num_reqs_padded + 1],
        query_start_loc_np=qsl_np,
        seq_lens=buffers.seq_lens[:num_reqs_padded],
        seq_lens_cpu_upper_bound=seq_lens_upper,
        dcp_local_seq_lens=None,
        num_computed_tokens_np=np.zeros(num_reqs, dtype=np.int32),
        prefill_len_np=np.zeros(num_reqs, dtype=np.int32),
        num_computed_prefill_tokens_np=np.zeros(num_reqs, dtype=np.int32),
        is_prefilling_np=np.zeros(num_reqs, dtype=np.bool_),
        has_prefill=False,
        decode_graph_eligible=True,
        input_ids=buffers.input_ids[:num_tokens_padded],
        positions=buffers.positions[:num_tokens_padded],
        is_padding=buffers.is_padding[:num_tokens_padded],
        logits_indices=torch.arange(int(cu_num_logits_np[-1]), dtype=torch.int64),
        cu_num_logits=cu_num_logits,
        cu_num_logits_np=cu_num_logits_np,
        has_structured_output_reqs=False,
        prompt_lens=None,
    )


def _make_target_runner(
    monkeypatch,
    *,
    input_batch: InputBatch,
    cg_mode: CUDAGraphMode,
    speculative_method: str | None = "eagle",
    inputs_embeds: torch.Tensor | None = None,
    call_log: list[str] | None = None,
) -> GPUModelRunner:
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.execution_observer = ExecutionObserverManager()
    runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0)
    )
    runner.parallel_config = runner.vllm_config.parallel_config
    runner.model_config = SimpleNamespace()
    runner.speculative_config = (
        SimpleNamespace(method=speculative_method)
        if speculative_method is not None
        else None
    )
    runner.lora_config = None
    runner.aux_output_connector = None
    runner.encoder_cache = None
    runner.pcp_manager = None
    runner.pp_handler = None
    runner.ubatch_runner = None
    runner.adaptive_verification = None
    runner.is_encoder_decoder = False
    runner.is_first_pp_rank = True
    runner.is_last_pp_rank = True
    runner.use_aux_hidden_state_outputs = False
    runner.uses_inputs_embeds = inputs_embeds is not None
    runner.supports_mm_inputs = False
    runner.dcp_size = 1
    runner.dcp_rank = 0
    runner.cp_interleave = 1
    runner.max_model_len = 128
    runner.max_num_reqs = 8
    runner.max_num_tokens = 32
    runner.vocab_size = 64
    runner.num_speculative_steps = 3 if speculative_method else 0
    runner.decode_query_len = 4 if speculative_method else 1
    runner.input_buffers = InputBuffers(8, 32, torch.device("cpu"))
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    runner.attn_groups = []
    runner.req_states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=torch.zeros(8, dtype=torch.int32)),
        req_id_to_index={r: i for i, r in enumerate(input_batch.req_ids)},
    )
    runner.draft_tokens_handler = SimpleNamespace(begin_step=lambda *_: None)
    runner.kv_connector = SimpleNamespace(
        handle_preemptions=lambda *_: None,
        pre_forward=lambda *_, **__: None,
        finish_forward=lambda: None,
        set_disabled=lambda *_: None,
    )
    runner.ec_connector = SimpleNamespace(maybe_get_output=lambda *_: nullcontext(None))
    runner.block_tables = SimpleNamespace(apply_staged_writes=lambda: None)
    runner.eplb = SimpleNamespace(
        prepare_forward=lambda *_, **__: None,
        suppress=lambda: nullcontext(),
        step=lambda *_, **__: None,
    )
    runner.step_timing = SimpleNamespace(
        record_batch=lambda *_, **__: None,
        forward_start=lambda: None,
        forward_end=lambda: None,
        drafter_start=lambda: None,
        drafter_end=lambda: None,
    )
    runner.speculator = None
    runner.execute_model_state = None

    hidden_out = torch.zeros(input_batch.num_tokens_after_padding, 4)

    def fake_model(**kwargs):
        if call_log is not None:
            call_log.append("target_model_eager")
        return hidden_out

    runner.model = fake_model

    def run_fullgraph(desc):
        if call_log is not None:
            call_log.append("target_model_fullgraph")
        return hidden_out

    def run_pw_graph(model, model_inputs):
        if call_log is not None:
            call_log.append("target_model_pwgraph")
        return hidden_out

    runner.cudagraph_manager = SimpleNamespace(
        run_fullgraph=run_fullgraph,
        run_pw_graph=run_pw_graph,
    )
    runner.model_state = SimpleNamespace(
        preprocess_state=lambda *_, **__: None,
        prepare_attn=lambda *_, **__: {},
        prepare_inputs=lambda *_, **__: {},
        prepare_inputs_embeds=lambda *_, **__: inputs_embeds,
        dummy_inputs_embeds=lambda *_, **__: inputs_embeds,
        num_new_sampled_tokens_per_step=1,
    )

    batch_req_state = SimpleNamespace(
        req_ids=input_batch.req_ids,
        num_scheduled_tokens=input_batch.num_scheduled_tokens,
        num_tokens=input_batch.num_tokens,
        num_draft_tokens_np=input_batch.num_draft_tokens_per_req,
        idx_mapping_np=input_batch.idx_mapping_np,
        is_prefilling_np=input_batch.is_prefilling_np,
        has_prefill=input_batch.has_prefill,
        decode_graph_eligible=input_batch.decode_graph_eligible,
    )
    runner.update_pp_decode_requests = lambda *_: None
    runner.finish_requests = lambda *_: None
    runner.free_states = lambda *_: None
    runner.add_requests = lambda *_: None
    runner.update_requests = lambda *_: None
    runner.gather_batch_req_state = lambda *_: (batch_req_state, None)
    runner.prepare_inputs = lambda *_: input_batch
    runner.prepare_attn = lambda *_: ((), torch.zeros(1, 1, dtype=torch.int64))
    runner.prepare_dummy_attn = lambda *_, **__: (
        (),
        torch.zeros(1, 1, dtype=torch.int64),
    )

    batch_desc = BatchExecutionDescriptor(
        cg_mode=cg_mode,
        num_tokens=input_batch.num_tokens_after_padding,
        num_reqs=(
            input_batch.num_reqs_after_padding
            if cg_mode == CUDAGraphMode.FULL
            else None
        ),
    )
    monkeypatch.setattr(
        model_runner_module,
        "dispatch_cg_and_sync_dp",
        lambda *_, **__: (batch_desc, None),
    )
    monkeypatch.setattr(
        model_runner_module,
        "build_slot_mappings_by_layer",
        lambda *_, **__: {},
    )
    monkeypatch.setattr(
        model_runner_module,
        "set_forward_context",
        lambda *_, **__: nullcontext(),
    )
    monkeypatch.setattr(
        model_runner_module,
        "requires_raw_input_tokens",
        lambda *_: False,
    )
    return runner


def _make_scheduler_output(input_batch: InputBatch) -> SchedulerOutput:
    sched = SchedulerOutput.make_empty()
    sched.num_scheduled_tokens = {
        req_id: int(n)
        for req_id, n in zip(input_batch.req_ids, input_batch.num_scheduled_tokens)
    }
    sched.total_num_scheduled_tokens = input_batch.num_tokens
    sched.num_spec_tokens_to_schedule = 3
    return sched


# ---------------------------------------------------------------------------
# Registration, unregistration, handles, and worker delegation
# ---------------------------------------------------------------------------


def test_observer_registration_ordering_and_unregistration():
    manager = ExecutionObserverManager()
    assert not manager.enabled

    with pytest.raises(TypeError, match="callable"):
        manager.register("not_callable")  # type: ignore[arg-type]

    seen: list[tuple[str, int]] = []

    def obs_a(event: ExecutionEvent) -> None:
        seen.append(("a", event.execution_id))

    def obs_b(event: ExecutionEvent) -> None:
        seen.append(("b", event.execution_id))

    handle_a = manager.register(obs_a)
    handle_b = manager.register(obs_b)
    assert manager.enabled
    assert handle_a.active and handle_b.active

    manager.emit_forward_begin(
        model_role="target",
        mode=CUDAGraphMode.NONE,
        phase="target",
        speculative_method=None,
        draft_step=None,
        num_reqs=1,
        valid_rows=1,
        total_rows=1,
        request_ids=("r0",),
        input_ids=None,
        inputs_embeds=None,
        positions=None,
        seq_lens=None,
        query_offsets=None,
    )
    assert seen == [("a", 1), ("b", 1)]

    # Remove via handle (idempotent).
    assert handle_a.remove() is True
    assert handle_a.remove() is False
    assert not handle_a.active
    assert manager.enabled

    manager.emit_forward_begin(
        model_role="target",
        mode=CUDAGraphMode.NONE,
        phase="target",
        speculative_method=None,
        draft_step=None,
        num_reqs=1,
        valid_rows=1,
        total_rows=1,
        request_ids=("r0",),
        input_ids=None,
        inputs_embeds=None,
        positions=None,
        seq_lens=None,
        query_offsets=None,
    )
    assert seen == [("a", 1), ("b", 1), ("b", 2)]

    # Remove via callable unregister.
    assert manager.unregister(obs_b) is True
    assert manager.unregister(obs_b) is False
    assert not handle_b.active
    assert not manager.enabled


def test_observer_context_manager_and_self_unregistration():
    manager = ExecutionObserverManager()
    events: list[int] = []
    holder: dict[str, object] = {}

    def one_shot(event: ExecutionEvent) -> None:
        events.append(event.execution_id)
        assert holder["handle"].remove() is True  # type: ignore[union-attr]

    holder["handle"] = manager.register(one_shot)
    for _ in range(3):
        manager.emit_forward_begin(
            model_role="target",
            mode=CUDAGraphMode.NONE,
            phase="target",
            speculative_method=None,
            draft_step=None,
            num_reqs=1,
            valid_rows=1,
            total_rows=1,
            request_ids=("r0",),
            input_ids=None,
            inputs_embeds=None,
            positions=None,
            seq_lens=None,
            query_offsets=None,
        )
    assert events == [1]
    assert not manager.enabled

    # Context manager removes even on exception.
    with (
        pytest.raises(RuntimeError, match="boom"),
        manager.register(lambda e: events.append(e.execution_id)) as handle,
    ):
        assert handle.active and manager.enabled
        raise RuntimeError("boom")
    assert not handle.active
    assert not manager.enabled


def test_worker_delegates_execution_observer_registration():
    worker = Worker.__new__(Worker)
    worker.model_runner = None
    with pytest.raises(RuntimeError, match="not initialized"):
        worker.register_execution_observer(lambda _: None)
    assert worker.unregister_execution_observer(lambda _: None) is False

    worker.model_runner = SimpleNamespace()  # type: ignore[assignment]
    with pytest.raises(NotImplementedError, match="does not support"):
        worker.register_execution_observer(lambda _: None)
    assert worker.unregister_execution_observer(lambda _: None) is False

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.speculator = SimpleNamespace(execution_observer=None)
    worker.model_runner = runner

    recorded: list[ExecutionEvent] = []
    handle = worker.register_execution_observer(recorded.append)
    assert runner.execution_observer.enabled
    assert runner.speculator.execution_observer is runner.execution_observer
    assert worker.unregister_execution_observer(handle) is True
    assert not runner.execution_observer.enabled


# ---------------------------------------------------------------------------
# Zero-observer fast path
# ---------------------------------------------------------------------------


def test_zero_observer_fast_path_skips_all_emission_and_tracking(monkeypatch):
    input_batch = _make_input_batch(
        req_ids=["req_0", "req_1"],
        token_ids=[10, 11, 20, 21],
        positions=[0, 1, 0, 1],
        query_lens=[2, 2],
        seq_lens=[2, 2],
        num_draft_tokens_per_req=[1, 1],
    )
    runner = _make_target_runner(
        monkeypatch, input_batch=input_batch, cg_mode=CUDAGraphMode.NONE
    )
    real_observer = runner.execution_observer
    spy = Mock(wraps=real_observer)
    spy.enabled = False
    spy.has_pending_proposals = False
    runner.execution_observer = spy
    spec = _make_target_dependent_ar_speculator(monkeypatch, spy, num_spec_steps=3)

    runner.execute_model(_make_scheduler_output(input_batch))
    _wire_sample_tokens_runner(
        monkeypatch,
        runner,
        spec,
        num_sampled=torch.tensor([2, 1], dtype=torch.int32),
        num_rejected=torch.tensor([0, 1], dtype=torch.int32),
        num_spec_tokens=3,
    )
    runner.sample_tokens(None)

    spy.emit_target_forward_begin.assert_not_called()
    spy.emit_forward_begin.assert_not_called()
    spy.emit_verification_end.assert_not_called()
    spy.emit_proposal_end.assert_not_called()
    assert real_observer._next_execution_id == 0
    assert real_observer._next_proposal_id == 0
    assert not real_observer._pending_proposal_id_by_req


# ---------------------------------------------------------------------------
# Target forward metadata accuracy (NONE, PIECEWISE, FULL) & borrowed tensors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cg_mode",
    [CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL],
)
def test_target_forward_begin_metadata_and_borrowed_tensors(monkeypatch, cg_mode):
    input_batch = _make_input_batch(
        req_ids=["req_a", "req_b"],
        token_ids=[101, 102, 201],
        positions=[5, 6, 9],
        query_lens=[2, 1],
        seq_lens=[7, 10],
        num_tokens_after_padding=4,
        num_reqs_after_padding=4 if cg_mode == CUDAGraphMode.FULL else 2,
    )
    call_log: list[str] = []
    runner = _make_target_runner(
        monkeypatch,
        input_batch=input_batch,
        cg_mode=cg_mode,
        speculative_method="eagle3",
        call_log=call_log,
    )
    events: list[ExecutionEvent] = []

    def observe(event: ExecutionEvent) -> None:
        call_log.append(f"event:{event.kind}")
        events.append(event)

    runner.register_execution_observer(observe)
    runner.execute_model(_make_scheduler_output(input_batch))

    assert len(events) == 1
    assert call_log[0] == "event:forward_begin"
    assert len(call_log) == 2

    event = events[0]
    assert event.kind == "forward_begin"
    assert event.execution_id == 1
    meta = event.metadata
    assert isinstance(meta, ForwardBeginMetadata)
    assert meta.model_role == "target"
    assert meta.mode == cg_mode
    assert meta.phase == "target"
    assert meta.speculative_method == "eagle3"
    assert meta.draft_step is None
    assert meta.num_reqs == 2
    assert meta.valid_rows == 3
    assert meta.total_rows == 4
    assert meta.request_ids == ("req_a", "req_b")
    assert meta.inputs_embeds is None
    assert meta.input_ids is not None
    assert meta.positions is not None
    assert meta.seq_lens is not None
    assert meta.query_offsets is not None
    assert meta.is_padding is not None

    # Borrowed read-only views (no tensor copies).
    assert meta.input_ids.data_ptr() == input_batch.input_ids.data_ptr()
    assert meta.positions.data_ptr() == input_batch.positions.data_ptr()
    assert meta.seq_lens.data_ptr() == input_batch.seq_lens.data_ptr()
    assert meta.query_offsets.data_ptr() == input_batch.query_start_loc.data_ptr()
    assert meta.is_padding.data_ptr() == input_batch.is_padding.data_ptr()
    assert meta.input_ids[: meta.valid_rows].tolist() == [101, 102, 201]
    assert meta.positions[: meta.valid_rows].tolist() == [5, 6, 9]
    assert meta.query_offsets[: meta.num_reqs + 1].tolist() == [0, 2, 3]
    assert meta.seq_lens[: meta.num_reqs].tolist() == [7, 10]
    assert meta.is_padding.tolist() == [False, False, False, True]


def test_target_forward_begin_exposes_inputs_embeds(monkeypatch):
    input_batch = _make_input_batch(
        req_ids=["mm_req"],
        token_ids=[1, 2],
        positions=[0, 1],
        query_lens=[2],
        seq_lens=[2],
    )
    embeds = torch.randn(2, 8)
    runner = _make_target_runner(
        monkeypatch,
        input_batch=input_batch,
        cg_mode=CUDAGraphMode.NONE,
        speculative_method=None,
        inputs_embeds=embeds,
    )
    events: list[ExecutionEvent] = []
    runner.register_execution_observer(events.append)
    runner.execute_model(_make_scheduler_output(input_batch))

    assert len(events) == 1
    meta = events[0].metadata
    assert isinstance(meta, ForwardBeginMetadata)
    assert meta.input_ids is None
    assert meta.inputs_embeds is embeds


# ---------------------------------------------------------------------------
# Multi-iteration ordering, target vs draft isolation, and proposal correlation
# ---------------------------------------------------------------------------


class _ConcreteTargetDependentARSpeculator(TargetDependentARSpeculator):
    def load_draft_model(self, target_model, target_attn_layer_names):
        raise NotImplementedError


def _make_target_dependent_ar_speculator(
    monkeypatch,
    observer: ExecutionObserverManager,
    *,
    num_spec_steps: int = 3,
    decode_cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    supports_fused_decode: bool = False,
    prefill_cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    call_log: list[str] | None = None,
) -> TargetDependentARSpeculator:
    spec = object.__new__(_ConcreteTargetDependentARSpeculator)
    spec.execution_observer = observer
    spec.method = "eagle"
    spec.num_speculative_steps = num_spec_steps
    spec.max_num_reqs = 8
    spec.max_num_tokens = 32
    spec.max_model_len_gpu = torch.tensor(128, dtype=torch.int32)
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=128),
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
    )
    spec.dp_size = 1
    spec.dp_rank = 0
    spec.dcp_size = 1
    spec.pcp_manager = None
    spec.early_exit = None
    spec.num_drafted_per_req = None
    spec.draft_logits = None
    spec.acceptance_estimator = None
    spec.eplb_state = None
    spec.supports_mm_inputs = False
    spec.can_reuse_target_attn_metadata = True
    spec.supports_decode_metadata_update = supports_fused_decode
    spec.input_buffers = InputBuffers(8, 32, torch.device("cpu"))
    spec.hidden_states = torch.zeros(32, 4)
    spec.last_token_indices = torch.zeros(8, dtype=torch.int64)
    spec.current_draft_step = torch.tensor(0, dtype=torch.int64)
    spec.idx_mapping = torch.zeros(8, dtype=torch.int64)
    spec.temperature = torch.zeros(8, dtype=torch.float32)
    spec.seeds = torch.zeros(8, dtype=torch.int64)
    spec.draft_tokens = torch.zeros(8, num_spec_steps, dtype=torch.int64)
    spec.sample_src_positions = torch.zeros(8, dtype=torch.int64)
    spec.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    spec.block_tables = SimpleNamespace(
        compute_slot_mappings=lambda *_, **__: torch.zeros(1, 1, dtype=torch.int64),
    )
    spec._build_uniform_attn_metadata = lambda **_: {}
    spec._update_draft_decode_metadata = lambda *_, **__: None
    spec._map_kernel_block_tables = lambda: None

    # Populate draft's own prefill buffers with shifted/distinct token IDs.
    def fake_prepare_prefill(
        last_token_indices,
        current_draft_step,
        input_buffers,
        input_batch,
        *args,
    ):
        n = input_batch.num_tokens
        nr = input_batch.num_reqs
        input_buffers.input_ids[:n] = input_batch.input_ids[:n] + 1000
        input_buffers.positions[:n] = input_batch.positions[:n] + 10
        input_buffers.query_start_loc[: nr + 1] = input_batch.query_start_loc[: nr + 1]
        input_buffers.seq_lens[:nr] = input_batch.seq_lens[:nr]
        current_draft_step.zero_()
        return last_token_indices

    monkeypatch.setattr(td_ar_module, "prepare_prefill_inputs", fake_prepare_prefill)

    def fake_prefill(num_reqs, num_tokens, *args, **kwargs):
        if call_log is not None:
            call_log.append("draft_prefill_eager")
        spec.draft_tokens[:num_reqs, 0] = torch.arange(500, 500 + num_reqs)

    def fake_prepare_decode(input_batch, num_rejected, num_reqs, skip_attn, batch_desc):
        spec.input_buffers.input_ids[:num_reqs] = spec.draft_tokens[:num_reqs, 0].int()
        spec.input_buffers.positions[:num_reqs] = torch.arange(20, 20 + num_reqs)
        spec.input_buffers.query_start_loc[: num_reqs + 1] = torch.arange(
            num_reqs + 1, dtype=torch.int32
        )
        spec.input_buffers.seq_lens[:num_reqs] = torch.arange(21, 21 + num_reqs)

    def fake_decode(num_reqs, *args, **kwargs):
        step = int(spec.current_draft_step.item())
        if call_log is not None:
            call_log.append(f"draft_decode_step_{step}")
        next_toks = torch.arange(600 + step * 10, 600 + step * 10 + num_reqs)
        spec.draft_tokens[:num_reqs, step] = next_toks
        spec.input_buffers.input_ids[:num_reqs] = next_toks.int()
        spec.input_buffers.positions[:num_reqs] += 1
        spec.input_buffers.seq_lens[:num_reqs] += 1

    spec._prefill = fake_prefill
    spec._prepare_decode_inputs = fake_prepare_decode
    spec._decode = fake_decode
    spec.prefill_cudagraph_manager = SimpleNamespace(
        run_fullgraph=lambda desc: (
            call_log.append("draft_prefill_fullgraph") if call_log is not None else None
        )
    )
    spec.decode_cudagraph_manager = SimpleNamespace(
        specialize_spec_tokens=lambda desc, k: desc,
        run_fullgraph=lambda desc: (
            call_log.append("draft_decode_fullgraph") if call_log is not None else None
        ),
    )

    def fake_dispatch_td(manager, num_reqs, num_tokens, *args, **kwargs):
        mode = (
            prefill_cg_mode
            if manager is spec.prefill_cudagraph_manager
            else decode_cg_mode
        )
        padded_reqs = max(num_reqs, 4) if mode == CUDAGraphMode.FULL else None
        padded_tokens = (
            max(num_tokens, padded_reqs) if padded_reqs is not None else num_tokens
        )
        return (
            BatchExecutionDescriptor(
                cg_mode=mode, num_tokens=padded_tokens, num_reqs=padded_reqs
            ),
            None,
        )

    monkeypatch.setattr(td_ar_module, "dispatch_cg_and_sync_dp", fake_dispatch_td)
    monkeypatch.setattr(ar_spec_module, "dispatch_cg_and_sync_dp", fake_dispatch_td)
    monkeypatch.setattr(
        ar_spec_module, "build_slot_mappings_by_layer", lambda *_, **__: {}
    )
    return spec


def _wire_sample_tokens_runner(
    monkeypatch,
    runner: GPUModelRunner,
    speculator,
    *,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    num_spec_tokens: int = 3,
    has_rejection_sampler: bool = True,
) -> None:
    runner.speculator = speculator
    runner.rejection_sampler = object() if has_rejection_sampler else None
    runner.draft_early_exit = None
    runner.adaptive_verification = None
    runner.prompt_logprobs_worker = SimpleNamespace(
        compute_prompt_logprobs=lambda *_, **__: None,
        compute_prompt_token_id_logprobs=lambda *_, **__: None,
    )
    runner.sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(
            draft_temperature=SimpleNamespace(gpu=torch.zeros(8)),
            seeds=SimpleNamespace(gpu=torch.zeros(8, dtype=torch.int64)),
        )
    )
    runner.req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=torch.zeros(8, 16, dtype=torch.int32)),
        num_computed_tokens=SimpleNamespace(gpu=torch.zeros(8, dtype=torch.int32)),
        prompt_len=SimpleNamespace(np=np.zeros(8, dtype=np.int32)),
        last_sampled_tokens=torch.zeros(8, 1, dtype=torch.int64),
        next_prefill_tokens=torch.zeros(1, 8, dtype=torch.int32),
        draft_tokens=torch.zeros(8, max(num_spec_tokens, 3), dtype=torch.int64),
    )
    runner.model = SimpleNamespace(compute_logits=lambda x: x)
    runner.draft_tokens_handler = SimpleNamespace(
        set_draft_tokens=lambda *_, **__: None
    )
    runner.kv_connector = SimpleNamespace(
        transfer_results_taker=lambda: lambda: None,
        post_forward=lambda *_, **__: None,
        finalize_step=lambda: None,
        requires_step_completion=False,
        add_kv_checksums=lambda out: out,
    )
    runner.eplb = SimpleNamespace(
        prepare_forward=lambda *_, **__: None,
        suppress=lambda: nullcontext(),
        step=lambda *_, **__: None,
    )
    runner.main_stream = None
    runner.output_copy_stream = None
    runner.check_ep_fault = False
    runner.model_state = SimpleNamespace(
        supports_mm_inputs=False,
        postprocess_writes_kv=False,
        num_new_sampled_tokens_per_step=1,
        take_draft_counts=lambda *_: None,
    )
    runner.draft_context = lambda: nullcontext()
    runner.sample = lambda hs, batch, grammar: (
        SimpleNamespace(sampled_token_ids=torch.zeros(batch.num_reqs, 4)),
        num_sampled,
        num_rejected,
    )
    runner.postprocess_sampled = lambda *_, **__: None
    monkeypatch.setattr(
        model_runner_module, "AsyncOutput", lambda **kwargs: SimpleNamespace(**kwargs)
    )
    monkeypatch.setattr(
        model_runner_module, "get_drafter_hidden_states", lambda model, hs: hs
    )


def test_two_iterations_event_order_reordered_batch_and_proposal_correlation(
    monkeypatch,
):
    """Verify full event sequence across 2 iterations with batch reordering:
    target -> draft (step 0, 1, 2) -> proposal A, then
    target -> verification(A) -> draft (step 0, 1, 2) -> proposal B."""
    observer = ExecutionObserverManager()
    events: list[ExecutionEvent] = []
    # Retain copies of borrowed input tensors inside callback, as documented.
    captured_inputs: list[tuple[str, int | None, list[int], list[int]]] = []

    def record(event: ExecutionEvent) -> None:
        events.append(event)
        if isinstance(event.metadata, ForwardBeginMetadata):
            meta = event.metadata
            assert meta.input_ids is not None and meta.positions is not None
            captured_inputs.append(
                (
                    meta.phase,
                    meta.draft_step,
                    meta.input_ids[: meta.valid_rows].clone().tolist(),
                    meta.positions[: meta.valid_rows].clone().tolist(),
                )
            )

    observer.register(record)
    spec = _make_target_dependent_ar_speculator(monkeypatch, observer, num_spec_steps=3)

    # --- Iteration 1: ["req_a", "req_b"], no prior drafts ---
    batch1 = _make_input_batch(
        req_ids=["req_a", "req_b"],
        token_ids=[1, 2, 3],
        positions=[0, 1, 0],
        query_lens=[2, 1],
        seq_lens=[2, 1],
        idx_mapping=[0, 1],
    )
    runner1 = _make_target_runner(
        monkeypatch, input_batch=batch1, cg_mode=CUDAGraphMode.NONE
    )
    runner1.execution_observer = observer
    runner1.execute_model(_make_scheduler_output(batch1))
    _wire_sample_tokens_runner(
        monkeypatch,
        runner1,
        spec,
        num_sampled=torch.tensor([1, 1], dtype=torch.int32),
        num_rejected=torch.tensor([0, 0], dtype=torch.int32),
        num_spec_tokens=3,
    )
    runner1.sample_tokens(None)

    assert [e.kind for e in events] == [
        "forward_begin",  # target
        "forward_begin",  # draft prefill (step 0)
        "forward_begin",  # draft decode (step 1)
        "forward_begin",  # draft decode (step 2)
        "proposal_end",  # proposal 1
    ]
    assert [e.execution_id for e in events] == [1, 2, 3, 4, 5]

    # Target vs draft inputs must be distinct (draft reads its own buffers).
    assert captured_inputs[0] == ("target", None, [1, 2, 3], [0, 1, 0])
    assert captured_inputs[1] == ("draft_prefill", 0, [1001, 1002, 1003], [10, 11, 10])
    assert captured_inputs[2] == ("draft_decode", 1, [500, 501], [20, 21])
    assert captured_inputs[3] == ("draft_decode", 2, [610, 611], [21, 22])

    prop1 = events[4].metadata
    assert isinstance(prop1, ProposalEndMetadata)
    assert prop1.proposal_id == 1
    assert prop1.request_ids == ("req_a", "req_b")
    assert prop1.draft_tokens.shape == (2, 3)
    assert prop1.num_draft_tokens_per_req == (3, 3)
    assert prop1.tree_layout is None

    # --- Iteration 2: reordered ["req_b", "req_a", "req_c"] (req_c is new prefill) ---
    batch2 = _make_input_batch(
        req_ids=["req_b", "req_a", "req_c"],
        token_ids=[11, 12, 13, 14, 21, 22, 23, 24, 31],
        positions=[1, 2, 3, 4, 2, 3, 4, 5, 0],
        query_lens=[4, 4, 1],
        seq_lens=[5, 6, 1],
        num_draft_tokens_per_req=[3, 3, 0],
        idx_mapping=[1, 0, 2],
    )
    runner2 = _make_target_runner(
        monkeypatch, input_batch=batch2, cg_mode=CUDAGraphMode.NONE
    )
    runner2.execution_observer = observer
    runner2.execute_model(_make_scheduler_output(batch2))
    num_sampled2 = torch.tensor([3, 2, 1], dtype=torch.int32)
    num_rejected2 = torch.tensor([1, 2, 0], dtype=torch.int32)
    _wire_sample_tokens_runner(
        monkeypatch,
        runner2,
        spec,
        num_sampled=num_sampled2,
        num_rejected=num_rejected2,
        num_spec_tokens=3,
    )
    runner2.sample_tokens(None)

    iter2_events = events[5:]
    assert [e.kind for e in iter2_events] == [
        "forward_begin",  # target
        "verification_end",  # verifies proposal 1 BEFORE draft & proposal 2
        "forward_begin",  # draft prefill (step 0)
        "forward_begin",  # draft decode (step 1)
        "forward_begin",  # draft decode (step 2)
        "proposal_end",  # proposal 2
    ]
    assert [e.execution_id for e in iter2_events] == [6, 7, 8, 9, 10, 11]

    verif = iter2_events[1].metadata
    assert isinstance(verif, VerificationEndMetadata)
    assert verif.proposal_id == 1
    assert verif.request_proposal_ids == (1, 1, None)
    assert verif.request_ids == ("req_b", "req_a", "req_c")
    assert verif.acceptance_counts is num_sampled2
    assert verif.num_sampled is num_sampled2
    assert verif.num_rejected is num_rejected2
    assert verif.includes_bonus_token is True
    assert verif.num_bonus_tokens == 1
    assert verif.num_draft_tokens_per_req == (3, 3, 0)

    prop2 = iter2_events[5].metadata
    assert isinstance(prop2, ProposalEndMetadata)
    assert prop2.proposal_id == 2
    assert prop2.request_ids == ("req_b", "req_a", "req_c")


def test_multi_proposal_verification_and_request_removal_cleanup():
    manager = ExecutionObserverManager()
    events: list[ExecutionEvent] = []
    manager.register(events.append)

    batch_a = _make_input_batch(["r1"], [1], [0], [1], [1])
    batch_b = _make_input_batch(["r2", "r3"], [2, 3], [0, 0], [1, 1], [1, 1])
    manager.emit_proposal_end(
        input_batch=batch_a,
        draft_tokens=torch.tensor([[10, 11]]),
        num_drafted_per_req=None,
        speculative_method="eagle",
    )
    manager.emit_proposal_end(
        input_batch=batch_b,
        draft_tokens=torch.tensor([[20, 21], [30, 31]]),
        num_drafted_per_req=torch.tensor([2, 1, 0], dtype=torch.int32),
        speculative_method="eagle",
    )
    # Variable per-request draft lengths from tensor.
    prop_b = events[1].metadata
    assert isinstance(prop_b, ProposalEndMetadata)
    assert isinstance(prop_b.num_draft_tokens_per_req, torch.Tensor)
    assert prop_b.num_draft_tokens_per_req.tolist() == [2, 1]

    # Removing r3 cleans up its pending proposal entry.
    assert manager.has_pending_proposals
    manager.on_request_removed("r3")
    assert "r3" not in manager._pending_proposal_id_by_req

    # Verify mixed batch containing requests from two distinct proposals.
    verify_batch = _make_input_batch(
        ["r2", "r1", "r3"],
        [1, 2, 3],
        [0, 0, 0],
        [1, 1, 1],
        [1, 1, 1],
        num_draft_tokens_per_req=[2, 2, 2],
    )
    manager.emit_verification_end(
        input_batch=verify_batch,
        num_sampled=torch.tensor([2, 3, 1], dtype=torch.int32),
        num_rejected=torch.tensor([1, 0, 2], dtype=torch.int32),
        num_bonus_tokens=1,
        speculative_method="eagle",
    )
    verif = events[2].metadata
    assert isinstance(verif, VerificationEndMetadata)
    assert verif.proposal_id is None
    assert verif.request_proposal_ids == (2, 1, None)
    assert not manager.has_pending_proposals


# ---------------------------------------------------------------------------
# Draft speculator coverage: fused FULL graphs, StandaloneAR, MultiModuleMTP,
# DFlash, ExtractHiddenStates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "decode_mode,expected_phases,expected_steps,expected_num_draft_steps",
    [
        (CUDAGraphMode.FULL, ["draft_decode_fused"], [None], [2]),
        (
            CUDAGraphMode.NONE,
            ["draft_decode", "draft_decode"],
            [1, 2],
            [None, None],
        ),
    ],
    ids=["fused-full-graph", "fused-eager-loop"],
)
def test_autoregressive_fused_decode_granularity(
    monkeypatch,
    decode_mode,
    expected_phases,
    expected_steps,
    expected_num_draft_steps,
):
    """Fused FULL decode graph emits one outer dispatch with draft_step=None;
    eager execution of the same loop emits each individual draft step."""
    observer = ExecutionObserverManager()
    events: list[ExecutionEvent] = []
    call_log: list[str] = []

    def observe(event: ExecutionEvent) -> None:
        events.append(event)
        assert isinstance(event.metadata, ForwardBeginMetadata)
        call_log.append(f"event:{event.metadata.phase}:{event.metadata.draft_step}")

    observer.register(observe)
    spec = _make_target_dependent_ar_speculator(
        monkeypatch,
        observer,
        num_spec_steps=3,
        decode_cg_mode=decode_mode,
        supports_fused_decode=True,
        call_log=call_log,
    )
    batch = _make_input_batch(
        req_ids=["r0", "r1"],
        token_ids=[5, 6],
        positions=[1, 2],
        query_lens=[1, 1],
        seq_lens=[2, 3],
    )
    spec.propose(
        input_batch=batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.zeros(2, 4),
        aux_hidden_states=None,
        num_sampled=torch.ones(2, dtype=torch.int32),
        num_rejected=torch.zeros(2, dtype=torch.int32),
        last_sampled=torch.zeros(8, 1, dtype=torch.int64),
        next_prefill_tokens=torch.zeros(1, 8, dtype=torch.int32),
        temperature=torch.zeros(8),
        seeds=torch.zeros(8, dtype=torch.int64),
    )

    decode_events = events[1:]
    assert [e.metadata.phase for e in decode_events] == expected_phases  # type: ignore[union-attr]
    assert [e.metadata.draft_step for e in decode_events] == expected_steps  # type: ignore[union-attr]
    assert [e.metadata.num_draft_steps for e in decode_events] == (  # type: ignore[union-attr]
        expected_num_draft_steps
    )
    if decode_mode == CUDAGraphMode.FULL:
        meta = decode_events[0].metadata
        assert isinstance(meta, ForwardBeginMetadata)
        assert meta.mode == CUDAGraphMode.FULL
        assert meta.valid_rows == 2
        assert meta.total_rows == 4
        assert call_log[-2:] == [
            "event:draft_decode_fused:None",
            "draft_decode_fullgraph",
        ]


def test_standalone_ar_speculator_exposes_expanded_prefill_and_decode(monkeypatch):
    observer = ExecutionObserverManager()
    events: list[ExecutionEvent] = []
    observer.register(events.append)

    spec = object.__new__(StandaloneARSpeculator)
    spec.execution_observer = observer
    spec.method = "draft_model"
    spec.model = object()
    spec.num_speculative_steps = 2
    spec.max_num_reqs = 4
    spec.max_num_tokens = 16
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64),
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
    )
    spec.dp_size = 1
    spec.dp_rank = 0
    spec.dcp_size = 1
    spec.early_exit = None
    spec.supports_decode_metadata_update = False
    spec.input_buffers = InputBuffers(4, 16, torch.device("cpu"))
    spec.expanded_input_ids = torch.zeros(20, dtype=torch.int32)
    spec.expanded_positions = torch.zeros(20, dtype=torch.int64)
    spec.expanded_slot_mappings = torch.zeros(1, 20, dtype=torch.int64)
    spec.last_token_indices = torch.zeros(4, dtype=torch.int64)
    spec.current_draft_step = torch.tensor(0, dtype=torch.int64)
    spec.idx_mapping = torch.zeros(4, dtype=torch.int64)
    spec.temperature = torch.zeros(4)
    spec.seeds = torch.zeros(4, dtype=torch.int64)
    spec.draft_tokens = torch.zeros(4, 2, dtype=torch.int64)
    spec.arange_np = np.arange(5, dtype=np.int32)
    spec.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    spec.block_tables = SimpleNamespace(
        compute_slot_mappings=lambda *_, **__: torch.zeros(1, 1, dtype=torch.int64)
    )
    spec._build_attn_metadata = lambda **_: {}
    spec._build_uniform_attn_metadata = lambda **_: {}
    spec.prefill_cudagraph_manager = None
    spec.decode_cudagraph_manager = None

    def fake_prepare_expanded(**kwargs):
        spec.expanded_input_ids[:5] = torch.tensor([70, 71, 72, 80, 81])
        spec.expanded_positions[:5] = torch.tensor([0, 1, 2, 0, 1])
        spec.input_buffers.query_start_loc[:3] = torch.tensor([0, 3, 5])
        spec.input_buffers.seq_lens[:2] = torch.tensor([3, 2])
        return 5

    spec._prefill = lambda *_, **__: spec.draft_tokens[:2, 0].copy_(
        torch.tensor([90, 91])
    )
    spec._prepare_decode_inputs = lambda *_: (
        spec.input_buffers.input_ids[:2].copy_(torch.tensor([90, 91])),
        spec.input_buffers.positions[:2].copy_(torch.tensor([3, 2])),
        spec.input_buffers.query_start_loc[:3].copy_(torch.tensor([0, 1, 2])),
        spec.input_buffers.seq_lens[:2].copy_(torch.tensor([4, 3])),
    )
    spec._decode = lambda *_, **__: None

    monkeypatch.setattr(
        standalone_ar_module, "prepare_prefill_inputs", fake_prepare_expanded
    )
    monkeypatch.setattr(
        standalone_ar_module,
        "dispatch_cg_and_sync_dp",
        lambda m, nr, nt, *_, **__: (
            BatchExecutionDescriptor(CUDAGraphMode.NONE, nt, None),
            None,
        ),
    )
    monkeypatch.setattr(
        standalone_ar_module, "build_slot_mappings_by_layer", lambda *_, **__: {}
    )
    monkeypatch.setattr(
        ar_spec_module,
        "dispatch_cg_and_sync_dp",
        lambda m, nr, nt, *_, **__: (
            BatchExecutionDescriptor(CUDAGraphMode.NONE, nt, None),
            None,
        ),
    )
    monkeypatch.setattr(
        ar_spec_module, "build_slot_mappings_by_layer", lambda *_, **__: {}
    )

    batch = _make_input_batch(
        req_ids=["r0", "r1"],
        token_ids=[1, 2, 3],
        positions=[0, 1, 0],
        query_lens=[2, 1],
        seq_lens=[2, 1],
    )
    spec.propose(
        input_batch=batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.zeros(3, 4),
        aux_hidden_states=None,
        num_sampled=torch.ones(2, dtype=torch.int32),
        num_rejected=torch.zeros(2, dtype=torch.int32),
        last_sampled=torch.zeros(4, 1, dtype=torch.int64),
        next_prefill_tokens=torch.zeros(1, 4, dtype=torch.int32),
        temperature=torch.zeros(4),
        seeds=torch.zeros(4, dtype=torch.int64),
    )

    assert len(events) == 2
    prefill_meta, decode_meta = events[0].metadata, events[1].metadata
    assert isinstance(prefill_meta, ForwardBeginMetadata)
    assert isinstance(decode_meta, ForwardBeginMetadata)
    assert prefill_meta.phase == "draft_prefill"
    assert prefill_meta.draft_step == 0
    assert prefill_meta.valid_rows == 5
    assert prefill_meta.input_ids is not None
    assert prefill_meta.input_ids.data_ptr() == spec.expanded_input_ids.data_ptr()
    assert prefill_meta.input_ids.tolist() == [70, 71, 72, 80, 81]
    assert decode_meta.phase == "draft_decode"
    assert decode_meta.draft_step == 1
    assert decode_meta.valid_rows == 2
    assert decode_meta.input_ids is not None
    assert decode_meta.input_ids.tolist() == [90, 91]


@pytest.mark.parametrize(
    "cg_mode,expected_steps,expected_num_draft_steps",
    [
        (CUDAGraphMode.NONE, [0, 1, 2], [None, None, None]),
        (CUDAGraphMode.FULL, [None], [3]),
    ],
    ids=["eager-per-module", "full-graph-outer"],
)
def test_multi_module_mtp_speculator_observation(
    monkeypatch, cg_mode, expected_steps, expected_num_draft_steps
):
    observer = ExecutionObserverManager()
    events: list[ExecutionEvent] = []
    observer.register(events.append)

    spec = object.__new__(MultiModuleMTPSpeculator)
    spec.execution_observer = observer
    spec.method = "mtp"
    spec.num_speculative_steps = 3
    spec.max_num_reqs = 4
    spec.max_num_tokens = 16
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64),
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
    )
    spec.dp_size = 1
    spec.dp_rank = 0
    spec.eplb_state = None
    spec.draft_logits = None
    spec.input_buffers = InputBuffers(4, 16, torch.device("cpu"))
    spec.inputs_embeds = None
    spec.hidden_states = torch.zeros(16, 4)
    spec.cached_draft_input_ids = torch.zeros(4, 2, dtype=torch.int64)
    spec.cached_draft_input_embeds = None
    spec.cached_target_hidden_states = torch.zeros(4, 2, 4)
    spec.num_cached_tokens = torch.zeros(4, dtype=torch.int32)
    spec.draft_input_id_overrides = torch.full((4, 2), -1, dtype=torch.int64)
    spec.last_token_indices = torch.zeros(4, dtype=torch.int64)
    spec.current_draft_step = torch.tensor(0, dtype=torch.int64)
    spec.idx_mapping = torch.zeros(4, dtype=torch.int64)
    spec.temperature = torch.zeros(4)
    spec.seeds = torch.zeros(4, dtype=torch.int64)
    spec.draft_tokens = torch.zeros(4, 3, dtype=torch.int64)
    spec.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    spec.block_tables = SimpleNamespace(
        compute_slot_mappings=lambda *_, **__: torch.zeros(1, 1, dtype=torch.int64)
    )
    spec._prepare_inputs = lambda *_, **__: None
    spec._build_attn_metadata = lambda **_: {}
    spec._run_model = lambda nt, *_, **__: (torch.zeros(nt, 4), torch.zeros(nt, 4))
    spec.sample_draft = lambda hs, *_, **__: torch.zeros(hs.shape[0], dtype=torch.int64)
    spec.cudagraph_manager = SimpleNamespace(run_fullgraph=lambda desc: None)

    monkeypatch.setattr(
        mm_mtp_module,
        "dispatch_cg_and_sync_dp",
        lambda m, nr, nt, *_, **__: (
            BatchExecutionDescriptor(
                cg_mode, nt, nr if cg_mode == CUDAGraphMode.FULL else None
            ),
            None,
        ),
    )
    monkeypatch.setattr(mm_mtp_module, "pad_trailing_draft_slots", lambda *_: None)
    monkeypatch.setattr(
        mm_mtp_module, "build_slot_mappings_by_layer", lambda *_, **__: {}
    )
    monkeypatch.setattr(mm_mtp_module, "cache_inputs", lambda *_, **__: None)
    monkeypatch.setattr(mm_mtp_module, "update_draft_inputs", lambda *_, **__: None)

    batch = _make_input_batch(["r0"], [1, 2], [0, 1], [2], [2])
    spec.propose(
        input_batch=batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.zeros(2, 4),
        aux_hidden_states=None,
        num_sampled=torch.ones(1, dtype=torch.int32),
        num_rejected=torch.zeros(1, dtype=torch.int32),
        last_sampled=torch.zeros(4, 1, dtype=torch.int64),
        next_prefill_tokens=torch.zeros(1, 4, dtype=torch.int32),
        temperature=torch.zeros(4),
        seeds=torch.zeros(4, dtype=torch.int64),
    )

    assert [e.metadata.phase for e in events] == ["draft_multi_step"] * len(  # type: ignore[union-attr]
        expected_steps
    )
    assert [e.metadata.draft_step for e in events] == expected_steps  # type: ignore[union-attr]
    assert [e.metadata.num_draft_steps for e in events] == expected_num_draft_steps  # type: ignore[union-attr]


def test_dflash_and_extract_hidden_states_speculators_observation(monkeypatch):
    observer = ExecutionObserverManager()
    events: list[ExecutionEvent] = []
    observer.register(events.append)

    # --- DFlashSpeculator ---
    dflash = object.__new__(DFlashSpeculator)
    dflash.execution_observer = observer
    dflash.method = "dflash"
    dflash.context_kv_only = False
    dflash.num_query_per_req = 4
    dflash.num_speculative_steps = 3
    dflash.max_num_reqs = 4
    dflash.max_num_tokens = 32
    dflash.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64),
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
    )
    dflash.dp_size = 1
    dflash.dp_rank = 0
    dflash.dcp_size = 1
    dflash.pcp_manager = None
    dflash.eplb_state = None
    dflash.supports_decode_metadata_update = False
    dflash.draft_kv_cache_group_id = 0
    dflash.draft_kv_cache_group_ids = []
    dflash._group_causal = True
    dflash.input_buffers = InputBuffers(4, 32, torch.device("cpu"))
    dflash.input_buffers.input_ids[:8] = torch.arange(300, 308, dtype=torch.int32)
    dflash.input_buffers.positions[:8] = torch.arange(10, 18, dtype=torch.int64)
    dflash.draft_tokens = torch.zeros(4, 3, dtype=torch.int64)
    dflash.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    dflash.block_tables = SimpleNamespace(slot_mappings=torch.zeros(1, 32))
    dflash._store_hidden_states = lambda *_, **__: None
    dflash.prepare_context_anchor = lambda *_, **__: None
    dflash._precompute_context_kv = lambda *_, **__: None
    dflash._build_uniform_attn_metadata = lambda **_: {}
    dflash._generate_draft = lambda *_, **__: None
    dflash.query_cudagraph_manager = None

    monkeypatch.setattr(
        dflash_spec_module,
        "dispatch_cg_and_sync_dp",
        lambda m, nr, nt, *_, **__: (
            BatchExecutionDescriptor(CUDAGraphMode.NONE, nt, None),
            None,
        ),
    )
    monkeypatch.setattr(
        dflash_spec_module, "build_slot_mappings_by_layer", lambda *_, **__: {}
    )

    batch = _make_input_batch(["r0", "r1"], [1, 2], [0, 0], [1, 1], [1, 1])
    dflash.propose(
        input_batch=batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.zeros(2, 4),
        aux_hidden_states=None,
        num_sampled=torch.ones(2, dtype=torch.int32),
        num_rejected=torch.zeros(2, dtype=torch.int32),
        last_sampled=torch.zeros(4, 1, dtype=torch.int64),
        next_prefill_tokens=torch.zeros(1, 4, dtype=torch.int32),
        temperature=torch.zeros(4),
        seeds=torch.zeros(4, dtype=torch.int64),
    )

    assert len(events) == 1
    dflash_meta = events[0].metadata
    assert isinstance(dflash_meta, ForwardBeginMetadata)
    assert dflash_meta.phase == "draft_query"
    assert dflash_meta.draft_step is None
    assert dflash_meta.num_draft_steps == 3
    assert dflash_meta.valid_rows == 8
    assert dflash_meta.input_ids is not None
    assert dflash_meta.input_ids.tolist() == list(range(300, 308))

    # --- ExtractHiddenStatesSpeculator ---
    extract = object.__new__(ExtractHiddenStatesSpeculator)
    extract.execution_observer = observer
    extract.method = "extract_hidden_states"
    extract.num_hidden_states = 1
    extract.hidden_states = torch.zeros(16, 1, 4)
    extract.draft_attn_layer_names = {"layer0"}
    extract.vllm_config = SimpleNamespace()
    extract.can_reuse_target_attn_metadata = True
    extract.model = lambda hidden_states: hidden_states
    monkeypatch.setattr(
        extract_hs_module, "set_forward_context", lambda *_, **__: nullcontext()
    )

    extract.propose(
        input_batch=batch,
        attn_metadata={"layer0": {}},
        slot_mappings={"layer0": torch.zeros(2, dtype=torch.int64)},
        last_hidden_states=torch.zeros(2, 4),
        aux_hidden_states=[torch.zeros(2, 4)],
        num_sampled=torch.ones(2, dtype=torch.int32),
        num_rejected=torch.zeros(2, dtype=torch.int32),
        last_sampled=torch.zeros(4, 1, dtype=torch.int64),
        next_prefill_tokens=torch.zeros(1, 4, dtype=torch.int32),
        temperature=torch.zeros(4),
        seeds=torch.zeros(4, dtype=torch.int64),
    )

    assert len(events) == 2
    ext_meta = events[1].metadata
    assert isinstance(ext_meta, ForwardBeginMetadata)
    assert ext_meta.phase == "draft_extract_hidden_states"
    assert ext_meta.draft_step == 0
    assert ext_meta.input_ids is None
    assert ext_meta.valid_rows == 2


# ---------------------------------------------------------------------------
# Warmup, dummy run, and CUDA graph capture exclusion
# ---------------------------------------------------------------------------


def test_dummy_run_warmup_and_capture_emit_no_events(monkeypatch):
    observer = ExecutionObserverManager()
    events: list[ExecutionEvent] = []
    observer.register(events.append)

    # 1. Target execute_model with dummy_run=True emits nothing.
    batch = _make_input_batch(["r0"], [1], [0], [1], [1])
    runner = _make_target_runner(
        monkeypatch, input_batch=batch, cg_mode=CUDAGraphMode.NONE
    )
    runner.execution_observer = observer
    runner.execute_model(_make_scheduler_output(batch), dummy_run=True)
    assert events == []

    # 2. Draft propose with dummy_run=True emits nothing.
    spec = _make_target_dependent_ar_speculator(monkeypatch, observer, num_spec_steps=3)
    spec.propose(
        input_batch=batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.zeros(1, 4),
        aux_hidden_states=None,
        num_sampled=torch.ones(1, dtype=torch.int32),
        num_rejected=torch.zeros(1, dtype=torch.int32),
        last_sampled=torch.zeros(8, 1, dtype=torch.int64),
        next_prefill_tokens=torch.zeros(1, 8, dtype=torch.int32),
        temperature=torch.zeros(8),
        seeds=torch.zeros(8, dtype=torch.int64),
        dummy_run=True,
    )
    assert events == []

    # 3. Direct speculator.capture() suppresses events and re-enables afterwards.
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64),
        num_spec_tokens_for_verification=3,
    )
    spec.speculative_config = SimpleNamespace(
        uses_dynamic_speculative_decoding=lambda: False
    )
    spec.model = object()
    spec.model_state = object()
    spec.attn_groups = []
    spec.target_input_buffers = spec.input_buffers
    spec.target_attn_groups = []

    def fake_capture(fn, *args, **kwargs):
        # Invoke the captured function directly (mirrors CUDA graph capture).
        assert not observer.enabled
        fn(1, 1, None, None, None, CUDAGraphMode.NONE)

    spec.prefill_cudagraph_manager = SimpleNamespace(
        use_breakable_cg=False, capture=fake_capture
    )
    spec.decode_cudagraph_manager = SimpleNamespace(
        capture=lambda fn, *_, **__: fn(1, 1, None, None, None, CUDAGraphMode.NONE, 3)
    )
    spec.capture()
    assert events == []
    assert observer.enabled

    # 4. Worker.compile_or_warm_up_model suppresses even dummy_run=False warmups.
    worker = Worker.__new__(Worker)
    worker.model_runner = runner

    def fake_warmup():
        assert not observer.enabled
        runner.execute_model(_make_scheduler_output(batch), dummy_run=False)
        return "ok"

    worker._compile_or_warm_up_model = fake_warmup
    assert worker.compile_or_warm_up_model() == "ok"
    assert events == []
    assert observer.enabled


# ---------------------------------------------------------------------------
# Exception propagation and cleanup behavior
# ---------------------------------------------------------------------------


def test_exception_in_observer_propagates_and_preserves_state():
    manager = ExecutionObserverManager()
    batch = _make_input_batch(["r0"], [1], [0], [1], [1], num_draft_tokens_per_req=[2])
    # Seed proposal 1 first.
    manager.register(lambda _: None)
    manager.emit_proposal_end(
        input_batch=batch,
        draft_tokens=torch.tensor([[10, 11]]),
        num_drafted_per_req=None,
        speculative_method="eagle",
    )
    manager.clear()

    # Re-seed with a real proposal so pending state is tested across failure.
    seen_before: list[ExecutionEvent] = []
    h_ok = manager.register(seen_before.append)
    manager.emit_proposal_end(
        input_batch=batch,
        draft_tokens=torch.tensor([[10, 11]]),
        num_drafted_per_req=None,
        speculative_method="eagle",
    )
    assert manager.has_pending_proposals

    def failing_observer(event: ExecutionEvent) -> None:
        raise ValueError("observer failed")

    # Context manager cleans up failing observer even though exception propagates.
    with (
        pytest.raises(ValueError, match="observer failed"),
        manager.register(failing_observer) as h_fail,
    ):
        manager.emit_verification_end(
            input_batch=batch,
            num_sampled=torch.tensor([2], dtype=torch.int32),
            num_rejected=torch.tensor([1], dtype=torch.int32),
            num_bonus_tokens=1,
            speculative_method="eagle",
        )
    assert not h_fail.active
    # Verification popped the pending proposal before dispatching, avoiding stale state.
    assert not manager.has_pending_proposals
    assert h_ok.active
    assert len(seen_before) == 2

    # suppress() restores enabled even when body raises.
    with pytest.raises(RuntimeError, match="inner error"), manager.suppress():
        assert not manager.enabled
        raise RuntimeError("inner error")
    assert manager.enabled


def test_runner_shutdown_clears_execution_observers(monkeypatch):
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.execution_observer = ExecutionObserverManager()
    runner.eplb = SimpleNamespace(state=None)
    runner.aux_output_connector = None
    runner.vllm_config = SimpleNamespace()
    runner.register_execution_observer(lambda _: None)
    assert runner.execution_observer.enabled

    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(model_runner_module, "set_offloader", lambda *_: None)
    monkeypatch.setattr(model_runner_module, "free_before_shutdown", lambda *_: None)

    runner.shutdown()
    assert not runner.execution_observer.enabled
    assert not runner.execution_observer.has_pending_proposals
