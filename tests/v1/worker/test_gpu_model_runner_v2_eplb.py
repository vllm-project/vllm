#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import torch

from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.config import CompilationConfig, CompilationMode
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.platforms import current_platform
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT
from vllm.v1.worker.gpu import eplb_utils as eplb
from vllm.v1.worker.gpu import model_runner as mrv2


class FakeMemoryProfiler:
    def __enter__(self):
        self.consumed_memory = 0
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeEplbState:
    instances: list["FakeEplbState"] = []

    def __init__(self, parallel_config: Any, device: torch.device):
        self.parallel_config = parallel_config
        self.device = device
        self.add_model_calls: list[tuple[Any, Any, str | None]] = []
        self.step_calls: list[tuple[bool, bool, bool]] = []
        self.phase_calls: list[tuple[bool, bool]] = []
        self.async_started = False
        self.async_stopped = 0
        self.is_async = True
        self.update_mapping_calls: list[tuple[Any, torch.Tensor]] = []
        FakeEplbState.instances.append(self)

    def add_model(
        self,
        model: Any,
        model_config: Any,
        *,
        model_name: str | None = None,
    ) -> None:
        self.add_model_calls.append((model, model_config, model_name))

    def step(self, is_dummy: bool, is_profile: bool, *, log_stats: bool) -> None:
        self.step_calls.append((is_dummy, is_profile, log_stats))

    def set_batch_phase(
        self, batch_has_prefill: bool, *, is_dummy: bool = False
    ) -> None:
        self.phase_calls.append((batch_has_prefill, is_dummy))

    def start_async_loop(self) -> None:
        self.async_started = True

    def stop_async_loop(self) -> None:
        self.async_stopped += 1

    def update_mapping(self, model_config: Any, mapping: torch.Tensor) -> None:
        self.update_mapping_calls.append((model_config, mapping))


def _make_runner(**overrides: Any) -> Any:
    runner: Any = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
    runner.device = torch.device("cpu")
    runner.model_config = SimpleNamespace(model="test-model", logits_processors=None)
    runner.req_states = SimpleNamespace(
        device=runner.device,
        max_num_reqs=8,
        vocab_size=0,
        all_token_ids=None,
        prompt_len=None,
        prefill_len=None,
        total_len=None,
    )
    runner.load_config = SimpleNamespace(load_format="hf")
    runner.parallel_config = SimpleNamespace(
        enable_eplb=True,
        enable_elastic_ep=False,
        enable_batch_sharded_sampling=False,
        eplb_config=SimpleNamespace(log_balancedness=True),
    )
    runner.compilation_config = CompilationConfig(mode=CompilationMode.NONE)
    runner.vllm_config = SimpleNamespace(
        compilation_config=runner.compilation_config,
        load_config=runner.load_config,
        model_config=runner.model_config,
    )
    runner.lora_config = None
    runner.use_aux_hidden_state_outputs = False
    runner.speculative_config = None
    runner.speculator = None
    runner.pcp_manager = None
    runner.pp_handler = None
    runner.num_speculative_steps = 0
    runner.encoder_cache = None
    runner.is_pooling_model = False
    runner.is_last_pp_rank = True
    runner.is_first_pp_rank = True
    runner.max_num_reqs = 8
    runner.max_num_tokens = 16
    runner.decode_query_len = 1
    runner.kv_connector = SimpleNamespace(
        set_disabled=lambda *_: None,
        post_forward=lambda *_, **__: None,
    )
    runner.eplb = eplb.EPLBController(runner.parallel_config, runner.device)
    runner.jit_warmup_registry = JitWarmupRegistry(runner.vllm_config)
    runner.pooling_runner = None
    runner.execute_model_state = None
    for key, value in overrides.items():
        setattr(runner, key, value)
    spec_config = runner.speculative_config
    runner._draft_workspace_lane = int(
        spec_config is not None
        and (
            spec_config.use_dspark()
            if hasattr(spec_config, "use_dspark")
            else getattr(spec_config, "method", None) == "dspark"
        )
    )
    return runner


def test_v2_load_model_registers_moe_with_eplb(monkeypatch):
    FakeEplbState.instances.clear()
    model = SimpleNamespace(is_moe=True)

    monkeypatch.setattr(mrv2, "DeviceMemoryProfiler", FakeMemoryProfiler)
    monkeypatch.setattr(eplb, "EplbState", FakeEplbState)
    monkeypatch.setattr(
        mrv2,
        "get_model_loader",
        lambda load_config: SimpleNamespace(load_model=lambda **_: model),
    )
    monkeypatch.setattr(
        mrv2,
        "init_model_state",
        lambda *args: SimpleNamespace(num_new_sampled_tokens_per_step=1),
    )
    monkeypatch.setattr(
        eplb,
        "get_mixture_of_experts_model",
        lambda loaded_model: (
            loaded_model if getattr(loaded_model, "is_moe", False) else None
        ),
    )

    runner = _make_runner(is_last_pp_rank=False)
    mrv2.GPUModelRunner.load_model(runner)

    assert runner.model is model
    assert runner.model_state is not None
    assert runner.eplb_state is not None
    assert runner.eplb_state.add_model_calls == [(model, runner.model_config, None)]
    assert runner.eplb_state.async_started is True


def test_v2_load_model_with_dummy_weights_defers_eplb_async_loop(monkeypatch):
    FakeEplbState.instances.clear()
    model = SimpleNamespace(is_moe=True)

    monkeypatch.setattr(mrv2, "DeviceMemoryProfiler", FakeMemoryProfiler)
    monkeypatch.setattr(eplb, "EplbState", FakeEplbState)
    monkeypatch.setattr(
        mrv2,
        "get_model_loader",
        lambda load_config: SimpleNamespace(load_model=lambda **_: model),
    )
    monkeypatch.setattr(
        mrv2,
        "init_model_state",
        lambda *args: SimpleNamespace(num_new_sampled_tokens_per_step=1),
    )
    monkeypatch.setattr(eplb, "get_mixture_of_experts_model", lambda model: model)

    runner = _make_runner(is_last_pp_rank=False)
    mrv2.GPUModelRunner.load_model(runner, load_dummy_weights=True)

    assert runner.load_config.load_format == "dummy"
    assert runner.eplb_state is not None
    # A scaling-up worker registers so it can join the EPLB communicator.
    assert runner.eplb_state.add_model_calls == [(model, runner.model_config, None)]
    assert runner.eplb_state.async_started is False


def test_v2_setup_eplb_from_mapping_updates_state_in_place():
    runner = _make_runner()
    state = FakeEplbState(runner.parallel_config, runner.device)
    runner.eplb_state = state
    mapping = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    mrv2.GPUModelRunner.setup_eplb_from_mapping(runner, mapping)

    assert runner.eplb_state is state
    assert state.update_mapping_calls == [(runner.model_config, mapping)]


def test_v2_load_model_registers_dspark_speculator_when_supported(monkeypatch):
    FakeEplbState.instances.clear()
    target_model = SimpleNamespace(is_moe=True)
    draft_model = SimpleNamespace(is_moe=True)
    draft_model_config = SimpleNamespace(
        model="dspark-draft",
        hf_config=SimpleNamespace(model_type="deepseek_v4"),
    )

    class FakeDSparkSpeculator:
        def __init__(self):
            self.model = draft_model
            self.eplb_state = None
            self.draft_logits = None

        def load_model(self, target_model):
            return None

        def set_eplb_state(self, state) -> None:
            self.eplb_state = state

        def free_unused_weights(self, target_model) -> None:
            return None

    monkeypatch.setattr(mrv2, "DeviceMemoryProfiler", FakeMemoryProfiler)
    monkeypatch.setattr(eplb, "EplbState", FakeEplbState)
    monkeypatch.setattr(mrv2, "DraftModelSpeculator", FakeDSparkSpeculator)
    monkeypatch.setattr(
        mrv2,
        "get_model_loader",
        lambda load_config: SimpleNamespace(load_model=lambda **_: target_model),
    )
    monkeypatch.setattr(
        mrv2,
        "init_model_state",
        lambda *args: SimpleNamespace(num_new_sampled_tokens_per_step=1),
    )
    monkeypatch.setattr(
        eplb,
        "get_mixture_of_experts_model",
        lambda model: model if getattr(model, "is_moe", False) else None,
    )

    speculator = FakeDSparkSpeculator()
    runner = _make_runner(
        is_last_pp_rank=False,
        speculative_config=fake_speculative_config(
            method="dspark",
            draft_model_config=draft_model_config,
            prefill_context_kv_only=False,
        ),
        speculator=speculator,
    )
    mrv2.GPUModelRunner.load_model(runner)

    eplb_state = runner.eplb_state
    assert eplb_state is not None
    expected_calls = [(target_model, runner.model_config, None)]
    if not current_platform.is_rocm():
        expected_calls.insert(
            0, (draft_model, draft_model_config, "dspark-draft (draft)")
        )
        assert speculator.eplb_state is eplb_state
    else:
        assert speculator.eplb_state is None
    assert eplb_state.add_model_calls == expected_calls


def test_v2_sample_tokens_runs_eplb_on_non_last_pp_rank(monkeypatch):
    events = []
    runner = _make_runner(is_last_pp_rank=False, num_speculative_steps=0)
    runner.execute_model_state = SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=2, idx_mapping=torch.zeros(2, dtype=torch.int32)
        ),
        attn_metadata=None,
        slot_mappings_by_layer=None,
        hidden_states=None,
        aux_hidden_states=None,
        dp_sync_state=None,
        finished_req_ids=set(),
        ec_connector_output=None,
        routed_experts=None,
        cudagraph_stats=None,
        num_spec_tokens_to_schedule=0,
    )
    runner.req_states = SimpleNamespace()

    def fake_receive(*args, **kwargs):
        events.append("receive")
        # all_decode_next=True, so model_state.postprocess_state is skipped.
        return True

    runner.pp_handler = SimpleNamespace(receive=fake_receive)
    runner.postprocess_num_computed_tokens = lambda *args, **kwargs: events.append(
        "postprocess_num_computed_tokens"
    )
    runner.eplb.step = lambda *args, **kwargs: events.append("eplb")

    output = mrv2.GPUModelRunner.sample_tokens(runner, None)
    assert output in (EMPTY_MODEL_RUNNER_OUTPUT, None)
    assert events == ["receive", "postprocess_num_computed_tokens", "eplb"]


def test_v2_shutdown_and_prepare_load_stop_eplb_async_loop(monkeypatch):
    FakeEplbState.instances.clear()
    monkeypatch.setattr(eplb, "EplbState", FakeEplbState)
    monkeypatch.setattr(mrv2, "free_before_shutdown", lambda *_: None)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    runner = _make_runner(aux_output_connector=None)
    runner.eplb.prepare_load()
    first_state = runner.eplb_state
    assert first_state is not None

    runner.eplb.prepare_load()
    second_state = runner.eplb_state
    assert first_state.async_stopped == 1
    assert second_state is not None and second_state is not first_state

    mrv2.GPUModelRunner.shutdown(runner)
    assert second_state.async_stopped == 1
    assert runner.eplb_state is second_state


def test_v2_execute_model_skips_phase_update_on_profile_and_marks_dummy(monkeypatch):
    FakeEplbState.instances.clear()
    monkeypatch.setattr(eplb, "EplbState", FakeEplbState)
    monkeypatch.setattr(mrv2, "set_forward_context", lambda *a, **kw: nullcontext())
    runner = _make_runner(
        is_encoder_decoder=False,
        dcp_size=1,
        dcp_rank=0,
        ubatch_runner=None,
        cudagraph_manager=None,
        max_model_len=16,
        input_buffers=SimpleNamespace(),
        uses_inputs_embeds=False,
        observability_config=SimpleNamespace(cudagraph_metrics=False),
        draft_tokens_handler=SimpleNamespace(begin_step=lambda *_: None),
        block_tables=SimpleNamespace(apply_staged_writes=lambda: None),
        aux_output_connector=None,
        ec_connector=SimpleNamespace(maybe_get_output=lambda *_: None),
        attn_groups=[],
        kv_cache_config=object(),
        model_state=SimpleNamespace(
            preprocess_state=lambda *_, **__: None,
            prepare_attn=lambda *_, **__: None,
            prepare_inputs=lambda *_, **__: {},
        ),
        step_timing=SimpleNamespace(
            record_batch=lambda *_: None, forward_start=lambda: None
        ),
        model=lambda **_: torch.zeros(2, 4),
    )
    runner.parallel_config.data_parallel_size = 1
    runner.parallel_config.data_parallel_rank = 0
    runner.parallel_config.eplb_config = SimpleNamespace(
        log_balancedness=True, load_collection_phase="decode"
    )
    runner.vllm_config.parallel_config = runner.parallel_config
    runner.req_states.num_computed_tokens = SimpleNamespace(
        gpu=torch.zeros(8, dtype=torch.int32)
    )
    runner.eplb.prepare_load()
    assert runner.eplb_state is not None
    runner.eplb_state.prepare_forward = lambda *args, **kwargs: None

    runner.update_pp_decode_requests = lambda: None
    runner.finish_requests = lambda *_: None
    runner.free_states = lambda *_: None
    runner.add_requests = lambda *_: None
    runner.update_requests = lambda *_: None
    runner.kv_connector = SimpleNamespace(
        pre_forward=lambda *_, **__: None,
        finish_forward=lambda: None,
    )
    runner.gather_batch_req_state = lambda _sched, dummy: (
        (None, None)
        if dummy
        else (SimpleNamespace(num_tokens=2, decode_graph_eligible=False), None)
    )
    runner.prepare_inputs = lambda *_: SimpleNamespace(
        has_prefill=True,
        num_tokens=2,
        num_tokens_after_padding=2,
        input_ids=torch.zeros(2, dtype=torch.int32),
        positions=torch.zeros(2, dtype=torch.int32),
        is_padding=False,
    )
    runner.prepare_attn = lambda *_: (object(), object())

    monkeypatch.setattr(
        mrv2,
        "dispatch_cg_and_sync_dp",
        lambda *args, **kwargs: (
            SimpleNamespace(
                num_tokens=2,
                num_reqs=1,
                max_query_len=2,
                cg_mode=mrv2.CUDAGraphMode.NONE,
                num_ubatches=1,
                num_active_loras=0,
            ),
            None,
        ),
    )
    monkeypatch.setattr(
        mrv2.InputBatch,
        "make_dummy",
        lambda *args, **kwargs: SimpleNamespace(
            has_prefill=False,
            num_tokens=2,
            num_tokens_after_padding=2,
            input_ids=torch.zeros(2, dtype=torch.int32),
            positions=torch.zeros(2, dtype=torch.int32),
            is_padding=True,
        ),
    )
    monkeypatch.setattr(mrv2, "build_slot_mappings_by_layer", lambda *_: {})

    sched = SimpleNamespace(
        num_scheduled_tokens={"r0": 2},
        total_num_scheduled_tokens=2,
        skip_drafts=False,
        finished_req_ids=set(),
        num_spec_tokens_to_schedule=0,
    )

    mrv2.GPUModelRunner.execute_model(
        runner, sched, dummy_run=True, skip_attn_for_dummy_run=True, is_profile=True
    )
    assert runner.eplb_state.phase_calls == []

    mrv2.GPUModelRunner.execute_model(
        runner, sched, dummy_run=True, skip_attn_for_dummy_run=True, is_profile=False
    )
    assert runner.eplb_state.phase_calls == [(False, True)]

    mrv2.GPUModelRunner.execute_model(runner, sched, dummy_run=False, is_profile=False)
    assert runner.eplb_state.phase_calls == [(False, True), (True, False)]
