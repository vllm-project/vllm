# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash_module
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator


class _DefaultSpeculator(BaseSpeculator):
    def init_cudagraph_manager(self, cudagraph_mode):
        pass

    def capture(self):
        pass

    def propose(self, *args, **kwargs):
        raise NotImplementedError


class _StopDummyRun(Exception):
    pass


def _run_dummy_batch(
    speculator,
    *,
    max_num_reqs=512,
    is_profile=False,
    skip_attn=False,
):
    captured = {}

    def execute_model(scheduler_output, **kwargs):
        captured["scheduler_output"] = scheduler_output
        raise _StopDummyRun

    runner = SimpleNamespace(
        max_num_reqs=max_num_reqs,
        max_num_tokens=2048,
        max_model_len=2048,
        decode_query_len=1,
        num_speculative_steps=4,
        speculator=speculator,
        speculative_config=SimpleNamespace(max_num_new_slots_for_drafting=0),
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
        is_first_pp_rank=True,
        lora_config=None,
        maybe_dummy_run_with_lora=lambda *args, **kwargs: nullcontext(),
        execute_model=execute_model,
    )

    with pytest.raises(_StopDummyRun):
        GPUModelRunner._dummy_run(
            runner,
            num_tokens=2048,
            skip_attn=skip_attn,
            is_profile=is_profile,
        )

    return captured["scheduler_output"]


def test_default_speculator_query_width_is_one():
    assert _DefaultSpeculator().num_query_per_req == 1


@pytest.mark.parametrize("speculator_cls", [DFlashSpeculator, DSparkSpeculator])
@pytest.mark.parametrize(
    ("is_profile", "skip_attn"),
    [(False, False), (True, False), (True, True)],
)
def test_dummy_run_caps_parallel_draft_requests(speculator_cls, is_profile, skip_attn):
    speculator = speculator_cls.__new__(speculator_cls)
    speculator.num_query_per_req = 5

    scheduler_output = _run_dummy_batch(
        speculator,
        is_profile=is_profile,
        skip_attn=skip_attn,
    )
    assert len(scheduler_output.num_scheduled_tokens) == 409
    assert scheduler_output.total_num_scheduled_tokens == 2048


def test_dummy_run_keeps_already_fitting_parallel_draft_batch():
    speculator = DFlashSpeculator.__new__(DFlashSpeculator)
    speculator.num_query_per_req = 5

    scheduler_output = _run_dummy_batch(speculator, max_num_reqs=128)
    assert len(scheduler_output.num_scheduled_tokens) == 128


def test_dummy_run_keeps_default_speculator_batch():
    scheduler_output = _run_dummy_batch(_DefaultSpeculator())
    assert len(scheduler_output.num_scheduled_tokens) == 512


class _ReachedDraftDispatch(Exception):
    pass


def _make_dflash_speculator(speculator_cls, *, context_kv_only: bool = False):
    speculator = speculator_cls.__new__(speculator_cls)
    speculator.context_kv_only = context_kv_only
    speculator.num_query_per_req = 4
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=2048)
    )
    speculator.max_num_reqs = 8
    speculator.max_num_tokens = 32
    speculator.dcp_size = 1
    speculator.parallel_drafting_token_id = 0
    speculator.sample_from_anchor = False
    speculator.pcp_manager = None
    speculator._replicated_pcp_draft = False
    speculator.draft_kv_cache_group_id = 0
    speculator.draft_kv_cache_group_ids = [0]
    speculator.block_tables = SimpleNamespace(
        block_sizes=[16],
        slot_mappings=[torch.zeros(32, dtype=torch.int64)],
        input_block_tables=[torch.zeros((8, 4), dtype=torch.int32)],
        cp_rank=0,
        cp_interleave=1,
    )
    speculator.attn_groups = [[SimpleNamespace(kernel_block_stride=0)]]
    speculator.input_buffers = SimpleNamespace()
    speculator.context_positions = torch.zeros(32, dtype=torch.int64)
    speculator._context_slot_mappings = [torch.zeros(32, dtype=torch.int64)]
    speculator.sample_indices = torch.zeros(24, dtype=torch.int64)
    speculator.sample_pos = torch.zeros(24, dtype=torch.int64)
    speculator.sample_idx_mapping = torch.zeros(24, dtype=torch.int32)
    speculator.temperature = torch.zeros(8, dtype=torch.float32)
    speculator.seeds = torch.zeros(8, dtype=torch.int64)
    speculator.hidden_states = torch.zeros((32, 16), dtype=torch.float32)
    speculator.draft_tokens = torch.arange(24, dtype=torch.int32).view(8, 3)

    calls: dict[str, list] = {
        "prepare_dflash_inputs": [],
        "store_hidden_states": [],
        "prepare_context_anchor": [],
        "model_precompute": [],
        "precompute_context_kv": [],
        "pcp_dummy_tables": [],
    }
    speculator._store_hidden_states = lambda *args, **kwargs: calls[
        "store_hidden_states"
    ].append(args)
    speculator.prepare_context_anchor = lambda *args, **kwargs: calls[
        "prepare_context_anchor"
    ].append(args)
    speculator.model = SimpleNamespace(
        precompute_and_store_context_kv=lambda *args, **kwargs: calls[
            "model_precompute"
        ].append(args)
    )
    speculator._precompute_context_kv = lambda *args, **kwargs: calls[
        "precompute_context_kv"
    ].append(args)

    def _fail_on_dispatch(*args, **kwargs):
        raise _ReachedDraftDispatch

    speculator._build_uniform_batch_dp_sync = _fail_on_dispatch
    return speculator, calls


def _call_propose(
    speculator,
    monkeypatch,
    calls,
    *,
    num_reqs: int = 2,
    num_tokens: int = 8,
    dummy_run: bool = False,
    skip_attn_for_dummy_run: bool = False,
    is_profile: bool = False,
    num_speculative_tokens: int | None = 0,
    dp_sync_state: DPSyncState | None = None,
):
    monkeypatch.setattr(
        dflash_module,
        "prepare_dflash_inputs",
        lambda *args, **kwargs: calls["prepare_dflash_inputs"].append(args),
    )
    input_batch = SimpleNamespace(
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        seq_lens_cpu_upper_bound=np.full(num_reqs, 16, dtype=np.int32),
        query_start_loc=torch.arange(num_reqs + 1, dtype=torch.int32),
        idx_mapping=torch.arange(num_reqs, dtype=torch.int32),
    )
    return speculator.propose(
        input_batch=input_batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.zeros((num_tokens, 16), dtype=torch.float32),
        aux_hidden_states=None,
        num_sampled=torch.ones(num_reqs, dtype=torch.int32),
        num_rejected=torch.zeros(num_reqs, dtype=torch.int32),
        last_sampled=torch.zeros(8, dtype=torch.int32),
        next_prefill_tokens=torch.zeros(8, dtype=torch.int32),
        temperature=torch.zeros(8, dtype=torch.float32),
        seeds=torch.zeros(8, dtype=torch.int64),
        dp_sync_state=dp_sync_state,
        dummy_run=dummy_run,
        skip_attn_for_dummy_run=skip_attn_for_dummy_run,
        is_profile=is_profile,
        num_speculative_tokens=num_speculative_tokens,
    )


def _make_dp_sync_state(*, num_reqs: int = 2, skip_drafts: bool = False) -> DPSyncState:
    return DPSyncState(
        num_tokens_across_dp=torch.tensor([8, 8], dtype=torch.int32),
        uniform_token_count=1,
        max_query_len=None,
        eager=False,
        num_reqs=num_reqs,
        skip_drafts=skip_drafts,
    )


@pytest.mark.parametrize("speculator_cls", [DFlashSpeculator, DSparkSpeculator])
@pytest.mark.parametrize("context_kv_only", [False, True])
def test_propose_skips_context_kv_on_coordinated_idle_dp_dummy(
    monkeypatch, speculator_cls, context_kv_only
):
    speculator, calls = _make_dflash_speculator(
        speculator_cls, context_kv_only=context_kv_only
    )
    dp_sync_state = _make_dp_sync_state(num_reqs=1, skip_drafts=True)

    out = _call_propose(
        speculator,
        monkeypatch,
        calls,
        num_reqs=2,
        num_tokens=8,
        dummy_run=True,
        skip_attn_for_dummy_run=False,
        is_profile=False,
        num_speculative_tokens=3 if context_kv_only else 0,
        dp_sync_state=dp_sync_state,
    )

    assert out.shape == (1, 3)
    assert calls["prepare_dflash_inputs"] == []
    assert calls["store_hidden_states"] == []
    assert calls["precompute_context_kv"] == []


@pytest.mark.parametrize("speculator_cls", [DFlashSpeculator, DSparkSpeculator])
def test_propose_preserves_memory_profiling_path(monkeypatch, speculator_cls):
    speculator, calls = _make_dflash_speculator(speculator_cls)
    dp_sync_state = _make_dp_sync_state(num_reqs=2, skip_drafts=True)

    out = _call_propose(
        speculator,
        monkeypatch,
        calls,
        dummy_run=True,
        skip_attn_for_dummy_run=True,
        is_profile=True,
        num_speculative_tokens=0,
        dp_sync_state=dp_sync_state,
    )

    assert out.shape == (2, 3)
    assert len(calls["store_hidden_states"]) == 1
    assert len(calls["prepare_context_anchor"]) == 1
    assert len(calls["model_precompute"]) == 1
    assert calls["prepare_dflash_inputs"] == []


@pytest.mark.parametrize(
    ("dummy_run", "is_profile", "dp_sync_state", "context_kv_only"),
    [
        # CUDA graph / AV profiling dummy run must still run prep and context KV.
        (True, True, _make_dp_sync_state(num_reqs=2, skip_drafts=True), False),
        # Real K=0 request (e.g. prefill or AV skip) must still sync context KV.
        (False, False, _make_dp_sync_state(num_reqs=2, skip_drafts=True), False),
        # Real context_kv_only request must still sync context KV.
        (False, False, _make_dp_sync_state(num_reqs=2, skip_drafts=True), True),
        # Standalone dummy run without DP coordination does not early-return.
        (True, False, None, False),
        # Uncoordinated / non-skip DP state does not early-return.
        (True, False, _make_dp_sync_state(num_reqs=2, skip_drafts=False), False),
    ],
)
def test_propose_keeps_context_kv_for_non_idle_k0_regimes(
    monkeypatch, dummy_run, is_profile, dp_sync_state, context_kv_only
):
    speculator, calls = _make_dflash_speculator(
        DFlashSpeculator, context_kv_only=context_kv_only
    )

    out = _call_propose(
        speculator,
        monkeypatch,
        calls,
        dummy_run=dummy_run,
        skip_attn_for_dummy_run=False,
        is_profile=is_profile,
        num_speculative_tokens=0,
        dp_sync_state=dp_sync_state,
    )

    assert out.shape == (2, 3)
    assert len(calls["prepare_dflash_inputs"]) == 1
    assert len(calls["store_hidden_states"]) == 1
    assert calls["precompute_context_kv"] == [(0, 8, dummy_run)]


def test_propose_continues_to_draft_dispatch_when_peer_dp_drafts(monkeypatch):
    speculator, calls = _make_dflash_speculator(DFlashSpeculator)
    dp_sync_state = _make_dp_sync_state(num_reqs=2, skip_drafts=False)

    with pytest.raises(_ReachedDraftDispatch):
        _call_propose(
            speculator,
            monkeypatch,
            calls,
            dummy_run=True,
            skip_attn_for_dummy_run=False,
            is_profile=False,
            num_speculative_tokens=3,
            dp_sync_state=dp_sync_state,
        )

    assert len(calls["prepare_dflash_inputs"]) == 1
    assert calls["precompute_context_kv"] == []
