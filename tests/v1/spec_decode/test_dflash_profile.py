# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.model_runner import GPUModelRunner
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


def test_sparse_context_projection_keeps_hidden_positions_and_slots_aligned():
    projected = []

    def store_context(hidden_states, positions, slots):
        projected.append((hidden_states.tolist(), positions.tolist(), slots.tolist()))

    speculator = DFlashSpeculator.__new__(DFlashSpeculator)
    speculator.device = torch.device("cpu")
    speculator.draft_kv_cache_group_ids = [1]
    speculator.context_positions = torch.tensor([8, 9, 10, 11, 12, 13, 0, 1])
    speculator._context_slot_mappings = torch.arange(20, 28).reshape(1, -1)
    speculator.model = SimpleNamespace(precompute_and_store_context_kv=store_context)
    batch = SimpleNamespace(
        num_tokens=8,
        req_ids=["replay", "other"],
        query_start_loc_np=np.array([0, 6, 8]),
        num_computed_tokens_np=np.array([8, 0]),
        reused_draft_spans={"replay": ((9, 10), (11, 13))},
    )

    speculator._project_new_context_rows(batch, torch.arange(8).reshape(-1, 1), None)

    assert projected == [
        ([[0], [2], [5], [6], [7]], [8, 10, 13, 0, 1], [20, 22, 25, 26, 27])
    ]
