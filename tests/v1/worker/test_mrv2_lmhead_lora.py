# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from vllm.config.lora import LoRAConfig
from vllm.lora.request import LoRARequest
from vllm.v1.worker.gpu.lora_utils import (
    LoraState,
    get_num_active_loras_for_dispatch,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def test_prompt_lora_mapping_aligns_with_spec_decode_logits_rows():
    """lm_head LoRA ids follow logits rows, not requests.

    Under speculative decoding cu_num_logits is one bonus row plus each
    draft row. A per-request mapping writes the adapter onto a neighbor.
    """
    state = LoraState(max_num_reqs=4)
    lora_b = LoRARequest("adapter-b", 5, "/tmp/adapter-b")
    # State slots are not batch order: slot 1 is req-a, slot 0 is req-b.
    state.add_request("req-a", 1, None)
    state.add_request("req-b", 0, lora_b)

    idx_mapping = np.array([1, 0], dtype=np.int32)
    # req-a: 1 bonus + 2 drafts. req-b: 1 bonus and no drafts.
    cu_num_logits = np.array([0, 3, 4], dtype=np.int32)
    num_logits = np.diff(cu_num_logits).astype(np.int32)
    # Query length is independent: req-a is still prefilling.
    num_scheduled = np.array([8, 1], dtype=np.int32)

    prompt, token, requests = state.make_lora_inputs(
        ["req-a", "req-b"],
        idx_mapping,
        num_scheduled,
        num_logits,
    )

    assert num_logits.tolist() == [3, 1]
    assert prompt == (0, 0, 0, 5)
    assert len(prompt) == int(cu_num_logits[-1])
    assert token == (0,) * 8 + (5,)
    assert requests == {lora_b}


def test_prompt_lora_mapping_repeats_for_multiple_sampled_tokens():
    """Multiple sampled tokens per step still get one lm_head id per row."""
    state = LoraState(max_num_reqs=2)
    lora = LoRARequest("adapter", 3, "/tmp/adapter")
    state.add_request("req-a", 0, lora)
    state.add_request("req-b", 1, None)
    # Two logits rows per request, no drafts.
    num_logits = np.array([2, 2], dtype=np.int32)
    prompt, token, _requests = state.make_lora_inputs(
        ["req-a", "req-b"],
        np.array([0, 1], dtype=np.int32),
        np.array([2, 2], dtype=np.int32),
        num_logits,
    )
    assert prompt == (3, 3, 0, 0)
    assert token == (3, 3, 0, 0)


def test_num_active_loras_counts_base_requests_with_adapters():
    """The LoRA kernels count no-LoRA requests as one more active LoRA, so
    the CUDA graph key must too."""
    state = LoraState(max_num_reqs=3)
    state.add_request("req-a", 0, LoRARequest("adapter", 1, "/tmp/adapter"))
    state.add_request("req-b", 1, None)
    state.add_request("req-c", 2, None)
    config = LoRAConfig(max_loras=2)

    def count(req_ids: list[str]) -> int:
        return get_num_active_loras_for_dispatch(config, state, req_ids, False)

    assert count(["req-a"]) == 1
    assert count(["req-a", "req-b"]) == 2
    assert count(["req-b", "req-c"]) == 0


def _run_step(state: LoraState, req_indices: dict[str, int]) -> set[LoRARequest]:
    """One step in model runner order; returns the adapters it activates."""
    req_ids = list(req_indices)
    # The runner counts active adapters before make_lora_inputs; keep that order.
    get_num_active_loras_for_dispatch(LoRAConfig(max_loras=2), state, req_ids, False)
    ones = np.ones(len(req_ids), dtype=np.int32)
    idx_mapping = np.array(list(req_indices.values()), dtype=np.int32)
    return state.make_lora_inputs(req_ids, idx_mapping, ones, ones)[2]


def test_load_inplace_reloads_only_on_first_step():
    """load_inplace re-reads the adapter from disk, so only a request's first
    step may pass it on, not every decode step."""
    state = LoraState(max_num_reqs=1)
    lora = LoRARequest("adapter", 1, "/tmp/adapter", load_inplace=True)
    state.add_request("req-a", 0, lora)

    assert [r.load_inplace for r in _run_step(state, {"req-a": 0})] == [True]
    assert [r.load_inplace for r in _run_step(state, {"req-a": 0})] == [False]
    # The caller may pass the same request again to reload.
    assert lora.load_inplace


@pytest.mark.parametrize("new_name", ["adapter", "adapter-v2"])
def test_load_inplace_reloads_beside_running_request_of_same_adapter(
    new_name: str,
):
    """A new load_inplace request reloads even when a running request of the
    same adapter id, already past its reload, shares its first step."""
    state = LoraState(max_num_reqs=2)
    running = LoRARequest("adapter", 1, "/tmp/adapter", load_inplace=True)
    state.add_request("running", 0, running)
    _run_step(state, {"running": 0})
    new = LoRARequest(new_name, 1, "/tmp/adapter", load_inplace=True)
    state.add_request("new", 1, new)
    batch = {"running": 0, "new": 1}

    first = _run_step(state, batch)
    assert {r.load_inplace for r in first} == {True}
    assert [r.load_inplace for r in _run_step(state, batch)] == [False]
