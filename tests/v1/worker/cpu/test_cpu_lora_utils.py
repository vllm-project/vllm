# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from vllm.lora.request import LoRARequest
from vllm.platforms import CpuArchEnum, current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.worker.cpu.lora_utils import LoraState

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu()
    or HAS_TRITON
    or current_platform.get_cpu_architecture() == CpuArchEnum.X86,
    reason="requires a non-x86 CPU platform without Triton",
)


def test_cpu_lora_state_maps_each_logits_row_to_its_request() -> None:
    state = LoraState(max_num_reqs=4)
    first = LoRARequest("first", 3, "/tmp/first")
    second = LoRARequest("second", 7, "/tmp/second")
    state.add_request("first-request", 1, first)
    state.add_request("base-request", 2, None)
    state.add_request("second-request", 3, second)

    prompt_mapping, token_mapping, active = state.make_lora_inputs(
        req_ids=["second-request", "base-request"],
        idx_mapping=np.array([3, 2], dtype=np.intp),
        num_scheduled_tokens=np.array([2, 3], dtype=np.int32),
        num_logits=np.array([1, 1], dtype=np.int32),
    )

    assert prompt_mapping == (7, 0)
    assert token_mapping == (7, 7, 0, 0, 0)
    assert active == {second}


def _run_step(state: LoraState, req_indices: dict[str, int]) -> set[LoRARequest]:
    """One step in model runner order; returns the adapters it activates."""
    ones = np.ones(len(req_indices), dtype=np.int32)
    idx_mapping = np.array(list(req_indices.values()), dtype=np.intp)
    return state.make_lora_inputs(list(req_indices), idx_mapping, ones, ones)[2]


def test_cpu_load_inplace_reloads_only_on_first_step() -> None:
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
def test_cpu_load_inplace_reloads_beside_running_request_of_same_adapter(
    new_name: str,
) -> None:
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
