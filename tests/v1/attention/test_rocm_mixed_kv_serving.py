# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import torch

from vllm.config.attention import AttentionConfig
from vllm.v1.attention.ops.rocm_mixed_kv.integration import MixedKVWorkerState
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVQuantMode,
)


def _new_request_step(
    req_id: str, blocks: list[int], allocated: list[int], start: int, count: int
) -> SchedulerOutput:
    output = SchedulerOutput.make_empty()
    output.scheduled_new_reqs.append(
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=None,
            mm_features=[],
            sampling_params=None,
            pooling_params=None,
            block_ids=([6], blocks),
            num_computed_tokens=start,
            lora_request=None,
            prefill_token_ids=[],
        )
    )
    output.num_scheduled_tokens[req_id] = count
    output.total_num_scheduled_tokens = count
    output.new_block_ids_to_zero = allocated
    return output


def test_worker_reuses_native_slot_only_for_eligible_generation():
    """Follow the actual scheduler output across prefix hits and COW pages."""
    attention = AttentionConfig(rocm_mixed_kv={"native_slots": 1, "recent_tokens": 16})
    config = SimpleNamespace(attention_config=attention)
    packed = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.CUSTOM,
        state_content_bytes=134,
    )
    native = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    manager = FullAttentionManager.config()
    kv_config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup({"other": native}, manager, 16),
            KVCacheGroup({"mixed": packed}, manager, 16),
        ],
    )
    device = torch.device("cpu")
    backing = torch.empty((8, 1, 16, 134), dtype=torch.uint8)
    layer = SimpleNamespace(impl=SimpleNamespace(), kv_cache=backing)
    state = MixedKVWorkerState(
        config, kv_config, {"mixed": layer}, {"mixed": backing}, device
    )
    assert layer.impl.native_slot_by_block is state.device_slots

    cold = _new_request_step("cold", [1, 2], [1, 2, 6], 0, 32)
    state.update(cold)
    assert state.device_slots.tolist() == [-1, -1, 0, -1, -1, -1, -1, -1]

    warm = _new_request_step("warm", [1, 3], [3], 16, 1)
    warm.finished_req_ids.add("cold")
    state.update(warm)
    assert state.device_slots.tolist() == [-1, -1, -1, 0, -1, -1, -1, -1]

    partial_copy = _new_request_step("copy", [3], [3], 12, 1)
    partial_copy.finished_req_ids.add("warm")
    state.update(partial_copy)
    assert state.device_slots.tolist() == [-1] * 8

    reused = _new_request_step("reused", [3], [3], 0, 1)
    reused.finished_req_ids.add("copy")
    state.update(reused)
    assert state.all_native_decode
    assert state.device_slots.tolist() == [-1, -1, -1, 0, -1, -1, -1, -1]
