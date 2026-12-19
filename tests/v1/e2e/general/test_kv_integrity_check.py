# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The KV integrity check stays silent on normal serving (prefix-cache hits,
chunked prefill, decode), and fails requests that read KV bytes changed outside
the forward, evicting that KV from the prefix cache."""

import pytest
import torch

from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig

PREFIX = "Repeat after me: " + " ".join(f"word{i}" for i in range(300))
PROMPTS = [PREFIX + f" and then story number {i}." for i in range(7)]


def _num_mismatches(worker) -> int:
    return worker.model_runner.kv_integrity.num_mismatches()


def _corrupt_kv_cache(worker) -> None:
    # Flip low bits of every block but the null block, as a stray write would.
    for cache in worker.model_runner.kv_caches:
        cache[1:].view(torch.uint8).add_(1)


def _corrupt_mamba_states(worker) -> None:
    # Only blocks holding Mamba states the check recorded, which no attention
    # layer reads, so that their check is what fails the request.
    runner = worker.model_runner
    for g in runner.kv_integrity.groups:
        if g.state_block_size:
            blocks = g.mirror.any(dim=1).nonzero().flatten()
            group = runner.kv_cache_config.kv_cache_groups[g.group_id]
            for name in group.layer_names:
                runner.kv_caches_by_layer[name][blocks] += 1


def check_fails_only_requests_reading_corrupted_kv(
    monkeypatch, model, corrupt=_corrupt_kv_cache, **kwargs
):
    monkeypatch.setenv("VLLM_KV_INTEGRITY_CHECK_SAMPLES", "4")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    llm = LLM(
        model,
        enable_prefix_caching=True,
        # Chunk the prefills so later chunks read KV written by earlier steps.
        max_num_batched_tokens=256,
        max_model_len=2048,
        gpu_memory_utilization=0.3,
        **kwargs,
    )
    params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)
    llm.generate(PROMPTS[:1], params)
    # Prefix-cache hits on the first request's blocks.
    llm.generate(PROMPTS[1:4], params)
    assert not any(llm.llm_engine.collective_rpc(_num_mismatches))

    llm.llm_engine.collective_rpc(corrupt)
    # Reads the corrupted blocks through a prefix-cache hit.
    (output,) = llm.generate(PROMPTS[4:5], params)
    assert output.outputs[0].finish_reason == "error"
    assert not output.outputs[0].token_ids
    num_mismatches = llm.llm_engine.collective_rpc(_num_mismatches)
    assert all(num_mismatches)

    # The corrupted blocks were evicted, so the prefix is computed or loaded
    # again, and then hit.
    for prompt in PROMPTS[5:]:
        (output,) = llm.generate(prompt, params)
        assert output.outputs[0].finish_reason == "length"
    assert llm.llm_engine.collective_rpc(_num_mismatches) == num_mismatches


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        None,
        # Loads KV asynchronously, which is recorded rather than verified.
        KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"cpu_bytes_to_use": 1 << 30},
        ),
    ],
    ids=["no_connector", "offloading"],
)
def test_fails_only_requests_reading_corrupted_kv(monkeypatch, kv_transfer_config):
    check_fails_only_requests_reading_corrupted_kv(
        monkeypatch, "Qwen/Qwen3-0.6B", kv_transfer_config=kv_transfer_config
    )


def test_fails_only_requests_reading_corrupted_mamba_state(monkeypatch):
    check_fails_only_requests_reading_corrupted_kv(
        monkeypatch, "Qwen/Qwen3.5-0.8B", corrupt=_corrupt_mamba_states
    )
