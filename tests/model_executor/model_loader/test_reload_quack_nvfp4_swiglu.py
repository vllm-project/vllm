# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The QuACK NVFP4 SwiGLU fusion keeps a weight operand (interleaved block
scales) derived from each NVFP4 gate_up weight. A real load must register it,
and a weight reload must rebuild it in the buffers the captured CUDA graphs
read."""

import pytest
import torch

from vllm.model_executor.layers.quack_swiglu import quack_nvfp4_swiglu_available

pytestmark = pytest.mark.skipif(
    not quack_nvfp4_swiglu_available(),
    reason="needs SM100/SM103, quack-kernels and FlashInfer",
)

MODEL = "nvidia/Qwen3-8B-NVFP4"
# Long enough to prefill above quack_swiglu_nvfp4_min_tokens (128).
PROMPT = "Here is a list of facts about the solar system. " * 40 + "The sun is"


def _registry(worker) -> dict:
    """Scale buffer address per registered weight, and whether each buffer
    matches a fresh derivation from the layer's current weight scales."""
    from vllm.model_executor.layers import quack_swiglu as qs

    state = {}
    for key, (w, wsf, op) in qs._NVFP4_WEIGHTS.items():
        _, fresh = qs._nvfp4_weight_parts(w, wsf)
        state[key] = (
            op.scale.data_ptr(),
            bool(torch.equal(op.scale.view(torch.uint8), fresh.view(torch.uint8))),
        )
    return state


def _count_fused_calls(worker) -> None:
    """Count eager calls of the fused QuACK path (the op looks up its config
    through this module global on every fused call, and only then)."""
    from vllm.model_executor.layers import quack_swiglu as qs

    real = qs._nvfp4_config
    worker.quack_fused_calls = [0]

    def counting(M):
        worker.quack_fused_calls[0] += 1
        return real(M)

    qs._nvfp4_config = counting


def _fused_calls(worker) -> int:
    return worker.quack_fused_calls[0]


def _corrupt(worker) -> int:
    from vllm.model_executor.layers import quack_swiglu as qs

    for _, _, op in qs._NVFP4_WEIGHTS.values():
        op.scale.view(torch.uint8).zero_()
    return len(qs._NVFP4_WEIGHTS)


@pytest.mark.parametrize("mode", ["direct", "layerwise"])
def test_reload_rebuilds_nvfp4_operands_in_place(mode, vllm_runner, monkeypatch):
    monkeypatch.setenv("VLLM_RELOAD_MODE", mode)
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    with vllm_runner(
        MODEL,
        max_model_len=2048,
        max_num_seqs=4,
        enable_prefix_caching=False,
        compilation_config={
            "pass_config": {"fuse_gemm_swiglu_quack": True},
            # Prefill outside CUDA graphs, so its fused calls can be counted;
            # decode steps are still captured.
            "cudagraph_mode": "FULL_DECODE_ONLY",
        },
    ) as llm:
        num_layers = llm.llm.model_config.hf_config.num_hidden_layers
        before = llm.collective_rpc(_registry)[0]
        # One gate_up_proj per layer, registered at load time
        assert len(before) == num_layers
        assert all(ok for _, ok in before.values())
        llm.collective_rpc(_count_fused_calls)
        text = llm.generate_greedy([PROMPT], max_tokens=16)
        # The prefill ran the fused QuACK kernel in every layer.
        assert llm.collective_rpc(_fused_calls)[0] >= num_layers

        # Break the derived scales: only a reload that reaches the post-load
        # hook with the weights in their final storage can repair them.
        assert llm.collective_rpc(_corrupt)[0] == num_layers
        llm.collective_rpc("reload_weights")
        after = llm.collective_rpc(_registry)[0]
        assert len(after) == num_layers
        assert all(ok for _, ok in after.values())
        if set(after) == set(before):
            # Same weight storage: refreshed in place, so captured CUDA
            # graphs keep reading valid buffers.
            assert {k: p for k, (p, _) in after.items()} == {
                k: p for k, (p, _) in before.items()
            }
        assert llm.generate_greedy([PROMPT], max_tokens=16) == text
