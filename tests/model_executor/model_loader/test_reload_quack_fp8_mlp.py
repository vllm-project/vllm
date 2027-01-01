# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The QuACK FP8 MLP fusion keeps MXFP8 scales derived from each block-FP8
MLP weight. A real load must register them, and a weight reload must rebuild
them in the buffers the captured CUDA graphs read."""

import pytest
import torch

from vllm.model_executor.layers.quack_fp8_mlp import quack_fp8_mlp_available
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

pytestmark = pytest.mark.skipif(
    not (quack_fp8_mlp_available() and is_deep_gemm_e8m0_used()),
    reason="needs SM100/SM103, quack-kernels, flashinfer and DeepGEMM UE8M0",
)

MODEL = "Qwen/Qwen3-8B-FP8"
# Long enough to prefill above quack_fp8_mlp_min_tokens (128).
PROMPT = "Here is a list of facts about the solar system. " * 40 + "The sun is"


def _registry(worker) -> dict:
    """Derived-scale buffer address per registered weight, and whether each
    buffer matches a fresh expansion of the layer's current weight scales."""
    from vllm.model_executor.layers import quack_fp8_mlp as qm

    state = {}
    for key, (w, ws, op, gated) in qm._WEIGHTS.items():
        fresh = qm._mx_scale(w, ws, gated)
        state[key] = (
            op.scale.data_ptr(),
            bool(torch.equal(op.scale.view(torch.uint8), fresh)),
        )
    return state


def _mxfp8_buckets(worker) -> int:
    """Pinned QuACK configs created so far: only the MXFP8 path makes them."""
    from vllm.model_executor.layers import quack_fp8_mlp as qm

    return qm._config.cache_info().currsize


def _corrupt(worker) -> int:
    from vllm.model_executor.layers import quack_fp8_mlp as qm

    for _, _, op, _ in qm._WEIGHTS.values():
        op.scale.view(torch.uint8).zero_()
    return len(qm._WEIGHTS)


@pytest.mark.parametrize("mode", ["direct", "layerwise"])
def test_reload_rebuilds_mxfp8_scales_in_place(mode, vllm_runner, monkeypatch):
    monkeypatch.setenv("VLLM_RELOAD_MODE", mode)
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    with vllm_runner(
        MODEL,
        max_model_len=2048,
        max_num_seqs=4,
        enable_prefix_caching=False,
        compilation_config={"pass_config": {"fuse_gemm_swiglu_quack": True}},
    ) as llm:
        num_layers = llm.llm.model_config.hf_config.num_hidden_layers
        before = llm.collective_rpc(_registry)[0]
        # gate_up_proj and down_proj of every layer, registered at load time
        assert len(before) == 2 * num_layers
        assert all(ok for _, ok in before.values())
        text = llm.generate_greedy([PROMPT], max_tokens=16)
        # The prefill really ran on the MXFP8 kernels.
        assert llm.collective_rpc(_mxfp8_buckets)[0] > 0

        # Break the derived scales: only a reload that reaches the post-load
        # hook with the weights in their final storage can repair them.
        assert llm.collective_rpc(_corrupt)[0] == 2 * num_layers
        llm.collective_rpc("reload_weights")
        after = llm.collective_rpc(_registry)[0]
        assert len(after) == 2 * num_layers
        assert all(ok for _, ok in after.values())
        if set(after) == set(before):
            # Same weight storage: refreshed in place, so captured CUDA
            # graphs keep reading valid buffers.
            assert {k: p for k, (p, _) in after.items()} == {
                k: p for k, (p, _) in before.items()
            }
        assert llm.generate_greedy([PROMPT], max_tokens=16) == text
