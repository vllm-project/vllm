# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm import envs
from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.warmup.rocm_aiter_mxfp4_w4a16_moe_warmup import (
    rocm_aiter_mxfp4_w4a16_moe_warmup,
)
from vllm.triton_utils import triton

pytestmark = pytest.mark.skipif(
    not is_aiter_found_and_supported(),
    reason="Requires ROCm with a supported AITER install",
)

NUM_EXPERTS, TOP_K, HIDDEN_SIZE, VOCAB_SIZE = 8, 2, 256, 64
ROUTER_LOGITS_DTYPE = torch.float32
# Crosses every tile size AITER picks for this layer and both of its sorts.
MAX_TOKENS = 264


def _w4a16_layer(hash_routing: bool) -> MoERunner:
    """A DeepSeek-V4 style MXFP4 layer with random weights."""
    with torch.device("cuda"):
        runner = FusedMoEFactory(
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            hidden_size=HIDDEN_SIZE,
            intermediate_size=HIDDEN_SIZE,
            params_dtype=torch.bfloat16,
            quant_config=Mxfp4Config(),
            prefix=f"model.layers.{int(hash_routing)}.ffn.experts",
            scoring_func="sqrtsoftplus",
            e_score_correction_bias=torch.zeros(NUM_EXPERTS),
            hash_indices_table=(
                torch.randint(0, NUM_EXPERTS, (VOCAB_SIZE, TOP_K), dtype=torch.int32)
                if hash_routing
                else None
            ),
            router_logits_dtype=ROUTER_LOGITS_DTYPE,
        )
        experts = runner.routed_experts
        for param in experts.parameters(recurse=False):
            if param.dtype == torch.uint8:  # packed FP4 values and E8M0 scales
                param.data.random_(120, 130)
        experts.quant_method.process_weights_after_loading(experts)
    return runner


@override_parallel_groups(SingleRankGroup())
@torch.inference_mode()
def test_warmup_leaves_no_token_count_to_compile(
    default_vllm_config, monkeypatch
) -> None:
    """Every Triton variant the routed experts launch at 1 to `MAX_TOKENS`
    tokens, with and without hash routing, is compiled by the warmup."""
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    envs.disable_envs_cache()
    rocm_aiter_ops.refresh_env_variables()
    default_vllm_config.kernel_config.moe_backend = "aiter_triton_mxfp4_bf16"
    model = torch.nn.ModuleList(
        _w4a16_layer(hash_routing) for hash_routing in (False, True)
    )

    rocm_aiter_mxfp4_w4a16_moe_warmup(model, MAX_TOKENS)

    compiled: list[str] = []
    monkeypatch.setattr(
        triton.knobs.runtime,
        "jit_post_compile_hook",
        lambda **kwargs: compiled.append(kwargs["fn"].name),
    )
    x = torch.randn(MAX_TOKENS, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    logits = torch.randn(
        MAX_TOKENS, NUM_EXPERTS, dtype=ROUTER_LOGITS_DTYPE, device="cuda"
    )
    input_ids = torch.randint(
        0, VOCAB_SIZE, (MAX_TOKENS,), dtype=torch.int32, device="cuda"
    )
    for runner in model:
        experts = runner.routed_experts
        hash_routing = experts.hash_indices_table is not None
        for n in range(1, MAX_TOKENS + 1):
            out = experts.forward_monolithic(
                x[:n], logits[:n], input_ids[:n] if hash_routing else None
            )
        # The experts run for real again once the warmup has returned.
        assert out.shape == x.shape and bool(torch.isfinite(out).all())
    assert compiled == []
