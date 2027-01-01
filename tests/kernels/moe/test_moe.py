# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the MOE layers.

Run `pytest tests/kernels/test_moe.py`.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict

import pytest
import torch
from torch.nn import Parameter
from torch.nn import functional as F

import vllm._custom_ops as ops
import vllm.model_executor.layers.fused_moe  # noqa
import vllm.model_executor.layers.fused_moe.experts.marlin_moe as marlin_moe_module
import vllm.model_executor.layers.fused_moe.fused_moe as fused_moe_module
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.moe.utils import (
    fused_moe,
    make_dummy_moe_config,
    make_test_quant_config,
    modular_triton_fused_moe,
)
from tests.kernels.utils import opcheck, stack_and_dev, torch_experts, torch_moe
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import (
    MoEActivation,
    fused_topk,
    override_config,
)
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    apply_moe_activation,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEQuantConfig,
    int4_w4a16_moe_quant_config,
    int8_w8a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
    batched_fused_marlin_moe,
    fused_marlin_moe,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonExperts,
    TritonWNA16Experts,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.fused_moe.utils import (
    masked_amax_scale,
    moe_kernel_quantize_input,
    moe_use_td_hw_supported,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_permute_bias,
    marlin_permute_scales,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    mxfp4_marlin_process_scales,
    nvfp4_marlin_process_global_scale,
    nvfp4_marlin_process_scales,
    rand_marlin_weight_mxfp4_like,
    rand_marlin_weight_nvfp4_like,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    marlin_quant_fp8_torch,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
    awq_marlin_quantize,
    marlin_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8DynamicTensorSym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
    kInt8StaticTensorSym,
    quantize_weights,
)
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType, scalar_types
from vllm.triton_utils import tl
from vllm.utils.import_utils import has_deep_ep_v2
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import set_random_seed

DEVICE_TYPE = current_platform.device_type
requires_deep_ep_v2 = pytest.mark.skipif(
    not has_deep_ep_v2(), reason="Requires DeepEP v2 (ElasticBuffer)"
)


@pytest.mark.skipif(not current_platform.is_xpu(), reason="Requires XPU execution")
def test_xpu_qwen3_5_shared_expert_decode(tmp_path):
    """FP8 shared-expert B1 decode uses the native kernel and matches stock MoE."""
    from transformers import Qwen3_5MoeConfig, Qwen3_5MoeTextConfig

    from vllm.config import ModelConfig
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.experts.xpu_moe import XPUExpertsFp8
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock
    from vllm.models.qwen3_5.xpu.model import Qwen3_5SparseMoeBlock
    from vllm.models.qwen3_5.xpu.specialized_decode.hooks import (
        initialize_specialized_decode,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    text_config = Qwen3_5MoeTextConfig(
        hidden_size=128,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_experts=8,
        num_experts_per_tok=2,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        vocab_size=128,
        layer_types=["full_attention"],
    )
    Qwen3_5MoeConfig(text_config=text_config).save_pretrained(tmp_path)
    config = VllmConfig(
        additional_config={"decode_backend": "latency_specialized"},
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            dtype=torch.float16,
            max_model_len=128,
        ),
        quant_config=Fp8Config(is_checkpoint_fp8_serialized=True),
    )
    try:
        with set_current_vllm_config(config), set_default_torch_dtype(torch.float16):
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                backend=current_platform.dist_backend,
                distributed_init_method=f"file://{tmp_path / 'distributed'}",
            )
            initialize_model_parallel(1, 1)
            init_workspace_manager(torch.device(DEVICE_TYPE))
            with torch.device(DEVICE_TYPE):
                block = Qwen3_5SparseMoeBlock(config, prefix="model.layers.0.mlp")
                torch.manual_seed(7)
                with torch.no_grad():
                    for name, param in block.named_parameters():
                        if "scale" in name:
                            param.fill_(0.0625)
                        else:
                            values = torch.randn(param.shape, dtype=torch.float32)
                            if param.dtype != torch.float8_e4m3fn:
                                values *= 0.0625
                            param.copy_(values.to(param.dtype))
                for layer in block.modules():
                    method = getattr(layer, "quant_method", None)
                    if method is not None:
                        method.process_weights_after_loading(layer)
                kernel = block.experts.routed_experts.quant_method.moe_kernel
                assert kernel is not None
                experts = kernel.fused_experts
                assert isinstance(experts, XPUExpertsFp8)
                provider = experts.fused_moe_impl
                assert provider is not None
                initialize_specialized_decode(block)
                assert block._decode is not None
                block._decode.runtime.prepare_capture(1, 1)
                x = torch.randn(1, 128, dtype=torch.float16)
            with set_forward_context(None, config), torch.inference_mode():
                expected = Qwen3NextSparseMoeBlock.forward(block, x)
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU]
                ) as profiler:
                    actual = block(x)
            assert experts.fused_moe_impl is provider
            assert (
                sum(
                    event.count
                    for event in profiler.key_averages()
                    if event.key == "_xpu_C::moe_shared_fused_decode_interface"
                )
                == 1
            )
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    finally:
        reset_workspace_manager()
        cleanup_dist_env_and_memory()


def test_triton_moe_launcher_passes_scalar_scale_as_pointer(monkeypatch) -> None:
    captured: dict[str, torch.Tensor] = {}

    class FakeKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs) -> None:
                captured["a_scale"] = args[5]

            return launch

    monkeypatch.setattr(fused_moe_module, "fused_moe_kernel", FakeKernel())

    a_scale = torch.tensor(0.5)
    fused_moe_module.invoke_fused_moe_triton_kernel(
        A=torch.ones((1, 1)),
        B=torch.ones((1, 1, 1)),
        C=torch.empty((1, 1, 1)),
        A_scale=a_scale,
        B_scale=torch.ones(1),
        topk_weights=torch.ones((1, 1)),
        sorted_token_ids=None,
        expert_ids=torch.zeros(1, dtype=torch.int32),
        num_tokens_post_padded=torch.ones(1, dtype=torch.int32),
        mul_routed_weight=True,
        top_k=1,
        config={"BLOCK_SIZE_M": 1, "BLOCK_SIZE_N": 1, "BLOCK_SIZE_K": 1},
        compute_type=tl.float32,
        use_fp8_w8a8=True,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
    )

    captured_scale = captured["a_scale"]
    assert a_scale.ndim == 0
    assert captured_scale.shape == (1,)
    assert captured_scale.data_ptr() == a_scale.data_ptr()


def test_triton_moe_launcher_defaults_weight_layout_to_activation_layout(
    monkeypatch,
) -> None:
    """Callers that only set per_channel_quant keep their old weight layout.

    Before the activation and weight scale layouts were split, per_channel_quant
    selected per-channel weight scales too. Callers that do not pass
    per_out_ch_quant must keep that behaviour instead of silently switching to
    per-expert (per-tensor) weight scales.
    """
    captured: dict[str, bool] = {}

    class FakeKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs) -> None:
                captured["per_channel_quant"] = kwargs["per_channel_quant"]
                captured["per_out_ch_quant"] = kwargs["per_out_ch_quant"]

            return launch

    monkeypatch.setattr(fused_moe_module, "fused_moe_kernel", FakeKernel())

    fused_moe_module.invoke_fused_moe_triton_kernel(
        A=torch.ones((1, 1)),
        B=torch.ones((1, 1, 1)),
        C=torch.empty((1, 1, 1)),
        A_scale=torch.tensor([0.5]),
        B_scale=torch.ones((1, 1, 1)),
        topk_weights=torch.ones((1, 1)),
        sorted_token_ids=None,
        expert_ids=torch.zeros(1, dtype=torch.int32),
        num_tokens_post_padded=torch.ones(1, dtype=torch.int32),
        mul_routed_weight=True,
        top_k=1,
        config={"BLOCK_SIZE_M": 1, "BLOCK_SIZE_N": 1, "BLOCK_SIZE_K": 1},
        compute_type=tl.float32,
        use_fp8_w8a8=False,
        use_int8_w8a8=True,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=True,
    )

    assert captured["per_channel_quant"] is True
    assert captured["per_out_ch_quant"] is True


def test_triton_moe_launcher_rejects_noncontiguous_topk_weights() -> None:
    wide_topk_weights = torch.ones((2, 4))
    topk_weights = wide_topk_weights[:, :2]
    assert not topk_weights.is_contiguous()

    with pytest.raises(ValueError, match="topk_weights must be contiguous"):
        fused_moe_module.invoke_fused_moe_triton_kernel(
            A=torch.ones((2, 1)),
            B=torch.ones((1, 1, 1)),
            C=torch.empty((2, 2, 1)),
            A_scale=None,
            B_scale=None,
            topk_weights=topk_weights,
            sorted_token_ids=None,
            expert_ids=torch.zeros(1, dtype=torch.int32),
            num_tokens_post_padded=torch.ones(1, dtype=torch.int32),
            mul_routed_weight=True,
            top_k=2,
            config={"BLOCK_SIZE_M": 1, "BLOCK_SIZE_N": 1, "BLOCK_SIZE_K": 1},
            compute_type=tl.float32,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
        )


def iterative_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    global_num_experts: int,
    expert_map: torch.Tensor = None,
    renormalize: bool = False,
) -> torch.Tensor:
    """Baseline implementation of fused moe.

    Args:
        hidden_states: [*, hidden_size]
        w1: [num_experts, intermediate_size * 2, hidden_size]
        w2: [num_experts, hidden_size, intermediate_size]
        gating_output: [*, num_experts]
        expert_map: [num_experts]

    """
    orig_shape = hidden_states.shape
    hidden_size = hidden_states.shape[-1]
    num_tokens = hidden_states.shape[:-1].numel()
    num_experts = w1.shape[0]
    intermediate_size = w2.shape[-1]
    dtype = hidden_states.dtype

    hidden_states = hidden_states.view(num_tokens, hidden_size)
    gating_output = gating_output.view(num_tokens, global_num_experts)
    topk_weights = gating_output.softmax(dim=-1, dtype=torch.float)
    topk_weights, selected_experts = topk_weights.topk(topk, dim=-1)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights.to(dtype)

    if expert_map is not None:
        selected_experts = expert_map[selected_experts]

    final_hidden_states = None
    for expert_idx in range(num_experts):
        expert_w1 = w1[expert_idx]
        expert_w2 = w2[expert_idx]
        expert_mask = selected_experts == expert_idx
        expert_weights = (topk_weights * expert_mask).sum(dim=-1, keepdim=True)
        x = F.linear(hidden_states, expert_w1)
        gate = F.silu(x[:, :intermediate_size])
        x = x[:, intermediate_size:] * gate
        x = F.linear(x, expert_w2)
        current_hidden_states = x * expert_weights
        if final_hidden_states is None:
            final_hidden_states = current_hidden_states
        else:
            final_hidden_states = final_hidden_states + current_hidden_states

    return final_hidden_states.view(orig_shape)


NUM_EXPERTS = [8, 64, 192]
NUM_EXPERTS_LARGE = [128, 256]
EP_SIZE = [1, 4]
TOP_KS = [2, 6]
TOP_KS_SMALL = [1, 2]


class MarlinMoEQuantTestConfig(TypedDict):
    a_type: NotRequired[list[ScalarType]]
    b_type: ScalarType
    c_type: NotRequired[list[ScalarType]]
    group_blocks: list[int]


MOE_MARLIN_QUANT_TEST_CONFIGS: list[MarlinMoEQuantTestConfig] = [
    # AWQ-INT4
    {"b_type": scalar_types.uint4, "group_blocks": [-1, 2, 4, 8]},
    # GPTQ-INT4
    {
        "b_type": scalar_types.uint4b8,
        "group_blocks": [-1, 2, 4, 8],
    },
    # GPTQ-INT8
    {
        "b_type": scalar_types.uint8b128,
        "group_blocks": [-1, 2, 4, 8],
    },
    # FP8
    {"b_type": scalar_types.float8_e4m3fn, "group_blocks": [-1, 8]},
    # NVFP4
    {"b_type": scalar_types.float4_e2m1f, "group_blocks": [1]},
    # MXFP4
    {
        "a_type": [scalar_types.bfloat16],
        "b_type": scalar_types.float4_e2m1f,
        "c_type": [scalar_types.bfloat16],
        "group_blocks": [2],
    },
    # MXFP8
    {
        "a_type": [scalar_types.bfloat16],
        "b_type": scalar_types.float8_e4m3fn,
        "c_type": [scalar_types.bfloat16],
        "group_blocks": [2],
    },
]

FUSED_MOE_MNK_FACTORS = [
    (1, 128, 128),
    (1, 2048, 128),
    (33, 2048, 128),
    (32768, 2048, 511),
    (40000, 1024, 1024),
]

FUSED_MOE_MNK_FACTORS_SMALL_M = [
    (1, 128, 128),
    (1, 2048, 128),
    (2, 2048, 128),
    (2, 2048, 511),
]

FUSED_MOE_WN16_MNK_FACTORS = [
    (1, 128, 128),
    (1, 1024, 1024),
    (32, 2048, 128),
    (222, 2048, 1024),
]

vllm_config = VllmConfig()


def run_moe_test(
    baseline: Callable | torch.Tensor,
    moe_fn: Callable,
    a: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    score: torch.Tensor,
    topk: int,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    padding: bool = False,
    use_compile: bool = False,
    use_cudagraph: bool = False,
    atol: float = 2e-2,
    rtol: float = 0,
) -> torch.Tensor:
    if isinstance(baseline, torch.Tensor):
        baseline_output = baseline
    else:
        baseline_output = baseline(
            a,
            w1,
            w2,
            score,
            topk,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
        )

    # Pad the weight if moe padding is enabled
    if padding:
        w1 = F.pad(w1, (0, 128), "constant", 0)[..., 0:-128]
        w2 = F.pad(w2, (0, 128), "constant", 0)[..., 0:-128]

    if use_compile:
        moe_fn = torch.compile(moe_fn, backend="inductor", fullgraph=True)
        torch._dynamo.mark_dynamic(a, 0)
        torch._dynamo.mark_dynamic(score, 0)

    test_output = moe_fn(
        a,
        w1,
        w2,
        score,
        topk,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
    )

    if use_cudagraph:
        test_output.fill_(0)
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            test_output = moe_fn(
                a,
                w1,
                w2,
                score,
                topk,
                global_num_experts=global_num_experts,
                expert_map=expert_map,
            )
        torch.accelerator.synchronize()
        graph.replay()
        torch.accelerator.synchronize()

    torch.testing.assert_close(test_output, baseline_output, atol=atol, rtol=rtol)

    return baseline_output


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("ep_size", EP_SIZE)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("padding", [True, False])
@pytest.mark.parametrize("use_td", [False, True])
def test_fused_moe(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    ep_size: int,
    dtype: torch.dtype,
    padding: bool,
    use_td: bool,
    monkeypatch,
    workspace_init,
):
    if use_td and not hasattr(tl, "make_tensor_descriptor"):
        pytest.skip("Triton < 3.6 lacks tl.make_tensor_descriptor")
    if use_td and not moe_use_td_hw_supported():
        pytest.skip(
            "tensor_descriptor.gather requires XPU or NVIDIA Blackwell "
            "(sm100+); lowers to tile::gather4 (tcgen05/TMEM), which ptxas "
            "rejects on Hopper (sm90) and earlier"
        )
    monkeypatch.setenv("VLLM_TRITON_USE_TD", "1" if use_td else "0")
    set_random_seed(7)

    #
    # Setup test data
    #

    #
    # Setup test data
    #

    a = torch.randn((m, k), device=DEVICE_TYPE, dtype=dtype) / 10
    w1 = torch.randn((e, 2 * n, k), device=DEVICE_TYPE, dtype=dtype) / 10
    w2 = torch.randn((e, k, n), device=DEVICE_TYPE, dtype=dtype) / 10

    score = torch.randn((m, e), device=DEVICE_TYPE, dtype=dtype)

    if ep_size > 1:
        local_e = e // ep_size
        e_ids = torch.randint(0, e, (local_e,), device=DEVICE_TYPE, dtype=torch.int32)
        e_map = torch.full((e,), -1, device=DEVICE_TYPE, dtype=torch.int32)
        e_map[e_ids] = torch.arange(local_e, device=DEVICE_TYPE, dtype=torch.int32)
        w1 = w1[e_ids]
        w2 = w2[e_ids]
    else:
        e_map = None

    #
    # Setup test functions
    #
    quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

    m_fused_moe_fn = modular_triton_fused_moe(make_dummy_moe_config(), quant_config)

    def m_fused_moe(
        a: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        score: torch.Tensor,
        topk: int,
        global_num_experts: int = -1,
        expert_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        topk_weights, topk_ids, _ = fused_topk(a, score, topk, False)
        return m_fused_moe_fn.apply(
            a,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            apply_router_weight_on_input=False,
        )

    fused_moe_fn = functools.partial(fused_moe, renormalize=False)

    #
    # Run tests
    #
    runner = functools.partial(
        run_moe_test,
        a=a,
        w1=w1,
        w2=w2,
        score=score,
        topk=topk,
        global_num_experts=e,
        expert_map=e_map,
        padding=padding,
    )

    # Note: for now use_compile will error out if the problem size is
    # large enough to trigger chunking. I'm leaving the flag and
    # setup code in case we are able to revisit this later.
    use_compile = False

    use_cudagraph = n >= 1024 and k >= 1024 and current_platform.is_cuda_alike()

    with set_current_vllm_config(vllm_config):
        baseline_output = runner(torch_moe, iterative_moe)
        runner(
            baseline_output,
            fused_moe_fn,
            use_compile=use_compile,
            use_cudagraph=use_cudagraph,
        )
        runner(
            baseline_output,
            m_fused_moe,
            use_compile=use_compile,
            use_cudagraph=use_cudagraph,
        )


def test_fused_shared_expert_alignment(workspace_init):
    set_random_seed(7)
    m, n, k = 4, 64, 128
    routed_experts = 8
    physical_experts = routed_experts + 1
    dtype = torch.bfloat16

    a = torch.randn((m, k), device=DEVICE_TYPE, dtype=dtype) / 10
    w1 = torch.randn((physical_experts, 2 * n, k), device=DEVICE_TYPE, dtype=dtype) / 10
    w2 = torch.randn((physical_experts, k, n), device=DEVICE_TYPE, dtype=dtype) / 10
    topk_ids = torch.tensor(
        [[0, 8], [1, 8], [2, 8], [3, 8]], device=DEVICE_TYPE, dtype=torch.int32
    )
    topk_weights = torch.tensor(
        [[0.5, 1.0]] * m, device=DEVICE_TYPE, dtype=torch.float32
    )

    moe_config = make_dummy_moe_config(
        num_experts=physical_experts,
        experts_per_token=2,
        hidden_dim=k,
        intermediate_size=n,
        in_dtype=dtype,
        max_num_tokens=m,
    )
    modular_moe = modular_triton_fused_moe(moe_config, FUSED_MOE_UNQUANTIZED_CONFIG)

    with set_current_vllm_config(vllm_config):
        expected = torch_experts(a, w1, w2, topk_weights, topk_ids)
        actual = modular_moe.apply(
            hidden_states=a,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=routed_experts,
            expert_map=None,
            apply_router_weight_on_input=False,
        )

    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=0)


def test_fused_moe_int64_overflow(workspace_init):
    """Regression test for int32 overflow in stride*offset products.

    With large M, stride_cm * offs_token can exceed int32 max. Verifies
    the offs_token int64 cast (fix for #34413) prevents overflow and
    produces correct results.

    Reproduces the scenario from PR #34279.
    """
    # ~12 GB GPU memory needed for intermediate caches
    free_mem = torch.accelerator.get_memory_info()[0]
    if free_mem < 12 * 1024**3:
        pytest.skip("Insufficient GPU memory for overflow test")

    set_random_seed(7)

    m, n, k, e, topk = 100000, 2048, 1024, 8, 6
    dtype = torch.bfloat16

    a = torch.randn((m, k), device="cuda", dtype=dtype) / 10
    w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=dtype) / 10
    w2 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 10
    score = torch.randn((m, e), device="cuda", dtype=dtype)

    # Verify the test exercises the overflow condition:
    # C has shape (M, topk, N) where N = w1.size(1) = 2*n
    # stride_cm = C.stride(1) = N, max offs_token = M * topk
    # Product must exceed int32 max for this test to be meaningful
    N = w1.size(1)
    assert N * m * topk > 2**31 - 1, "Test params don't trigger int32 overflow"

    fused_moe_fn = functools.partial(fused_moe, renormalize=False)

    with set_current_vllm_config(vllm_config):
        run_moe_test(
            torch_moe,
            fused_moe_fn,
            a=a,
            w1=w1,
            w2=w2,
            score=score,
            topk=topk,
            global_num_experts=e,
        )


@pytest.mark.parametrize("m", [1, 2, 4])
@pytest.mark.parametrize("host_resident", [False, True])
@pytest.mark.parametrize("modular", [True, False])
def test_host_resident_weights_take_sorted_path(
    m: int, host_resident: bool, modular: bool, monkeypatch, workspace_init
):
    """At small batch the naive path reads an expert once per (token, expert)
    pair. Weights read from host memory in place (UVA offloading) must take
    the sorted path instead, with the same output."""
    from vllm.platforms import current_platform
    from vllm.utils.platform_utils import is_uva_available

    if host_resident and not is_uva_available():
        pytest.skip("needs UVA")
    set_random_seed(7)
    e, n, k, topk, dtype = 128, 256, 128, 8, torch.bfloat16
    # Inputs scaled so that outputs sit well above the tolerance below.
    a = torch.randn((m, k), device="cuda", dtype=dtype)
    w1 = torch.randn((e, 2 * n, k), dtype=dtype) / 8
    w2 = torch.randn((e, k, n), dtype=dtype) / 8
    score = torch.randn((m, e), device="cuda", dtype=dtype)
    if host_resident:
        w1_dev = current_platform.get_accelerator_view_from_cpu_tensor(w1.pin_memory())
        w2_dev = current_platform.get_accelerator_view_from_cpu_tensor(w2.pin_memory())
        w1_dev._vllm_is_uva_offloaded = True
        w2_dev._vllm_is_uva_offloaded = True
    else:
        w1_dev, w2_dev = w1.cuda(), w2.cuda()

    aligned: list[int] = []
    align = fused_moe_module.moe_align_block_size

    def counting_align(*args, **kwargs):
        aligned.append(1)
        return align(*args, **kwargs)

    monkeypatch.setattr(fused_moe_module, "moe_align_block_size", counting_align)
    with set_current_vllm_config(vllm_config):
        if modular:
            fused_moe_fn = modular_triton_fused_moe(
                make_dummy_moe_config(), FUSED_MOE_UNQUANTIZED_CONFIG
            )
            topk_weights, topk_ids, _ = fused_topk(a, score, topk, False)
            out = fused_moe_fn.apply(
                a,
                w1_dev,
                w2_dev,
                topk_weights,
                topk_ids,
                activation=MoEActivation.SILU,
                global_num_experts=e,
                expert_map=None,
                apply_router_weight_on_input=False,
            )
        else:
            out = fused_moe(a, w1_dev, w2_dev, score, topk, renormalize=False)
        ref = torch_moe(a, w1.cuda(), w2.cuda(), score, topk)
    assert ref.abs().mean() > 0.1
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    expected_aligned = host_resident or (current_platform.is_integrated_gpu() and m > 1)
    assert bool(aligned) == expected_aligned


@pytest.mark.parametrize("m", [1, 2, 4, 8])
@pytest.mark.parametrize("is_integrated", [False, True])
def test_integrated_gpu_expert_assignment(
    m: int, is_integrated: bool, monkeypatch, workspace_init
):
    """Integrated GPUs (such as GB10 / DGX Spark) take the naive path only
    at batch 1 to avoid repeated weight reads over unified memory.
    Discrete GPUs preserve the heuristic threshold."""
    from vllm.platforms import current_platform

    monkeypatch.setattr(
        current_platform, "is_integrated_gpu", lambda device_id=0: is_integrated
    )
    aligned: list[int] = []
    align = fused_moe_module.moe_align_block_size

    def counting_align(*args, **kwargs):
        aligned.append(1)
        return align(*args, **kwargs)

    monkeypatch.setattr(fused_moe_module, "moe_align_block_size", counting_align)

    set_random_seed(7)
    e, n, k, topk, dtype = 128, 256, 128, 8, torch.bfloat16
    a = torch.randn((m, k), device="cuda", dtype=dtype)
    w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=dtype) / 8
    w2 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 8
    score = torch.randn((m, e), device="cuda", dtype=dtype)

    with set_current_vllm_config(vllm_config):
        out = fused_moe(a, w1, w2, score, topk, renormalize=False)
        ref = torch_moe(a, w1, w2, score, topk)

    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    expected_aligned = (m > 1) if is_integrated else (m * topk * 4 > e)
    assert bool(aligned) == expected_aligned


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS_SMALL_M)
@pytest.mark.parametrize("e", NUM_EXPERTS_LARGE)
@pytest.mark.parametrize("topk", TOP_KS_SMALL)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("padding", [True, False])
def test_naive_block_assignment_moe(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    dtype: torch.dtype,
    padding: bool,
    monkeypatch,
    workspace_init,
):
    set_random_seed(7)

    #
    # Setup test data
    #

    #
    # Setup test data
    #

    a = torch.randn((m, k), device="cuda", dtype=dtype) / 10
    w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=dtype) / 10
    w2 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 10

    score = torch.randn((m, e), device="cuda", dtype=dtype)

    e_map = None

    #
    # Setup test functions
    #
    quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

    m_fused_moe_fn = modular_triton_fused_moe(make_dummy_moe_config(), quant_config)

    def m_fused_moe(
        a: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        score: torch.Tensor,
        topk: int,
        global_num_experts: int = -1,
        expert_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        topk_weights, topk_ids, _ = fused_topk(a, score, topk, False)
        return m_fused_moe_fn.apply(
            a,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            apply_router_weight_on_input=False,
        )

    fused_moe_fn = functools.partial(fused_moe, renormalize=False)

    #
    # Run tests
    #
    runner = functools.partial(
        run_moe_test,
        a=a,
        w1=w1,
        w2=w2,
        score=score,
        topk=topk,
        global_num_experts=e,
        expert_map=e_map,
        padding=padding,
    )

    # Note: for now use_compile will error out if the problem size is
    # large enough to trigger chunking. I'm leaving the flag and
    # setup code in case we are able to revisit this later.
    use_compile = False

    use_cudagraph = n >= 1024 and k >= 1024 and current_platform.is_cuda_alike()

    with set_current_vllm_config(vllm_config):
        baseline_output = runner(torch_moe, iterative_moe)
        runner(
            baseline_output,
            fused_moe_fn,
            use_compile=use_compile,
            use_cudagraph=use_cudagraph,
        )
        runner(
            baseline_output,
            m_fused_moe,
            use_compile=use_compile,
            use_cudagraph=use_cudagraph,
        )


def _make_wn16_weights(
    e: int,
    n: int,
    k: int,
    group_size: int,
    has_zp: bool,
    weight_bits: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, ...]:
    w1 = torch.randn((e, 2 * n, k), device=DEVICE_TYPE, dtype=dtype) / 10
    w2 = torch.randn((e, k, n), device=DEVICE_TYPE, dtype=dtype) / 10

    if weight_bits == 4:
        pack_factor = 2
        quant_type = scalar_types.uint4 if has_zp else scalar_types.uint4b8
    elif weight_bits == 8:
        pack_factor = 1
        quant_type = scalar_types.uint8 if has_zp else scalar_types.uint8b128

    w1_ref = w1.clone()
    w2_ref = w2.clone()
    w1_qweight = torch.empty(
        (e, 2 * n, k // pack_factor), device=DEVICE_TYPE, dtype=torch.uint8
    )
    w2_qweight = torch.empty(
        (e, k, n // pack_factor), device=DEVICE_TYPE, dtype=torch.uint8
    )
    w1_scales = torch.empty(
        (e, 2 * n, k // group_size), device=DEVICE_TYPE, dtype=dtype
    )
    w2_scales = torch.empty((e, k, n // group_size), device=DEVICE_TYPE, dtype=dtype)
    w1_qzeros = torch.empty(
        (e, 2 * n // pack_factor, k // group_size),
        device=DEVICE_TYPE,
        dtype=torch.uint8,
    )
    w2_qzeros = torch.empty(
        (e, k // pack_factor, n // group_size), device=DEVICE_TYPE, dtype=torch.uint8
    )

    for i in range(e * 2):
        expert_id = i % e
        if i // e == 0:
            w, w_ref, w_qweight, w_scales, w_qzeros = (
                w1,
                w1_ref,
                w1_qweight,
                w1_scales,
                w1_qzeros,
            )
        else:
            w, w_ref, w_qweight, w_scales, w_qzeros = (
                w2,
                w2_ref,
                w2_qweight,
                w2_scales,
                w2_qzeros,
            )
        weight, qweight, scales, qzeros = quantize_weights(
            w[expert_id].T, quant_type, group_size, has_zp, False
        )
        weight = weight.T
        qweight = qweight.T.contiguous().to(torch.uint8)
        scales = scales.T
        if has_zp:
            qzeros = qzeros.T.contiguous().to(torch.uint8)
        if weight_bits == 4:
            qweight = qweight[:, 1::2] * 16 + qweight[:, ::2]
            if has_zp:
                qzeros = qzeros[1::2, :] * 16 + qzeros[::2, :]

        w_ref[expert_id] = weight
        w_qweight[expert_id] = qweight
        w_scales[expert_id] = scales
        if has_zp:
            w_qzeros[expert_id] = qzeros

    return (
        w1_ref,
        w2_ref,
        w1_qweight,
        w2_qweight,
        w1_scales,
        w2_scales,
        w1_qzeros,
        w2_qzeros,
    )


# TD and pointer paths may round output elements differently. At the output
# magnitude (~0.03, bf16 ULP 1.2e-4) this allows about 6 ULP, far below the
# error of a wrong nibble order.
WN16_TD_TOL = dict(atol=2.5e-4, rtol=1.6e-2)


def _skip_unless_moe_td_supported() -> None:
    if not hasattr(tl, "make_tensor_descriptor"):
        pytest.skip("Triton < 3.6 lacks tl.make_tensor_descriptor")
    if not moe_use_td_hw_supported():
        pytest.skip("tensor_descriptor.gather requires XPU or NVIDIA sm100+")


def _record_wn16_flag(monkeypatch, flag: str) -> list[bool]:
    """Record a keyword argument of every fused_moe_kernel_gptq_awq launch."""
    kernel = fused_moe_module.fused_moe_kernel_gptq_awq
    launches: list[bool] = []

    class Spy:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append(kwargs[flag])
                return kernel[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(fused_moe_module, "fused_moe_kernel_gptq_awq", Spy())
    return launches


def _record_wn16_use_td(monkeypatch) -> list[bool]:
    return _record_wn16_flag(monkeypatch, "USE_TD")


@pytest.mark.parametrize("m,n,k", FUSED_MOE_WN16_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("ep_size", EP_SIZE)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("has_zp", [True, False])
@pytest.mark.parametrize("weight_bits,use_td", [(4, False), (4, True), (8, False)])
@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="MoE WNA16 Triton kernels require CUDA/ROCm or XPU.",
)
def test_fused_moe_wn16(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    ep_size: int,
    dtype: torch.dtype,
    group_size: int,
    has_zp: bool,
    weight_bits: int,
    use_td: bool,
    monkeypatch,
):
    if use_td:
        _skip_unless_moe_td_supported()
    a = torch.randn((m, k), device=DEVICE_TYPE, dtype=dtype) / 10
    score = torch.randn((m, e), device=DEVICE_TYPE, dtype=dtype)
    (
        w1_ref,
        w2_ref,
        w1_qweight,
        w2_qweight,
        w1_scales,
        w2_scales,
        w1_qzeros,
        w2_qzeros,
    ) = _make_wn16_weights(e, n, k, group_size, has_zp, weight_bits, dtype)

    if ep_size > 1:
        local_e = e // ep_size
        e_ids = torch.randint(0, e, (local_e,), device=DEVICE_TYPE, dtype=torch.int32)
        e_map = torch.full((e,), -1, device=DEVICE_TYPE, dtype=torch.int32)
        e_map[e_ids] = torch.arange(local_e, device=DEVICE_TYPE, dtype=torch.int32)
        w1_ref = w1_ref[e_ids]
        w2_ref = w2_ref[e_ids]
        w1_qweight = w1_qweight[e_ids]
        w2_qweight = w2_qweight[e_ids]
        w1_scales = w1_scales[e_ids]
        w2_scales = w2_scales[e_ids]
        w1_qzeros = w1_qzeros[e_ids]
        w2_qzeros = w2_qzeros[e_ids]
    else:
        e_map = None

    if weight_bits == 4:
        quant_config_builder = int4_w4a16_moe_quant_config
    else:
        assert weight_bits == 8
        quant_config_builder = int8_w8a16_moe_quant_config

    quant_config = quant_config_builder(
        w1_scale=w1_scales,
        w2_scale=w2_scales,
        w1_zp=w1_qzeros if has_zp else None,
        w2_zp=w2_qzeros if has_zp else None,
        block_shape=[0, group_size],
    )

    def run() -> torch.Tensor:
        return fused_moe(
            a,
            w1_qweight,
            w2_qweight,
            score,
            topk,
            renormalize=False,
            global_num_experts=e,
            expert_map=e_map,
            quant_config=quant_config,
        )

    launches = _record_wn16_use_td(monkeypatch)
    with set_current_vllm_config(vllm_config):
        monkeypatch.setenv("VLLM_TRITON_USE_TD", "0")
        triton_output = run()
        torch_output = torch_moe(a, w1_ref, w2_ref, score, topk, expert_map=e_map)
        assert not any(launches)
        if use_td:
            if not launches:
                pytest.skip("shape is routed to the CUDA WNA16 kernel")
            launches.clear()
            monkeypatch.setenv("VLLM_TRITON_USE_TD", "1")
            td_output = run()
            # TD is gated off for a single token (in both GEMMs) and at the
            # default BLOCK_SIZE_M=32, used for 20 < m <= 40.
            assert any(launches) == (m > 1 and not 20 < m <= 40)
            torch.testing.assert_close(td_output, triton_output, **WN16_TD_TOL)

    torch.testing.assert_close(triton_output, torch_output, atol=2e-2, rtol=0)


@pytest.mark.parametrize(
    "m,n,k,group_size,config",
    [
        # Smallest BLOCK_SIZE_M the gather allows.
        (33, 512, 128, 32, {"BLOCK_SIZE_M": 8, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 32}),
        # N tail in both GEMMs (N = 2 * n and N = k).
        (33, 96, 96, 32, {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32}),
    ],
)
@pytest.mark.parametrize("has_zp", [True, False])
def test_fused_moe_wn16_td_forced_config(
    m: int,
    n: int,
    k: int,
    group_size: int,
    config: dict[str, int],
    has_zp: bool,
    monkeypatch,
):
    _skip_unless_moe_td_supported()
    e, topk, dtype = 8, 2, torch.bfloat16
    a = torch.randn((m, k), device=DEVICE_TYPE, dtype=dtype) / 10
    score = torch.randn((m, e), device=DEVICE_TYPE, dtype=dtype)
    (
        w1_ref,
        w2_ref,
        w1_qweight,
        w2_qweight,
        w1_scales,
        w2_scales,
        w1_qzeros,
        w2_qzeros,
    ) = _make_wn16_weights(e, n, k, group_size, has_zp, 4, dtype)
    quant_config = int4_w4a16_moe_quant_config(
        w1_scale=w1_scales,
        w2_scale=w2_scales,
        w1_zp=w1_qzeros if has_zp else None,
        w2_zp=w2_qzeros if has_zp else None,
        block_shape=[0, group_size],
    )

    def run(use_td: bool) -> torch.Tensor:
        monkeypatch.setenv("VLLM_TRITON_USE_TD", "1" if use_td else "0")
        with override_config({**config, "GROUP_SIZE_M": 1, "SPLIT_K": 1}):
            return fused_moe(
                a,
                w1_qweight,
                w2_qweight,
                score,
                topk,
                renormalize=False,
                global_num_experts=e,
                quant_config=quant_config,
            )

    launches = _record_wn16_use_td(monkeypatch)
    with set_current_vllm_config(vllm_config):
        pointer_output = run(use_td=False)
        launches.clear()
        td_output = run(use_td=True)
        torch_output = torch_moe(a, w1_ref, w2_ref, score, topk)

    assert launches == [True, True]
    torch.testing.assert_close(td_output, pointer_output, **WN16_TD_TOL)
    torch.testing.assert_close(td_output, torch_output, atol=2e-2, rtol=0)


@pytest.mark.parametrize("m", [1, 8, 16])
@pytest.mark.parametrize("has_zp", [True, False])
def test_triton_wna16_experts_td(m: int, has_zp: bool, monkeypatch, workspace_init):
    """TritonWNA16Experts (`--moe-backend triton`) launches the WNA16 Triton
    kernel directly with its default config, including BLOCK_SIZE_M 8/16
    shapes that fused_experts sends to the CUDA WNA16 kernel."""
    _skip_unless_moe_td_supported()
    e, topk, n, k, group_size, dtype = 8, 2, 128, 128, 32, torch.bfloat16
    a = torch.randn((m, k), device=DEVICE_TYPE, dtype=dtype) / 10
    score = torch.randn((m, e), device=DEVICE_TYPE, dtype=dtype)
    (
        w1_ref,
        w2_ref,
        w1_qweight,
        w2_qweight,
        w1_scales,
        w2_scales,
        w1_qzeros,
        w2_qzeros,
    ) = _make_wn16_weights(e, n, k, group_size, has_zp, 4, dtype)
    quant_config = int4_w4a16_moe_quant_config(
        w1_scale=w1_scales,
        w2_scale=w2_scales,
        w1_zp=w1_qzeros if has_zp else None,
        w2_zp=w2_qzeros if has_zp else None,
        block_shape=[0, group_size],
    )
    moe_fn = modular_triton_fused_moe(
        make_dummy_moe_config(), quant_config, experts_cls=TritonWNA16Experts
    )
    topk_weights, topk_ids, _ = fused_topk(a, score.float(), topk, False)

    def run(use_td: bool) -> torch.Tensor:
        monkeypatch.setenv("VLLM_TRITON_USE_TD", "1" if use_td else "0")
        return moe_fn.apply(
            a,
            w1_qweight,
            w2_qweight,
            topk_weights,
            topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=False,
        )

    launches = _record_wn16_use_td(monkeypatch)
    with set_current_vllm_config(vllm_config):
        pointer_output = run(use_td=False)
        assert launches == [False, False]
        launches.clear()
        td_output = run(use_td=True)
        torch_output = torch_moe(a, w1_ref, w2_ref, score, topk)

    # [first GEMM, down projection]: no TD in either for a single token.
    assert launches == [m > 1, m > 1]
    torch.testing.assert_close(td_output, pointer_output, **WN16_TD_TOL)
    torch.testing.assert_close(td_output, torch_output, atol=2e-2, rtol=0)


@pytest.mark.parametrize(
    "m,k,block_m,block_k,use_int4,hw_supported,num_input_tokens,expected",
    [
        (16, 128, 16, 32, True, True, None, True),
        (16, 128, 8, 32, True, True, None, True),
        (16, 128, 32, 32, True, True, None, False),
        (16, 128, 4, 32, True, True, None, False),
        (1, 128, 16, 32, True, True, None, False),
        # Down projection: A has num_input_tokens * top_k rows.
        (4, 128, 16, 32, True, True, 1, False),
        (4, 128, 16, 32, True, True, 2, True),
        (16, 96, 16, 64, True, True, None, False),
        (16, 128, 16, 16, True, True, None, False),
        (16, 128, 16, 32, False, True, None, False),
        (16, 128, 16, 32, True, False, None, False),
    ],
)
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_wna16_triton_launcher_td_gate(
    m: int,
    k: int,
    block_m: int,
    block_k: int,
    use_int4: bool,
    hw_supported: bool,
    num_input_tokens: int | None,
    expected: bool,
    batch_invariant: bool,
    monkeypatch,
) -> None:
    captured: dict[str, bool] = {}

    class FakeKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs) -> None:
                captured["USE_TD"] = kwargs["USE_TD"]

            return launch

    monkeypatch.setenv("VLLM_TRITON_USE_TD", "1")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1" if batch_invariant else "0")
    monkeypatch.setattr(fused_moe_module, "fused_moe_kernel_gptq_awq", FakeKernel())
    monkeypatch.setattr(
        fused_moe_module, "moe_use_td_hw_supported", lambda: hw_supported
    )
    monkeypatch.setattr(fused_moe_module, "set_triton_allocator", lambda device: None)
    e, n, group_size = 4, 64, 32
    pack_factor = 2 if use_int4 else 1
    fused_moe_module.invoke_fused_moe_wna16_triton_kernel(
        A=torch.empty((m, k)),
        B=torch.empty((e, n, k // pack_factor), dtype=torch.uint8),
        C=torch.empty((m, 1, n)),
        B_scale=torch.empty((e, n, k // group_size)),
        B_zp=None,
        topk_weights=None,
        sorted_token_ids=torch.zeros(block_m, dtype=torch.int32),
        expert_ids=torch.zeros(1, dtype=torch.int32),
        num_tokens_post_padded=torch.ones(1, dtype=torch.int32),
        mul_routed_weight=False,
        top_k=1,
        config={"BLOCK_SIZE_M": block_m, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": block_k},
        compute_type=tl.bfloat16,
        use_int8_w8a16=not use_int4,
        use_int4_w4a16=use_int4,
        block_shape=[0, group_size],
        num_input_tokens=num_input_tokens,
    )
    assert captured["USE_TD"] is (expected and not batch_invariant)


def _on_awq_fast_path_gpu() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx12x, on_gfx1100

    return on_gfx12x() or on_gfx1100()


def _set_rocm_arch(monkeypatch, arch: str) -> None:
    import vllm.platforms.rocm as rocm_platform

    monkeypatch.setattr(rocm_platform, "on_gfx12x", lambda: arch == "gfx12x")
    monkeypatch.setattr(rocm_platform, "on_gfx1100", lambda: arch == "gfx1100")


@pytest.mark.skipif(
    not _on_awq_fast_path_gpu(),
    reason="the group-aligned AWQ fast path runs on gfx12x and gfx1100",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "m,group_size,config",
    [
        # Default tiles, one batch size per regime.
        (1, 64, None),
        (32, 128, None),
        (222, 128, None),
        # The gfx1100 N tile, on every GPU.
        (32, 64, {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64}),
    ],
)
def test_fused_moe_wn16_awq_fast_path(
    m: int,
    group_size: int,
    config: dict[str, int] | None,
    dtype: torch.dtype,
    monkeypatch,
):
    e, topk, n, k = 8, 2, 256, 512
    a = torch.randn((m, k), device=DEVICE_TYPE, dtype=dtype) / 10
    score = torch.randn((m, e), device=DEVICE_TYPE, dtype=dtype)
    (
        w1_ref,
        w2_ref,
        w1_qweight,
        w2_qweight,
        w1_scales,
        w2_scales,
        w1_qzeros,
        w2_qzeros,
    ) = _make_wn16_weights(e, n, k, group_size, True, 4, dtype)
    quant_config = int4_w4a16_moe_quant_config(
        w1_scale=w1_scales,
        w2_scale=w2_scales,
        w1_zp=w1_qzeros,
        w2_zp=w2_qzeros,
        block_shape=[0, group_size],
    )

    launches = _record_wn16_flag(monkeypatch, "USE_RDNA_AWQ_FAST_PATH")
    if config is not None:
        config = {**config, "GROUP_SIZE_M": 1, "SPLIT_K": 1}
    with set_current_vllm_config(vllm_config), override_config(config):
        output = fused_moe(
            a,
            w1_qweight,
            w2_qweight,
            score,
            topk,
            global_num_experts=e,
            quant_config=quant_config,
        )
        ref = torch_moe(a.float(), w1_ref.float(), w2_ref.float(), score, topk)

    assert launches == [True, True]
    # About three times the measured error, for outputs up to ~0.13.
    torch.testing.assert_close(
        output.float(), ref, atol=0.25 * torch.finfo(dtype).eps, rtol=0
    )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm tile selection only")
@pytest.mark.parametrize(
    "arch,m,k,group_size,has_zp,tiles",
    [
        ("gfx12x", 16, 256, 128, True, (16, 128, 128, 1)),
        ("gfx12x", 64, 256, 128, True, (16, 256, 128, 1)),
        ("gfx12x", 2048, 256, 128, True, (32, 128, 128, 2)),
        ("gfx1100", 16, 256, 64, True, (16, 64, 64, 1)),
        ("gfx1100", 32, 256, 128, True, (16, 64, 128, 1)),
        ("gfx1100", 512, 256, 128, True, (16, 128, 128, 1)),
        ("gfx1100", 2048, 256, 128, True, None),
        ("other", 64, 256, 128, True, None),
        # Symmetric weights, K not a multiple of the group size, and group 32.
        ("gfx12x", 64, 256, 128, False, None),
        ("gfx12x", 64, 192, 128, True, None),
        ("gfx12x", 64, 256, 32, True, None),
    ],
)
def test_wna16_awq_fast_path_default_config(
    arch: str,
    m: int,
    k: int,
    group_size: int,
    has_zp: bool,
    tiles: tuple[int, int, int, int] | None,
    monkeypatch,
):
    _set_rocm_arch(monkeypatch, arch)
    config = fused_moe_module.get_default_config(
        M=m,
        E=8,
        N=192,
        K=k,
        topk=2,
        dtype="int4_w4a16",
        block_shape=[0, group_size],
        has_zp=has_zp,
    )
    if tiles is None:
        assert config.keys() == {"BLOCK_SIZE_M", "GROUP_SIZE_M", "SPLIT_K"}
        return
    keys = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "num_stages")
    assert tuple(config[key] for key in keys) == tiles
    assert config["num_warps"] == 4


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm launch flags only")
@pytest.mark.parametrize(
    "arch,block_m,group_size,fast_path,use_a32",
    [
        ("gfx12x", 32, 128, True, True),
        ("gfx12x", 16, 128, True, False),
        ("gfx12x", 32, 32, False, False),
        # gfx1100 is slower than the generic path with taller tiles.
        ("gfx1100", 16, 128, True, False),
        ("gfx1100", 32, 128, False, False),
        ("other", 16, 128, False, False),
    ],
)
def test_wna16_triton_launcher_awq_fast_path_gate(
    arch: str,
    block_m: int,
    group_size: int,
    fast_path: bool,
    use_a32: bool,
    monkeypatch,
):
    _set_rocm_arch(monkeypatch, arch)
    captured: dict[str, Any] = {}

    class FakeKernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: captured.update(kwargs)

    monkeypatch.setattr(fused_moe_module, "fused_moe_kernel_gptq_awq", FakeKernel())
    m, e, n, k = 32, 4, 128, 256
    fused_moe_module.invoke_fused_moe_wna16_triton_kernel(
        A=torch.empty((m, k), dtype=torch.bfloat16),
        B=torch.empty((e, n, k // 2), dtype=torch.uint8),
        C=torch.empty((m, 1, n), dtype=torch.bfloat16),
        B_scale=torch.empty((e, n, k // group_size)),
        B_zp=torch.empty((e, n // 2, k // group_size), dtype=torch.uint8),
        topk_weights=None,
        sorted_token_ids=torch.zeros(block_m, dtype=torch.int32),
        expert_ids=torch.zeros(1, dtype=torch.int32),
        num_tokens_post_padded=torch.ones(1, dtype=torch.int32),
        mul_routed_weight=False,
        top_k=1,
        config={"BLOCK_SIZE_M": block_m, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128},
        compute_type=tl.bfloat16,
        use_int8_w8a16=False,
        use_int4_w4a16=True,
        block_shape=[0, group_size],
    )
    assert captured["USE_RDNA_AWQ_FAST_PATH"] is fast_path
    assert captured["USE_A32"] is use_a32


MARLIN_MOE_SCENARIOS = [
    # (m, n, k, e, topk, ep_size)
    # N>=256 required for Marlin kernel thread config for MXFP8.
    # Single token, small matrices
    (1, 128, 256, 5, 2, 1),
    # Single token, large matrices
    (1, 1024, 2048, 5, 2, 1),
    # Unaligned m, small matrices
    (133, 256, 256, 5, 2, 1),
    # Unaligned m, large matrices
    (133, 1024, 2048, 12, 3, 1),
    # Aligned batch, small matrices
    (128, 256, 256, 5, 2, 1),
    # Aligned batch, large matrices
    (128, 1024, 2048, 12, 3, 1),
    # Expert parallelism
    (64, 1024, 2048, 12, 3, 4),
]


def marlin_moe_generate_valid_test_cases():
    import itertools

    def is_valid(
        a_type,
        b_type,
        c_type,
        group_blocks,
        m,
        n,
        k,
        e,
        topk,
        ep_size,
    ):
        group_size = group_blocks if group_blocks <= 0 else group_blocks * 16
        if group_size > 0 and k % group_size != 0:
            return False
        if group_size in [k, n]:
            return False
        if b_type == scalar_types.float8_e4m3fn and group_size == 32:
            return False
        return a_type is c_type

    cases = []
    for quant_test_config in MOE_MARLIN_QUANT_TEST_CONFIGS:
        f16_types = [scalar_types.float16]
        inner_combinations = list(
            itertools.product(
                quant_test_config.get("a_type", f16_types),
                [quant_test_config["b_type"]],
                quant_test_config.get("c_type", f16_types),
                quant_test_config["group_blocks"],
            )
        )

        for sub_case in inner_combinations:
            for scenario in MARLIN_MOE_SCENARIOS:
                m, n, k, e, topk, ep_size = scenario
                args = sub_case + (m, n, k, e, topk, ep_size)
                if is_valid(*args):
                    cases.append(args)
    return cases


@dataclass(slots=True)
class MarlinMoEWeightData:
    w_ref: torch.Tensor
    qweight: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor | None
    zeros: torch.Tensor | None
    marlin_bias: torch.Tensor | None

    @staticmethod
    def make(
        w: torch.Tensor,
        quant_type: ScalarType,
        group_size: int,
        bias: torch.Tensor | None = None,
    ) -> "MarlinMoEWeightData":
        assert w.ndim == 3

        has_zp = quant_type in [scalar_types.uint4, scalar_types.uint8]

        w_ref_l: list[torch.Tensor] = []
        qweight_l: list[torch.Tensor] = []
        scales_l: list[torch.Tensor] = []
        global_scale_l: list[torch.Tensor] = []
        zeros_l: list[torch.Tensor] = []
        bias_l: list[torch.Tensor] = []

        for i in range(w.shape[0]):
            if quant_type == scalar_types.float4_e2m1f:
                if group_size == 16:
                    w_ref, qweight, scales, global_scale = (
                        rand_marlin_weight_nvfp4_like(w[i], group_size)
                    )
                else:
                    w_ref, qweight, scales = rand_marlin_weight_mxfp4_like(
                        w[i], group_size
                    )
                    global_scale = None

                w_ref_l.append(w_ref.T)
                qweight_l.append(qweight)
                scales_l.append(scales)
                if global_scale is not None:
                    global_scale_l.append(global_scale)
            elif quant_type == scalar_types.float8_e4m3fn:
                w_ref, qweight, scales = marlin_quant_fp8_torch(w[i], group_size)
                w_ref_l.append(w_ref.T)
                qweight_l.append(qweight)
                scales_l.append(scales)
            elif has_zp:
                w_ref, qweight, scales, zeros = awq_marlin_quantize(
                    w[i].transpose(1, 0),
                    quant_type,
                    group_size,
                )

                w_ref_l.append(w_ref.T)
                qweight_l.append(qweight)
                scales_l.append(scales)
                zeros_l.append(zeros)
            else:
                w_ref, qweight, scales = marlin_quantize(
                    w[i].transpose(1, 0),
                    quant_type,
                    group_size,
                )

                w_ref_l.append(w_ref.T)
                qweight_l.append(qweight)
                scales_l.append(scales)

            if bias is not None:
                bias_l.append(marlin_permute_bias(bias[i]))

        w_ref = stack_and_dev(w_ref_l)
        qweight = stack_and_dev(qweight_l).contiguous()
        scales = stack_and_dev(scales_l)
        global_scale = stack_and_dev(global_scale_l) if global_scale_l else None
        zeros = stack_and_dev(zeros_l) if zeros_l else None
        marlin_bias = stack_and_dev(bias_l) if bias_l else None

        return MarlinMoEWeightData(
            w_ref=w_ref,
            qweight=qweight,
            scales=scales,
            global_scale=global_scale,
            zeros=zeros,
            marlin_bias=marlin_bias,
        )


def _stack_marlin_moe_weight_data(
    weights: list[MarlinMoEWeightData],
) -> MarlinMoEWeightData:
    def maybe_stack(values: list[torch.Tensor | None]) -> torch.Tensor | None:
        if values[0] is None:
            return None
        return stack_and_dev([v for v in values if v is not None])

    return MarlinMoEWeightData(
        w_ref=stack_and_dev([w.w_ref for w in weights]),
        qweight=stack_and_dev([w.qweight for w in weights]).contiguous(),
        scales=stack_and_dev([w.scales for w in weights]),
        global_scale=maybe_stack([w.global_scale for w in weights]),
        zeros=maybe_stack([w.zeros for w in weights]),
        marlin_bias=maybe_stack([w.marlin_bias for w in weights]),
    )


def _make_constant_nvfp4_marlin_weight(
    size_n: int,
    size_k: int,
    global_scale: float,
    dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> MarlinMoEWeightData:
    """Build deterministic all-+1 FP4 weights with uniform NVFP4 scales."""
    assert size_k % 16 == 0
    # E2M1 nibble 0x2 is +1.0; FP8 E4M3 scale 448 gives scale_factor == 1.
    fp4_weight = torch.full(
        (size_n, size_k // 2), 0x22, dtype=torch.uint8, device="cuda"
    )
    qweight = ops.gptq_marlin_repack(
        b_q_weight=fp4_weight.view(torch.int32).T.contiguous(),
        size_k=size_k,
        size_n=size_n,
        num_bits=4,
    )
    fp8_scales = torch.full(
        (size_n, size_k // 16), 448.0, dtype=torch.float32, device="cuda"
    ).to(torch.float8_e4m3fn)
    marlin_scales = marlin_permute_scales(
        s=fp8_scales.T.to(dtype),
        size_k=size_k,
        size_n=size_n,
        group_size=16,
    )
    marlin_scales, scale_factor = nvfp4_marlin_process_scales(marlin_scales)
    global_scale_tensor = torch.tensor(global_scale, dtype=dtype, device="cuda")
    processed_global_scale = (
        nvfp4_marlin_process_global_scale(global_scale_tensor).to(torch.float32)
        / scale_factor
    )
    w_ref = torch.full(
        (size_n, size_k), 448.0 * global_scale, dtype=dtype, device="cuda"
    )
    return MarlinMoEWeightData(
        w_ref=w_ref,
        qweight=qweight,
        scales=marlin_scales,
        global_scale=processed_global_scale,
        zeros=None,
        marlin_bias=marlin_permute_bias(bias) if bias is not None else None,
    )


def _make_constant_mxfp4_marlin_weight(
    size_n: int,
    size_k: int,
    dtype: torch.dtype,
    scale_exp: int = 122,
    bias: torch.Tensor | None = None,
) -> MarlinMoEWeightData:
    """Build deterministic all-+1 FP4 weights with uniform MXFP4 scales."""
    assert size_k % 32 == 0
    fp4_weight = torch.full(
        (size_n, size_k // 2), 0x22, dtype=torch.uint8, device="cuda"
    )
    qweight = ops.gptq_marlin_repack(
        b_q_weight=fp4_weight.view(torch.int32).T.contiguous(),
        size_k=size_k,
        size_n=size_n,
        num_bits=4,
    )
    scale_u8 = torch.full(
        (size_n, size_k // 32), scale_exp, dtype=torch.uint8, device="cuda"
    )
    e8m0_scales = scale_u8.view(torch.float8_e8m0fnu)
    marlin_scales = marlin_permute_scales(
        s=e8m0_scales.T.to(dtype),
        size_k=size_k,
        size_n=size_n,
        group_size=32,
    )
    marlin_scales = mxfp4_marlin_process_scales(marlin_scales).to(torch.float8_e8m0fnu)
    weight_scale = 2.0 ** (scale_exp - 127)
    w_ref = torch.full((size_n, size_k), weight_scale, dtype=dtype, device="cuda")
    return MarlinMoEWeightData(
        w_ref=w_ref,
        qweight=qweight,
        scales=marlin_scales,
        global_scale=None,
        zeros=None,
        marlin_bias=marlin_permute_bias(bias) if bias is not None else None,
    )


@pytest.mark.flaky(reruns=2)
@pytest.mark.parametrize(
    ("a_type, b_type, c_type, group_blocks,m, n, k, e, topk, ep_size"),
    marlin_moe_generate_valid_test_cases(),
)
@pytest.mark.skipif(current_platform.is_rocm(), reason="Skip for rocm")
@pytest.mark.usefixtures("default_vllm_config")
def test_fused_marlin_moe(
    a_type: ScalarType,
    b_type: ScalarType,
    c_type: ScalarType,
    group_blocks: int,
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    ep_size: int,
):
    set_random_seed(1)
    group_size = group_blocks if group_blocks <= 0 else group_blocks * 16

    if c_type == scalar_types.float16:
        dtype = torch.float16
    elif c_type == scalar_types.bfloat16:
        dtype = torch.bfloat16
    else:
        raise RuntimeError("unsupported c_type")

    a = torch.randn((m, k), device="cuda", dtype=dtype) / 10
    w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=dtype) / 10
    w2 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 10

    if ep_size > 1:
        local_e = e // ep_size
        e_ids = torch.randperm(e, device="cuda", dtype=torch.int32)[:local_e]
        e_map = torch.full((e,), -1, device="cuda", dtype=torch.int32)
        e_map[e_ids] = torch.arange(local_e, device="cuda", dtype=torch.int32)
        w1 = w1[e_ids]
        w2 = w2[e_ids]
    else:
        e_map = None

    w1_data = MarlinMoEWeightData.make(
        w=w1,
        quant_type=b_type,
        group_size=group_size,
    )

    w2_data = MarlinMoEWeightData.make(
        w=w2,
        quant_type=b_type,
        group_size=group_size,
    )

    score = torch.randn((m, e), device="cuda", dtype=dtype)

    topk_weights, topk_ids, _ = fused_topk(a, score, topk, False)

    with set_current_vllm_config(vllm_config):
        score = torch.softmax(score, dim=-1, dtype=torch.float32)
        topk_weight, topk_ids = torch.topk(score, topk)
        torch_output = torch_experts(
            a,
            w1_data.w_ref,
            w2_data.w_ref,
            topk_weight=topk_weight,
            topk_ids=topk_ids,
            global_num_experts=e,
            expert_map=e_map,
        )

    def instance_activation(
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        *,
        topk_ids: torch.Tensor | None = None,
        expert_map: torch.Tensor | None = None,
    ) -> None:
        apply_moe_activation(
            activation,
            output,
            input,
            activation_config=ApplyMoEActivationConfig(),
            topk_ids=topk_ids,
            expert_map=expert_map,
        )

    marlin_output = fused_marlin_moe(
        a,
        w1_data.qweight,
        w2_data.qweight,
        None,
        None,
        w1_data.scales,
        w2_data.scales,
        topk_weights,
        topk_ids,
        global_num_experts=e,
        expert_map=e_map,
        global_scale1=w1_data.global_scale,
        global_scale2=w2_data.global_scale,
        w1_zeros=w1_data.zeros,
        w2_zeros=w2_data.zeros,
        quant_type_id=b_type.id,
        activation_func=instance_activation,
    )

    torch.testing.assert_close(marlin_output, torch_output, atol=4e-2, rtol=0)


def _marlin_skip_if_unsupported_dtype(dtype: torch.dtype) -> None:
    if dtype == torch.bfloat16 and not current_platform.has_device_capability(80):
        pytest.skip("bfloat16 Marlin requires native bfloat16 tensor-core support")


@pytest.mark.skipif(current_platform.is_rocm(), reason="Skip for rocm")
@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(("m", "e", "topk"), [(1, 1, 1), (20, 2, 2)])
def test_fused_marlin_moe_nvfp4_topk_scale_no_overflow(
    dtype: torch.dtype,
    m: int,
    e: int,
    topk: int,
    monkeypatch: pytest.MonkeyPatch,
):
    """NVFP4 Marlin must apply global_scale and topk weights in FP32.

    With deterministic all-+1 FP4 weights the raw GEMM2 accumulator before the
    processed NVFP4 global scale is well above the float16 range, while the
    scaled and weighted final output fits comfortably. Casting the raw
    accumulator to the output dtype before applying global_scale and the
    router weight would overflow to inf/NaN. The multi-expert case also
    exercises a non-m8 block size.
    """
    _marlin_skip_if_unsupported_dtype(dtype)
    k, n = 256, 128
    global_scale = 2.0**-10
    topk_weight = 0.01

    seen_block_sizes: list[int] = []
    orig_align = marlin_moe_module.moe_align_block_size

    def record_block_size(*args: Any, **kwargs: Any):
        seen_block_sizes.append(args[1] if len(args) > 1 else kwargs["block_size"])
        return orig_align(*args, **kwargs)

    monkeypatch.setattr(marlin_moe_module, "moe_align_block_size", record_block_size)

    a = torch.ones((m, k), device="cuda", dtype=dtype)
    w1_data = _stack_marlin_moe_weight_data(
        [
            _make_constant_nvfp4_marlin_weight(2 * n, k, global_scale, dtype)
            for _ in range(e)
        ]
    )
    w2_data = _stack_marlin_moe_weight_data(
        [
            _make_constant_nvfp4_marlin_weight(k, n, global_scale, dtype)
            for _ in range(e)
        ]
    )
    topk_weights = torch.full(
        (m, topk), topk_weight, device="cuda", dtype=torch.float32
    )
    topk_ids = (
        torch.arange(m, device="cuda", dtype=torch.int32).view(m, 1)
        + torch.arange(topk, device="cuda", dtype=torch.int32).view(1, topk)
    ) % e

    output = fused_marlin_moe(
        a,
        w1_data.qweight,
        w2_data.qweight,
        None,
        None,
        w1_data.scales,
        w2_data.scales,
        topk_weights,
        topk_ids,
        global_num_experts=e,
        global_scale1=w1_data.global_scale,
        global_scale2=w2_data.global_scale,
        quant_type_id=scalar_types.float4_e2m1f.id,
        activation=MoEActivation.SILU,
    )

    hidden = F.linear(a.float(), w1_data.w_ref[0].float())
    gate = hidden[..., :n]
    unweighted = F.linear(F.silu(gate) * hidden[..., n:], w2_data.w_ref[0].float())
    assert w2_data.global_scale is not None
    if dtype == torch.float16:
        raw_accumulator = unweighted / w2_data.global_scale[0]
        assert raw_accumulator.abs().max() > torch.finfo(torch.float16).max
    if m >= 20:
        assert seen_block_sizes
        assert max(seen_block_sizes) >= 32
    ref = unweighted * topk_weight * topk
    rtol = 1e-3 if dtype == torch.float16 else 5e-3
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output.float(), ref, atol=0.0, rtol=rtol)


@pytest.mark.skipif(current_platform.is_rocm(), reason="Skip for rocm")
@pytest.mark.usefixtures("default_vllm_config")
def test_moe_wna16_marlin_gemm_fp16_forces_fp32_reduce():
    dtype = torch.float16
    size_m, size_n, size_k = 1, 128, 256
    global_scale = 2.0**-10
    w = _stack_marlin_moe_weight_data(
        [_make_constant_nvfp4_marlin_weight(size_n, size_k, global_scale, dtype)]
    )
    a = torch.full((size_m, size_k), 256.0, device="cuda", dtype=dtype)
    topk_ids = torch.zeros((size_m, 1), device="cuda", dtype=torch.int32)
    sorted_ids, expert_ids, num_tokens_post_padded = (
        marlin_moe_module.moe_align_block_size(
            topk_ids, 8, 1, None, ignore_invalid_experts=True
        )
    )
    assert w.global_scale is not None
    out = torch.full((size_m, size_n), float("nan"), device="cuda", dtype=dtype)
    ops.moe_wna16_marlin_gemm(
        a,
        out,
        w.qweight,
        None,
        w.scales,
        w.global_scale,
        None,
        torch.zeros(1024, device="cuda", dtype=torch.int32),
        sorted_ids,
        expert_ids,
        num_tokens_post_padded,
        torch.ones((size_m,), device="cuda", dtype=torch.float32),
        8,
        1,
        False,
        scalar_types.float4_e2m1f,
        size_m,
        size_n,
        size_k,
        False,
        False,
        False,
    )
    torch.accelerator.synchronize()
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    expected = a.float() @ w.w_ref[0].float().T
    assert (expected / w.global_scale[0]).abs().max() > torch.finfo(dtype).max
    torch.testing.assert_close(out.float(), expected, atol=0, rtol=1e-3)


@pytest.mark.skipif(current_platform.is_rocm(), reason="Skip for rocm")
@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("m", "topk", "e", "mul_topk_weights_in_gemm2"),
    [
        (1, 1, 1, True),
        (2, 2, 2, True),
        (20, 2, 2, True),
        (2, 2, 2, False),
    ],
)
def test_fused_marlin_moe_nvfp4_epilogue_fp32(
    dtype: torch.dtype,
    m: int,
    topk: int,
    e: int,
    mul_topk_weights_in_gemm2: bool,
):
    """NVFP4 epilogue applies scale, bias and router weight in FP32."""
    _marlin_skip_if_unsupported_dtype(dtype)
    n, k = 128, 256
    global_scales = [2.0**-10, 2.0**-11][:e]
    bias1 = torch.stack(
        [
            torch.linspace(-0.5, 0.5, 2 * n, dtype=dtype, device="cuda") * (i + 1)
            for i in range(e)
        ]
    )
    bias2 = torch.stack(
        [
            torch.linspace(0.25, -0.25, k, dtype=dtype, device="cuda") * (i + 1)
            for i in range(e)
        ]
    )
    w1_data = _stack_marlin_moe_weight_data(
        [
            _make_constant_nvfp4_marlin_weight(2 * n, k, g, dtype, bias=bias1[i])
            for i, g in enumerate(global_scales)
        ]
    )
    w2_data = _stack_marlin_moe_weight_data(
        [
            _make_constant_nvfp4_marlin_weight(k, n, g, dtype, bias=bias2[i])
            for i, g in enumerate(global_scales)
        ]
    )
    a = (
        torch.linspace(0.015625, 0.03125, m, dtype=dtype, device="cuda")
        .view(m, 1)
        .expand(m, k)
        .contiguous()
    )
    topk_weights = torch.arange(
        1, m * topk + 1, dtype=torch.float32, device="cuda"
    ).view(m, topk) / (m * topk + 1)
    row_offsets = torch.arange(m, dtype=torch.int32, device="cuda").view(m, 1)
    col_ids = torch.arange(topk, dtype=torch.int32, device="cuda").view(1, topk)
    topk_ids = (row_offsets + col_ids) % e

    ref_topk_weights = (
        topk_weights if mul_topk_weights_in_gemm2 else torch.ones_like(topk_weights)
    )
    with set_current_vllm_config(vllm_config):
        ref = torch_experts(
            a,
            w1_data.w_ref,
            w2_data.w_ref,
            topk_weight=ref_topk_weights,
            topk_ids=topk_ids,
            global_num_experts=e,
            b_bias1=bias1,
            b_bias2=bias2,
        )

    output = fused_marlin_moe(
        a,
        w1_data.qweight,
        w2_data.qweight,
        w1_data.marlin_bias,
        w2_data.marlin_bias,
        w1_data.scales,
        w2_data.scales,
        topk_weights,
        topk_ids,
        global_num_experts=e,
        global_scale1=w1_data.global_scale,
        global_scale2=w2_data.global_scale,
        quant_type_id=scalar_types.float4_e2m1f.id,
        activation=MoEActivation.SILU,
        mul_topk_weights_in_gemm2=mul_topk_weights_in_gemm2,
    )

    atol = 5e-2 if dtype == torch.float16 else 1e-1
    rtol = 1e-2 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(output, ref, atol=atol, rtol=rtol)


@pytest.mark.skipif(current_platform.is_rocm(), reason="Skip for rocm")
@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("m", [2, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_marlin_moe_nvfp4_apply_router_weight_on_input(
    dtype: torch.dtype, m: int
):
    """Input-side router weighting scales activations before GEMM1."""
    _marlin_skip_if_unsupported_dtype(dtype)
    topk, n, k = 1, 128, 256
    global_scale = 2.0**-10
    bias1 = torch.linspace(-0.5, 0.5, 2 * n, dtype=dtype, device="cuda")
    bias2 = torch.linspace(0.25, -0.25, k, dtype=dtype, device="cuda")
    w1_data = _stack_marlin_moe_weight_data(
        [_make_constant_nvfp4_marlin_weight(2 * n, k, global_scale, dtype, bias=bias1)]
    )
    w2_data = _stack_marlin_moe_weight_data(
        [_make_constant_nvfp4_marlin_weight(k, n, global_scale, dtype, bias=bias2)]
    )
    a = (
        torch.linspace(0.125, 0.25, m, dtype=dtype, device="cuda")
        .view(m, 1)
        .expand(m, k)
        .contiguous()
    )
    topk_weights = (
        torch.linspace(0.5, 0.25, m, dtype=torch.float32, device="cuda")
        .view(m, 1)
        .contiguous()
    )
    topk_ids = torch.zeros((m, topk), dtype=torch.int32, device="cuda")

    output = fused_marlin_moe(
        a,
        w1_data.qweight,
        w2_data.qweight,
        w1_data.marlin_bias,
        w2_data.marlin_bias,
        w1_data.scales,
        w2_data.scales,
        topk_weights,
        topk_ids,
        global_num_experts=1,
        global_scale1=w1_data.global_scale,
        global_scale2=w2_data.global_scale,
        quant_type_id=scalar_types.float4_e2m1f.id,
        apply_router_weight_on_input=True,
        activation=MoEActivation.SILU,
    )

    weighted = (a * topk_weights.to(dtype)).float()
    hidden = F.linear(weighted, w1_data.w_ref[0].float()) + bias1.float()
    hidden = hidden.to(dtype).float()
    act = (F.silu(hidden[..., :n]) * hidden[..., n:]).to(dtype).float()
    ref = F.linear(act, w2_data.w_ref[0].float()) + bias2.float()
    atol = 5e-2 if dtype == torch.float16 else 1e-1
    rtol = 1e-2 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(output.float(), ref, atol=atol, rtol=rtol)


@pytest.mark.skipif(current_platform.is_rocm(), reason="Skip for rocm")
@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("m", [2, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_marlin_moe_nvfp4_apply_router_weight_on_input_no_overflow(
    dtype: torch.dtype, m: int
):
    """GEMM1 raw accumulator can exceed FP16 max before global_scale1."""
    _marlin_skip_if_unsupported_dtype(dtype)
    topk, n, k = 1, 128, 256
    global_scale1 = 2.0**-20
    global_scale2 = 2.0**-10
    topk_weight = 0.75
    bias1 = torch.linspace(-0.5, 0.5, 2 * n, dtype=dtype, device="cuda")
    w1_data = _stack_marlin_moe_weight_data(
        [_make_constant_nvfp4_marlin_weight(2 * n, k, global_scale1, dtype, bias=bias1)]
    )
    w2_data = _stack_marlin_moe_weight_data(
        [_make_constant_nvfp4_marlin_weight(k, n, global_scale2, dtype)]
    )
    a = torch.full((m, k), 128.0, device="cuda", dtype=dtype)
    topk_weights = torch.full(
        (m, topk), topk_weight, device="cuda", dtype=torch.float32
    )
    topk_ids = torch.zeros((m, topk), dtype=torch.int32, device="cuda")

    output = fused_marlin_moe(
        a,
        w1_data.qweight,
        w2_data.qweight,
        w1_data.marlin_bias,
        None,
        w1_data.scales,
        w2_data.scales,
        topk_weights,
        topk_ids,
        global_num_experts=1,
        global_scale1=w1_data.global_scale,
        global_scale2=w2_data.global_scale,
        quant_type_id=scalar_types.float4_e2m1f.id,
        apply_router_weight_on_input=True,
        activation=MoEActivation.SILU,
    )

    weighted = (a * topk_weights.to(dtype)).float()
    linear_hidden = F.linear(weighted, w1_data.w_ref[0].float())
    assert w1_data.global_scale is not None
    if dtype == torch.float16:
        raw_accumulator = linear_hidden / w1_data.global_scale[0]
        assert raw_accumulator.abs().max() > torch.finfo(torch.float16).max
    hidden = (linear_hidden + bias1.float()).to(dtype).float()
    act = (F.silu(hidden[..., :n]) * hidden[..., n:]).to(dtype).float()
    ref = F.linear(act, w2_data.w_ref[0].float())
    atol = 5e-2 if dtype == torch.float16 else 1e-1
    rtol = 1e-2 if dtype == torch.float16 else 2e-2
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output.float(), ref, atol=atol, rtol=rtol)


@pytest.mark.skipif(
    current_platform.is_rocm() or not current_platform.has_device_capability(80),
    reason="MXFP4 bfloat16 Marlin requires native bfloat16 tensor-core support",
)
@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("m", [2, 8])
def test_fused_marlin_moe_mxfp4_epilogue(m: int):
    """MXFP4 epilogue applies bias and router weights in FP32."""
    n, k, e = 128, 256, 2
    dtype = torch.bfloat16
    scale_exp = 124  # E8M0 exponent byte for 2**-3
    bias1 = torch.stack(
        [
            torch.linspace(-0.25, 0.25, 2 * n, dtype=dtype, device="cuda") * (i + 1)
            for i in range(e)
        ]
    )
    bias2 = torch.stack(
        [
            torch.linspace(0.125, -0.125, k, dtype=dtype, device="cuda") * (i + 1)
            for i in range(e)
        ]
    )
    w1_data = _stack_marlin_moe_weight_data(
        [
            _make_constant_mxfp4_marlin_weight(
                2 * n, k, dtype, scale_exp=scale_exp, bias=bias1[i]
            )
            for i in range(e)
        ]
    )
    w2_data = _stack_marlin_moe_weight_data(
        [
            _make_constant_mxfp4_marlin_weight(
                k, n, dtype, scale_exp=scale_exp, bias=bias2[i]
            )
            for i in range(e)
        ]
    )
    a = (
        torch.linspace(0.015625, 0.03125, m, dtype=dtype, device="cuda")
        .view(m, 1)
        .expand(m, k)
        .contiguous()
    )
    topk_weights = (
        torch.linspace(0.25, 0.75, m * 2, dtype=torch.float32, device="cuda")
        .view(m, 2)
        .contiguous()
    )
    topk_ids = (
        torch.tensor([0, 1], dtype=torch.int32, device="cuda").repeat(m, 1).contiguous()
    )
    topk_ids[1::2] = topk_ids[1::2].flip(1)

    with set_current_vllm_config(vllm_config):
        ref = torch_experts(
            a,
            w1_data.w_ref,
            w2_data.w_ref,
            topk_weight=topk_weights,
            topk_ids=topk_ids,
            global_num_experts=e,
            b_bias1=bias1,
            b_bias2=bias2,
        )
    output = fused_marlin_moe(
        a,
        w1_data.qweight,
        w2_data.qweight,
        w1_data.marlin_bias,
        w2_data.marlin_bias,
        w1_data.scales,
        w2_data.scales,
        topk_weights,
        topk_ids,
        global_num_experts=e,
        quant_type_id=scalar_types.float4_e2m1f.id,
        activation=MoEActivation.SILU,
    )
    torch.testing.assert_close(output, ref, atol=1e-1, rtol=2e-2)


@pytest.mark.skipif(current_platform.is_rocm(), reason="Skip for rocm")
@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("m", [2, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("quant_type", "group_size"),
    [
        (scalar_types.uint4, 128),
        (scalar_types.uint4, -1),
        (scalar_types.uint4b8, 128),
        (scalar_types.uint4b8, -1),
        (scalar_types.uint8b128, 128),
        (scalar_types.float8_e4m3fn, 128),
    ],
)
def test_fused_marlin_moe_epilogue_bias_and_topk(
    quant_type: ScalarType, group_size: int, dtype: torch.dtype, m: int
):
    """Generic Marlin epilogue matches reference with bias and top-k weights."""
    _marlin_skip_if_unsupported_dtype(dtype)
    n, k, e = 256, 256, 2
    a = torch.linspace(-0.1, 0.1, m * k, dtype=dtype, device="cuda").view(m, k)
    w1 = (
        torch.linspace(-0.3, 0.3, e * 2 * n * k, dtype=torch.float32, device="cuda")
        .to(dtype)
        .view(e, 2 * n, k)
        .contiguous()
    )
    w2 = (
        torch.linspace(-0.3, 0.3, e * k * n, dtype=torch.float32, device="cuda")
        .to(dtype)
        .view(e, k, n)
        .contiguous()
    )
    bias1 = torch.stack(
        [
            torch.linspace(-0.25, 0.25, 2 * n, dtype=dtype, device="cuda") * (i + 1)
            for i in range(e)
        ]
    )
    bias2 = torch.stack(
        [
            torch.linspace(0.125, -0.125, k, dtype=dtype, device="cuda") * (i + 1)
            for i in range(e)
        ]
    )
    w1_data = MarlinMoEWeightData.make(w1, quant_type, group_size, bias=bias1)
    w2_data = MarlinMoEWeightData.make(w2, quant_type, group_size, bias=bias2)
    topk_weights = (
        torch.linspace(0.25, 0.75, m * 2, dtype=torch.float32, device="cuda")
        .view(m, 2)
        .contiguous()
    )
    topk_ids = (
        torch.tensor([0, 1], dtype=torch.int32, device="cuda").repeat(m, 1).contiguous()
    )
    topk_ids[1::2] = topk_ids[1::2].flip(1)

    with set_current_vllm_config(vllm_config):
        ref = torch_experts(
            a,
            w1_data.w_ref,
            w2_data.w_ref,
            topk_weight=topk_weights,
            topk_ids=topk_ids,
            global_num_experts=e,
            b_bias1=bias1,
            b_bias2=bias2,
        )
    output = fused_marlin_moe(
        a,
        w1_data.qweight,
        w2_data.qweight,
        w1_data.marlin_bias,
        w2_data.marlin_bias,
        w1_data.scales,
        w2_data.scales,
        topk_weights,
        topk_ids,
        global_num_experts=e,
        w1_zeros=w1_data.zeros,
        w2_zeros=w2_data.zeros,
        quant_type_id=quant_type.id,
        activation=MoEActivation.SILU,
    )
    atol = 1e-1 if dtype == torch.float16 else 2e-1
    rtol = 1e-2 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(output, ref, atol=atol, rtol=rtol)


def _make_fake_marlin_gemm(
    calls: list[dict[str, Any]],
    *,
    gemm1_value: float,
    gemm2_value: float | None = None,
):
    def fake_moe_wna16_marlin_gemm(
        input: torch.Tensor,
        output: torch.Tensor | None,
        b_qweight: torch.Tensor,
        b_bias: torch.Tensor | None,
        b_scales: torch.Tensor,
        global_scale: torch.Tensor | None,
        b_qzeros: torch.Tensor | None,
        workspace: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_past_padded: torch.Tensor,
        topk_weights: torch.Tensor,
        moe_block_size: int,
        top_k: int,
        mul_topk_weights: bool,
        b_q_type: ScalarType,
        size_m: int,
        size_n: int,
        size_k: int,
        use_atomic_add: bool,
        use_fp32_reduce: bool,
        is_zp_float: bool,
        thread_k: int = -1,
        thread_n: int = -1,
        blocks_per_sm: int = -1,
    ) -> torch.Tensor:
        assert output is not None
        calls.append(
            {
                "input": input,
                "global_scale": global_scale,
                "mul_topk_weights": mul_topk_weights,
                "b_q_type": b_q_type,
            }
        )
        if len(calls) == 1:
            output.fill_(gemm1_value)
        elif gemm2_value is not None:
            output.fill_(gemm2_value)
        else:
            output.copy_(input)
        if mul_topk_weights:
            weights = topk_weights.reshape(-1, 1).to(output.dtype)
            output.mul_(weights)
        return output

    return fake_moe_wna16_marlin_gemm


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_marlin_moe_nvfp4_post_topk_weight_preserves_dtype(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
):
    """GEMM2 applies top-k weights in the kernel for float16 and bfloat16."""
    m, num_topk, k = 2, 2, 32
    hidden_states = torch.ones((m, k), device="cuda", dtype=dtype)
    topk_weights = torch.tensor(
        [[0.25, 0.5], [0.75, 0.125]], device="cuda", dtype=torch.float32
    )
    w1 = torch.empty((1, 2, 2), device="cuda", dtype=dtype)
    w2 = torch.empty((1, 2, k), device="cuda", dtype=dtype)
    scale = torch.ones(1, device="cuda")
    workspace = torch.empty(1, device="cuda", dtype=torch.int32)
    scale1 = torch.tensor([1.0], device="cuda")
    scale2 = torch.tensor([2.0], device="cuda")
    calls: list[dict[str, Any]] = []

    def fake_apply_moe_activation(
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        **kwargs: Any,
    ) -> None:
        output.fill_(2.0)

    monkeypatch.setattr(
        marlin_moe_module.ops,
        "moe_wna16_marlin_gemm",
        _make_fake_marlin_gemm(calls, gemm1_value=1.0, gemm2_value=8.0),
    )
    monkeypatch.setattr(
        marlin_moe_module, "apply_moe_activation", fake_apply_moe_activation
    )

    output = marlin_moe_module._fused_marlin_moe(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        bias1=None,
        bias2=None,
        w1_scale=scale,
        w2_scale=scale,
        topk_weights=topk_weights,
        num_topk=num_topk,
        quant_type=scalar_types.float4_e2m1f,
        apply_router_weight_on_input=False,
        expert_map=None,
        block_size_m=16,
        sorted_token_ids=torch.empty(0, device="cuda", dtype=torch.int32),
        expert_ids=torch.empty(0, device="cuda", dtype=torch.int32),
        num_tokens_post_padded=torch.empty(0, device="cuda", dtype=torch.int32),
        activation=MoEActivation.SILU,
        global_scale1=scale1,
        global_scale2=scale2,
        workspace=workspace,
    )

    assert len(calls) == 2
    assert calls[0]["global_scale"] is scale1
    assert calls[0]["mul_topk_weights"] is False
    assert calls[1]["global_scale"] is scale2
    assert calls[1]["mul_topk_weights"] is True
    assert calls[1]["b_q_type"] == scalar_types.float4_e2m1f
    assert output.dtype == dtype
    expected = (8.0 * topk_weights).to(dtype).unsqueeze(-1).expand(m, num_topk, k)
    torch.testing.assert_close(
        output.view(m, num_topk, k),
        expected,
        atol=0,
        rtol=0,
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_marlin_moe_nvfp4_apply_router_weight_on_input_preserves_dtype(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
):
    """Input-side router weighting scales activations in their dtype."""
    m, num_topk, k = 2, 1, 32
    hidden_states = torch.ones((m, k), device="cuda", dtype=dtype)
    topk_weights = torch.tensor([[0.5], [0.25]], device="cuda", dtype=torch.float32)
    w1 = torch.empty((1, 2, 2), device="cuda", dtype=dtype)
    w2 = torch.empty((1, 2, k), device="cuda", dtype=dtype)
    scale = torch.ones(1, device="cuda")
    workspace = torch.empty(1, device="cuda", dtype=torch.int32)
    scale1 = torch.tensor([1.0], device="cuda")
    scale2 = torch.tensor([2.0], device="cuda")
    calls: list[dict[str, Any]] = []

    def fake_apply_moe_activation(
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        **kwargs: Any,
    ) -> None:
        output.copy_(input[:, : output.shape[1]])

    monkeypatch.setattr(
        marlin_moe_module.ops,
        "moe_wna16_marlin_gemm",
        _make_fake_marlin_gemm(calls, gemm1_value=8.0),
    )
    monkeypatch.setattr(
        marlin_moe_module, "apply_moe_activation", fake_apply_moe_activation
    )

    output = marlin_moe_module._fused_marlin_moe(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        bias1=None,
        bias2=None,
        w1_scale=scale,
        w2_scale=scale,
        topk_weights=topk_weights,
        num_topk=num_topk,
        quant_type=scalar_types.float4_e2m1f,
        apply_router_weight_on_input=True,
        expert_map=None,
        block_size_m=16,
        sorted_token_ids=torch.empty(0, device="cuda", dtype=torch.int32),
        expert_ids=torch.empty(0, device="cuda", dtype=torch.int32),
        num_tokens_post_padded=torch.empty(0, device="cuda", dtype=torch.int32),
        activation=MoEActivation.SILU,
        global_scale1=scale1,
        global_scale2=scale2,
        workspace=workspace,
    )

    assert len(calls) == 2
    expected_input = hidden_states * topk_weights.to(dtype)
    torch.testing.assert_close(calls[0]["input"], expected_input, atol=0, rtol=0)
    assert calls[0]["global_scale"] is scale1
    assert calls[0]["mul_topk_weights"] is False
    assert calls[1]["global_scale"] is scale2
    assert calls[1]["mul_topk_weights"] is False
    assert output.dtype == dtype
    expected = torch.full((m, num_topk, k), 8.0, dtype=dtype, device="cuda")
    torch.testing.assert_close(
        output.view(m, num_topk, k),
        expected,
        atol=0,
        rtol=0,
    )

    with pytest.raises(AssertionError, match="only implemented for topk=1"):
        marlin_moe_module._fused_marlin_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            bias1=None,
            bias2=None,
            w1_scale=scale,
            w2_scale=scale,
            topk_weights=torch.ones((m, 2), device="cuda", dtype=torch.float32),
            num_topk=2,
            quant_type=scalar_types.float4_e2m1f,
            apply_router_weight_on_input=True,
            expert_map=None,
            block_size_m=16,
            sorted_token_ids=torch.empty(0, device="cuda", dtype=torch.int32),
            expert_ids=torch.empty(0, device="cuda", dtype=torch.int32),
            num_tokens_post_padded=torch.empty(0, device="cuda", dtype=torch.int32),
            activation=MoEActivation.SILU,
            global_scale1=scale1,
            global_scale2=scale2,
            workspace=workspace,
        )


def test_marlin_experts_router_weight_application():
    experts = object.__new__(marlin_moe_module.MarlinExperts)
    assert experts.router_weight_application() == mk.RouterWeightApplication.GEMM1
    # Batched Marlin passes all-ones topk weights to the kernel and relies on
    # prepare to apply the real router weights.
    batched_experts = object.__new__(marlin_moe_module.BatchedMarlinExperts)
    assert (
        batched_experts.router_weight_application()
        == mk.RouterWeightApplication.PREPARE
    )


def test_batched_fused_marlin_moe_skips_pre_applied_router_weight(
    monkeypatch: pytest.MonkeyPatch,
):
    """Batched wrapper expects inputs already weighted by prepare."""
    b, max_tokens, k, e = 2, 3, 16, 2
    hidden_states = torch.ones((b, max_tokens, k), dtype=torch.float16)
    expert_num_tokens = torch.tensor([1, 2], dtype=torch.int32)
    w1 = torch.empty((e, k // 16, 2), dtype=torch.int64)
    w2 = torch.empty((e, 2, 2 * k), dtype=torch.int64)
    captured: dict[str, Any] = {}

    def fake_batched_moe_align_block_size(**kwargs: Any):
        return tuple(torch.empty(0, dtype=torch.int32) for _ in range(3))

    def fake_fused_marlin_moe(**kwargs: Any):
        captured.update(kwargs)
        return torch.zeros_like(kwargs["hidden_states"])

    monkeypatch.setattr(
        marlin_moe_module,
        "batched_moe_align_block_size",
        fake_batched_moe_align_block_size,
    )
    monkeypatch.setattr(marlin_moe_module, "_fused_marlin_moe", fake_fused_marlin_moe)

    output = batched_fused_marlin_moe(
        hidden_states=hidden_states,
        expert_num_tokens=expert_num_tokens,
        w1=w1,
        w2=w2,
        bias1=None,
        bias2=None,
        w1_scale=torch.ones(e),
        w2_scale=torch.ones(e),
        quant_type_id=scalar_types.float4_e2m1f.id,
        global_num_experts=e,
        activation=MoEActivation.SILU,
    )

    assert output.shape == hidden_states.shape
    assert captured["apply_router_weight_on_input"] is False
    assert captured["mul_topk_weights_in_gemm2"] is False
    assert captured["num_topk"] == 1
    assert captured["hidden_states"].data_ptr() == hidden_states.data_ptr()
    torch.testing.assert_close(
        captured["topk_weights"],
        torch.ones((b * max_tokens, 1), dtype=torch.float32),
    )


def test_batched_fused_marlin_moe_rejects_input_router_weight():
    """Input router weights must be applied by the PREPARE stage."""
    b, max_tokens, k, e = 2, 3, 16, 2
    with pytest.raises(AssertionError, match="applied during PREPARE"):
        batched_fused_marlin_moe(
            hidden_states=torch.ones((b, max_tokens, k), dtype=torch.float16),
            expert_num_tokens=torch.tensor([1, 2], dtype=torch.int32),
            w1=torch.empty((e, k // 16, 2), dtype=torch.int64),
            w2=torch.empty((e, 2, 2 * k), dtype=torch.int64),
            bias1=None,
            bias2=None,
            w1_scale=torch.ones(e),
            w2_scale=torch.ones(e),
            quant_type_id=scalar_types.float4_e2m1f.id,
            apply_router_weight_on_input=True,
            global_num_experts=e,
            activation=MoEActivation.SILU,
        )


def test_batched_marlin_experts_rejects_multi_topk_input_router_weight():
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        ExpertTokensMetadata,
    )

    experts = SimpleNamespace()
    topk_ids = torch.zeros((2, 2), dtype=torch.int64)
    with pytest.raises(AssertionError, match="only implemented for topk=1"):
        marlin_moe_module.BatchedMarlinExperts.apply(
            experts,
            output=torch.empty((2, 4)),
            hidden_states=torch.empty((2, 4)),
            w1=torch.empty(0),
            w2=torch.empty(0),
            topk_weights=torch.ones((2, 2)),
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=2,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=torch.empty(0),
            workspace2=torch.empty(0),
            expert_tokens_meta=ExpertTokensMetadata(
                torch.tensor([1, 1], dtype=torch.int32), None
            ),
            apply_router_weight_on_input=True,
        )


def test_marlin_experts_rejects_lora_with_input_router_weight():
    from types import SimpleNamespace

    experts = SimpleNamespace(
        w1_scale=torch.empty(0),
        w2_scale=torch.empty(0),
        _maybe_emulate_act_quant=lambda x: x,
        _uses_post_gemm2_hook=lambda m: False,
        _lora_context=object(),
    )
    with pytest.raises(
        NotImplementedError,
        match="Marlin MoE LoRA requires routing weights on the output",
    ):
        marlin_moe_module.MarlinExperts.apply(
            experts,
            output=torch.empty((1, 1)),
            hidden_states=torch.empty((1, 1)),
            w1=torch.empty(0),
            w2=torch.empty(0),
            topk_weights=torch.empty(0),
            topk_ids=torch.empty(0),
            activation=MoEActivation.SILU,
            global_num_experts=1,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=torch.empty(0),
            workspace2=torch.empty(0),
            expert_tokens_meta=None,
            apply_router_weight_on_input=True,
        )


@pytest.mark.flaky(reruns=2)
@pytest.mark.skipif(current_platform.is_rocm(), reason="Skip for rocm")
@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("m", [1, 256])
def test_fused_marlin_moe_with_bias(m):
    set_random_seed(0)

    e, topk = 32, 4
    n, k = 2048, 2048
    group_size = 128
    quant_type = scalar_types.uint4b8
    dtype = torch.half

    a = torch.randn((m, k), device="cuda", dtype=dtype) / 10
    w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=dtype) / 10
    w2 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 10
    b_bias1 = torch.randn((e, 2 * n), device="cuda", dtype=dtype) / 10
    b_bias2 = torch.randn((e, k), device="cuda", dtype=dtype) / 10

    w1_data = MarlinMoEWeightData.make(
        w=w1,
        quant_type=quant_type,
        group_size=group_size,
        bias=b_bias1,
    )

    w2_data = MarlinMoEWeightData.make(
        w=w2,
        quant_type=quant_type,
        group_size=group_size,
        bias=b_bias2,
    )

    score = torch.randn((m, e), device="cuda", dtype=dtype)

    topk_weights, topk_ids, _ = fused_topk(a, score, topk, False)

    with set_current_vllm_config(vllm_config):
        torch_output = torch_moe(
            a, w1_data.w_ref, w2_data.w_ref, score, topk, b_bias1, b_bias2
        )

    marlin_output = fused_marlin_moe(
        a,
        w1_data.qweight,
        w2_data.qweight,
        w1_data.marlin_bias,
        w2_data.marlin_bias,
        w1_data.scales,
        w2_data.scales,
        topk_weights,
        topk_ids,
        global_num_experts=e,
        expert_map=None,
        global_scale1=w1_data.global_scale,
        global_scale2=w2_data.global_scale,
        w1_zeros=w1_data.zeros,
        w2_zeros=w2_data.zeros,
        quant_type_id=quant_type.id,
    )

    torch.testing.assert_close(marlin_output, torch_output, atol=5e-2, rtol=0)


@pytest.mark.flaky(reruns=2)
@pytest.mark.skipif(current_platform.is_rocm(), reason="Skip for rocm")
@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("m", [1, 64, 256])
@pytest.mark.parametrize("n,k", [(1024, 1024), (2048, 2048)])
@pytest.mark.parametrize("e,topk", [(8, 2), (64, 4)])
@pytest.mark.parametrize("activation", [MoEActivation.RELU2_NO_MUL])
def test_fused_marlin_moe_non_gated(
    m: int, n: int, k: int, e: int, topk: int, activation: MoEActivation
):
    """Test Marlin MoE with non-gated activation (relu2_no_mul).

    Non-gated activations like relu2 don't have the gate-up projection pattern,
    so w1 has shape (e, n, k) instead of (e, 2*n, k).
    """
    set_random_seed(42)

    group_size = 16  # NVFP4 group size
    quant_type = scalar_types.float4_e2m1f
    dtype = torch.bfloat16

    a = torch.randn((m, k), device="cuda", dtype=dtype) / 10
    # Non-gated: w1 shape is (e, n, k) not (e, 2*n, k)
    w1 = torch.randn((e, n, k), device="cuda", dtype=dtype) / 10
    w2 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 10

    w1_data = MarlinMoEWeightData.make(
        w=w1,
        quant_type=quant_type,
        group_size=group_size,
    )

    w2_data = MarlinMoEWeightData.make(
        w=w2,
        quant_type=quant_type,
        group_size=group_size,
    )

    score = torch.randn((m, e), device="cuda", dtype=dtype)

    topk_weights, topk_ids, _ = fused_topk(a, score, topk, False)

    with set_current_vllm_config(vllm_config):
        torch_output = torch_moe(
            a,
            w1_data.w_ref,
            w2_data.w_ref,
            score,
            topk,
            activation=activation,
        )

    marlin_output = fused_marlin_moe(
        a,
        w1_data.qweight,
        w2_data.qweight,
        None,  # bias1
        None,  # bias2
        w1_data.scales,
        w2_data.scales,
        topk_weights,
        topk_ids,
        global_num_experts=e,
        expert_map=None,
        global_scale1=w1_data.global_scale,
        global_scale2=w2_data.global_scale,
        w1_zeros=w1_data.zeros,
        w2_zeros=w2_data.zeros,
        quant_type_id=quant_type.id,
        activation=activation,
    )

    torch.testing.assert_close(marlin_output, torch_output, atol=1e-1, rtol=0)


def _make_humming_experts(
    activation: MoEActivation, experts_cls_name: str = "HummingIndexedExperts"
):
    pytest.importorskip("humming")
    from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe
    from vllm.model_executor.layers.quantization.utils import humming as humming_utils
    from vllm.utils import humming

    top_k, num_experts = 6, 12
    hidden_size, intermediate_size = 2688, 1856
    gate_up_size = intermediate_size * 2 if activation.is_gated else intermediate_size
    num_w13_stacks = 2 if activation.is_gated else 1
    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
        activation=activation,
    )

    layer = torch.nn.Module()
    layer.moe_config = moe_config
    layer.params_dtype = torch.bfloat16

    weight_schema = humming.ModeloptNvfp4WeightSchema()
    for sublayer_name, shape_n, shape_k, stack_size in (
        ("w13", gate_up_size, hidden_size, num_w13_stacks),
        ("w2", hidden_size, intermediate_size, 1),
    ):
        tensor_attrs = weight_schema.get_tensors_attrs(
            shape_n=shape_n,
            shape_k=shape_k,
            param_dtype=layer.params_dtype,
            num_experts=num_experts,
            stack_size=stack_size,
        )
        for tensor_name, attrs in tensor_attrs.items():
            shape, dtype = attrs["shape"], attrs["dtype"]
            if dtype == torch.uint8:
                # Random FP4 codes (all finite) make every expert distinct.
                value = torch.randint(256, shape, dtype=dtype, device="cuda")
            else:
                # Small group scales keep the activations O(1).
                fill = 2**-6 if dtype == torch.float8_e4m3fn else 1
                value = torch.full(shape, fill, dtype=dtype, device="cuda")
            layer.register_parameter(
                f"{sublayer_name}_{tensor_name}",
                Parameter(value, requires_grad=False),
            )

    humming_utils.convert_to_humming_moe_kernel_format(
        layer,
        weight_schema=weight_schema,
        input_schema=humming.HummingInputSchema(a_dtype=humming.dtypes.bfloat16),
    )

    layer.local_num_experts = layer.global_num_experts = num_experts
    layer.hidden_size = hidden_size
    layer.intermediate_size_per_partition = intermediate_size
    quant_config = humming_utils.get_humming_moe_quant_config(layer)
    experts = getattr(fused_humming_moe, experts_cls_name)(
        moe_config=moe_config,
        quant_config=quant_config,
    )
    return experts, layer


@pytest.mark.parametrize("valid_shape_m", [8192, 8193])
@pytest.mark.parametrize("w2_block_size", [64, 96, 128])
def test_humming_indexed_routing_matches_each_projection_tile(
    valid_shape_m: int, w2_block_size: int
):
    """Independently tuned projections preserve routed rows and expert identity."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )

    topk_ids = torch.tensor([[0, 1], [1, 2], [2, 0]], device="cuda")
    expert_map = torch.tensor([1, -1, 0], dtype=torch.int32, device="cuda")
    experts = SimpleNamespace(
        global_num_experts=3,
        estimate_local_valid_shape_m=lambda _: valid_shape_m,
        w13_tuning_config=[
            [0, 8192, {"block_shape": [64, 128, 64]}],
            [8192, 16384, {"block_shape": [128, 128, 64]}],
        ],
        w2_tuning_config=[
            [0, 8192, {"block_shape": [64, 128, 64]}],
            [8192, 16384, {"block_shape": [w2_block_size, 128, 64]}],
        ],
        compute_config_str="compute",
        w13_tuning_config_str="w13",
        w2_tuning_config_str="w2",
    )
    first, second, _ = HummingIndexedExperts.prepare_humming_moe_kwargs(
        experts, topk_ids, expert_map, None
    )
    block_sizes = (64, 64) if valid_shape_m == 8192 else (128, w2_block_size)
    expected_rows = torch.where(expert_map[topk_ids.flatten()] >= 0)[0]
    for kwargs, block_size in zip((first, second), block_sizes):
        padded = kwargs["num_tokens_padded"].item()
        assert padded % block_size == 0
        rows = kwargs["sorted_ids"][:padded].long()
        valid = rows < topk_ids.numel()
        torch.testing.assert_close(rows[valid].sort().values, expected_rows)
        routed_experts = kwargs["expert_ids"][: padded // block_size]
        torch.testing.assert_close(
            routed_experts.repeat_interleave(block_size)[valid],
            expert_map[topk_ids.flatten()[rows[valid]]],
        )
    assert (first["top_k"], second["top_k"]) == (2, 1)
    for key in ("sorted_ids", "expert_ids", "num_tokens_padded"):
        assert (first[key] is second[key]) == (block_sizes[0] == block_sizes[1])


@pytest.mark.parametrize("activation", list(MoEActivation))
def test_humming_activation_metadata_tracks_shared_apply(activation: MoEActivation):
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingExpertsBase,
    )

    assert HummingExpertsBase._supports_activation(
        activation
    ) == apply_moe_activation_supported(activation)


@pytest.mark.parametrize(
    ("env_override", "use_ep", "expected"),
    [
        (None, False, "indexed"),
        (None, True, "grouped_contiguous"),
        ("auto", True, "grouped_contiguous"),
        ("indexed", True, "indexed"),
        ("grouped", False, "grouped_contiguous"),
    ],
)
def test_humming_selects_gemm_from_parallelism_and_override(
    monkeypatch: pytest.MonkeyPatch,
    env_override: str | None,
    use_ep: bool,
    expected: str,
):
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        get_humming_moe_gemm_type,
    )

    if env_override is None:
        monkeypatch.delenv("VLLM_HUMMING_MOE_GEMM_TYPE", raising=False)
    else:
        monkeypatch.setenv("VLLM_HUMMING_MOE_GEMM_TYPE", env_override)
    moe_config = make_dummy_moe_config()
    moe_config.moe_parallel_config.use_ep = use_ep

    assert get_humming_moe_gemm_type(moe_config) == expected


@pytest.mark.parametrize(
    ("dp_token_counts", "topk_shape", "expected"),
    [
        pytest.param(None, (7, 3), 21, id="runtime-layout"),
        pytest.param([3, 5], (48, 1), 48, id="expanded-dp-layout"),
    ],
)
def test_humming_global_valid_shape_m(
    monkeypatch: pytest.MonkeyPatch,
    dp_token_counts: list[int] | None,
    topk_shape: tuple[int, int],
    expected: int,
):
    from types import SimpleNamespace

    import vllm.model_executor.layers.fused_moe.experts.fused_humming_moe as humming

    dp_metadata = (
        None
        if dp_token_counts is None
        else SimpleNamespace(
            num_tokens_across_dp_cpu=torch.tensor(dp_token_counts, dtype=torch.int32)
        )
    )
    monkeypatch.setattr(
        humming,
        "get_forward_context",
        lambda: SimpleNamespace(dp_metadata=dp_metadata),
    )
    experts = SimpleNamespace(moe_config=make_dummy_moe_config(experts_per_token=6))
    topk_ids = torch.empty(topk_shape, dtype=torch.int64)

    result = humming.HummingExpertsBase.get_global_valid_shape_m(experts, topk_ids)

    assert result == expected


def test_humming_permute_scratch_is_shared_by_config(
    monkeypatch: pytest.MonkeyPatch,
):
    """Layers share one scratch whose key is independent of batch shape."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import vllm.model_executor.layers.fused_moe.experts.fused_humming_moe as humming
    import vllm.model_executor.layers.fused_moe.moe_permute_unpermute as permute
    import vllm.v1.worker.workspace as workspace

    manager = workspace.WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(workspace, "_manager", manager)

    scratch = Mock()
    scratch_type = Mock(side_effect=[scratch])
    monkeypatch.setattr(humming, "moe_permute_unpermute_supported", lambda: True)
    monkeypatch.setattr(permute, "MoEPermuteScratch", scratch_type)
    moe_config = make_dummy_moe_config(max_num_tokens=512, experts_per_token=6)
    experts = SimpleNamespace(moe_config=moe_config)
    other_layer = SimpleNamespace(moe_config=moe_config)

    assert humming.HummingExpertsBase._get_permute_scratch(experts) is scratch
    assert humming.HummingExpertsBase._get_permute_scratch(other_layer) is scratch
    manager.lock()
    assert humming.HummingExpertsBase._get_permute_scratch(experts) is scratch
    assert scratch_type.call_count == 1


def test_humming_delegates_to_instance_activation():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingExpertsBase,
    )

    activation_func = Mock()
    activation_config = ApplyMoEActivationConfig(
        clamp_limit=7.0,
        alpha=1.5,
        beta=0.25,
        activation_situ_beta=2.0,
        activation_situ_linear_beta=3.0,
    )
    experts = SimpleNamespace(
        activation=activation_func,
        activation_config=activation_config,
    )
    input = torch.empty(1, 2)
    output = torch.empty(1, 1)

    HummingExpertsBase.apply_activation(
        experts, MoEActivation.SWIGLUOAI_UNINTERLEAVE, output, input
    )

    activation_func.assert_called_once_with(
        activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        input=input,
        output=output,
    )


def test_humming_grouped_apply_forwards_valid_prefix(
    monkeypatch: pytest.MonkeyPatch,
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import vllm.model_executor.layers.fused_moe.experts.fused_humming_moe as humming
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingGroupedExperts,
    )

    buffers = {
        "gate_up_output": torch.empty(6, 4),
        "quanted_down_input": torch.empty(6, 2),
        "down_output": torch.empty(6, 4),
    }
    experts = SimpleNamespace(
        num_experts=2,
        estimate_local_valid_shape_m=lambda _: 6,
        prepare_buffers=lambda *_: buffers,
        _get_permute_scratch=lambda: object(),
        process_input=Mock(
            side_effect=lambda _, **kwargs: (
                kwargs["inputs"],
                kwargs.get("input_scale"),
                None,
            )
        ),
        humming_forward=Mock(),
        _uses_post_gemm2_hook=lambda _: False,
        compute_config_str="",
        w13_tuning_config_str="",
        w2_tuning_config_str="",
    )

    hidden_states = torch.empty(3, 4)
    output = torch.empty_like(hidden_states)
    topk_ids = torch.zeros((3, 2), dtype=torch.int64)
    topk_weights = torch.ones_like(topk_ids, dtype=torch.float32)
    expert_offsets = torch.tensor([0, 2, 4], dtype=torch.int64)
    monkeypatch.setattr(
        humming,
        "moe_prepare_scatter",
        lambda *_: (expert_offsets, torch.arange(6).view(3, 2)),
    )
    monkeypatch.setattr(humming, "moe_unpermute", lambda **_: None)

    HummingGroupedExperts.apply(
        experts,
        output=output,
        hidden_states=hidden_states,
        w1=torch.empty(0),
        w2=torch.empty(0),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SITU,
        global_num_experts=2,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=torch.empty(0),
        workspace2=torch.empty(0),
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )

    call_kwargs = experts.process_input.call_args.kwargs
    assert call_kwargs["activation"] == MoEActivation.SITU
    assert call_kwargs["inputs"].shape == (6, 4)
    assert call_kwargs["quanted_input"].shape == (6, 2)
    torch.testing.assert_close(call_kwargs["num_valid_tokens"], expert_offsets[-1:])


@pytest.mark.parametrize("apply_router_weight_on_input", [False, True])
def test_batched_marlin_activation_uses_expert_token_counts(
    monkeypatch: pytest.MonkeyPatch, apply_router_weight_on_input: bool
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import vllm.model_executor.layers.fused_moe.experts.marlin_moe as marlin
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
        BatchedMarlinExperts,
    )
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        ExpertTokensMetadata,
    )

    activation_func = Mock()
    g1_alphas = torch.tensor([0.5], dtype=torch.float32)
    g2_alphas = torch.tensor([0.25], dtype=torch.float32)
    experts = SimpleNamespace(
        activation=activation_func,
        w1_bias=None,
        w2_bias=None,
        w1_scale=None,
        w2_scale=None,
        g1_alphas=g1_alphas,
        g2_alphas=g2_alphas,
        quant_type_id=0,
        w1_zp=None,
        w2_zp=None,
        activation_config=ApplyMoEActivationConfig(
            clamp_limit=3.0, alpha=1.3, beta=0.5
        ),
        _maybe_emulate_act_quant=lambda x: x,
    )
    hidden_states = torch.empty(2, 3, 4)
    expert_num_tokens = torch.tensor([1, 2], dtype=torch.int32)
    topk = 1 if apply_router_weight_on_input else 3
    topk_ids = torch.zeros((2, topk), dtype=torch.int64)
    expert_map = torch.arange(2, dtype=torch.int32)
    captured: dict[str, Any] = {}

    def fake_batched_fused_marlin_moe(**kwargs):
        captured.update(kwargs)
        kwargs["activation_func"](
            kwargs["activation"],
            torch.empty(6, 4),
            torch.empty(6, 8),
            topk_ids=topk_ids,
            expert_map=expert_map,
        )
        return kwargs["output"]

    monkeypatch.setattr(
        marlin, "batched_fused_marlin_moe", fake_batched_fused_marlin_moe
    )
    output = torch.empty_like(hidden_states)

    BatchedMarlinExperts.apply(
        experts,
        output=output,
        hidden_states=hidden_states,
        w1=torch.empty(0),
        w2=torch.empty(0),
        topk_weights=torch.full(
            (2, topk), 0.5, dtype=torch.float32, device=topk_ids.device
        ),
        topk_ids=topk_ids,
        activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        global_num_experts=2,
        expert_map=expert_map,
        a1q_scale=None,
        a2_scale=None,
        workspace13=torch.empty(0),
        workspace2=torch.empty(0),
        expert_tokens_meta=ExpertTokensMetadata(expert_num_tokens, None),
        apply_router_weight_on_input=apply_router_weight_on_input,
    )

    activation_func.assert_called_once()
    call = activation_func.call_args
    assert call.args[0] == MoEActivation.SWIGLUOAI_UNINTERLEAVE
    assert call.args[1].shape == (2, 3, 4)
    assert call.args[2].shape == (2, 3, 8)
    torch.testing.assert_close(call.kwargs["valid_token_counts"], expert_num_tokens)
    assert captured["global_scale1"] is g1_alphas
    assert captured["global_scale2"] is g2_alphas
    assert "apply_router_weight_on_input" not in captured
    assert captured["hidden_states"].data_ptr() == hidden_states.data_ptr()


@pytest.mark.parametrize(
    "activation",
    [
        MoEActivation.SILU,
        MoEActivation.RELU2_NO_MUL,
    ],
    ids=["gated", "non_gated"],
)
def test_humming_gated_non_gated_shape_contract(activation: MoEActivation):
    from vllm.utils import humming

    experts, layer = _make_humming_experts(activation)
    moe_config = experts.moe_config
    top_k = moe_config.experts_per_token
    num_experts = moe_config.num_experts
    hidden_size = moe_config.hidden_dim
    intermediate_size = moe_config.intermediate_size
    gate_up_size = intermediate_size * 2 if activation.is_gated else intermediate_size

    w13_meta, w2_meta = (experts.humming_configs[name] for name in ("w13", "w2"))
    for meta in (w13_meta, w2_meta):
        assert meta.a_dtype == humming.dtypes.bfloat16
        assert meta.b_dtype == humming.dtypes.float4e2m1

    assert w13_meta.shape_n - w13_meta.pad_shape_n == gate_up_size
    assert w2_meta.shape_k - w2_meta.pad_shape_k == intermediate_size

    buffer_metas, _ = experts.get_buffer_metas(
        M=1,
        topk=top_k,
        activation=moe_config.activation,
    )
    assert buffer_metas["gate_up_output"]["shape"][-1] == gate_up_size
    assert "activation_output" not in buffer_metas
    assert buffer_metas["quanted_down_input"]["shape"][-1] == intermediate_size
    assert experts.moe_problem_size(
        a1=torch.empty(1, hidden_size),
        w1=torch.empty(num_experts, 1),
        w2=torch.empty(num_experts, 1),
        topk_ids=torch.empty(1, top_k, dtype=torch.long),
    ) == (num_experts, 1, intermediate_size, hidden_size, top_k)

    # Quantized batched input storage must cover every dispatcher's token slots.
    experts.is_batched = lambda: True
    experts.max_num_tokens = 17
    experts.num_dispatchers = 2
    batched_metas, _ = experts.get_buffer_metas(17, top_k, activation)
    assert batched_metas["quanted_gate_up_input"]["shape"][0] == num_experts * 17 * 2


def _apply_humming_experts(
    experts,
    layer,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run `experts.apply` into a NaN-filled output buffer."""
    from vllm.forward_context import set_forward_context

    moe_config = experts.moe_config
    num_tokens, top_k = topk_ids.shape
    workspace13_shape, workspace2_shape, _ = experts.workspace_shapes(
        M=num_tokens,
        N=moe_config.intermediate_size,
        K=moe_config.hidden_dim,
        topk=top_k,
        global_num_experts=moe_config.num_experts,
        local_num_experts=moe_config.num_experts,
        expert_tokens_meta=None,
        activation=MoEActivation.SILU,
    )
    dtype, device = hidden_states.dtype, hidden_states.device
    output = torch.full_like(hidden_states, torch.nan)
    with set_forward_context(None, vllm_config, num_tokens=num_tokens):
        experts.apply(
            output=output,
            hidden_states=hidden_states,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=moe_config.num_experts,
            expert_map=expert_map,
            a1q_scale=None,
            a2_scale=None,
            workspace13=torch.empty(workspace13_shape, dtype=dtype, device=device),
            workspace2=torch.empty(workspace2_shape, dtype=dtype, device=device),
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
    return output


def test_humming_indexed_writes_supplied_output_buffer():
    experts, layer = _make_humming_experts(MoEActivation.SILU)
    moe_config = experts.moe_config
    top_k = moe_config.experts_per_token
    hidden_states = torch.ones(
        (1, moe_config.hidden_dim), dtype=layer.params_dtype, device="cuda"
    )
    topk_weights = torch.full(
        (1, top_k), 1 / top_k, dtype=layer.params_dtype, device="cuda"
    )
    topk_ids = torch.arange(top_k, dtype=torch.int32, device="cuda").unsqueeze(0)

    output = _apply_humming_experts(
        experts, layer, hidden_states, topk_weights, topk_ids
    )

    assert torch.isfinite(output).all()


@pytest.mark.parametrize(
    "experts_cls_name", ["HummingIndexedExperts", "HummingGroupedExperts"]
)
@pytest.mark.parametrize("use_expert_map", [False, True])
def test_humming_post_gemm2_hook_matches_topk_reduce(
    experts_cls_name: str, use_expert_map: bool
):
    """The hook gets unweighted rows that it can reduce to the stock output."""
    set_random_seed(0)
    experts, layer = _make_humming_experts(MoEActivation.SILU, experts_cls_name)
    num_tokens, top_k = 37, experts.moe_config.experts_per_token
    num_experts = experts.moe_config.num_experts
    expert_map = None
    if use_expert_map:
        # Every other expert is remote.
        expert_map = torch.full((num_experts,), -1, dtype=torch.int32, device="cuda")
        expert_map[::2] = torch.arange(num_experts // 2, dtype=torch.int32)
    hidden_states = torch.randn(
        num_tokens,
        experts.moe_config.hidden_dim,
        dtype=layer.params_dtype,
        device="cuda",
    )
    topk_weights = torch.rand(num_tokens, top_k, device="cuda")
    topk_ids = torch.rand(num_tokens, num_experts, device="cuda").argsort(dim=1)
    topk_ids = topk_ids[:, :top_k].to(torch.int32)
    args = (experts, layer, hidden_states, topk_weights, topk_ids, expert_map)

    expected = _apply_humming_experts(*args)

    def reduce_routes(unfinalized, output):
        idx = unfinalized.expanded_idx_to_permuted_idx.long()
        rows = unfinalized.gemm2_permuted[idx.clamp(min=0)].float()
        weights = unfinalized.expert_weights.float() * (idx >= 0)
        output.copy_((rows * weights.unsqueeze(-1)).sum(dim=1))

    experts.post_gemm2_hook = reduce_routes
    actual = _apply_humming_experts(*args)

    assert torch.isfinite(expected).all()
    # Humming's GEMMs differ by up to 1 bf16 ulp from run to run, so allow 2 ulp
    # of the largest output; a misrouted row is off by the output's magnitude.
    ulp = torch.finfo(layer.params_dtype).eps * expected.abs().max().item()
    torch.testing.assert_close(actual, expected, atol=2 * ulp, rtol=0)


@pytest.mark.parametrize("ep_size", [1, 2])
def test_moe_align_block_size_opcheck(ep_size):
    num_experts = 4
    block_size = 4

    expert_map = None
    if ep_size != 1:
        local_num_experts = num_experts // ep_size
        expert_ids = torch.randint(
            0, num_experts, (local_num_experts,), device="cuda", dtype=torch.int32
        )
        expert_map = torch.full((num_experts,), -1, device="cuda", dtype=torch.int32)
        expert_map[expert_ids] = torch.arange(
            local_num_experts, device="cuda", dtype=torch.int32
        )

    topk_ids = torch.randint(0, num_experts, (3, 4), dtype=torch.int32, device="cuda")

    max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)
    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    sorted_ids.fill_(topk_ids.numel())
    max_num_m_blocks = max_num_tokens_padded // block_size
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty((1), dtype=torch.int32, device=topk_ids.device)

    opcheck(
        torch.ops._moe_C.moe_align_block_size,
        (
            topk_ids,
            num_experts,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            expert_map,
        ),
    )


def test_batched_moe_align_block_size_opcheck():
    max_tokens_per_batch = 512
    num_experts = 4
    block_size = 16

    expert_num_tokens = torch.randint(
        low=0,
        high=max_tokens_per_batch,
        size=(num_experts,),
        dtype=torch.int32,
        device="cuda",
    )

    max_num_tokens_padded = num_experts * max(max_tokens_per_batch, block_size)
    sorted_ids = torch.empty((max_num_tokens_padded,), dtype=torch.int32, device="cuda")

    assert max_num_tokens_padded % block_size == 0
    max_num_m_blocks = max_num_tokens_padded // block_size
    expert_ids = torch.empty((max_num_m_blocks,), dtype=torch.int32, device="cuda")

    num_tokens_post_pad = torch.empty((1), dtype=torch.int32, device="cuda")

    opcheck(
        torch.ops._moe_C.batched_moe_align_block_size,
        (
            max_tokens_per_batch,
            block_size,
            expert_num_tokens,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
        ),
    )


# topk=8 covers topk > 4; k=511 covers the non-vectorized scalar path. The
# layouts exercise contiguous input plus the two non-contiguous cases: a
# transpose (strided hidden -> scalar gather) and a topk-slice (hidden still
# contiguous -> vectorized).
@pytest.mark.parametrize("m", [1, 33, 222])
@pytest.mark.parametrize("topk", [*TOP_KS, 8])
@pytest.mark.parametrize("k", [128, 511, 1024])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["contig", "transpose", "slice"])
def test_moe_sum(m: int, topk: int, k: int, dtype: torch.dtype, layout: str):
    if layout == "transpose":
        input = torch.randn((m, k, topk), device="cuda", dtype=dtype).transpose(1, 2)
    elif layout == "slice":
        input = torch.randn((m, 2 * topk, k), device="cuda", dtype=dtype)[:, ::2, :]
    else:
        input = torch.randn((m, topk, k), device="cuda", dtype=dtype)
    assert input.is_contiguous() == (layout == "contig")
    actual = torch.empty((m, k), device="cuda", dtype=dtype)

    # Reduction accumulates in fp32.
    expected = input.float().sum(dim=1).to(dtype)
    torch.ops._moe_C.moe_sum(input, actual)

    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=0)

    opcheck(torch.ops._moe_C.moe_sum, (input, actual))


@pytest.mark.parametrize("topk", [2, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("topk_ids_dtype", [torch.int32, torch.int64])
def test_moe_sum_pad_aware(topk: int, dtype: torch.dtype, topk_ids_dtype: torch.dtype):
    m, k = 17, 128
    input = torch.randn((m, topk, k), device="cuda", dtype=dtype)

    topk_ids = torch.randint(0, 4, (m, topk), device="cuda", dtype=topk_ids_dtype)
    # Force some slots unrouted, independent of expert parallelism.
    topk_ids[0, :] = -1
    topk_ids[1, 0] = -1

    expert_map = torch.tensor([0, -1, 1, -1], device="cuda", dtype=torch.int32)

    actual = torch.empty((m, k), device="cuda", dtype=dtype)
    torch.ops._moe_C.moe_sum(input, actual, topk_ids, expert_map)

    routed = expert_map[topk_ids.clamp(min=0).long()] >= 0
    routed &= topk_ids >= 0
    expected = (input.float() * routed.unsqueeze(-1)).sum(dim=1).to(dtype)

    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=0)

    opcheck(torch.ops._moe_C.moe_sum, (input, actual, topk_ids, expert_map))


@pytest.mark.parametrize(
    ("quant_dtype", "scale_max"),
    [(torch.float8_e4m3fn, 448.0), (torch.int8, 127.0)],
    ids=["fp8", "int8"],
)
@pytest.mark.parametrize("mode", ["mask", "bound", "expert_bound"])
def test_masked_amax_scale_ignores_unrouted_rows(quant_dtype, scale_max, mode):
    """Padding rows must never contribute to a per-tensor activation scale."""
    num_rows, num_valid, k = 64, 48, 256
    rows = torch.arange(num_rows, device="cuda")
    if mode == "mask":
        # Non-prefix valid rows: only a mask can express this.
        included = rows % 2 == 1
        kwargs = {"row_valid": included}
    elif mode == "bound":
        included = rows < num_valid
        kwargs = {
            "num_valid": torch.tensor([num_valid], device="cuda", dtype=torch.int32)
        }
    else:
        # Batched dispatch layout: [expert, rows_per_expert, K] with worst-case
        # per-expert capacity, so each expert has its own valid prefix.
        rows_per_expert = 16
        expert_num_tokens = torch.tensor(
            [16, 9, 0, 16], device="cuda", dtype=torch.int32
        )
        expert = rows // rows_per_expert
        included = (rows % rows_per_expert) < expert_num_tokens[expert]
        kwargs = {
            "expert_num_tokens": expert_num_tokens,
            "rows_per_expert": rows_per_expert,
        }

    x = torch.randn((num_rows, k), device="cuda", dtype=torch.bfloat16)
    x[~included] = float("nan")

    scale = masked_amax_scale(x, quant_dtype, **kwargs)

    expected = x[included].float().abs().amax() / scale_max
    torch.testing.assert_close(scale, expected.reshape(1))


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, True),
        ({"a1_scale": torch.ones(1)}, False),
        ({"per_act_token_quant": True}, False),
        ({"block_shape": [128, 128]}, False),
    ],
    ids=["dynamic_per_tensor", "static", "per_token", "block"],
)
def test_act_scale_is_tensor_wide_fp8(kwargs, expected):
    """Only a data-dependent per-tensor act scale can be poisoned by padding."""
    quant_config = FusedMoEQuantConfig.make(current_platform.fp8_dtype(), **kwargs)
    assert quant_config.act_scale_is_tensor_wide(kwargs.get("a1_scale")) is expected


def test_act_scale_is_tensor_wide_other_schemes():
    """int8 is tensor-wide, but MX string schemes and unquantized are not."""
    assert FusedMoEQuantConfig.make(torch.int8).act_scale_is_tensor_wide(None)
    # An MX scheme without block_shape still reports PER_TENSOR; it must not be
    # mistaken for a native fp8/int8 tensor-wide scale.
    assert not FusedMoEQuantConfig.make("mxfp8").act_scale_is_tensor_wide(None)
    assert not FusedMoEQuantConfig.make(None).act_scale_is_tensor_wide(None)


def test_triton_experts_declare_padded_standard():
    """Triton experts must accept the DeepEP v2 padded layout."""
    assert (
        TritonExperts.activation_format() == mk.FusedMoEActivationFormat.PaddedStandard
    )
    # Every Triton scheme either uses a row-local scale or masks the per-tensor
    # one, so all of them can consume a padded buffer.
    moe_config = make_dummy_moe_config(
        num_experts=8, experts_per_token=2, hidden_dim=256, intermediate_size=512
    )
    schemes: list[tuple[Any, Any]] = [(None, None)]
    if current_platform.supports_fp8():
        schemes += [
            (kFp8StaticTensorSym, kFp8DynamicTensorSym),
            (kFp8StaticTensorSym, kFp8DynamicTokenSym),
            (kFp8Static128BlockSym, kFp8Dynamic128Sym),
        ]

    for weight_key, activation_key in schemes:
        supported, reason = TritonExperts.is_supported_config(
            TritonExperts,
            moe_config,
            weight_key,
            activation_key,
            mk.FusedMoEActivationFormat.PaddedStandard,
        )
        assert supported, reason


def _run_triton_experts(
    experts,
    hidden_states,
    a1q_scale,
    w1,
    w2,
    topk_weights,
    topk_ids,
    out_dtype,
):
    """Drive `TritonExperts.apply` with caller-provided workspaces."""
    moe_config = experts.moe_config
    workspace13_shape, workspace2_shape, out_shape = experts.workspace_shapes(
        M=hidden_states.size(0),
        N=moe_config.intermediate_size,
        K=moe_config.hidden_dim,
        topk=topk_ids.size(1),
        global_num_experts=moe_config.num_experts,
        local_num_experts=moe_config.num_local_experts,
        expert_tokens_meta=None,
        activation=MoEActivation.SILU,
    )
    device = hidden_states.device
    workspace_dtype = experts.workspace_dtype(out_dtype)
    workspace13 = torch.empty(workspace13_shape, dtype=workspace_dtype, device=device)
    workspace2 = torch.empty(workspace2_shape, dtype=workspace_dtype, device=device)
    output = torch.empty(out_shape, dtype=out_dtype, device=device)
    experts.apply(
        output=output,
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=moe_config.num_experts,
        expert_map=None,
        a1q_scale=a1q_scale,
        a2_scale=experts.a2_scale,
        workspace13=workspace13,
        workspace2=workspace2,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    return output


@pytest.mark.parametrize(
    ("block_shape", "per_act_token_quant"),
    [(None, False), (None, True), ([128, 128], False)],
    ids=["tensorwise", "tokenwise", "block"],
)
@torch.inference_mode()
def test_triton_moe_padded_standard_ignores_padding(block_shape, per_act_token_quant):
    """Inactive rows of a PaddedStandard buffer must not affect valid outputs."""
    m, n, k, e, topk, pad = 32, 256, 512, 8, 2, 16
    dtype, quant_dtype = torch.bfloat16, current_platform.fp8_dtype()

    w1, w2, quant_config = make_test_quant_config(
        e,
        n,
        k,
        in_dtype=dtype,
        quant_dtype=quant_dtype,
        per_act_token_quant=per_act_token_quant,
        block_shape=block_shape,
    )
    moe_config = make_dummy_moe_config(
        num_experts=e,
        experts_per_token=topk,
        hidden_dim=k,
        intermediate_size=n,
        in_dtype=dtype,
        max_num_tokens=next_power_of_2(m + pad),
    )
    experts = TritonExperts(moe_config, quant_config)

    set_random_seed(7)
    a = torch.randn((m, k), device="cuda", dtype=dtype) / 10
    scores = torch.randn((m, e), device="cuda", dtype=torch.float32).softmax(dim=-1)
    topk_weights, topk_ids = torch.topk(scores, topk)
    topk_ids = topk_ids.to(torch.int32)

    # DeepEP v2 layout: valid rows are a prefix, the tail is inactive.
    topk_ids_padded = torch.full((m + pad, topk), -1, dtype=torch.int32, device="cuda")
    topk_ids_padded[:m] = topk_ids
    topk_weights_padded = torch.zeros(
        (m + pad, topk), device="cuda", dtype=topk_weights.dtype
    )
    topk_weights_padded[:m] = topk_weights

    def quantize(x_padded):
        if block_shape is None and not per_act_token_quant:
            row_valid = torch.arange(x_padded.size(0), device="cuda") < m
            scale = masked_amax_scale(
                x_padded,
                quant_dtype,
                row_valid=row_valid,
            )
            return moe_kernel_quantize_input(x_padded, scale, quant_dtype, False, None)
        return moe_kernel_quantize_input(
            x_padded, None, quant_dtype, per_act_token_quant, block_shape
        )

    a_clean = torch.zeros((m + pad, k), device="cuda", dtype=dtype)
    a_clean[:m] = a
    a_poison = a_clean.clone()
    a_poison[m:] = float("nan")

    hs_clean, scale_clean = quantize(a_clean)
    hs_poison, scale_poison = quantize(a_poison)
    hs_unpadded, scale_unpadded = quantize(a)

    out_clean = _run_triton_experts(
        experts,
        hs_clean,
        scale_clean,
        w1,
        w2,
        topk_weights_padded,
        topk_ids_padded,
        dtype,
    )
    out_poison = _run_triton_experts(
        experts,
        hs_poison,
        scale_poison,
        w1,
        w2,
        topk_weights_padded,
        topk_ids_padded,
        dtype,
    )
    out_unpadded = _run_triton_experts(
        experts, hs_unpadded, scale_unpadded, w1, w2, topk_weights, topk_ids, dtype
    )

    assert torch.isfinite(out_poison[:m]).all(), (
        "padding garbage leaked into valid outputs"
    )
    torch.testing.assert_close(out_poison[:m], out_clean[:m], rtol=0, atol=0)
    torch.testing.assert_close(out_clean[:m], out_unpadded, atol=2e-2, rtol=2e-1)


@requires_deep_ep_v2
@torch.inference_mode()
def test_deepep_v2_padded_scale_ignores_padding_tail():
    """The prepare stage must keep decode padding out of a per-tensor scale."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_v2 import (
        DeepEPV2PrepareAndFinalize,
    )

    m_valid, pad, k = 16, 16, 256
    expert_x = torch.randn((m_valid + pad, k), device="cuda", dtype=torch.bfloat16)
    expert_x[m_valid:] = float("nan")

    _, _, quant_config = make_test_quant_config(
        8, k, k, in_dtype=torch.bfloat16, quant_dtype=current_platform.fp8_dtype()
    )

    prepare_finalize = object.__new__(DeepEPV2PrepareAndFinalize)
    prepare_finalize.do_expand = False
    prepare_finalize.do_cpu_sync = False
    prepare_finalize.defer_globalize = False
    prepare_finalize.rank_expert_offset = 0
    prepare_finalize.num_experts = 8

    topk = 1
    recv_topk_idx = torch.zeros((m_valid + pad, topk), dtype=torch.int64, device="cuda")
    recv_topk_idx[m_valid:] = -1
    recv_topk_weights = torch.ones(
        (m_valid + pad, topk), dtype=torch.float32, device="cuda"
    )
    # Per-rank prefix sums; the last entry is the received token count.
    psum_recv_per_rank = torch.tensor([3, m_valid], dtype=torch.int32, device="cuda")
    handle = SimpleNamespace(
        psum_num_recv_tokens_per_scaleup_rank=psum_recv_per_rank,
    )

    x_q, scale, meta, topk_ids, _ = prepare_finalize._receiver(
        SimpleNamespace(event=None),
        expert_x,
        recv_topk_idx,
        recv_topk_weights,
        handle,
        None,
        quant_config,
        False,
    )

    assert x_q.dtype == torch.float8_e4m3fn
    assert torch.isfinite(scale).all(), "padding poisoned the per-tensor scale"
    expected = expert_x[:m_valid].float().abs().amax() / 448.0
    torch.testing.assert_close(scale, expected.reshape(1))
    assert topk_ids is not None
    assert (topk_ids[m_valid:] == -1).all()
    assert meta is not None
    assert meta.psum_recv_per_rank is psum_recv_per_rank


def _batched_fused_marlin_moe_cases() -> list[Any]:
    cases = [
        pytest.param(
            m,
            128,
            128,
            e,
            topk,
            max_tokens_per_batch,
            torch.bfloat16,
            scalar_types.float4_e2m1f,
            1e-3,
            id=(
                f"m{m}-n128-k128-e{e}-topk{topk}-max_tokens{max_tokens_per_batch}-mxfp4"
            ),
        )
        for m in [16, 32, 64]
        for e in [8, 12, 16, 32]
        for topk in [2, 4]
        for max_tokens_per_batch in [16, 32, 64]
    ]
    return cases


@pytest.mark.parametrize(
    ("m,n,k,e,topk,max_tokens_per_batch,dtype,quant_dtype,atol"),
    _batched_fused_marlin_moe_cases(),
)
@pytest.mark.skipif(current_platform.is_rocm(), reason="Skip for rocm")
def test_batched_fused_marlin_moe(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    max_tokens_per_batch: int,
    dtype: torch.dtype,
    quant_dtype: ScalarType,
    atol: float,
):
    print(
        f"testing m={m}, n={n}, k={k}, e={e}, "
        f"topk={topk}, "
        f"max_tokens_per_batch={max_tokens_per_batch}, "
        f"dtype={dtype}, quant_dtype={quant_dtype}"
    )
    set_random_seed(0)

    group_size = 32

    a = torch.randn((m, k), device="cuda", dtype=dtype) / 10
    w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=dtype) / 20
    w2 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 20

    w1_data = MarlinMoEWeightData.make(
        w=w1,
        quant_type=quant_dtype,
        group_size=group_size,
    )
    w2_data = MarlinMoEWeightData.make(
        w=w2,
        quant_type=quant_dtype,
        group_size=group_size,
    )

    score = torch.randn((m, e), device="cuda", dtype=dtype)
    topk_weights, topk_ids, _ = fused_topk(a, score, topk, False)

    class BatchedRun:
        @staticmethod
        def _make_expert_num_tokens_cpu(
            e: int,  # num_experts
            topk_ids_cpu: torch.Tensor,
        ) -> torch.Tensor:
            expert_num_tokens_cpu = torch.zeros((e,), dtype=torch.int32, device="cpu")
            for topk_id in torch.flatten(topk_ids_cpu):
                expert_num_tokens_cpu[topk_id] += 1
            return expert_num_tokens_cpu

        def __init__(
            self,
            max_tokens_per_batch: int,
            num_experts: int,
            _topk_ids: torch.Tensor,
            _topk_weights: torch.Tensor,
        ):
            self.max_tokens_per_batch = max_tokens_per_batch
            self.e = num_experts
            self.topk_ids_cpu = _topk_ids.to("cpu")
            self.topk_weights_cpu = _topk_weights.to("cpu")
            self.expert_num_tokens_cpu = self._make_expert_num_tokens_cpu(
                self.e, self.topk_ids_cpu
            )

        def is_valid(self):
            """Return True only if the input can be represented in a Batched
            format.
            """
            return torch.all(self.expert_num_tokens_cpu <= self.max_tokens_per_batch)

        def _scatter(self, hidden_states: torch.Tensor) -> torch.Tensor:
            hidden_states_cpu = hidden_states.to("cpu")
            K = hidden_states_cpu.size(1)
            batched_hidden_states_cpu = torch.empty(
                (e, max_tokens_per_batch, K),
                dtype=hidden_states_cpu.dtype,
                device="cpu",
            )

            counter_cpu = torch.zeros_like(self.expert_num_tokens_cpu)
            for t_idx, token in enumerate(hidden_states_cpu):
                for topk_id in self.topk_ids_cpu[t_idx]:
                    pos_in_batch = counter_cpu[topk_id]
                    batched_hidden_states_cpu[topk_id, pos_in_batch] = token
                    counter_cpu[topk_id] += 1
            assert torch.allclose(counter_cpu, self.expert_num_tokens_cpu)
            return batched_hidden_states_cpu.to("cuda")

        def _gather(
            self, batched_outputs: torch.Tensor, gather_outputs: torch.Tensor
        ) -> torch.Tensor:
            batched_outputs_cpu = batched_outputs.to("cpu")
            gather_outputs_cpu = torch.zeros_like(gather_outputs)

            counter_cpu = torch.zeros((e,), device="cpu", dtype=torch.int32)
            md = gather_outputs_cpu.size(0)
            for t_idx in range(md):
                token = None
                for topk_id, topk_weight in zip(
                    self.topk_ids_cpu[t_idx], self.topk_weights_cpu[t_idx]
                ):
                    pos_in_batch = counter_cpu[topk_id]
                    t = batched_outputs_cpu[topk_id, pos_in_batch] * topk_weight
                    if token is None:
                        token = t
                    else:
                        token += t
                    counter_cpu[topk_id] += 1
                assert token is not None
                gather_outputs_cpu[t_idx] = token
            gather_outputs.copy_(gather_outputs_cpu)
            return gather_outputs

        def run(
            self, hidden_states: torch.Tensor, fused_marlin_moe_kwargs: dict[Any, Any]
        ) -> torch.Tensor:
            assert hidden_states.ndim == 2
            assert self.is_valid()

            batched_hidden_states = self._scatter(hidden_states)

            kwargs = fused_marlin_moe_kwargs | {
                "hidden_states": batched_hidden_states,
                "expert_num_tokens": self.expert_num_tokens_cpu.to("cuda"),
            }
            batched_outputs = batched_fused_marlin_moe(**kwargs)

            output = torch.zeros_like(hidden_states)
            output = self._gather(batched_outputs, output)
            return output

    kwargs = {
        "w1": w1_data.qweight,
        "w2": w2_data.qweight,
        "bias1": None,
        "bias2": None,
        "w1_scale": w1_data.scales,
        "w2_scale": w2_data.scales,
        "global_num_experts": e,
        "expert_map": None,
        "global_scale1": w1_data.global_scale,
        "global_scale2": w2_data.global_scale,
        "w1_zeros": w1_data.zeros,
        "w2_zeros": w2_data.zeros,
        "quant_type_id": quant_dtype.id,
    }

    # Reference
    fused_marlin_moe_kwargs = kwargs | {
        "hidden_states": a,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
    }
    ref_marlin_output = fused_marlin_moe(**fused_marlin_moe_kwargs)

    # Batched
    br = BatchedRun(max_tokens_per_batch, e, topk_ids, topk_weights)
    if not br.is_valid():
        pytest.skip("Cannot represent data in Batched Format.")
    marlin_output = br.run(a, kwargs)

    torch.testing.assert_close(marlin_output, ref_marlin_output, atol=atol, rtol=0)


@pytest.mark.parametrize("m,n,k", [(32, 1024, 1024)])
@pytest.mark.parametrize("e,topk", [(8, 2)])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="TRTLLM backend test only runs on Blackwell GPUs (SM10x).",
)
def test_unquantized_bf16_flashinfer_trtllm_backend(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    dtype: torch.dtype,
    workspace_init,
):
    """Test BF16 unquantized MoE with FlashInfer TRTLLM backend."""
    set_random_seed(7)

    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
    )
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    # Setup test data
    a = torch.randn((m, k), device="cuda", dtype=dtype) / 10
    w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=dtype) / 10
    w2 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 10
    router_logits = torch.randn((m, e), device="cuda", dtype=dtype)

    moe_config = FusedMoEConfig(
        num_experts=e,
        experts_per_token=topk,
        hidden_dim=k,
        intermediate_size=n,
        num_local_experts=e,
        num_logical_experts=e,
        activation=MoEActivation.SILU,
        device="cuda",
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=dtype,
        routing_method=RoutingMethodType.Renormalize,
        max_num_tokens=next_power_of_2(m),
        moe_backend="flashinfer_trtllm",
    )

    with set_current_vllm_config(vllm_config):
        quant_method = UnquantizedFusedMoEMethod(moe_config)

        # Verify TRTLLM backend was selected
        assert (
            quant_method.unquantized_backend == UnquantizedMoeBackend.FLASHINFER_TRTLLM
        ), f"Expected FLASHINFER_TRTLLM backend, got {quant_method.unquantized_backend}"

        # Verify it's using monolithic path
        assert quant_method.is_monolithic, (
            "FLASHINFER_TRTLLM backend should use monolithic forward"
        )
        layer = torch.nn.Module()
        layer.w13_weight = Parameter(w1.clone(), requires_grad=False)
        layer.w2_weight = Parameter(w2.clone(), requires_grad=False)
        layer.global_num_experts = e
        layer.local_num_experts = e
        layer.top_k = topk
        layer.num_expert_group = 1
        layer.topk_group = 1
        layer.intermediate_size_per_partition = n
        layer.ep_rank = 0
        layer.activation = MoEActivation.SILU
        layer.e_score_correction_bias = None
        layer.routing_method_type = RoutingMethodType.Renormalize
        layer.expert_map = None
        layer.apply_router_weight_on_input = False
        layer.routed_scaling_factor = 2.446
        layer.shared_experts = None
        layer._expert_routing_tables = lambda: None

        quant_method.process_weights_after_loading(layer)

        assert quant_method.moe_kernel is not None, (
            "moe_kernel should be set after process_weights_after_loading"
        )
        assert quant_method.supports_internal_mk, (
            "supports_internal_mk should be True after setup"
        )

        trtllm_output = quant_method.apply_monolithic(
            layer=layer,
            x=a,
            router_logits=router_logits,
        )

        # Compute torch baseline
        w1_original = w1.clone()
        w2_original = w2.clone()
        baseline_output = (
            torch_moe(a, w1_original, w2_original, router_logits, topk)
            * layer.routed_scaling_factor
        )

    close = torch.isclose(trtllm_output, baseline_output, atol=1e-1, rtol=0.85)
    assert close.float().mean() > 0.925


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("per_out_ch_quant", [False, True])
@pytest.mark.parametrize("weight_on_input", [False, True])
def test_static_int8_modular_matches_legacy(
    workspace_init, dtype, per_out_ch_quant, weight_on_input
):
    """Match legacy static scales, bias and router order for both GEMMs."""
    # TODO: Replace the legacy comparison with a high-precision torch reference
    # that preserves static quantization and router-weight application order.
    experts, hidden, tokens = 3, 128, 4
    moe = make_dummy_moe_config(
        num_experts=experts, hidden_dim=hidden, intermediate_size=hidden, in_dtype=dtype
    )
    rng = torch.Generator(device="cuda").manual_seed(7)

    def weights(rows):
        return torch.randint(
            -3,
            4,
            (experts, rows, hidden),
            generator=rng,
            device="cuda",
            dtype=torch.int8,
        )

    def scales(rows, low, high):
        channels = rows if per_out_ch_quant else 1
        return torch.linspace(low, high, experts * channels, device="cuda").reshape(
            experts, channels, 1
        )

    w1, w2 = weights(2 * hidden), weights(hidden)
    qc = FusedMoEQuantConfig.make(
        torch.int8,
        w1_scale=scales(2 * hidden, 0.002, 0.018),
        w2_scale=scales(hidden, 0.003, 0.021),
        a1_scale=torch.tensor(0.035, device="cuda"),
        a2_scale=torch.tensor(0.02, device="cuda"),
        w1_bias=torch.linspace(
            -0.25, 0.25, experts * 2 * hidden, device="cuda"
        ).reshape(experts, 2 * hidden),
        w2_bias=torch.linspace(-0.125, 0.125, experts * hidden, device="cuda").reshape(
            experts, hidden
        ),
        per_out_ch_quant=per_out_ch_quant,
    )
    kernel = mk.FusedMoEKernel(
        MoEPrepareAndFinalizeNoDPEPModular(),
        TritonExperts(moe, qc, activation_key=kInt8StaticTensorSym),
    )
    x = torch.randn((tokens, hidden), device="cuda", dtype=dtype, generator=rng)
    ids = torch.tensor([[0], [2], [1], [2]], device="cuda", dtype=torch.int32)
    router = torch.tensor([[0.0], [0.37], [0.9], [1.0]], device="cuda")

    def modular(inputs, topk_weights, topk_ids):
        return kernel.apply(
            hidden_states=inputs,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=experts,
            expert_map=None,
            apply_router_weight_on_input=weight_on_input,
        )

    with set_current_vllm_config(VllmConfig()):
        expected = fused_moe_module.fused_experts(
            x,
            w1,
            w2,
            router,
            ids,
            apply_router_weight_on_input=weight_on_input,
            quant_config=qc,
        )
        actual = modular(x, router, ids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        empty = modular(x[:0], router[:0], ids[:0])
        assert empty.shape == (0, hidden)
        assert empty.dtype == dtype

        if dtype == torch.bfloat16 and per_out_ch_quant and weight_on_input:
            torch.accelerator.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = modular(x, router, ids)
            graph.replay()
            torch.testing.assert_close(captured, actual, rtol=0, atol=0)
