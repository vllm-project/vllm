# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from nvfp4_utils import (
    FLOAT4_E2M1_MAX,
    FLOAT8_E4M3_MAX,
    break_fp4_bytes,
    kE2M1ToFloat,
)
from safetensors import safe_open

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import _custom_ops as ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.kernel import KernelConfig
from vllm.model_executor.kernels.linear import init_nvfp4_linear_kernel
from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig
from vllm.model_executor.kernels.linear.nvfp4.emulation import (
    EmulationNvFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.rdna4_flydsl import (
    Rdna4FlydslNvFp4LinearKernel,
)
from vllm.model_executor.layers.fused_moe import override_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
    nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.nvfp4_emulation_moe import (
    Nvfp4QuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.fused_moe import (
    get_config_file_name,
    get_moe_configs,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptNvFp4Config,
    ModelOptNvFp4FusedMoE,
)
from vllm.model_executor.layers.quantization.utils import (
    nvfp4_emulation_utils,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    dequantize_to_dtype,
    nvfp4_per_token_quant_dequant,
    ref_nvfp4_quant_dequant,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.platforms import PlatformEnum, current_platform
from vllm.transformers_utils.repo_utils import hf_api
from vllm.triton_utils import triton
from vllm.utils.torch_utils import set_random_seed

if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx950
else:

    def on_gfx950() -> bool:
        return False


MOE_MODEL_CONFIGS = {
    "nvidia/Qwen3-30B-A3B-NVFP4": {
        "shards": ["model-00001-of-00004.safetensors"],
        "expert_prefix": "model.layers.9.mlp.experts.",
        # Position of the expert index in the dot-split key.
        "expert_idx_pos": 5,
    }
}


@pytest.fixture(scope="module")
def loaded_model_files():
    return {
        model_id: hf_api().snapshot_download(
            repo_id=model_id, allow_patterns=config["shards"]
        )
        for model_id, config in MOE_MODEL_CONFIGS.items()
    }


class Nvfp4QuantizationEmulationTritonExpertsReference(TritonExperts):
    """Extension of TritonExperts to support emulated NVFP4 MoE experts.

    It may be used for NVFP4 models when the device does not have
    native support for this dtype.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)

        # `TritonExperts.apply` expects pre-dequantized weights,
        # which we handle in `apply` below.
        self.w1_scale_val = self.quant_config.w1_scale
        self.w2_scale_val = self.quant_config.w2_scale

        self.quant_config._w1.scale = None
        self.quant_config._w2.scale = None

        self.quantization_emulation = True

    @property
    def quant_dtype(self) -> torch.dtype | str | None:
        return "nvfp4"

    @property
    def a1_scale(self) -> torch.Tensor | None:
        return self.quant_config.a1_gscale

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kNvfp4Static, kNvfp4Dynamic)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        assert w1.dtype == torch.uint8
        assert w2.dtype == torch.uint8

        # Dequantize w1 from packed NVFP4 to fp16/bf16
        w13_global_scale = self.quant_config.g1_alphas

        w1_dequant = dequantize_to_dtype(
            tensor_fp4=w1,
            tensor_sf=self.w1_scale_val,
            global_scale=w13_global_scale,
            dtype=hidden_states.dtype,
            block_size=16,
            swizzle=False,
        )

        # Dequantize w2 from packed NVFP4 to fp16/bf16
        w2_global_scale = self.quant_config.g2_alphas

        w2_dequant = dequantize_to_dtype(
            tensor_fp4=w2,
            tensor_sf=self.w2_scale_val,
            global_scale=w2_global_scale,
            dtype=hidden_states.dtype,
            block_size=16,
            swizzle=False,
        )

        super().apply(
            output=output,
            hidden_states=hidden_states,
            w1=w1_dequant,
            w2=w2_dequant,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            a1q_scale=None,
            a2_scale=self.quant_config.a2_gscale,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=expert_tokens_meta,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )


@pytest.mark.parametrize(
    ("config_kwargs", "expected_reason"),
    [
        ({"has_bias": True}, "kernel does not support expert bias"),
        ({"is_lora_enabled": True}, "kernel does not support LoRA"),
    ],
)
def test_nvfp4_emulation_support_check_rejects_bias_and_lora(
    config_kwargs: dict[str, bool],
    expected_reason: str,
) -> None:
    moe_config = FusedMoEConfig(
        num_experts=2,
        experts_per_token=1,
        hidden_dim=16,
        intermediate_size=16,
        num_local_experts=2,
        num_logical_experts=2,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device=current_platform.device_type,
        routing_method=RoutingMethodType.TopK,
        **config_kwargs,
    )

    supported, reason = Nvfp4QuantizationEmulationTritonExperts.is_supported_config(
        Nvfp4QuantizationEmulationTritonExperts,
        moe_config,
        kNvfp4Static,
        kNvfp4Dynamic,
        mk.FusedMoEActivationFormat.Standard,
    )

    assert not supported
    assert reason == expected_reason


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Triton NVFP4 kernel requires CUDA.",
)
def test_triton_dequantize_nvfp4(monkeypatch, loaded_model_files) -> None:
    """Test the Triton dequantization kernel against the CPU reference
    using real NVFP4 weights from a checkpoint.

    Tests both 2D (attention projection) and 3D (stacked MoE experts).
    """
    checkpoint_path = loaded_model_files["nvidia/Qwen3-30B-A3B-NVFP4"]
    shards = cast(list[str], MOE_MODEL_CONFIGS["nvidia/Qwen3-30B-A3B-NVFP4"]["shards"])
    shard_path = f"{checkpoint_path}/{shards[0]}"
    block_size = 16

    with safe_open(shard_path, framework="pt", device="cpu") as f:
        all_keys = list(f.keys())

        # 2D case: attention projection
        tensor_fp4_2d = f.get_tensor("model.layers.9.self_attn.k_proj.weight")
        tensor_sf_2d = f.get_tensor("model.layers.9.self_attn.k_proj.weight_scale")
        global_scale_2d = f.get_tensor("model.layers.9.self_attn.k_proj.weight_scale_2")

        # 3D case: stack ALL experts for layer 9 up_proj
        expert_prefix = "model.layers.9.mlp.experts."
        expert_indices = sorted(
            int(key.split(".")[5])
            for key in all_keys
            if key.startswith(expert_prefix) and key.endswith(".up_proj.weight")
        )
        assert len(expert_indices) > 0

        all_fp4 = []
        all_sf = []
        all_global_scale = []
        for index in expert_indices:
            name = f"{expert_prefix}{index}.up_proj"
            all_fp4.append(f.get_tensor(f"{name}.weight"))
            all_sf.append(f.get_tensor(f"{name}.weight_scale"))
            all_global_scale.append(f.get_tensor(f"{name}.weight_scale_2"))

    tensor_fp4_3d = torch.stack(all_fp4)
    tensor_sf_3d = torch.stack(all_sf)
    global_scale_3d = torch.stack(all_global_scale)

    test_cases = [
        ("2D base", tensor_fp4_2d, tensor_sf_2d, global_scale_2d),
        (
            "2D 2x rows",
            tensor_fp4_2d.repeat(2, 1),
            tensor_sf_2d.repeat(2, 1),
            global_scale_2d,
        ),
        (
            "2D 4x rows",
            tensor_fp4_2d.repeat(4, 1),
            tensor_sf_2d.repeat(4, 1),
            global_scale_2d,
        ),
        (
            "2D 2x cols",
            tensor_fp4_2d.repeat(1, 2),
            tensor_sf_2d.repeat(1, 2),
            global_scale_2d,
        ),
        ("3D base", tensor_fp4_3d, tensor_sf_3d, global_scale_3d),
        (
            "3D 2x experts",
            tensor_fp4_3d.repeat(2, 1, 1),
            tensor_sf_3d.repeat(2, 1, 1),
            global_scale_3d.repeat(2),
        ),
        (
            "3D 2x rows",
            tensor_fp4_3d.repeat(1, 2, 1),
            tensor_sf_3d.repeat(1, 2, 1),
            global_scale_3d,
        ),
        (
            "3D 2x cols",
            tensor_fp4_3d.repeat(1, 1, 2),
            tensor_sf_3d.repeat(1, 1, 2),
            global_scale_3d,
        ),
    ]

    quantiles = [0.5, 0.001, 0.999]

    # Move the E2M1 lookup table to CUDA ahead of time, as would normally
    # happen during model loading (process_weights_after_loading).  Both the
    # Triton and PyTorch reference paths run on CUDA.
    nvfp4_emulation_utils.kE2M1ToFloat_handle.val = (
        nvfp4_emulation_utils.kE2M1ToFloat_handle.val.cuda()
    )

    for label, tensor_fp4, tensor_sf, global_scale in test_cases:
        fp4_cuda = tensor_fp4.cuda()
        sf_cuda = tensor_sf.cuda()
        gs_cuda = global_scale.cuda()

        # Triton path
        triton_result = dequantize_to_dtype(
            fp4_cuda,
            sf_cuda,
            gs_cuda,
            torch.bfloat16,
            block_size,
            swizzle=False,
        )

        # Reference path (PyTorch ops on CUDA, Triton dispatch disabled)
        with monkeypatch.context() as m:
            m.setattr(
                nvfp4_emulation_utils.current_platform,
                "is_cuda_alike",
                lambda: False,
            )
            reference = dequantize_to_dtype(
                fp4_cuda,
                sf_cuda,
                gs_cuda,
                torch.bfloat16,
                block_size,
                swizzle=False,
            )

        torch.testing.assert_close(triton_result, reference, atol=0, rtol=0)

        # Benchmark
        shape = list(tensor_fp4.shape)

        def _triton_bench(
            fp4_cuda=fp4_cuda,
            scale_cuda=sf_cuda,
            global_scale_cuda=gs_cuda,
            block_size=block_size,
        ):
            return dequantize_to_dtype(
                fp4_cuda,
                scale_cuda,
                global_scale_cuda,
                torch.bfloat16,
                block_size,
                swizzle=False,
            )

        triton_ms, triton_min, triton_max = triton.testing.do_bench(
            _triton_bench, quantiles=quantiles
        )

        def _reference_bench(
            fp4_cuda=fp4_cuda,
            scale_cuda=sf_cuda,
            global_scale_cuda=gs_cuda,
            block_size=block_size,
        ):
            with monkeypatch.context() as m2:
                m2.setattr(
                    nvfp4_emulation_utils.current_platform,
                    "is_cuda_alike",
                    lambda: False,
                )
                dequantize_to_dtype(
                    fp4_cuda,
                    scale_cuda,
                    global_scale_cuda,
                    torch.bfloat16,
                    block_size,
                    swizzle=False,
                )

        ref_ms, ref_min, ref_max = triton.testing.do_bench(
            _reference_bench, quantiles=quantiles
        )

        speedup = ref_ms / triton_ms if triton_ms > 0 else float("inf")
        print(f"  dequantize {label} {shape}:")
        print(
            f"    triton:    median={triton_ms:.3f}ms, "
            f"min={triton_min:.3f}ms, max={triton_max:.3f}ms"
        )
        print(
            f"    reference: median={ref_ms:.3f}ms, "
            f"min={ref_min:.3f}ms, max={ref_max:.3f}ms"
        )
        print(f"    speedup:   {speedup:.2f}x")


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Triton NVFP4 kernel requires CUDA.",
)
@pytest.mark.parametrize(
    "m, k",
    [
        (1, 16),
        (1, 4096),
        (2, 4096),
        (4, 4096),
        (8, 4096),
        (16, 4096),
        (24, 4096),
        (32, 4096),
        (1, 8192),
        (2, 8192),
        (4, 8192),
        (8, 8192),
        (16, 8192),
        (24, 8192),
        (32, 8192),
        (1, 32),
        (2, 48),
        (7, 64),
        (16, 128),
        (33, 160),
        (128, 256),
        (256, 512),
        (1024, 1024),
        (5120, 2048),
        (2048, 4096),
        (4096, 7168),
        (8192, 8192),
        (128, 16384),
    ],
)
@pytest.mark.parametrize("global_scale_value", [0.5, 1.0, 0.001])
def test_triton_nvfp4_quant_dequant(
    monkeypatch, m: int, k: int, global_scale_value: float
) -> None:
    """Test the Triton quant-dequant kernel against the CPU reference."""
    block_size = 16
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    global_scale = torch.tensor(global_scale_value, dtype=torch.float32, device="cuda")

    # Triton path
    triton_result = ref_nvfp4_quant_dequant(x, global_scale, block_size)

    # CPU reference path
    with monkeypatch.context() as mp:
        mp.setattr(
            nvfp4_emulation_utils.current_platform,
            "is_cuda_alike",
            lambda: False,
        )
        reference = ref_nvfp4_quant_dequant(x.cpu(), global_scale.cpu(), block_size)

    torch.testing.assert_close(triton_result.cpu(), reference, atol=0, rtol=0)

    # Benchmark (both paths on CUDA tensors for fair comparison)
    quantiles = [0.5, 0.001, 0.999]

    def _triton_bench(
        input_tensor=x, input_global_scale=global_scale, input_block_size=block_size
    ):
        return ref_nvfp4_quant_dequant(
            input_tensor, input_global_scale, input_block_size
        )

    triton_ms, triton_min, triton_max = triton.testing.do_bench(
        _triton_bench, quantiles=quantiles
    )

    def _reference_bench(
        input_tensor=x, input_global_scale=global_scale, input_block_size=block_size
    ):
        with monkeypatch.context() as mp2:
            mp2.setattr(
                nvfp4_emulation_utils.current_platform,
                "is_cuda_alike",
                lambda: False,
            )
            ref_nvfp4_quant_dequant(input_tensor, input_global_scale, input_block_size)

    ref_ms, ref_min, ref_max = triton.testing.do_bench(
        _reference_bench, quantiles=quantiles
    )

    speedup = ref_ms / triton_ms if triton_ms > 0 else float("inf")
    print(f"  quant_dequant [{m}x{k}] gs={global_scale_value}:")
    print(
        f"    triton:    median={triton_ms:.3f}ms, "
        f"min={triton_min:.3f}ms, max={triton_max:.3f}ms"
    )
    print(
        f"    reference: median={ref_ms:.3f}ms, "
        f"min={ref_min:.3f}ms, max={ref_max:.3f}ms"
    )
    print(f"    speedup:   {speedup:.2f}x")


def _load_nvfp4_moe_weights(
    model_files: dict[str, str],
    model_id: str,
    tensor_parallel_size: int,
    max_experts: int | None = None,
):
    """Load and stack NVFP4 MoE weights from checkpoint shards.

    Returns (w1, w1_scale, w1_gscale, w2, w2_scale, w2_gscale,
             a1_gscale, a2_gscale, num_experts, hidden_dim,
             intermediate_size).

    When max_experts is set, only the first max_experts experts are loaded.

    When tensor_parallel_size > 1, the N dimension of w1 and the K
    dimension of w2 are narrowed to the first TP shard (simulating
    column-parallel on w1 / row-parallel on w2).
    """
    cfg = MOE_MODEL_CONFIGS[model_id]
    shards = cast(list[str], cfg["shards"])
    checkpoint_path = model_files[model_id]

    expert_prefix = cfg["expert_prefix"]
    idx_pos = cast(int, cfg["expert_idx_pos"])

    # Collect all tensors across shards into a flat dict — an expert's
    # tensors may be split across multiple shard files.
    all_tensors: dict[str, torch.Tensor] = {}
    for shard_name in shards:
        shard_path = f"{checkpoint_path}/{shard_name}"
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118
                if key.startswith(expert_prefix):
                    all_tensors[key] = f.get_tensor(key)

    expert_indices = sorted(
        {
            int(key.split(".")[idx_pos])
            for key in all_tensors
            if key.endswith(".gate_proj.weight")
        }
    )
    if max_experts is not None:
        expert_indices = expert_indices[:max_experts]
    num_experts = len(expert_indices)

    gate_weights, up_weights, down_weights = [], [], []
    gate_scales, up_scales, down_scales = [], [], []
    gate_gscales, up_gscales, down_gscales = [], [], []
    a1_scales, a2_scales = [], []

    for idx in expert_indices:
        prefix = f"{expert_prefix}{idx}"
        gate_weights.append(all_tensors[f"{prefix}.gate_proj.weight"])
        gate_scales.append(all_tensors[f"{prefix}.gate_proj.weight_scale"])
        gate_gscales.append(all_tensors[f"{prefix}.gate_proj.weight_scale_2"])
        up_weights.append(all_tensors[f"{prefix}.up_proj.weight"])
        up_scales.append(all_tensors[f"{prefix}.up_proj.weight_scale"])
        up_gscales.append(all_tensors[f"{prefix}.up_proj.weight_scale_2"])
        down_weights.append(all_tensors[f"{prefix}.down_proj.weight"])
        down_scales.append(all_tensors[f"{prefix}.down_proj.weight_scale"])
        down_gscales.append(all_tensors[f"{prefix}.down_proj.weight_scale_2"])
        a1_scales.append(all_tensors[f"{prefix}.gate_proj.input_scale"])
        a2_scales.append(all_tensors[f"{prefix}.down_proj.input_scale"])

    # Stack into MoE format.
    # w1 = [E, 2*intermediate, hidden//2]  (gate + up concatenated)
    w1 = torch.stack(
        [torch.cat([g, u], dim=0) for g, u in zip(gate_weights, up_weights)]
    ).cuda()
    w1_scale = torch.stack(
        [torch.cat([g, u], dim=0) for g, u in zip(gate_scales, up_scales)]
    ).cuda()
    w1_gscale = torch.stack(gate_gscales).cuda()

    # w2 = [E, hidden, intermediate//2]
    w2 = torch.stack(down_weights).cuda()
    w2_scale = torch.stack(down_scales).cuda()
    w2_gscale = torch.stack(down_gscales).cuda()

    a13_scale_raw = torch.stack(a1_scales).cuda()
    a2_scale_raw = torch.stack(a2_scales).cuda()

    # Apply EMULATION transforms (matches oracle/nvfp4.py).
    nvfp4_emulation_utils.kE2M1ToFloat_handle.val = (
        nvfp4_emulation_utils.kE2M1ToFloat_handle.val.cuda()
    )
    a1_gscale = 1.0 / a13_scale_raw.max().to(torch.float32)
    a2_gscale = 1.0 / a2_scale_raw.max().to(torch.float32)

    # ── Simulate TP sharding ──
    # w1 (gate_up): column-parallel → shard the N dimension (dim 1).
    # w2 (down):    row-parallel   → shard the K dimension (dim 2,
    #               which is the packed K//2 dim).
    # Scales follow the same sharding on the corresponding dimension.
    tp = tensor_parallel_size
    if tp > 1:
        n1 = w1.size(1) // tp
        w1 = w1[:, :n1, :].contiguous()
        w1_scale = w1_scale[:, :n1, :].contiguous()

        k2_packed = w2.size(2) // tp
        k2_scale = w2_scale.size(2) // tp
        w2 = w2[:, :, :k2_packed].contiguous()
        w2_scale = w2_scale[:, :, :k2_scale].contiguous()

    hidden_dim = w1.size(2) * 2
    intermediate_size = w1.size(1) // 2

    return (
        w1,
        w1_scale,
        w1_gscale,
        w2,
        w2_scale,
        w2_gscale,
        a1_gscale,
        a2_gscale,
        num_experts,
        hidden_dim,
        intermediate_size,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Triton NVFP4 kernel requires CUDA.",
)
@pytest.mark.parametrize(
    ("model_id", "num_tokens", "tensor_parallel_size", "variant"),
    [
        pytest.param(model, m, tp, None, id=f"{model}-M{m}-TP{tp}")
        for model in MOE_MODEL_CONFIGS
        for m in (1, 2, 4, 1024)
        for tp in (1, 2, 4, 8)
    ]
    + [
        pytest.param(
            None,
            3,
            1,
            (per_token, compact, hw),
            marks=pytest.mark.skipif(hw and not on_gfx950(), reason="gfx950"),
            id=f"masked_k-per_token={per_token}-compact={compact}-hw={hw}",
        )
        for per_token in (False, True)
        for compact in (False, True)
        for hw in (False, True)
    ],
)
def test_nvfp4_moe_correctness(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    model_id: str | None,
    num_tokens: int,
    tensor_parallel_size: int,
    variant: tuple[bool, bool, bool] | None,
) -> None:
    """Check checkpoint weights against unfused MoE and variants bitwise."""
    if model_id is not None:
        top_k = 4
        (
            w1,
            w1_scale,
            w1_gscale,
            w2,
            w2_scale,
            w2_gscale,
            a1_gscale,
            a2_gscale,
            num_experts,
            hidden_dim,
            intermediate_size,
        ) = _load_nvfp4_moe_weights(
            request.getfixturevalue("loaded_model_files"),
            model_id,
            tensor_parallel_size,
            max_experts=8,
        )
    else:
        # Neither K=80 nor K=48 is divisible by the chosen K tile of 64.
        # Keep this case independent of checkpoint downloads and tiling heuristics.
        set_random_seed(42)
        num_experts, hidden_dim, intermediate_size, top_k = 4, 80, 48, 2

        def make_weight(n: int, k: int):
            weight = torch.randint(
                256, (num_experts, n, k // 2), dtype=torch.uint8, device="cuda"
            )
            scale = (torch.rand(num_experts, n, k // 16, device="cuda") + 0.125).to(
                torch.float8_e4m3fn
            )
            return weight, scale, torch.rand(num_experts, device="cuda") * 0.25

        w1, w1_scale, w1_gscale = make_weight(2 * intermediate_size, hidden_dim)
        w2, w2_scale, w2_gscale = make_weight(hidden_dim, intermediate_size)
        a1_gscale = a2_gscale = torch.ones((), device="cuda")

    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden_dim,
        intermediate_size=intermediate_size,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=512,
    )

    def _make_quant_config():
        return nvfp4_moe_quant_config(
            g1_alphas=w1_gscale.clone(),
            g2_alphas=w2_gscale.clone(),
            a1_gscale=a1_gscale.clone(),
            a2_gscale=a2_gscale.clone(),
            w1_scale=w1_scale.clone(),
            w2_scale=w2_scale.clone(),
        )

    per_token_activation = variant[0] if variant is not None else False

    def make_fused_experts():
        return Nvfp4QuantizationEmulationTritonExperts(
            moe_config=moe_config,
            quant_config=_make_quant_config(),
            per_token_activation=per_token_activation,
        )

    torch.manual_seed(42)
    hidden_states = torch.randn(
        num_tokens, hidden_dim, dtype=torch.bfloat16, device="cuda"
    )

    topk_weights = torch.randn(
        num_tokens, top_k, dtype=torch.float32, device="cuda"
    ).softmax(dim=-1)
    topk_ids = torch.stack(
        [torch.randperm(num_experts, device="cuda")[:top_k] for _ in range(num_tokens)]
    ).to(torch.int32)

    N = w1.size(1)  # 2 * intermediate
    K = hidden_dim

    ws13_size = num_tokens * top_k * max(intermediate_size, K)
    ws2_size = num_tokens * top_k * max(N, K)

    apply_kwargs = dict(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )

    def run(experts):
        output = torch.zeros_like(hidden_states)
        experts.apply(
            output=output,
            workspace13=hidden_states.new_zeros(ws13_size),
            workspace2=hidden_states.new_zeros(ws2_size),
            **apply_kwargs,
        )
        assert torch.isfinite(output).all(), "NVFP4 MoE produced non-finite outputs"
        return output

    fused_experts = make_fused_experts()
    if variant is None:
        ref_experts = Nvfp4QuantizationEmulationTritonExpertsReference(
            moe_config=moe_config,
            quant_config=_make_quant_config(),
        )
        # Fused and unfused GEMMs can lower to different MMA tilings on
        # H100, MI325, and MI300; require exact equality on gfx950.
        torch.testing.assert_close(
            run(fused_experts),
            run(ref_experts),
            atol=0.0 if on_gfx950() else 0.02,
            rtol=0,
        )
        return

    _, compact_scale_load, hw_decode = variant
    base_config = dict(
        BLOCK_SIZE_M=16, BLOCK_SIZE_N=32, BLOCK_SIZE_K=64, GROUP_SIZE_M=1
    )
    ref_experts = make_fused_experts()
    ref_experts.use_gfx950_fp4_cvt = False
    with override_config(base_config):
        expected = run(ref_experts)

    # Use different flags for FC1 and FC2 to check that each stage sees its
    # own config. Both mask a K tail, including the compact scale load.
    fc1 = {**base_config, "COMPACT_SCALE_LOAD": compact_scale_load}
    fc2 = {**base_config, "COMPACT_SCALE_LOAD": not compact_scale_load}
    if hw_decode:
        assert (
            fused_experts.use_gfx950_fp4_cvt
        )  # Also true for static activation scales.
        config_path = tmp_path / get_config_file_name(
            num_experts, intermediate_size, "nvfp4_emulation"
        )
        config_path.write_text(json.dumps({num_tokens: {"fc1": fc1, "fc2": fc2}}))
        # The config cache is keyed by shape, not by the override directory.
        with monkeypatch.context() as mp:
            mp.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tmp_path))
            get_moe_configs.cache_clear()
            try:
                cfg1, cfg2 = fused_experts._get_gemm_configs(
                    w1, w2, hidden_states.dtype, num_tokens, top_k
                )
                assert cfg1 == {**fc1, "USE_GFX950_FP4_CVT": True}
                assert cfg2 == {**fc2, "USE_GFX950_FP4_CVT": True}
                actual = run(fused_experts)
            finally:
                get_moe_configs.cache_clear()
    else:
        monkeypatch.setattr(fused_experts, "_get_gemm_configs", lambda *_: (fc1, fc2))
        actual = run(fused_experts)

    # Same packed weights, activation mode, and tiles; changing only decode
    # and scale loading must preserve every output bit, including signed zero.
    torch.testing.assert_close(
        actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
    )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Requires Triton")
@pytest.mark.parametrize("m", [0, 1, 3])
def test_nvfp4_per_token_quant_dequant(m: int) -> None:
    x = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
    if m == 3:
        x[1] *= 16
        x[2].zero_()
    reference = []
    for row in x.split(1):
        if row.numel() and (amax := row.abs().max().float()).item() > 0:
            scale = (448 * FLOAT4_E2M1_MAX) / amax
            reference.append(ref_nvfp4_quant_dequant(row, scale, block_size=16))
        else:
            reference.append(row)
    torch.testing.assert_close(
        nvfp4_per_token_quant_dequant(x),
        torch.cat(reference) if reference else x,
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm NVFP4 emulation")
@pytest.mark.parametrize("moe_backend", ["auto", "emulation", "cutlass"])
def test_modelopt_per_token_nvfp4_backend(moe_backend: str) -> None:
    """The oracle accepts emulation and rejects an incompatible explicit backend."""
    moe = FusedMoEConfig(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=256,
        intermediate_size=256,
        num_local_experts=4,
        num_logical_experts=4,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.TopK,
        moe_backend=moe_backend,
    )
    config = ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)
    config.moe_activation_override = kNvfp4DynamicToken
    with set_current_vllm_config(VllmConfig()):
        if moe_backend == "cutlass":
            with pytest.raises(ValueError, match="does not support per-token NVFP4"):
                ModelOptNvFp4FusedMoE(config, moe)
        else:
            method = ModelOptNvFp4FusedMoE(config, moe)
            assert method.nvfp4_backend == NvFp4MoeBackend.EMULATION
            assert method.per_token_activation


def _dense_nvfp4_reference(
    layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """Decode E2M1 nibbles and both scale levels without production helpers."""
    levels = kE2M1ToFloat.cpu()
    weight = break_fp4_bytes(layer.weight.cpu(), torch.float32)
    weight *= (
        layer.weight_scale.cpu().float() * layer.weight_global_scale.cpu()
    ).repeat_interleave(16, dim=-1)
    blocks = x.cpu().float().reshape(x.shape[0], -1, 16)
    global_scale = layer.input_global_scale_inv.cpu()
    scales = (
        (blocks.abs().amax(-1, keepdim=True) * (1.0 / FLOAT4_E2M1_MAX) * global_scale)
        .clamp(max=FLOAT8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .float()
    )
    inverse = torch.where(scales == 0, 0, global_scale / scales)
    scaled = (blocks * inverse).abs().clamp(max=FLOAT4_E2M1_MAX)
    distances = (scaled.unsqueeze(-1) - levels).abs()
    # E2M1 ties round to the even significand (even encoding).
    nearest_mask = distances == distances.amin(-1, keepdim=True)
    even_mask = nearest_mask & (torch.arange(8, device="cpu") % 2 == 0)
    candidates = torch.where(even_mask.any(-1, keepdim=True), even_mask, nearest_mask)
    nearest = candidates.to(torch.int8).argmax(-1)
    activation = levels[nearest] * blocks.sign() * (scales / global_scale)
    expected = activation.reshape_as(x).to(x.dtype) @ weight.to(x.dtype).T
    if bias is not None:
        expected += bias.cpu()
    return expected


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm NVFP4 fallback")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m,n,k", [(1, 32, 64), (17, 128, 256)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_nvfp4_dense_emulation(
    dtype: torch.dtype, m: int, n: int, k: int, with_bias: bool
) -> None:
    """W4A4 fallback preserves packed scales, bias and outputs across replay."""
    set_random_seed(47)
    layer = torch.nn.Module()
    # Every signed E2M1 code appears, including both zero encodings.
    codes = (torch.randperm(n * k, device="cuda") % 16).reshape(n, k)
    layer.weight = (codes[:, ::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    layer.weight_scale = (
        torch.arange(n * k // 16, device="cuda").reshape(n, k // 16) % 7 / 8
    ).to(torch.float8_e4m3fn)
    layer.weight_global_scale = torch.tensor(0.25, device="cuda")
    layer.input_global_scale_inv = torch.tensor(3.0, device="cuda")
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    x[:, :16] = 0
    bias = torch.randn(n, device="cuda", dtype=dtype) if with_bias else None
    with set_current_vllm_config(
        VllmConfig(kernel_config=KernelConfig(linear_backend="emulation"))
    ):
        kernel = init_nvfp4_linear_kernel()
    assert isinstance(kernel, EmulationNvFp4LinearKernel)
    kernel.process_weights_after_loading(layer)
    original_weight = layer.weight.clone()
    original_scale = layer.weight_scale.view(torch.uint8).clone()
    actual = kernel.apply_weights(layer, x, bias)
    torch.testing.assert_close(
        actual.cpu(), _dense_nvfp4_reference(layer, x, bias), atol=0.03, rtol=0.01
    )
    assert actual.abs().max() > 0.1
    saved = actual.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel.apply_weights(layer, x, bias)
    for sign in (-1, 1):
        x.mul_(sign * 0.75)
        graph.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(
            captured.cpu(), _dense_nvfp4_reference(layer, x, bias), atol=0.03, rtol=0.01
        )
        torch.testing.assert_close(actual, saved, atol=0, rtol=0)
    assert torch.equal(layer.weight, original_weight)
    assert torch.equal(layer.weight_scale.view(torch.uint8), original_scale)


@pytest.mark.cpu_test
def test_nvfp4_flydsl_cdna_keeps_emulation(monkeypatch):
    config = VllmConfig(kernel_config=KernelConfig(linear_backend="flydsl"))
    with set_current_vllm_config(config):
        monkeypatch.setattr(current_platform, "_enum", PlatformEnum.ROCM)
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda index: SimpleNamespace(gcnArchName="gfx942:xnack-"),
        )
        assert isinstance(init_nvfp4_linear_kernel(), EmulationNvFp4LinearKernel)


@pytest.mark.cpu_test
@pytest.mark.parametrize("use_a16", [False, True])
def test_nvfp4_flydsl_preprocessed_weights(monkeypatch, use_a16):
    # IPC attaches packed tensors without running the kernel's repack step.
    cls = Rdna4FlydslNvFp4LinearKernel
    monkeypatch.setattr(cls, "is_supported", staticmethod(lambda: (True, None)))

    kernel = cls(NvFp4LinearLayerConfig(use_a16=use_a16))
    layer = torch.nn.Module()
    layer.input_size_per_partition = 80
    layer.output_size_per_partition = 67
    with torch.device("meta"):
        layer.weight = torch.empty(2, 2, 64, 32, dtype=torch.uint8)
        layer.weight_scale = torch.empty(2, 2, 64, 4, dtype=torch.uint8)
        layer.weight_global_scale = torch.ones(())
        if not use_a16:
            layer.input_global_scale_inv = torch.ones(())
        x = torch.empty(2, 3, 80, dtype=torch.bfloat16)
        assert kernel.apply_weights(layer, x).shape == (2, 3, 67)


@pytest.mark.skipif(
    not Rdna4FlydslNvFp4LinearKernel.is_supported()[0],
    reason="Requires RDNA 4 and FlyDSL >= 0.4.1",
)
@pytest.mark.parametrize(
    "m,n,k,use_a16,dtype",
    [
        (1, 32, 64, False, torch.bfloat16),
        (19, 71, 48, True, torch.bfloat16),
        (17, 71, 272, True, torch.float16),
        (64, 128, 256, False, torch.float16),
        (129, 71, 272, True, torch.bfloat16),
        (1, 96, 5120, True, torch.bfloat16),
        (1, 5120, 2048, True, torch.bfloat16),
        (4, 1040, 2048, True, torch.bfloat16),
        (16, 5120, 2048, False, torch.bfloat16),
        (2, 576, 7168, False, torch.bfloat16),
        (2, 1040, 7168, True, torch.bfloat16),
        (2, 4096, 14336, True, torch.bfloat16),
        (2, 8192, 3840, True, torch.bfloat16),
        (3, 6144, 4096, True, torch.bfloat16),
        (3, 5120, 2048, True, torch.bfloat16),
        (5, 5120, 2048, True, torch.bfloat16),
        (12, 7168, 5120, True, torch.bfloat16),
        (13, 5120, 2048, True, torch.bfloat16),
        (4, 1040, 3072, True, torch.bfloat16),
        (7, 8192, 3840, True, torch.bfloat16),
        (8, 7168, 5120, False, torch.bfloat16),
        (8, 5120, 6144, True, torch.bfloat16),
        (9, 5120, 6144, True, torch.bfloat16),
        (9, 6144, 4096, True, torch.bfloat16),
        (13, 1056, 3072, True, torch.bfloat16),
        (16, 8192, 3840, True, torch.bfloat16),
        (128, 96, 32768, True, torch.bfloat16),
        (513, 576, 7168, True, torch.bfloat16),
        (1, 1024, 4096, True, torch.bfloat16),
        (1, 96, 3840, True, torch.bfloat16),
        (2, 8192, 3840, True, torch.bfloat16),
        (4, 576, 7168, True, torch.bfloat16),
        (8, 576, 7168, True, torch.bfloat16),
        (5, 272, 5120, True, torch.bfloat16),
        (7, 496, 6144, True, torch.bfloat16),
        (3, 576, 2304, True, torch.bfloat16),
        (253, 96, 8192, True, torch.bfloat16),
        (3, 96, 5120, True, torch.bfloat16),
        (9, 96, 5120, True, torch.bfloat16),
        (11, 96, 5120, True, torch.bfloat16),
        (16, 96, 5120, True, torch.bfloat16),
        (17, 96, 3840, True, torch.bfloat16),
        (17, 96, 8192, True, torch.bfloat16),
        (17, 96, 32768, True, torch.bfloat16),
        (7, 160, 2304, True, torch.float16),
        (9, 576, 7168, True, torch.bfloat16),
        (17, 576, 7168, True, torch.bfloat16),
        (33, 96, 5120, True, torch.bfloat16),
        (41, 96, 5120, True, torch.bfloat16),
        (3, 576, 7168, True, torch.bfloat16),
        (161, 96, 5120, True, torch.bfloat16),
        (128, 96, 5120, True, torch.bfloat16),
        (3073, 96, 5120, True, torch.bfloat16),
        (456, 96, 5120, True, torch.bfloat16),
        (2688, 96, 5120, True, torch.bfloat16),
        (512, 96, 5120, True, torch.bfloat16),
        (64, 576, 7168, True, torch.bfloat16),
        (128, 576, 7168, True, torch.bfloat16),
        (256, 576, 7168, True, torch.bfloat16),
        (512, 576, 7168, True, torch.bfloat16),
        (961, 576, 7168, True, torch.bfloat16),
        (1281, 576, 7168, True, torch.bfloat16),
        (1792, 576, 7168, True, torch.bfloat16),
        (1793, 576, 7168, True, torch.bfloat16),
        (2048, 576, 7168, True, torch.bfloat16),
        (3840, 576, 7168, True, torch.bfloat16),
        (8193, 576, 7168, True, torch.bfloat16),
        (12289, 576, 7168, True, torch.bfloat16),
        (3, 1040, 8192, True, torch.bfloat16),
        (2, 2048, 8192, True, torch.bfloat16),
        (8, 2048, 8192, False, torch.bfloat16),
        (9, 2048, 8192, True, torch.bfloat16),
        (31, 2048, 8192, True, torch.bfloat16),
        (19, 3072, 32768, True, torch.bfloat16),
        (32, 6144, 4096, True, torch.bfloat16),
        (7, 6144, 4352, True, torch.bfloat16),
        (64, 2048, 2048, False, torch.bfloat16),
        (33, 5120, 2048, True, torch.bfloat16),
        (48, 2048, 8192, True, torch.bfloat16),
        (47, 6144, 4096, True, torch.bfloat16),
        (48, 16384, 5120, True, torch.bfloat16),
        (49, 9216, 3840, True, torch.bfloat16),
        (33, 7168, 5120, True, torch.bfloat16),
        (64, 6208, 2048, True, torch.bfloat16),
        (63, 5120, 3840, True, torch.bfloat16),
        (48, 7168, 5120, True, torch.float16),
        (63, 3072, 5120, True, torch.bfloat16),
        (61, 2016, 2304, True, torch.bfloat16),
        (33, 3072, 6144, True, torch.bfloat16),
        (48, 5120, 17408, True, torch.bfloat16),
        (65, 2048, 8192, True, torch.bfloat16),
        (80, 3072, 4096, True, torch.bfloat16),
        (95, 8192, 3840, True, torch.bfloat16),
        (96, 5120, 17408, True, torch.bfloat16),
        (97, 2048, 8192, True, torch.bfloat16),
        (64, 5120, 6144, True, torch.bfloat16),
        (33, 5120, 8192, True, torch.bfloat16),
        (64, 5120, 2048, True, torch.float16),
        (64, 2048, 8192, True, torch.float16),
        (64, 6144, 4096, True, torch.bfloat16),
        (63, 16384, 3072, True, torch.bfloat16),
        (64, 16384, 5120, True, torch.bfloat16),
        (63, 8192, 3840, True, torch.bfloat16),
        (33, 28672, 4096, True, torch.bfloat16),
        (127, 4096, 5120, True, torch.bfloat16),
        (128, 6144, 4096, True, torch.bfloat16),
        (97, 5120, 2048, True, torch.bfloat16),
        (128, 16384, 5120, True, torch.bfloat16),
        (1024, 8192, 3840, True, torch.bfloat16),
        (129, 5120, 2048, True, torch.bfloat16),
        (129, 1024, 2048, True, torch.bfloat16),
        (64, 6656, 19968, False, torch.bfloat16),
        (128, 4608, 6656, True, torch.bfloat16),
        (129, 6144, 4096, True, torch.bfloat16),
        (145, 4096, 6656, True, torch.bfloat16),
        (166, 6656, 19968, False, torch.bfloat16),
        (166, 6656, 33280, True, torch.bfloat16),
        (177, 16384, 5120, False, torch.bfloat16),
        (1024, 1088, 2048, True, torch.bfloat16),
    ],
)
def test_rdna4_nvfp4_flydsl(
    m: int, n: int, k: int, use_a16: bool, dtype: torch.dtype
) -> None:
    """Check fused dot and WMMA on uneven panels and replay with new row scales."""
    set_random_seed(47)
    key = "nvfp4_w4a16" if use_a16 else "nvfp4_w4a4"
    config = KernelConfig(linear_backend_per_quant={key: "flydsl"})
    with set_current_vllm_config(VllmConfig(kernel_config=config)):
        kernel = init_nvfp4_linear_kernel(use_a16=use_a16, act_dtype=dtype)
    assert isinstance(kernel, Rdna4FlydslNvFp4LinearKernel)

    layer = torch.nn.Module()
    layer.input_size_per_partition = k
    layer.output_size_per_partition = n
    layer.weight = torch.nn.Parameter(
        torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8),
        requires_grad=False,
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.rand(n, k // 16, device="cuda").to(torch.float8_e4m3fn),
        requires_grad=False,
    )
    layer.weight_global_scale = torch.tensor(0.125, device="cuda")
    if not use_a16:
        layer.input_global_scale_inv = torch.tensor(3.0, device="cuda")
    weight = break_fp4_bytes(layer.weight, torch.float32)
    group_scales = layer.weight_scale.float()
    kernel.process_weights_after_loading(layer)
    x = torch.randn(1, m, k, device="cuda", dtype=dtype)
    bias = torch.randn(n, device="cuda", dtype=dtype)

    def reference():
        tokens = x.view(m, k)
        if not use_a16:
            tokens = ref_nvfp4_quant_dequant(tokens, layer.input_global_scale_inv, 16)
        a, scales = ops.scaled_fp8_quant(tokens, use_per_token_if_dynamic=True)
        # Apply each K16 scale to its dot product in FP32 before output rounding.
        y = torch.zeros(m, n, device=x.device, dtype=torch.float32)
        for group, (a16, w16) in enumerate(
            zip(a.float().split(16, 1), weight.split(16, 1))
        ):
            y.addcmul_(a16 @ w16.T, group_scales[:, group])
        y = y * layer.weight_global_scale * scales
        return y.to(dtype).unsqueeze(0)

    actual = kernel.apply_weights(layer, x)
    torch.testing.assert_close(actual, reference())
    assert kernel.apply_weights(layer, x[:, :0]).shape == (1, 0, n)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel.apply_weights(layer, x, bias)
    x.normal_()
    if m > 1:
        x[:, 0].zero_()
        x[:, -1].mul_(4)
    if m >= 3 and use_a16 and dtype == torch.bfloat16:
        # A rounded reciprocal alone maps the 400 midpoint to 416 instead of 384.
        x[:, 1].fill_(1.3671875)
        x[:, 1, 0] = 1.53125
    graph.replay()
    eager = kernel.apply_weights(layer, x)
    torch.testing.assert_close(eager, reference())
    torch.testing.assert_close(captured, eager + bias, atol=0, rtol=0)


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("invert_global_scales", [True, False])
@pytest.mark.parametrize("experts_per_chunk", [1, 2, 3, 8])
def test_dequantize_nvfp4_moe_weights_chunked_matches_full(
    experts_per_chunk: int, invert_global_scales: bool, monkeypatch
) -> None:
    """Chunked dequantization must equal the single-chunk dequantization exactly.

    5 experts cover one expert per chunk, a smaller last chunk (2, 3) and a
    chunk larger than the number of experts (8).
    """
    set_random_seed(0)
    device = torch.device(current_platform.device_type)
    num_experts, hidden, inter, group = 5, 64, 32, 16

    def packed(rows: int, cols: int) -> torch.Tensor:
        return torch.randint(
            0, 256, (num_experts, rows, cols // 2), dtype=torch.uint8, device=device
        )

    def block_scale(rows: int, cols: int) -> torch.Tensor:
        scale = torch.rand(num_experts, rows, cols // group, device=device) * 4 + 0.5
        return scale.to(torch.float8_e4m3fn)

    w13_packed, w13_scale = packed(2 * inter, hidden), block_scale(2 * inter, hidden)
    w2_packed, w2_scale = packed(hidden, inter), block_scale(hidden, inter)
    w13_global = torch.rand(num_experts, 2, device=device) + 0.5
    w2_global = torch.rand(num_experts, device=device) + 0.5

    args = (w13_packed, w13_scale, w13_global, w2_packed, w2_scale, w2_global)
    dtype = torch.float32
    # The default chunk budget holds all experts at once.
    ((_, expected_w13, expected_w2),) = (
        nvfp4_emulation_utils.dequantize_nvfp4_moe_weights(
            *args, dtype, invert_global_scales=invert_global_scales
        )
    )

    expert_bytes = dtype.itemsize * 2 * (w13_packed[0].numel() + w2_packed[0].numel())
    monkeypatch.setattr(
        nvfp4_emulation_utils,
        "_DEQUANT_CHUNK_BYTES",
        experts_per_chunk * expert_bytes,
    )
    chunks = list(
        nvfp4_emulation_utils.dequantize_nvfp4_moe_weights(
            *args, dtype, invert_global_scales=invert_global_scales
        )
    )

    expected_starts = list(range(0, num_experts, experts_per_chunk))
    assert [c[0].start for c in chunks] == expected_starts
    assert chunks[-1][0].stop == num_experts
    assert torch.equal(torch.cat([c[1] for c in chunks]), expected_w13)
    assert torch.equal(torch.cat([c[2] for c in chunks]), expected_w2)
