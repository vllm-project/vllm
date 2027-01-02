# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import math
from dataclasses import replace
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
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.kernel import KernelConfig
from vllm.model_executor.kernels.linear import init_nvfp4_linear_kernel
from vllm.model_executor.kernels.linear.nvfp4.emulation import (
    EmulationNvFp4LinearKernel,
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
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    make_nvfp4_moe_quant_config,
    select_nvfp4_moe_backend,
)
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
from vllm.platforms import current_platform
from vllm.transformers_utils.repo_utils import hf_api
from vllm.triton_utils import triton
from vllm.utils.torch_utils import set_random_seed

if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx950, on_gfx1201
else:

    def on_gfx1201() -> bool:
        return False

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


def _rdna4_config(
    geometry: tuple[int, int, int, int], activation: MoEActivation
) -> FusedMoEConfig:
    h, i, e, top_k = geometry
    return FusedMoEConfig(
        num_experts=e,
        experts_per_token=top_k,
        hidden_dim=h,
        intermediate_size=i,
        num_local_experts=e,
        num_logical_experts=e,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=activation,
        activation_situ_beta=7.0 if activation == MoEActivation.SITU else None,
        activation_situ_linear_beta=7.0 if activation == MoEActivation.SITU else None,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.TopK,
        moe_backend="flydsl",
    )


def test_rdna4_nvfp4_routing_specializations() -> None:
    """Share scans only when the loop bounds and packed counter widths agree."""
    from vllm.model_executor.layers.fused_moe.experts.nvfp4.rdna4.config import (
        ExpertRoutingConfig,
    )

    retained = ExpertRoutingConfig(512, True, 264)
    assert retained.scan_config(64, 128, 64, 16) == retained.scan_config(
        256, 128, 64, 16
    )
    assert retained.scan_config(1024, 128, 64, 16) == (2, 0, 0)
    packed = ExpertRoutingConfig(512, True, 488)
    assert packed.scan_config(64, 128, 48, 48) == (1, 7, 7)
    assert packed.scan_config(128, 128, 48, 48) == (1, 8, 8)
    # The packed sum would exceed 31 bits. A large scan also rereads IDs.
    assert packed.scan_config(32768, 128, 48, 32) == (0, 0, 0)


def test_rdna4_nvfp4_projection_layouts() -> None:
    """Every tuned projection must cover K and use a compatible output layout."""
    from vllm.model_executor.layers.fused_moe.experts.nvfp4.rdna4.config import (
        Grouped,
        GroupedSplitKConfig,
    )
    from vllm.model_executor.layers.fused_moe.experts.nvfp4.rdna4.schedules import (
        SCHEDULES,
    )

    for (h, i, _, _), plans in SCHEDULES.items():
        for plan in plans:
            if not isinstance(plan, Grouped):
                continue
            for layout, k in ((plan.gate, h), (plan.down, i)):
                if isinstance(layout, GroupedSplitKConfig):
                    assert k % (64 * layout.split * layout.unroll) == 0
                    continue
                assert layout.bk in (64, 128, 256)
                if k % layout.bk:
                    assert k % (16 * layout.tail_scale_width) == 0
                if layout.cache_scales:
                    assert layout.bk * layout.unroll == 256
                    assert k % 256 == 0
                if layout.bank:
                    assert not layout.stagger
                if layout.slab_width:
                    assert k % layout.slab_width == 0
                    assert not layout.skip_padding
                if layout.transpose_store:
                    assert layout is plan.down and layout.masked
                    assert layout.fetch and not layout.gather
                    assert not (layout.sorted_rows or layout.stripe or layout.fold)


def test_rdna4_nvfp4_fused_workspace() -> None:
    """Only fused stages need completion counters in the captured workspace."""
    from vllm.model_executor.layers.fused_moe.experts.nvfp4.rdna4.config import (
        Grouped,
        GroupedWmmaConfig,
    )
    from vllm.model_executor.layers.fused_moe.experts.nvfp4.rdna4.schedules import (
        SCHEDULES,
    )
    from vllm.model_executor.layers.fused_moe.experts.nvfp4.rdna4.workspace import (
        views,
        workspace_size,
    )

    for geometry, plans in SCHEDULES.items():
        for power, plan in enumerate(plans):
            if not isinstance(plan, Grouped):
                continue
            tokens = 1 << power
            size = workspace_size(tokens, geometry)
            scratch = torch.empty(size, dtype=torch.bfloat16, device="meta")
            buffers = views(scratch, tokens, geometry)
            assert ("gate_done" in buffers) == (plan.encode is None)
            assert ("down_done" in buffers) == (plan.reduce is None)
            if plan.encode is None:
                assert isinstance(plan.gate, GroupedWmmaConfig)
            if plan.down.stripe:
                assert plan.reduce is None
                assert plan.down.stripe in (plan.down.bn, 2 * plan.down.bn)


def test_rdna4_nvfp4_schedule_boundaries() -> None:
    """Sharding preserves the nearest measured plan on both sides of each midpoint."""
    from vllm.model_executor.layers.fused_moe.experts.nvfp4.rdna4.common import (
        EP_SIZES,
        MAX_TOKENS,
    )
    from vllm.model_executor.layers.fused_moe.experts.nvfp4.rdna4.schedules import (
        SCHEDULES,
    )
    from vllm.model_executor.layers.fused_moe.experts.nvfp4.rdna4.selector import select

    for (h, i, e, k), plans in SCHEDULES.items():
        for shards in (1, *EP_SIZES):
            geometry = (h, i, e // shards, k)
            assert select(MAX_TOKENS, geometry) == plans[-1]
            for power in range(MAX_TOKENS.bit_length() - 1):
                last = int((1 << power) * math.sqrt(2))
                assert select(last, geometry) == plans[power]
                assert select(last + 1, geometry) == plans[power + 1]


@pytest.mark.skipif(not on_gfx1201(), reason="RDNA 4 NVFP4 experts")
def test_rdna4_nvfp4_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only an explicit request can change the activation precision on gfx1201."""
    moe = _rdna4_config((2048, 768, 128, 8), MoEActivation.SILU)
    with set_current_vllm_config(VllmConfig()):
        modelopt = ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)
        method = ModelOptNvFp4FusedMoE(modelopt, replace(moe, moe_backend="auto"))
        assert method.nvfp4_backend == NvFp4MoeBackend.EMULATION
        assert (
            ModelOptNvFp4FusedMoE(modelopt, moe).nvfp4_backend == NvFp4MoeBackend.FLYDSL
        )
        parallel = replace(moe.moe_parallel_config, use_ep=True, ep_size=2)
        sharded = replace(moe, num_local_experts=64, moe_parallel_config=parallel)
        with pytest.raises(ValueError, match="evenly partitioned"):
            ModelOptNvFp4FusedMoE(modelopt, replace(sharded, num_local_experts=63))
        for invalid in (
            replace(parallel, enable_eplb=True),
            replace(parallel, dp_size=2, all2all_backend="deepep_high_throughput"),
            replace(parallel, sp_size=2),
            replace(parallel, all2all_backend="passthrough"),
            replace(parallel, pcp_size=2),
        ):
            with pytest.raises(ValueError, match="parallel config"):
                ModelOptNvFp4FusedMoE(
                    modelopt, replace(sharded, moe_parallel_config=invalid)
                )
        with pytest.raises(ValueError, match="no RDNA 4 NVFP4 schedule"):
            ModelOptNvFp4FusedMoE(modelopt, replace(moe, experts_per_token=4))
        with pytest.raises(ValueError, match="requires BF16"):
            ModelOptNvFp4FusedMoE(modelopt, replace(moe, in_dtype=torch.float16))
        with pytest.raises(ValueError, match="per-token NVFP4"):
            select_nvfp4_moe_backend(moe, kNvfp4Static, kNvfp4DynamicToken)
        monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
        with pytest.raises(ValueError, match="VLLM_STRICT_QUANT_SCHEME"):
            ModelOptNvFp4FusedMoE(modelopt, moe)


@pytest.mark.skipif(not on_gfx1201(), reason="RDNA 4 NVFP4 experts")
@pytest.mark.parametrize(("dp", "ep"), [(2, 2), (2, 4), (4, 4)])
def test_rdna4_nvfp4_dp_ep(dp: int, ep: int) -> None:
    """Data parallel dispatch retains full intermediate width on each expert rank."""
    moe = _rdna4_config((2048, 768, 128, 8), MoEActivation.SILU)
    parallel = replace(moe.moe_parallel_config, use_ep=True, ep_size=ep, dp_size=dp)
    moe = replace(moe, num_local_experts=128 // ep, moe_parallel_config=parallel)
    with set_current_vllm_config(VllmConfig()):
        backend, _ = select_nvfp4_moe_backend(moe, kNvfp4Static, kNvfp4Dynamic)
    assert backend == NvFp4MoeBackend.FLYDSL


@pytest.mark.skipif(not on_gfx1201(), reason="RDNA 4 NVFP4 experts")
@torch.inference_mode()
def test_rdna4_nvfp4_warmed_silu() -> None:
    """Exercise a warmed dot and grouped panel at a BF16 rounding boundary."""
    from vllm.model_executor.layers.fused_moe.experts.nvfp4.rdna4.launch import (
        moe_nvfp4,
        warmup,
    )
    from vllm.model_executor.layers.fused_moe.experts.nvfp4.rdna4.workspace import (
        workspace_size,
    )

    geometry = (2048, 768, 128, 8)
    h, i, e, top = geometry
    act = ("silu", 0.0, 0.0)
    # Nine tokens use the eight-token panel with a larger routing capacity.
    warmup.warmup(geometry, act, torch.accelerator.current_device_index(), 9)
    x = torch.zeros(9, h, dtype=torch.bfloat16, device="cuda")
    x[:, 0] = x[:, 16] = 1
    w1 = x.new_zeros((e, 2 * i, h // 2), dtype=torch.uint8)
    w2 = x.new_zeros((e, h, i // 2), dtype=torch.uint8)
    s1 = x.new_ones((e, 2 * i, h // 16), dtype=torch.float8_e4m3fn)
    s2 = x.new_ones((e, h, i // 16), dtype=torch.float8_e4m3fn)
    g = x.new_ones((e,), dtype=torch.float32)
    # E2M1 low nibbles +1, -1 with different K16 scales give 6 - 1/16.
    w1[0, 0, 0], w1[0, 0, 8] = 0x02, 0x0A
    s1[0, 0, 0], s1[0, 0, 1] = 6, 1 / 16
    w1[0, i, 0] = w2[0, 0, 0] = 0x02
    weights = x.new_ones((9, top), dtype=torch.float32)
    ids = x.new_full((9, top), -1, dtype=torch.int32)
    ids[:, 0] = 0
    scratch = x.new_empty(workspace_size(9, geometry))
    expected = torch.zeros_like(x)
    expected[:, 0] = 5.9375 / (1 + math.exp(-5.9375))
    for m in (1, 9):
        out = torch.empty_like(x[:m])
        moe_nvfp4(x[:m], w1, w2, s1, s2, g, g, weights[:m], ids[:m], out, scratch, act)
        torch.testing.assert_close(out, expected[:m], atol=0, rtol=0)


def _rdna4_reference(x, weights, ids, w1, w2, s1, s2, g1, g2, activation):
    """Dequantize active experts and round both GEMM inputs to FP8 per row."""

    def project(rows, packed, scales, alpha):
        peak = rows.float().abs().amax(dim=-1, keepdim=True)
        scale = torch.where(peak == 0, 1.0, peak / FLOAT8_E4M3_MAX)
        codes = (rows.float() / scale).to(torch.float8_e4m3fn)
        w = break_fp4_bytes(packed, torch.float32)
        w = w * scales.float().repeat_interleave(16, dim=-1)
        return (codes.float() @ w.T) * alpha * scale

    parts = x.new_zeros((*ids.shape, x.shape[1]))
    for expert in ids.unique().tolist():
        if not 0 <= expert < len(w1):
            continue
        rows, slots = torch.where(ids == expert)
        raw = project(x[rows], w1[expert], s1[expert], g1[expert])
        gate, up = raw.bfloat16().chunk(2, dim=-1)
        if activation == MoEActivation.SITU:
            g, u = gate.float(), up.float()
            mid = 7 * (g / 7).tanh() * g.sigmoid() * (7 * (u / 7).tanh())
        elif activation == MoEActivation.GELU_TANH:
            mid = (
                torch.nn.functional.gelu(gate.float(), approximate="tanh").bfloat16()
                * up
            )
        else:
            mid = torch.nn.functional.silu(gate.float()).bfloat16() * up
        out = project(mid.bfloat16(), w2[expert], s2[expert], g2[expert])
        parts[rows, slots] = (out * weights[rows, slots, None]).bfloat16()
    return parts.float().sum(dim=1).bfloat16()


@pytest.mark.skipif(not on_gfx1201(), reason="RDNA 4 NVFP4 experts")
@pytest.mark.parametrize(
    ("geometry", "m", "activation"),
    [
        ((2048, 512, 256, 8), 1, MoEActivation.SILU),  # direct
        ((2048, 512, 256, 8), 129, MoEActivation.SILU),  # multi-row encoding
        ((2048, 768, 128, 8), 13, MoEActivation.SILU),  # grouped
        ((2560, 640, 512, 10), 101, MoEActivation.SILU),  # split K, windowed down
        ((2816, 704, 128, 8), 193, MoEActivation.GELU_TANH),
        ((2304, 1152, 128, 8), 769, MoEActivation.SITU),  # fused requantization
        ((2048, 768, 128, 8), 8193, MoEActivation.SILU),  # second chunk
    ],
)
@pytest.mark.parametrize("ep_size", [1, 2, 4])
@torch.inference_mode()
def test_rdna4_nvfp4_moe_replay(
    geometry: tuple[int, int, int, int], m: int, activation: MoEActivation, ep_size: int
) -> None:
    """Replay with changed, repeated and invalid slots over poisoned scratch."""
    set_random_seed(123)
    h, i, e, top_k = geometry
    moe = _rdna4_config(geometry, activation)

    local_e = e // ep_size
    offset = e - local_e
    expert_map = None
    if ep_size > 1:
        moe = replace(
            moe,
            num_local_experts=local_e,
            moe_parallel_config=replace(
                moe.moe_parallel_config,
                ep_size=ep_size,
                ep_rank=ep_size - 1,
                use_ep=True,
            ),
        )
        expert_map = torch.full((e,), -1, device="cuda", dtype=torch.int32)
        expert_map[offset:] = torch.arange(local_e, device="cuda", dtype=torch.int32)

    def bank(n, k):
        w = torch.randint(256, (local_e, n, k // 2), device="cuda", dtype=torch.uint8)
        s = torch.rand(local_e, n, k // 16, device="cuda").to(torch.float8_e4m3fn)
        g = (0.25 + 0.125 * torch.rand(local_e, device="cuda")) / math.sqrt(k)
        return w, s, g

    w1, s1, g1 = bank(2 * i, h)
    w2, s2, g2 = bank(h, i)
    x = torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
    if m > 1:
        x[0].zero_()
    weights = torch.rand(m, top_k, device="cuda").softmax(-1)
    ids = torch.randint(8, (m, top_k), dtype=torch.int32, device="cuda")
    with set_current_vllm_config(VllmConfig()):
        backend, cls = select_nvfp4_moe_backend(moe, kNvfp4Static, kNvfp4Dynamic)
        one = torch.ones((), device="cuda")
        quant = make_nvfp4_moe_quant_config(backend, s1, s2, g1, g2, one, one)
        experts = cls(moe, quant)
    assert isinstance(experts, mk.FusedMoEExpertsModular)
    sizes = experts.workspace_shapes(m, 2 * i, h, top_k, e, local_e, None, activation)
    ws13, ws2, out = (x.new_empty(shape) for shape in sizes)

    def run():
        experts.apply(
            out,
            x,
            w1,
            w2,
            weights,
            ids,
            activation,
            e,
            expert_map=expert_map,
            a1q_scale=None,
            a2_scale=None,
            workspace13=ws13,
            workspace2=ws2,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()

    def replay():
        ws2.view(torch.uint8).fill_(255)
        out.fill_(torch.nan)
        graph.replay()

    ids.fill_(-1)
    replay()
    assert torch.count_nonzero(out) == 0
    if ep_size > 1:
        ids.fill_(offset - 1)
        replay()
        assert torch.count_nonzero(out) == 0
    ids.random_(e - 8, e)
    ids[:, 0] = ids[:, 1]
    ids[::2, 2] = e
    if ep_size > 1:
        ids[:, 3] = 0
    original = ids.clone()
    weights[:, 0].neg_()
    replay()
    assert torch.equal(ids, original)
    reference_ids = ids - offset
    ref = _rdna4_reference(
        x, weights, reference_ids, w1, w2, s1, s2, g1, g2, activation
    )
    torch.testing.assert_close(out.float(), ref.float(), atol=0.008, rtol=0.018)
    assert (out.float() - ref).norm() < 0.002 * ref.float().norm()
    first = out.clone()
    replay()
    torch.testing.assert_close(out, first, atol=0, rtol=0)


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
