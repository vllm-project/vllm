# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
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
from vllm.model_executor.kernels.linear.nvfp4.rdna3_flydsl import (
    Rdna3FlydslNvFp4LinearKernel,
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
from vllm.platforms import current_platform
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


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm NVFP4 dispatch")
@pytest.mark.parametrize(
    ("arch", "supported"),
    [
        ("gfx1100", True),
        ("gfx1101:sramecc-:xnack-", True),
        ("gfx1102", True),
        ("gfx1103", True),
        ("gfx1150", True),
        ("gfx1151", True),
        ("gfx1152:xnack-", True),
        ("gfx1153", True),
        ("gfx1170", False),
        ("gfx1200", False),
        ("gfx942", False),
    ],
)
def test_rdna_nvfp4_device_support(monkeypatch, arch, supported):
    from unittest.mock import Mock

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    properties = Mock(gcnArchName=arch)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)
    assert Rdna3FlydslNvFp4LinearKernel.is_supported_device() is supported


@pytest.mark.parametrize(("n", "splits"), [(2048, (2, 6, 9)), (2304, (2, 4, 8))])
def test_rdna3_nvfp4_split_k_tracks_grid_size(n, splits):
    from vllm.model_executor.kernels.linear.nvfp4.rdna3.config import (
        NvFp4WmmaConfig,
        select_schedule,
    )

    for num_cu, split_k in zip((16, 32, 48), splits, strict=True):
        schedule = select_schedule(
            17, n, 8192, num_cu, is_rdna35=False, aligned=True, bf16=True
        )
        assert isinstance(schedule.config, NvFp4WmmaConfig)
        assert schedule.config.split_k == split_k


def test_rdna35_nvfp4_dot_crossover_tracks_grid_size():
    from vllm.model_executor.kernels.linear.nvfp4.rdna3.config import (
        NvFp4DotConfig,
        NvFp4WmmaConfig,
        select_schedule,
    )

    for cu in (4, 8, 12, 16, 20):
        for m in (24, 25):
            config = select_schedule(
                m, 4 * cu, 5120, cu, is_rdna35=True, aligned=True, bf16=True
            ).config
            if m == 24:
                assert isinstance(config, NvFp4DotConfig)
            else:
                assert isinstance(config, NvFp4WmmaConfig)
                assert config.workgroup_split_k == 8


def test_rdna3_nvfp4_weight_load_width():
    from dataclasses import replace

    from vllm.model_executor.kernels.linear.nvfp4.rdna3.config import NvFp4WmmaConfig

    tile = NvFp4WmmaConfig(group_tile_n=32, stage_k=128)
    assert tile.weight_groups_per_load(64, 4096) == 2
    assert tile.weight_groups_per_load(63, 4096) == 1
    assert tile.weight_groups_per_load(64, 4080) == 1
    assert replace(tile, right_in_registers=True).weight_groups_per_load(64, 4096) == 1
    assert replace(tile, wave_groups_n=2).weight_groups_per_load(96, 4096) == 1
    assert replace(tile, workgroup_split_k=2).weight_groups_per_load(64, 4352) == 1
    assert replace(tile, split_k=2).weight_groups_per_load(64, 4096) == 1
    # 128 pairs cannot be distributed evenly across three or five waves.
    for waves in (3, 5):
        uneven = replace(tile, waves_per_group_m=waves, waves_per_group_n=1)
        assert uneven.weight_groups_per_load(64, 4096) == 1


def test_rdna35_nvfp4_prefill_schedules():
    from vllm.model_executor.kernels.linear.nvfp4.rdna3.config import (
        NvFp4WmmaConfig,
        select_schedule,
    )

    def select(m, n, k, *, aligned=True, bf16=True, rdna35=True):
        return select_schedule(
            m, n, k, 20, is_rdna35=rdna35, aligned=aligned, bf16=bf16
        ).config

    register_tile = NvFp4WmmaConfig(
        group_tile_m=128, waves_per_group_m=4, waves_per_group_n=1
    )
    for shape in [(207, 6656, 19968), (256, 6144, 6656), (512, 16384, 5120)]:
        assert select(*shape) == register_tile

    # Preserve the old schedules for evenly filled grids, deep K aligned to
    # 1024, and other activation formats and architectures.
    assert select(256, 5120, 6656).group_tile_m == 256
    assert select(256, 5120, 17408).group_tile_m == 256
    assert select(64, 34816, 5120).group_tile_n == 32
    assert select(288, 4608, 6656).group_tile_m == 64
    assert select(320, 16384, 5120).group_tile_m == 64
    assert select(768, 6656, 19968).stage_k == 32
    assert select(768, 6656, 33280).group_tile_m == 256
    shape = (207, 6656, 19968)
    assert select(*shape, aligned=False) != register_tile
    assert select(*shape, bf16=False) != register_tile
    assert select(*shape, rdna35=False) != register_tile

    for m, rows, splits in [(208, 16, 8), (209, 16, 4), (288, 32, 4)]:
        config = select(m, 96, 5120)
        assert isinstance(config, NvFp4WmmaConfig)
        assert (config.group_tile_m, config.workgroup_split_k) == (rows, splits)
        assert config.split_k == 1 and config.palette_in_lds


def test_rdna3_nvfp4_partial_prefill():
    from vllm.model_executor.kernels.linear.nvfp4.rdna3.config import (
        NvFp4RowSplitConfig,
        NvFp4WmmaConfig,
        select_schedule,
    )

    def select(m, n, k, *, aligned=True, bf16=True):
        return select_schedule(
            m, n, k, 48, is_rdna35=False, aligned=aligned, bf16=bf16
        ).config

    for m, rows in [(192, 64), (193, 128), (207, 128), (320, 64), (321, 128)]:
        config = select(m, 6656, 19968)
        assert isinstance(config, NvFp4WmmaConfig)
        assert (config.group_tile_m, config.group_tile_n) == (rows, 32)
        assert config.waves_per_group_m == rows // 32
        assert config.palette_in_lds == (rows == 128)

    for m, rows, splits in [
        (207, 16, 16),
        (256, 32, 8),
        (257, 16, 8),
        (383, 16, 8),
        (385, 32, 8),
    ]:
        config = select(m, 96, 5120)
        assert isinstance(config, NvFp4WmmaConfig)
        assert (config.group_tile_m, config.workgroup_split_k) == (rows, splits)

    for m, n, k, bulk in [
        (207, 16384, 5120, 192),
        (257, 16384, 5120, 256),
        (288, 6656, 19968, 256),
        (400, 4608, 6656, 384),
    ]:
        config = select(m, n, k)
        assert isinstance(config, NvFp4RowSplitConfig)
        assert config.split_row == bulk
        assert config.bulk.group_tile_m == (64 if bulk == 192 else 128)
    assert isinstance(select(289, 6656, 19968), NvFp4WmmaConfig)
    shape = (207, 4608, 6656)
    assert select(*shape, aligned=False) != select(*shape)
    assert select(*shape, bf16=False) != select(*shape)


def test_rdna3_nvfp4_schedules():
    from vllm.model_executor.kernels.linear.nvfp4.rdna3.config import (
        NvFp4DotConfig,
        NvFp4RowSplitConfig,
        NvFp4WmmaConfig,
        Schedule,
        select_config,
        select_schedule,
    )

    def select(m, n, k, cu=48, is_rdna35=False, aligned=True, bf16=True):
        return select_schedule(
            m, n, k, cu, is_rdna35=is_rdna35, aligned=aligned, bf16=bf16
        )

    assert isinstance(select(1, 4096, 8192).config, NvFp4DotConfig)
    for k in (4096, 8448, 12288):
        config = select(24, 768, k, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig) and config.workgroup_split_k == 4

    for m, rows in [(17, 32), (41, 48), (64, 64), (80, 96)]:
        config = select(m, 4096, 8192, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig)
        assert config.group_tile_m == rows and config.packed_stage_offset

    for m, n, local, global_k in [(32, 10240, 2, 1), (48, 512, 4, 1), (96, 512, 1, 4)]:
        config = select(m, n, 8192, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig)
        assert (config.workgroup_split_k, config.split_k) == (local, global_k)

    for cu, n, rows, splits in [(20, 704, 16, 1), (20, 768, 48, 4), (24, 768, 16, 1)]:
        config = select(41, n, 8192, cu=cu, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig)
        assert (config.group_tile_m, config.split_k) == (rows, splits)

    for m, k, groups in [
        (48, 14336, 2),
        (64, 14336, 2),
        (65, 12288, 1),
        (96, 14336, 1),
        (96, 16384, 2),
        (96, 17408, 2),
        (96, 24576, 2),
    ]:
        config = select(m, 4096, k, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig)
        assert config.weight_groups_per_load(4096, k) == groups

    for m, n, threads, groups in [
        (96, 512, 64, 2),
        (96, 1024, 96, 1),
        (96, 1152, 64, 2),
        (128, 512, 128, 1),
        (2048, 512, 64, 2),
    ]:
        config = select(m, n, 8192, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig)
        assert config.group_threads == threads
        assert config.weight_groups_per_load(n, 8192) == groups

    for m, columns in [(4095, 128), (4096, 256), (4162, 256), (6301, 256), (8192, 512)]:
        config = select(m, 5120, 6144, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig)
        assert config.group_tile_n == columns

    fallback = select(4162, 5120, 6144, cu=20).config
    assert isinstance(fallback, NvFp4WmmaConfig) and fallback.group_tile_n == 128

    for m, n, k, stages in [
        (640, 96, 5120, 1),
        (672, 96, 5120, 2),
        (32, 2048, 8192, 2),
        (32, 2304, 12288, 1),
        (1536, 512, 8192, 1),
        (2048, 512, 8192, 2),
        (4096, 5120, 6144, 1),
    ]:
        config = select(m, n, k, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig)
        assert config.lds_stages == stages

    for m, n, k, mode in [
        (16, 5120, 6144, "swizzle"),
        (8, 832, 9472, "padding"),
        (32, 2048, 8192, "swizzle"),
        (512, 8192, 28672, "swizzle"),
        (511, 8192, 28672, "padding"),
    ]:
        config = select(m, n, k, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig) and config.lds_mode == mode

    tail = select(257, 6144, 4096, cu=20, is_rdna35=True).config
    assert isinstance(tail, NvFp4RowSplitConfig) and tail.split_row == 256
    assert isinstance(tail.bulk, NvFp4WmmaConfig)
    assert isinstance(tail.tail, NvFp4DotConfig)
    for m in (256, 273, 513):
        assert isinstance(
            select(m, 6144, 4096, cu=20, is_rdna35=True).config, NvFp4WmmaConfig
        )

    assert select(8192, 576, 7168) == Schedule(None, 512, True)
    assert select(8192, 5120, 2048) == Schedule(None)
    assert select(8192, 640, 7296, cu=40) == Schedule(None, 512, True)
    assert select(8192, 640, 7296, cu=32) != Schedule(None, 512, True)
    shape = (128, 5120, 2048)
    config = select(*shape).config
    assert isinstance(config, NvFp4WmmaConfig) and config.packed_stage_offset
    for cu, is_rdna35, aligned, bf16 in [
        (48, True, True, True),
        (20, True, True, True),
        (48, False, False, True),
        (48, False, True, False),
    ]:
        expected = select_config(*shape, cu, bf16_aligned=aligned and bf16)
        assert select(*shape, cu, is_rdna35, aligned, bf16).config == expected


def _attach_processed_weights(source, engine):
    from vllm.model_executor.model_loader.utils import _register_processed_tensors
    from vllm.model_executor.utils import weights_already_processed
    from vllm.preload.ipc_backends.base import storage_bytes
    from vllm.preload.protocol import check_ipc_quant_support
    from vllm.preload.utils import collect_tensors
    from vllm.preload.weight_seed.utils import build_manifest, rebuild_tensors

    check_ipc_quant_support(source)
    check_ipc_quant_support(engine)
    tensors, kinds, aliases = collect_tensors(source)
    manifest, storages = build_manifest(tensors, kinds)
    buffers = [storage_bytes(storage) for storage in storages]
    rebuilt = rebuild_tensors(manifest, buffers)
    _register_processed_tensors(engine, rebuilt, manifest, aliases)
    with weights_already_processed():
        engine.quant_method.process_weights_after_loading(engine)
    assert engine.weight.data_ptr() == source.weight.data_ptr()


@pytest.mark.skipif(
    not Rdna3FlydslNvFp4LinearKernel.is_supported()[0],
    reason="requires gfx110x or gfx115x and FlyDSL",
)
@pytest.mark.parametrize("fmt", ["quark", "ct_w4a4", "ct_w4a16"])
def test_rdna_nvfp4_preprocessed_schemes(fmt, dist_init, monkeypatch):
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsLinearMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4 import (  # noqa: E501
        CompressedTensorsW4A4Fp4,
    )
    from vllm.model_executor.layers.quantization.quark.quark import QuarkLinearMethod
    from vllm.model_executor.layers.quantization.quark.schemes.quark_nvfp4 import (
        QuarkNVFP4,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
    config = VllmConfig(kernel_config=KernelConfig(linear_backend="flydsl"))

    def make_layer():
        layer = torch.nn.Module()
        if fmt == "quark":
            layer.scheme = QuarkNVFP4(kNvfp4Dynamic)
            layer.quant_method = QuarkLinearMethod(None)
        else:
            layer.scheme = CompressedTensorsW4A4Fp4(use_a16=fmt == "ct_w4a16")
            layer.quant_method = CompressedTensorsLinearMethod(None)
        layer.quant_method.create_weights(
            layer,
            128,
            [96],
            128,
            96,
            torch.bfloat16,
            weight_loader=default_weight_loader,
        )
        return layer

    with set_current_vllm_config(config), torch.device("cuda"):
        source = make_layer()
        for name, param in source.named_parameters():
            param.fill_(0x22 if name in ("weight", "weight_packed") else 1)
        source.quant_method.process_weights_after_loading(source)
        with torch.device("meta"):
            engine = make_layer()
        _attach_processed_weights(source, engine)
        x = torch.randn(2, 128, dtype=torch.bfloat16)
        expected = source.quant_method.apply(source, x)
        assert expected.shape == (2, 96)
        torch.testing.assert_close(
            engine.quant_method.apply(engine, x), expected, atol=0, rtol=0
        )


@pytest.mark.skipif(
    not Rdna3FlydslNvFp4LinearKernel.is_supported()[0],
    reason="requires gfx110x or gfx115x and FlyDSL",
)
@pytest.mark.parametrize("quant_method", ["NVFP4", "W4A16_NVFP4"])
@pytest.mark.parametrize("strict", [False, True])
def test_rdna_nvfp4_preprocessed_modelopt(quant_method, strict, monkeypatch, dist_init):
    """IPC transfers packed tensors but not the logical width or device metadata."""
    from vllm.model_executor.layers.linear import ReplicatedLinear

    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    config = VllmConfig(kernel_config=KernelConfig(linear_backend="flydsl"))
    quant = ModelOptNvFp4Config(
        quant_method=quant_method, is_checkpoint_nvfp4_serialized=True
    )

    def make_layer():
        return ReplicatedLinear(
            128, 96, bias=False, params_dtype=torch.bfloat16, quant_config=quant
        )

    with set_current_vllm_config(config), torch.device("cuda"):
        source = make_layer()
        source.weight.fill_(0x22)
        source.weight_scale.fill_(1)
        source.weight_scale_2.fill_(1)
        if quant_method == "NVFP4":
            source.input_scale.fill_(1)
        source.quant_method.process_weights_after_loading(source)

        with torch.device("meta"):
            engine = make_layer()
        _attach_processed_weights(source, engine)

        # With a block maximum of 6, FP4 rounds 0.125 to zero.
        x = torch.tensor([6.0, 0.125], dtype=torch.bfloat16).repeat(2, 64)
        expected = 384 if strict and quant_method == "NVFP4" else 392
        torch.testing.assert_close(source(x)[0], x.new_full((2, 96), expected))
        torch.testing.assert_close(engine(x)[0], source(x)[0], atol=0, rtol=0)


@pytest.mark.skipif(
    not Rdna3FlydslNvFp4LinearKernel.is_supported()[0],
    reason="requires gfx110x or gfx115x and FlyDSL",
)
@pytest.mark.parametrize(
    ("k", "unroll", "left_in_registers"),
    [(64, 2, False), (160, 1, False), (256, 2, True), (272, 3, False)],
)
def test_rdna_nvfp4_lds_reuse(k, unroll, left_in_registers):
    """Alternating slots must preserve K order, including a partial final tile."""
    from vllm.model_executor.kernels.linear.nvfp4.rdna3.config import NvFp4WmmaConfig
    from vllm.model_executor.kernels.linear.nvfp4.rdna3.wmma import packed_wmma
    from vllm.model_executor.kernels.linear.nvfp4.rdna3_flydsl import (
        prepare_nvfp4_weights,
    )

    set_random_seed(113)
    m, n = 37, 128
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    weight = torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8)
    scales = torch.rand(n, k // 16, device="cuda").to(torch.float8_e4m3fn)
    w, s, tables = prepare_nvfp4_weights(weight, scales, x.new_tensor(0.125))

    def run(stages, stage_k=64, mode="padding"):
        config = NvFp4WmmaConfig(
            group_tile_m=32,
            stage_k=stage_k,
            lds_mode=mode,
            k_unroll=unroll,
            left_in_registers=left_in_registers,
            lds_stages=stages,
        )
        out = x.new_empty((m, n))
        packed_wmma(x, w, s, tables[0], out, config)
        return out

    torch.testing.assert_close(run(2), run(1), atol=0, rtol=0)
    for stage_k in (32, 64, 128):
        expected = run(2, stage_k)
        for mode in ("baseline", "swizzle"):
            torch.testing.assert_close(run(2, stage_k, mode), expected, atol=0, rtol=0)


@pytest.mark.skipif(
    not Rdna3FlydslNvFp4LinearKernel.is_supported()[0],
    reason="requires gfx110x or gfx115x and FlyDSL",
)
@pytest.mark.parametrize(
    ("checkpoint_format", "use_a16", "dtype", "n", "k", "rows"),
    [
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            96,
            5120,
            207,
            id="rdna35-prefill-local-reduction",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            6144,
            6656,
            207,
            id="rdna35-prefill-register-tile",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            2304,
            8192,
            17,
            id="rdna3-grid-split",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            768,
            8448,
            24,
            id="rdna35-narrow-prefill",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            768,
            8192,
            40,
            id="rdna35-narrow-global-split",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            2560,
            2048,
            40,
            id="rdna35-three-fragment-tile",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            2560,
            2048,
            88,
            id="rdna35-six-fragment-tile",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            4096,
            14336,
            88,
            id="rdna35-deep-k-single-loads",
        ),
        pytest.param(
            "compressed-tensors",
            False,
            torch.bfloat16,
            5120,
            6144,
            4162,
            id="rdna35-wide-prefill-tail",
        ),
        pytest.param(
            "compressed-tensors",
            False,
            torch.bfloat16,
            512,
            8192,
            2048,
            id="rdna35-double-buffered-prefill",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            1536,
            24576,
            73,
            id="rdna3-five-fragment-tile",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            224,
            5248,
            3,
            id="rdna3-dot-partial-stage",
        ),
        pytest.param(
            "compressed-tensors",
            False,
            torch.bfloat16,
            70,
            160,
            3,
            id="compressed-tensors-w4a4",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            5120,
            2048,
            128,
            id="rdna3-packed-stage",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            576,
            7168,
            8192,
            id="rdna3-decoded-batched",
        ),
        pytest.param(
            "compressed-tensors", True, torch.float16, 96, 1280, 3, id="split-k-w4a16"
        ),
        pytest.param(
            "compressed-tensors", True, torch.bfloat16, 96, 5120, 1, id="dot-w4a16"
        ),
        pytest.param(
            "compressed-tensors", True, torch.bfloat16, 91, 4160, 1, id="dot-n-k-tail"
        ),
        pytest.param(
            "compressed-tensors", False, torch.bfloat16, 96, 5120, 1, id="dot-w4a4"
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            96,
            5120,
            19,
            id="dot-partial-fifth-row-tile-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            2048,
            8192,
            1,
            id="dot-wmma-crossover-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            False,
            torch.bfloat16,
            5120,
            2048,
            1,
            id="dot-wmma-crossover-w4a4",
        ),
        pytest.param(
            "compressed-tensors",
            False,
            torch.bfloat16,
            2048,
            8192,
            7,
            id="dot-partial-m-tile-w4a4",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            3840,
            12288,
            257,
            id="prefill-row-split-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            91,
            2192,
            513,
            id="narrow-prefill-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.float16,
            91,
            2192,
            513,
            id="narrow-prefill-fp16-tails",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            96,
            5120,
            6144,
            id="chunked-prefill-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            640,
            7168,
            2048,
            id="batched-prefill-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.float16,
            576,
            8192,
            8192,
            id="chunked-prefill-fp16-partial-last-chunk",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            96,
            5120,
            128,
            id="workgroup-split-k-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            848,
            7168,
            6,
            id="wmma-local-split-crossover-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            96,
            5120,
            512,
            id="lds-palette-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            576,
            7168,
            512,
            id="tall-lds-palette-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            576,
            7168,
            2048,
            id="decoded-chunked-matmul-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            576,
            7168,
            6144,
            id="decoded-batched-matmul-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            1600,
            9216,
            1024,
            id="paired-k16-weight-loads-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            2048,
            8192,
            24,
            id="k32-swizzle-w4a16",
        ),
        pytest.param("quark", False, torch.bfloat16, 96, 1280, 3, id="quark-w4a4"),
    ],
)
def test_rdna_nvfp4_linear_replays_checkpoint_semantics(
    checkpoint_format, use_a16, dtype, n, k, rows, dist_init, monkeypatch
):
    """Exercise load-time preparation and changing inputs in separate HIP graphs."""
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4 import (  # noqa: E501
        CompressedTensorsW4A4Fp4,
    )
    from vllm.model_executor.layers.quantization.quark.schemes.quark_nvfp4 import (
        QuarkNVFP4,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
    set_random_seed(113)
    key = "nvfp4_w4a16" if use_a16 else "nvfp4_w4a4"
    weight = torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8)
    scales = (torch.randint(-10, 11, (n, k // 16), device="cuda").float() / 8).to(
        torch.float8_e4m3fn
    )

    def load(backend):
        config = VllmConfig(
            kernel_config=KernelConfig(linear_backend_per_quant={key: backend})
        )
        with set_current_vllm_config(config), torch.device("cuda"):
            layer = torch.nn.Module()
            scheme: QuarkNVFP4 | CompressedTensorsW4A4Fp4
            if checkpoint_format == "quark":
                scheme = QuarkNVFP4(kNvfp4Dynamic)
                scheme.create_weights(layer, [n], k, dtype, default_weight_loader)
                default_weight_loader(layer.weight, weight)
                default_weight_loader(layer.weight_scale_2, torch.tensor([0.125]))
                default_weight_loader(layer.input_scale_2, torch.tensor([1.0 / 3.0]))
            else:
                scheme = CompressedTensorsW4A4Fp4(use_a16=use_a16)
                scheme.create_weights(layer, [n], k, dtype, default_weight_loader)
                default_weight_loader(layer.weight_packed, weight)
                default_weight_loader(layer.weight_global_scale, torch.tensor([8.0]))
                if not use_a16:
                    default_weight_loader(layer.input_global_scale, torch.tensor([3.0]))
            default_weight_loader(layer.weight_scale, scales)
            scheme.process_weights_after_loading(layer)
        return scheme, layer

    scheme, layer = load("flydsl" if use_a16 else "auto")
    reference, original = load("emulation")
    assert isinstance(scheme.kernel, Rdna3FlydslNvFp4LinearKernel)
    assert isinstance(reference.kernel, EmulationNvFp4LinearKernel)
    bias = torch.randn(n, device="cuda", dtype=dtype) / 16
    activations = (
        torch.randn(k, rows, device="cuda", dtype=dtype).T / 8,
        torch.randn(rows + 8, k, device="cuda", dtype=dtype) / 8,
    )
    if use_a16 and rows < 16:
        # A one-row view can be contiguous with a different leading stride.
        padded_row = torch.randn(1, k + 16, device="cuda", dtype=dtype) / 8
        activations += (
            padded_row[:, :k],
            padded_row[:, 1 : k + 1],
            padded_row[:, 2 : k + 2],
            padded_row[:, 4 : k + 4],
        )
    empty = activations[0][:0]
    torch.testing.assert_close(
        scheme.apply_weights(layer, empty, bias), empty.new_empty((0, n))
    )

    def check_output(x, output):
        # Adding bias can round adjacent BF16 values in opposite directions.
        # Compare GEMMs before bias, then verify the bias addition exactly.
        expected = reference.apply_weights(original, x.contiguous(), None)
        actual = scheme.apply_weights(layer, x, None)
        torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.012)
        torch.testing.assert_close(output, actual + bias, atol=0, rtol=0)

    graphs = []
    for x in activations:
        check_output(x, scheme.apply_weights(layer, x, bias))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = scheme.apply_weights(layer, x, bias)
        graphs.append((graph, output))

    for _ in range(3):
        for x, (graph, output) in zip(activations, graphs, strict=True):
            x.mul_(-0.75)
            graph.replay()
            check_output(x, output)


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
