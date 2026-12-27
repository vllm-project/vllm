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
from vllm.model_executor.kernels.rdna3_nvfp4 import rdna3_nvfp4_support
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


def _attach_processed_moe_weights(source, engine):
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
    assert engine.w13_weight.data_ptr() == source.w13_weight.data_ptr()


def _nvfp4_moe_config(
    moe_backend: str,
    experts: int = 4,
    top_k: int = 2,
    dim: int | tuple[int, int] = 256,
    activation: MoEActivation = MoEActivation.SILU,
    situ_beta: float | None = None,
    situ_linear_beta: float | None = None,
) -> FusedMoEConfig:
    hidden, width = dim if isinstance(dim, tuple) else (dim, dim)
    return FusedMoEConfig(
        num_experts=experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=width,
        num_local_experts=experts,
        num_logical_experts=experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=activation,
        activation_situ_beta=situ_beta,
        activation_situ_linear_beta=situ_linear_beta,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.TopK,
        moe_backend=moe_backend,
    )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm NVFP4 MoE")
@pytest.mark.parametrize(
    "backend,quant_method,strict",
    [
        ("auto", "NVFP4", False),
        ("auto", "NVFP4", True),
        ("flydsl", "W4A16_NVFP4", True),
    ],
)
def test_rdna_nvfp4_moe_selection(backend, quant_method, strict, monkeypatch):
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    config = ModelOptNvFp4Config(
        quant_method=quant_method, is_checkpoint_nvfp4_serialized=True
    )
    supported = rdna3_nvfp4_support()[0]
    with set_current_vllm_config(VllmConfig()):
        moe = _nvfp4_moe_config(backend)
        if backend == "flydsl" and not supported:
            with pytest.raises(ValueError, match="(?i)flydsl"):
                ModelOptNvFp4FusedMoE(config, moe)
            return
        method = ModelOptNvFp4FusedMoE(config, moe)
        if supported and (not strict or quant_method == "W4A16_NVFP4"):
            assert method.nvfp4_backend == NvFp4MoeBackend.FLYDSL
        else:
            assert method.nvfp4_backend == NvFp4MoeBackend.EMULATION


@pytest.mark.skipif(not rdna3_nvfp4_support()[0], reason="Requires RDNA 3 and FlyDSL")
@pytest.mark.parametrize(
    "beta,linear_beta",
    [
        (None, None),
        (0.0, None),
        (-1.0, None),
        (float("nan"), None),
        (4.0, float("inf")),
    ],
)
def test_rdna_nvfp4_moe_rejects_invalid_situ_beta(beta, linear_beta):
    config = ModelOptNvFp4Config(
        quant_method="W4A16_NVFP4", is_checkpoint_nvfp4_serialized=True
    )
    with set_current_vllm_config(VllmConfig()):
        moe = _nvfp4_moe_config(
            "flydsl",
            activation=MoEActivation.SITU,
            situ_beta=beta,
            situ_linear_beta=linear_beta,
        )
        with pytest.raises(ValueError, match="activation_situ_(linear_)?beta"):
            ModelOptNvFp4FusedMoE(config, moe)


def test_rdna_nvfp4_moe_shape_selection():
    """The tuned worklists must stay local to the measured shape and GPU."""
    from vllm.model_executor.layers.fused_moe.experts.rdna3_nvfp4.selector import (
        Schedule,
        select_config,
    )

    shape = (2048, 768, 128, 8)
    tuned = select_config(*shape, gfx1151=True)
    fallback = select_config(*shape, gfx1151=False)
    assert tuned.schedule(128) is Schedule.MIXED
    assert tuned.schedule(288) is Schedule.MIXED
    assert tuned.schedule(320) is Schedule.LONG
    assert tuned.schedule(3) is Schedule.STRIPS
    assert tuned.direct_order(3)
    assert not tuned.direct_order(4)
    assert tuned.block_rows(Schedule.MIXED) == 48
    assert fallback.schedule(128) is Schedule.BATCHED
    assert fallback.block_rows(Schedule.MIXED) == 16
    assert select_config(2048, 768, 128, 4, gfx1151=True) == fallback
    assert select_config(2048, 768, 256, 8, gfx1151=True) == fallback


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm NVFP4 MoE")
@pytest.mark.parametrize(
    "tokens,experts,top_k,dim,restore,activation",
    [
        *(
            (t, 4, 2, 256, False, MoEActivation.SILU)
            for t in (1, 4, 16, 316, 632, 1537)
        ),
        (16, 4, 2, 256, True, MoEActivation.SILU),
        (16, 4, 2, 256, True, MoEActivation.GELU_TANH),
        (16, 4, 2, 256, True, MoEActivation.SITU),
        # One and two K16 groups per lane on the direct down projection.
        (1, 128, 8, (2816, 704), False, MoEActivation.GELU_TANH),
        (4, 128, 8, (2304, 1152), False, MoEActivation.SITU),
        # Local and global mixed lists, then separate gate and down tiles.
        (32, 128, 8, (2304, 1152), False, MoEActivation.SITU),
        (128, 128, 8, (2048, 768), False, MoEActivation.SILU),
        (129, 128, 8, (2048, 768), False, MoEActivation.SILU),
        (512, 128, 8, (2048, 768), False, MoEActivation.SILU),
        (2048, 128, 8, (2816, 704), False, MoEActivation.GELU_TANH),
        # Skewed routing with 128-row gates and the wide top-8 reduction.
        (1537, 97, 8, 2048, False, MoEActivation.SITU),
        # Partial final wave, more experts than routes.
        (16, 513, 16, 256, False, MoEActivation.SILU),
        # Last gate/up expert starts at byte 2**31.
        (316, 513, 2, 2048, False, MoEActivation.SILU),
        # Global worklist at 1024 routes, including a sparse partial final block.
        (64, 1024, 16, 256, False, MoEActivation.SILU),
        (64, 1025, 16, 256, False, MoEActivation.SILU),
    ],
)
@torch.inference_mode()
def test_rdna_nvfp4_moe_replay(
    tokens,
    experts,
    top_k,
    dim,
    restore,
    activation,
    workspace_init,
    dist_init,
    monkeypatch,
):
    from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    if not rdna3_nvfp4_support()[0]:
        pytest.skip("Requires RDNA 3 and FlyDSL")
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "0")
    situ = activation == MoEActivation.SITU
    moe = _nvfp4_moe_config(
        "auto",
        experts,
        top_k,
        dim,
        activation,
        situ_beta=2.0 if situ else None,
        situ_linear_beta=1.5 if situ else None,
    )
    config = ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)
    manager = ExpertMapManager(
        max_num_batched_tokens=tokens,
        top_k=top_k,
        global_num_experts=experts,
        num_redundant_experts=0,
        num_expert_group=None,
        moe_parallel_config=moe.moe_parallel_config,
        placement_strategy="linear",
        enable_eplb=False,
    )
    with set_current_vllm_config(VllmConfig()), torch.device("cuda"):
        layer = RoutedExperts(
            "model.layers.0.mlp.experts", torch.bfloat16, moe, config, manager
        )
        method = layer.quant_method
        assert isinstance(method, ModelOptNvFp4FusedMoE)
        assert method.nvfp4_backend == NvFp4MoeBackend.FLYDSL
        # Code 2 in the low nibble represents 1. Only the last expert contributes.
        for name, param in layer.named_parameters():
            param.fill_(1 if "scale" in name else 0)
        layer.w13_weight[-1, 0, 0] = 2
        layer.w13_weight[-1, moe.intermediate_size_per_partition, 0] = 2
        layer.w2_weight[-1, 0, 0] = 2
        method.process_weights_after_loading(layer)
        if restore:
            with torch.device("meta"):
                engine = RoutedExperts(
                    "model.layers.0.mlp.experts", torch.bfloat16, moe, config, manager
                )
            _attach_processed_moe_weights(layer, engine)
            layer = engine
            method = layer.quant_method
        x = torch.zeros((tokens, moe.hidden_dim), dtype=torch.bfloat16)
        x[:, 0] = 1
        ids = torch.arange(top_k, dtype=torch.int32).repeat(tokens, 1)
        ids[:, 0] = experts - 1
        weights = torch.full((tokens, top_k), 0.75 / (top_k - 1))
        weights[:, 0] = 0.25
        method.apply(layer, x, weights, ids, None, None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = method.apply(layer, x, weights, ids, None, None)
        expected = torch.zeros_like(x)
        if situ:
            # Both projections produce one. Check the configured caps against vLLM.
            pair = x[:, :1].repeat(1, 2)
            value = x.new_empty((tokens, 1))
            torch.ops._C.situ_and_mul(value, pair, 2.0, 1.5)
            expected[:, 0] = 0.25 * value[:, 0]
        elif activation == MoEActivation.GELU_TANH:
            expected[:, 0] = 0.25 * torch.nn.functional.gelu(
                x[:, 0], approximate="tanh"
            )
        else:
            expected[:, 0] = 0.25 * torch.nn.functional.silu(x[:, 0])
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        # Move the contributing expert to the light list on the same graph.
        if tokens > 4:
            ids[4:, 0] = 0
            expected[4:] = 0
            graph.replay()
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
        ids[:, 0] = 0
        graph.replay()
        torch.testing.assert_close(out, torch.zeros_like(x), rtol=0, atol=0)


@pytest.mark.skipif(not rdna3_nvfp4_support()[0], reason="Requires RDNA 3 and FlyDSL")
@pytest.mark.parametrize(
    "tokens,hidden,width,offset",
    [
        *((tokens, 80, 48, 0) for tokens in (3, 12, 13, 129, 513, 1537)),
        # Exercise both four-group WMMA load patterns on gate/up and down.
        (129, 384, 192, 0),
        (513, 192, 384, 0),
        (129, 384, 192, 1),
        (513, 192, 384, 1),
    ],
)
@pytest.mark.parametrize(
    "activation,beta,linear_beta",
    [
        (MoEActivation.SILU, None, None),
        (MoEActivation.GELU_TANH, None, None),
        (MoEActivation.SITU, 4.0, 25.0),
        (MoEActivation.SITU, 1.75, None),
    ],
)
@torch.inference_mode()
def test_rdna_nvfp4_moe_reference(
    tokens, hidden, width, offset, activation, beta, linear_beta
):
    """Compare all schedules against unpacked experts, including masked routes."""
    from vllm.model_executor.layers.fused_moe.experts.rdna3_nvfp4.launch import (
        moe_nvfp4,
    )
    from vllm.model_executor.layers.fused_moe.experts.rdna3_nvfp4.workspace import (
        workspace_plan,
    )

    experts, top_k = 9, 3
    rng = torch.Generator(device="cpu").manual_seed(50)

    def to_device(tensor):
        buf = torch.empty(tensor.numel() + offset, device="cuda", dtype=tensor.dtype)
        return buf[offset:].view_as(tensor).copy_(tensor)

    def projection(n, k):
        packed = torch.randint(
            256, (experts, n, k // 2), dtype=torch.uint8, generator=rng
        )
        scales = torch.randint(
            32, 57, (experts, n, k // 16), dtype=torch.uint8, generator=rng
        )
        factors = torch.randint(1, 5, (experts,), generator=rng).float() / 32
        weights = break_fp4_bytes(packed.flatten(0, 1), torch.float32).view(
            experts, n, k
        )
        blocks = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
        dense = (weights * blocks * factors[:, None, None]).bfloat16().float()
        return to_device(packed), to_device(scales), factors.cuda(), dense

    w1, s1, g1, gate_up = projection(2 * width, hidden)
    w2, s2, g2, down = projection(hidden, width)
    x = torch.randn(tokens, hidden, generator=rng).bfloat16()
    ids = torch.randint(experts, (tokens, top_k), dtype=torch.int32, generator=rng)
    ids[::7, 0] = -1
    ids[::13, 1] = experts
    ids[0] = -1
    weights = torch.rand(tokens, top_k, generator=rng).softmax(1)
    plan = workspace_plan(tokens, top_k, experts, hidden, width)
    out = torch.empty_like(x, device="cuda")
    buffers = [out.new_full(shape, float("nan")) for shape in plan.shapes]
    moe_nvfp4(
        x.cuda(),
        w1,
        w2,
        s1,
        s2,
        g1,
        g2,
        weights.cuda(),
        ids.cuda(),
        out,
        *buffers,
        activation=activation,
        situ_beta=beta,
        situ_linear_beta=linear_beta,
    )

    parts = torch.zeros(tokens, top_k, hidden)
    for expert in range(experts):
        token, slot = (ids == expert).nonzero(as_tuple=True)
        gate, up = (x[token].float() @ gate_up[expert].T).bfloat16().chunk(2, -1)
        if activation == MoEActivation.SITU:
            g, u = gate.float(), up.float()
            if linear_beta is not None and linear_beta > 0:
                u = linear_beta * torch.tanh(u / linear_beta)
            act = (beta * torch.tanh(g / beta) * torch.sigmoid(g) * u).bfloat16()
        elif activation == MoEActivation.GELU_TANH:
            act = (
                torch.nn.functional.gelu(gate.float(), approximate="tanh").bfloat16()
                * up
            )
        else:
            act = torch.nn.functional.silu(gate.float()).bfloat16() * up
        values = act.float() @ down[expert].T
        parts[token, slot] = (values * weights[token, slot, None]).bfloat16().float()
    expected = parts.sum(1).bfloat16().float()
    actual = out.cpu().float()
    assert torch.equal(actual[0], expected[0])
    # FP32 reduction order and activation approximations can cross BF16 rounding ties.
    assert (actual - expected).norm() <= 1e-3 * expected.norm()


@pytest.mark.skipif(not rdna3_nvfp4_support()[0], reason="Requires RDNA 3 and FlyDSL")
@pytest.mark.parametrize("tokens_pair", [(4, 8), (2048, 4096)])
@torch.inference_mode()
def test_rdna_nvfp4_moe_reuses_compiled_kernels(tokens_pair, monkeypatch):
    """Varying token, route and workspace counts reuse one compiled callable."""
    import flydsl.compiler as flyc

    from vllm.model_executor.layers.fused_moe.experts.rdna3_nvfp4 import (
        common,
        cooperative,
        dot,
        grouped,
        launch,
        schedule,
    )
    from vllm.model_executor.layers.fused_moe.experts.rdna3_nvfp4.launch import (
        moe_nvfp4,
    )
    from vllm.model_executor.layers.fused_moe.experts.rdna3_nvfp4.workspace import (
        workspace_plan,
    )

    for module in (common, cooperative, dot, grouped, launch, schedule):
        for name, value in vars(module).items():
            if name.startswith("_COMPILED_") and isinstance(value, dict):
                value.clear()

    calls = []
    original_compile = flyc.compile

    def counting_compile(launcher, *args, **kwargs):
        calls.append(launcher)
        return original_compile(launcher, *args, **kwargs)

    monkeypatch.setattr(flyc, "compile", counting_compile)

    experts, top_k, hidden, width = 9, 3, 80, 48
    rng = torch.Generator(device="cpu").manual_seed(51)

    def packed_projection(n, k):
        packed = torch.randint(
            256, (experts, n, k // 2), dtype=torch.uint8, generator=rng
        ).cuda()
        scales = torch.randint(
            32, 57, (experts, n, k // 16), dtype=torch.uint8, generator=rng
        ).cuda()
        factors = (torch.randint(1, 5, (experts,), generator=rng).float() / 32).cuda()
        return packed, scales, factors

    w1, s1, g1 = packed_projection(2 * width, hidden)
    w2, s2, g2 = packed_projection(hidden, width)

    def run(tokens):
        x = torch.randn(tokens, hidden, generator=rng).bfloat16().cuda()
        ids = torch.randint(
            experts, (tokens, top_k), dtype=torch.int32, generator=rng
        ).cuda()
        weights = torch.rand(tokens, top_k, generator=rng).softmax(1).cuda()
        plan = workspace_plan(tokens, top_k, experts, hidden, width)
        out = torch.empty_like(x)
        buffers = [out.new_empty(shape) for shape in plan.shapes]
        moe_nvfp4(x, w1, w2, s1, s2, g1, g2, weights, ids, out, *buffers)
        torch.accelerator.synchronize()

    run(tokens_pair[0])
    first = len(calls)
    assert first > 0
    run(tokens_pair[1])
    assert len(calls) == first


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm NVFP4 emulation")
@pytest.mark.parametrize("moe_backend", ["auto", "emulation", "cutlass"])
def test_modelopt_per_token_nvfp4_backend(moe_backend: str) -> None:
    """The oracle accepts emulation and rejects an incompatible explicit backend."""
    moe = _nvfp4_moe_config(moe_backend)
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
