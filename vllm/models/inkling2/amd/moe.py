# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 mixture-of-experts layer (routed experts only, NVFP4 or MXFP8).

Experts are sharded contiguously over the TP group (EP size = TP size); each
rank returns the full all-reduced bf16 output. Checkpoint names under
`model.llm.layers.N.mlp` map 1:1 to parameters.
"""

import functools
from typing import Literal

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.config.quantization import (
    QuantizationConfigArgs,
    QuantSpec,
    quant_key_name,
)
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
    kNvfp4DynamicToken,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs

from .ops import nvfp4_bmm, triton_bmm
from .ops.activation import swiglu_quantize
from .ops.moe import NUM_COUNTERS, combine, route
from .ops.nvfp4 import nvfp4_quantize

QuantFormat = Literal["nvfp4", "mxfp8"]

_QUANTIZED_ACT_KEY: dict[QuantFormat, QuantKey] = {
    "nvfp4": kNvfp4DynamicToken,
    "mxfp8": kMxfp8Dynamic,
}


def _expert_quant_spec(prefix: str) -> QuantSpec | None:
    """Resolved `--quantization-config` spec for an expert layer at `prefix`
    (`moe` or `targets`), honoring `ignore`."""
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return None

    quant_config = vllm_config.quant_config
    online_config = (
        quant_config.online_quantization_config if quant_config is not None else None
    )
    if online_config is None:
        from vllm.model_executor.layers.quantization.online.base import (
            OnlineQuantizationConfig,
        )

        if isinstance(quant_config, OnlineQuantizationConfig):
            online_config = quant_config
        else:
            model_config = vllm_config.model_config
            args = model_config.quantization_config if model_config else None
            if isinstance(args, dict):
                args = QuantizationConfigArgs(**args)
            if not isinstance(args, QuantizationConfigArgs):
                return None
            online_config = OnlineQuantizationConfig(args)

    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
        should_ignore_layer,
    )

    if online_config.args.targets is not None:
        matched = online_config._resolve_targets_quant_method_metadata(
            prefix, RoutedExperts
        )
        return matched[3] if matched is not None else None

    if should_ignore_layer(
        prefix,
        ignore=online_config.ignored_layers,
        fused_mapping=online_config.packed_modules_mapping,
        use_fnmatch=True,
    ):
        return None
    return online_config.args.moe


def _bf16_activations(quant_format: QuantFormat, prefix: str = "") -> bool:
    """Whether experts of `quant_format` run on bf16 activations (W4A16 /
    W8A16) rather than quantizing them as the checkpoint's
    hf_quant_config.json declares (what NVIDIA Blackwell runs).

    On RDNA4, bf16 is as fast and closer to the bf16 reference. On MI300/MI350,
    MXFP8 experts quantize: gfx950's scaled MFMA takes MXFP8 (E8M0 scales per
    32 values), and gfx942's MXFP8 GEMM still beats bf16 activations. NVFP4
    (E4M3 scales per 16) has no such MFMA, so its experts stay on bf16.

    An explicit `--quantization-config` override (`moe.activation` or
    per-layer `targets`) overrides the default: `null` selects bf16
    activations, while `nvfp4_per_token` (NVFP4 experts) and `mxfp8` (MXFP8
    experts) select quantized activations.
    """
    spec = _expert_quant_spec(prefix)
    if spec is not None:
        layer = f" ({prefix})" if prefix else ""
        if "weight" in spec.fields_set:
            raise ValueError(
                f"Inkling2 {quant_format} experts{layer} use checkpoint weights "
                f"and do not support quantization_config weight="
                f"{quant_key_name(spec.weight)!r}."
            )
        if spec.hadamard_size is not None:
            raise ValueError(
                f"Inkling2 {quant_format} experts{layer} do not support "
                f"quantization_config hadamard_size={spec.hadamard_size}."
            )
        if "activation" in spec.fields_set:
            if spec.activation is None:
                return True
            expected = _QUANTIZED_ACT_KEY[quant_format]
            if spec.activation == expected:
                return False
            raise ValueError(
                f"Inkling2 {quant_format} experts{layer} do not support "
                f"quantization_config activation="
                f"{quant_key_name(spec.activation)!r}; expected "
                f"{quant_key_name(expected)!r} or null (use "
                "quantization_config.targets for mixed NVFP4/MXFP8 checkpoints)."
            )

    from vllm.platforms.rocm import on_mi3xx

    return quant_format == "nvfp4" or not on_mi3xx()


class Inkling2Gate(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        assert config.use_gate_bias
        num_experts, hidden = config.n_routed_experts, config.hidden_size
        self.topk = config.num_experts_per_tok
        self.route_scale = config.route_scale
        self.weight = nn.Parameter(
            torch.empty(num_experts, hidden, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        for param in (self.weight, self.bias):
            set_weight_attrs(param, {"weight_loader": default_weight_loader})
        # Completion counters of the routing kernels (reset by the kernels).
        self.register_buffer(
            "counters", torch.zeros(NUM_COUNTERS, dtype=torch.int32), persistent=False
        )


@functools.cache
def _supports_flydsl_nvfp4() -> bool:
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return False
    # Resolve optional imports before committing to a packed weight layout.
    try:
        from .ops import flydsl_nvfp4
    except (ImportError, OSError):
        return False
    return flydsl_nvfp4.is_supported()


class Inkling2Experts(nn.Module):
    def __init__(
        self, config, quant_format: QuantFormat = "mxfp8", prefix: str = ""
    ) -> None:
        super().__init__()
        self.nvfp4 = quant_format == "nvfp4"
        self.bf16_activations = _bf16_activations(quant_format, prefix)
        self.ep_rank = get_tensor_model_parallel_rank()
        self.ep_size = get_tensor_model_parallel_world_size()
        assert config.n_routed_experts % self.ep_size == 0
        self.num_experts = config.n_routed_experts // self.ep_size
        self.topk = config.num_experts_per_tok
        self.gate_cap = config.mlp_gate_softcap
        self.up_cap = config.mlp_up_softcap
        hidden, inter = config.hidden_size, config.intermediate_size
        self.hidden_size, self.intermediate_size = hidden, inter
        self.packed_nvfp4 = (
            self.nvfp4
            and self.bf16_activations
            and self.ep_size == 1
            and (hidden, inter, self.num_experts, self.topk) == (2304, 1152, 128, 8)
            and self._can_pack()
        )
        if self.packed_nvfp4:
            # ShardedStateLoader copies bytes by key without calling weight_loader.
            # Version the key so mismatched layouts fail in either direction.
            self.register_buffer(
                "flydsl_nvfp4_layout_v1", torch.zeros(1, dtype=torch.uint8)
            )
        pack, group = (2, 16) if self.nvfp4 else (1, 32)
        weight_dtype = torch.uint8 if self.nvfp4 else torch.float8_e4m3fn
        scale_dtype = torch.float8_e4m3fn if self.nvfp4 else torch.uint8
        for name, (n, k) in (("w13", (2 * inter, hidden)), ("w2", (hidden, inter))):
            self._register(f"{name}_weight", (n, k // pack), weight_dtype)
            self._register(f"{name}_weight_scale", (n, k // group), scale_dtype)
            if self.nvfp4:
                self._register(f"{name}_weight_amax", (), torch.float32)
                set_weight_attrs(
                    getattr(self, f"{name}_weight_amax"), {"dummy_weight_value": 1.0}
                )
                param = nn.Parameter(
                    torch.empty(1, dtype=torch.float32), requires_grad=False
                )
                set_weight_attrs(
                    param,
                    {
                        "weight_loader": default_weight_loader,
                        "dummy_weight_value": 2688.0,
                    },
                )
                self.register_parameter(f"{name}_weight_outer_scale_denominator", param)
                if self.bf16_activations:
                    self.register_buffer(
                        f"{name}_expert_scale",
                        torch.empty(self.num_experts, dtype=torch.float32),
                        persistent=False,
                    )

        start = self.ep_rank * self.num_experts
        self.register_buffer(
            "expert_bounds",
            torch.tensor([start, start + self.num_experts], dtype=torch.int32),
            persistent=False,
        )
        # Rows per local expert of the routing kernels (reset by the kernels).
        self.register_buffer(
            "counts", torch.zeros(self.num_experts, dtype=torch.int32), persistent=False
        )

    def _register(self, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        param = nn.Parameter(
            torch.empty((self.num_experts, *shape), dtype=dtype), requires_grad=False
        )
        set_weight_attrs(param, {"weight_loader": self._load_expert_shard})
        self.register_parameter(name, param)

    def _load_expert_shard(self, param: nn.Parameter, loaded: torch.Tensor) -> None:
        start = self.ep_rank * self.num_experts
        loaded = loaded[start : start + self.num_experts]
        assert loaded.shape == param.shape and loaded.dtype == param.dtype, (
            f"{loaded.shape} {loaded.dtype} != {param.shape} {param.dtype}"
        )
        param.data.copy_(loaded)
        if self.packed_nvfp4 and param.ndim == 3:
            from .ops import flydsl_nvfp4

            flydsl_nvfp4.pack(param.data)

    def plan(self, tokens: int) -> triton_bmm.ExpertPlan:
        return triton_bmm.expert_plan(tokens, self.topk, self.num_experts)

    def _can_pack(self) -> bool:
        # A FlyDSL buffer view has a 32-bit byte offset. On Mini the largest
        # operand is either a fixed weight (< 512 MiB) or the padded output.
        config = get_current_vllm_config_or_none()
        if config is None:
            return False
        rows = self.plan(config.scheduler_config.max_num_batched_tokens).rows
        return rows * self.hidden_size * 2 < 2**32 and _supports_flydsl_nvfp4()

    def process_weights_after_loading(self) -> None:
        if self.packed_nvfp4 and not hasattr(self, "situ_table"):
            from .ops.flydsl_nvfp4 import situ_table

            self.register_buffer(
                "situ_table",
                situ_table(self.w13_weight.device, self.gate_cap, self.up_cap),
                persistent=False,
            )
        if self.nvfp4 and self.bf16_activations:
            # Refresh the scales in place on reload for captured graphs.
            for name in ("w13", "w2"):
                amax, denominator = self.scales(name)
                getattr(self, f"{name}_expert_scale").copy_(
                    amax.data / denominator.data
                )

    def scales(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Outer scale amax and denominator of a projection's NVFP4 weights."""
        return (
            getattr(self, f"{name}_weight_amax"),
            getattr(self, f"{name}_weight_outer_scale_denominator"),
        )

    def _gemm(self, quantized, name: str, tiles, plan, tokens: int) -> torch.Tensor:
        if self.bf16_activations:
            act, row_index = quantized
            # A token's experts are distinct: no expert has more rows.
            return nvfp4_bmm.bmm_a16(
                act,
                getattr(self, f"{name}_weight"),
                getattr(self, f"{name}_weight_scale"),
                getattr(self, f"{name}_expert_scale", None),
                tiles,
                plan,
                row_index,
                max_rows=tokens,
                packed_nvfp4=self.packed_nvfp4,
            )
        if self.nvfp4:
            act, act_scale, row_scale, row_index = quantized
            return nvfp4_bmm.bmm(
                act,
                act_scale,
                row_scale,
                getattr(self, f"{name}_weight"),
                getattr(self, f"{name}_weight_scale"),
                tiles,
                plan,
                row_index,
            )
        act, act_scale = quantized
        return triton_bmm.bmm(
            act,
            act_scale,
            getattr(self, f"{name}_weight"),
            getattr(self, f"{name}_weight_scale"),
            tiles,
            plan,
        )

    def forward(
        self, x: torch.Tensor, routing, quantized, plan: triton_bmm.ExpertPlan
    ) -> torch.Tensor:
        """`routing` is from `ops.moe.route`, and for MXFP8 `quantized` (`x`
        in the expert layout) too; NVFP4 quantizes `x` per token here. The
        routing weight is applied inside the SwiGLU, before the down
        projection."""
        src2dst, gammas, rows, tiles = routing
        m = plan.max_ctas
        if self.bf16_activations:
            row_index, _ = nvfp4_bmm.layout_rows(
                src2dst, None, tiles, None, None, self.topk, plan
            )
            quantized = (x, row_index)
        elif self.nvfp4:
            values, block_scales, amax = nvfp4_quantize(x)
            row_index, row_scale = nvfp4_bmm.layout_rows(
                src2dst, amax, tiles, *self.scales("w13"), self.topk, plan
            )
            quantized = (values, block_scales, row_scale, row_index)
        down_in: tuple[torch.Tensor | None, ...]
        if self.packed_nvfp4 and 2 < x.shape[0] <= 128:
            # Fuse SiTU for the small, single-wave up projection. One or
            # two tokens still take GEMV to preserve its reduction order.
            from .ops import flydsl_nvfp4

            down_in = (
                flydsl_nvfp4.bmm(
                    x,
                    self.w13_weight,
                    self.w13_weight_scale,
                    self.w13_expert_scale,
                    tiles,
                    quantized[1],
                    plan,
                    self.situ_table,
                    gammas,
                ),
                None,
            )
        else:
            gate_up = self._gemm(quantized, "w13", tiles, plan, x.shape[0])
            weight_amax, weight_denominator = (
                self.scales("w2") if self.nvfp4 else (None, None)
            )
            activated = swiglu_quantize(
                gate_up,
                gammas,
                self.gate_cap,
                self.up_cap,
                (rows, tiles[2 * m + 2 :], tiles[:m]),
                plan.tile,
                weight_amax,
                weight_denominator,
                bf16=self.bf16_activations,
            )
            del gate_up
            if self.nvfp4 and not self.bf16_activations:
                down_in = (*activated, None)
            else:
                down_in = activated[:2]
        down = self._gemm(down_in, "w2", tiles, plan, x.shape[0])
        # Each rank's fp32 combine is rounded once to bf16 before the all-reduce.
        out = combine(down, src2dst, self.topk, x.dtype)
        return out if self.ep_size == 1 else tensor_model_parallel_all_reduce(out)


class Inkling2MoE(nn.Module):
    def __init__(
        self, config, quant_format: QuantFormat = "mxfp8", prefix: str = ""
    ) -> None:
        super().__init__()
        assert config.n_shared_experts == 0
        self.gate = Inkling2Gate(config)
        experts_prefix = f"{prefix}.experts" if prefix else ""
        self.experts = Inkling2Experts(config, quant_format, prefix=experts_prefix)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """bf16 [T, H] -> bf16 [T, H], reduced over the expert-parallel group.
        Padding tokens (`is_padding` of the forward context) are routed to
        no expert and come out as 0."""
        x = x.contiguous()
        gate, experts = self.gate, self.experts
        plan = experts.plan(x.shape[0])
        is_padding = None
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            is_padding = get_forward_context().is_padding
        routing, quantized = route(
            x,
            gate.weight,
            gate.bias,
            gate.counters,
            experts.counts,
            gate.topk,
            gate.route_scale,
            experts.expert_bounds,
            plan,
            is_padding,
            quantize=not (experts.nvfp4 or experts.bf16_activations),
        )
        return experts(x, routing, quantized, plan)
