# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 mixture-of-experts layer (routed experts only, NVFP4 or MXFP8).

Experts are sharded contiguously over the TP group (EP size = TP size); each
rank returns the full all-reduced bf16 output. Checkpoint names under
`model.llm.layers.N.mlp` map 1:1 to parameters, kept in the checkpoint's
layout.
"""

from typing import Literal

import torch
from torch import nn

import vllm.envs as envs
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs

from .ops import nvfp4_bmm, triton_bmm
from .ops.activation import swiglu_quantize
from .ops.moe import NUM_COUNTERS, combine, route
from .ops.nvfp4 import nvfp4_quantize

QuantFormat = Literal["nvfp4", "mxfp8"]


def _bf16_activations(quant_format: QuantFormat) -> bool:
    """Whether experts of `quant_format` run on bf16 activations (W4A16 /
    W8A16) rather than quantizing them as the checkpoint's
    hf_quant_config.json declares (what NVIDIA Blackwell runs).

    On RDNA4, bf16 is as fast and closer to the bf16 reference. On MI300/MI350,
    MXFP8 experts quantize: gfx950's scaled MFMA takes MXFP8 (E8M0 scales per
    32 values), and gfx942's MXFP8 GEMM still beats bf16 activations. NVFP4
    (E4M3 scales per 16) has no such MFMA, so its experts stay on bf16.
    VLLM_INKLING2_ROCM_ACT_QUANT=1 quantizes every expert, =0 none.
    """
    override = envs.VLLM_INKLING2_ROCM_ACT_QUANT
    if override is not None:
        return not override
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


class Inkling2Experts(nn.Module):
    def __init__(self, config, quant_format: QuantFormat = "mxfp8") -> None:
        super().__init__()
        self.nvfp4 = quant_format == "nvfp4"
        self.a16 = _bf16_activations(quant_format)
        self.ep_rank = get_tensor_model_parallel_rank()
        self.ep_size = get_tensor_model_parallel_world_size()
        assert config.n_routed_experts % self.ep_size == 0
        self.num_experts = config.n_routed_experts // self.ep_size
        self.topk = config.num_experts_per_tok
        self.gate_cap = config.mlp_gate_softcap
        self.up_cap = config.mlp_up_softcap
        hidden, inter = config.hidden_size, config.intermediate_size
        self.hidden_size, self.intermediate_size = hidden, inter
        # The checkpoint's layouts: NVFP4 packs two e2m1 values per byte with
        # an e4m3 scale per 16 and a per-expert outer scale (amax over a
        # shared denominator); MXFP8 has a ue8m0 scale per 32.
        pack, group = (2, 16) if self.nvfp4 else (1, 32)
        weight_dtype = torch.uint8 if self.nvfp4 else torch.float8_e4m3fn
        scale_dtype = torch.float8_e4m3fn if self.nvfp4 else torch.uint8
        for name, (n, k) in (("w13", (2 * inter, hidden)), ("w2", (hidden, inter))):
            self._register(f"{name}_weight", (n, k // pack), weight_dtype)
            self._register(f"{name}_weight_scale", (n, k // group), scale_dtype)
            if self.nvfp4:
                self._register(f"{name}_weight_amax", (), torch.float32)
                param = nn.Parameter(
                    torch.empty(1, dtype=torch.float32), requires_grad=False
                )
                set_weight_attrs(param, {"weight_loader": default_weight_loader})
                self.register_parameter(f"{name}_weight_outer_scale_denominator", param)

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

    def plan(self, tokens: int) -> triton_bmm.ExpertPlan:
        return triton_bmm.expert_plan(tokens, self.topk, self.num_experts)

    def process_weights_after_loading(self) -> None:
        if self.nvfp4 and self.a16:
            # Each expert's outer weight scale, for the bf16-activation GEMMs.
            for name in ("w13", "w2"):
                amax, denominator = self.scales(name)
                setattr(self, f"{name}_expert_scale", amax.data / denominator.data)

    def scales(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Outer scale amax and denominator of a projection's NVFP4 weights."""
        return (
            getattr(self, f"{name}_weight_amax"),
            getattr(self, f"{name}_weight_outer_scale_denominator"),
        )

    def _gemm(self, quantized, name: str, tiles, plan, tokens: int) -> torch.Tensor:
        if self.a16:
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
        if self.a16:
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
            bf16=self.a16,
        )
        del gate_up
        down_in: tuple[torch.Tensor | None, ...]
        if self.a16:
            down_in = (activated[0], None)
        elif self.nvfp4:
            values, block_scales, row_scale = activated
            down_in = (values, block_scales, row_scale, None)
        else:
            down_in = activated[:2]
        down = self._gemm(down_in, "w2", tiles, plan, x.shape[0])
        # Each rank's fp32 combine is rounded once to bf16 before the all-reduce.
        out = combine(down, src2dst, self.topk, x.dtype)
        return out if self.ep_size == 1 else tensor_model_parallel_all_reduce(out)


class Inkling2MoE(nn.Module):
    def __init__(self, config, quant_format: QuantFormat = "mxfp8") -> None:
        super().__init__()
        assert config.n_shared_experts == 0
        self.gate = Inkling2Gate(config)
        self.experts = Inkling2Experts(config, quant_format)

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
            quantize=not (experts.nvfp4 or experts.a16),
        )
        return experts(x, routing, quantized, plan)
