# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepGEMM MegaMoE experts for ZAYA (Blackwell), with staged inputs and
weight prefetch."""

import torch
from torch import nn
from transformers.models.zaya.configuration_zaya import ZayaConfig

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.triton_utils import triton
from vllm.utils.torch_utils import direct_register_custom_op

from .routing import _precomputed_routing


def _megamoe_layer(layer_name: str) -> "ZayaMegaMoE | None":
    if not layer_name:
        return None
    return get_forward_context().no_compile_layers[layer_name]


def _megamoe_prefetch_chunk(
    weight: torch.Tensor, scale: torch.Tensor, lanes: int
) -> int:
    """Bytes per bulk L2 prefetch when `lanes` lanes in all cover `weight`
    and `scale` (a power of two, at least 1 KiB)."""
    num_bytes = weight.numel() * weight.element_size()
    num_bytes += scale.numel() * scale.element_size()
    return max(triton.next_power_of_2(triton.cdiv(num_bytes, lanes)), 1024)


# With `--moe-backend deep_gemm_mega_moe`, batches of at least this many rows run
# as one DeepGEMM MegaMoE launch and smaller ones on the deep_gemm backend
# (MegaMoE is faster from 384 rows and slower at 24).
MEGAMOE_MIN_TOKENS = 384
# MegaMoE's scheduler hands out L1 tasks in pool order, which is expert order,
# so its first wave (74 two-SM clusters over 8 L1 N-clusters: about 5 m-blocks,
# one per expert from 384 rows with the top-1 routing's spread) streams the L1
# weights of the first experts while the rest of the GPU waits on dispatch. The
# router tail's idle SMs L2-prefetch these experts' L1 weights and scales
# (5 x 8.4 MB for ZAYA1-8B) ahead of the launch. 0 turns the prefetch off.
MEGAMOE_PREFETCH_EXPERTS = 5
# Bytes one router-tail program may prefetch, so that the prefetch ends within
# the row tiles; larger shares lengthen the router tail and MegaMoE waits.
MEGAMOE_PREFETCH_PROGRAM_BYTES = 2 << 20
# With MegaMoE, the post-attention norm writes the launch's MXFP8 rows and the
# router tail its expert ids and weights straight into MegaMoE's input buffer,
# bitwise as `prepare_megamoe_inputs` would, which then does not run.
MEGAMOE_STAGED_INPUTS = True
# Split the MegaMoE experts over the GPU's locality domains once loaded, each
# die's half of N in its own memory (`DeepGemmMegaMoEExperts.localize_weights`).
# Faster MoE layers; outputs bitwise unchanged.
MEGAMOE_LOCALIZE_WEIGHTS = True


def _moe_config_with_backend(backend: str):
    """`FusedMoEFactory(moe_config_cls=...)` that pins the layer's backend."""
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

    def make(**kwargs) -> FusedMoEConfig:
        kwargs["moe_backend"] = backend
        return FusedMoEConfig(**kwargs)

    return make


class ZayaMegaMoE(nn.Module):
    """Top-1 SiLU experts as one DeepGEMM MegaMoE launch from
    `MEGAMOE_MIN_TOKENS` rows up, else the block's FusedMoE (`fallback`).

    MegaMoE keeps its own MXFP8 copy of the experts (E4M3, one E8M0 scale per 32
    inputs), quantized from the BF16 checkpoint while loading, next to the
    fallback's weights (ZAYA1-8B: about 0.2 GB per layer, 8 GB in all). The expert
    numerics therefore depend on the batch size. One rank only: no TP, EP, DP or
    sequence-parallel sharding.
    """

    def __init__(
        self,
        config: ZayaConfig,
        vllm_config: VllmConfig,
        fallback: nn.Module,
        prefix: str,
    ):
        super().__init__()
        from vllm import envs
        from vllm.distributed import (
            get_ep_group,
            get_tensor_model_parallel_world_size,
        )
        from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
            MEGA_MOE_MXFP8,
            DeepGemmMegaMoEExperts,
            MegaMoEActivation,
        )

        if config.num_experts_per_tok != 1:
            raise ValueError("ZAYA MegaMoE runs top-1 experts only")
        if get_ep_group().world_size != 1 or (
            get_tensor_model_parallel_world_size() != 1
        ):
            raise ValueError("ZAYA MegaMoE runs on one rank (TP 1, no EP)")
        if envs.VLLM_BATCH_INVARIANT:
            raise ValueError(
                "ZAYA MegaMoE switches expert numerics with the batch size, "
                "which VLLM_BATCH_INVARIANT forbids"
            )
        scheduler = vllm_config.scheduler_config
        max_tokens = max(
            scheduler.max_num_batched_tokens,
            vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        )
        spec = vllm_config.speculative_config
        if spec is not None and spec.method in ("single_forward", "double_forward"):
            max_tokens += scheduler.max_num_seqs * config.single_forward["block_size"]
        self.mega = DeepGemmMegaMoEExperts(
            vllm_config,
            num_experts=config.num_experts,
            num_local_experts=config.num_experts,
            experts_start_idx=0,
            top_k=1,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            activation=MegaMoEActivation(),
            weight_format=MEGA_MOE_MXFP8,
            max_num_tokens=max_tokens,
            prefix=f"{prefix}.mega",
        )
        # A tuple keeps the fallback out of this module's children: the block
        # owns it and its weights
        self._fallback = (fallback,)
        # Set by the block when its norm and router tail can stage the inputs
        self.stage_inputs = False
        self.layer_name = f"{prefix}.dispatch"
        static = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static[self.layer_name] = self

    def forward(self, hidden_states: torch.Tensor, routing: torch.Tensor):
        # An opaque op, so that the row test runs per batch rather than once
        # per compiled range
        return torch.ops.vllm.zaya_megamoe(hidden_states, routing, self.layer_name)

    def dispatch(
        self, hidden_states: torch.Tensor, routing: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        if num_tokens < MEGAMOE_MIN_TOKENS:
            return self._fallback[0](hidden_states, routing)
        weights, ids = _precomputed_routing(hidden_states, routing, 1, False)
        # Rows routed to skip arrive as expert 0 with weight 0. MegaMoE leaves
        # the rows that the forward context's `is_padding` marks unrouted, so
        # The canvas rows must be covered by that mask
        # (`ZayaForCausalLM.forward`).
        prestaged = self.staged_inputs(num_tokens) is not None
        return self.mega(hidden_states, weights, ids, prestaged=prestaged)

    def staged_inputs(self, num_tokens: int):
        """MegaMoE's input views when the post-attention norm and the router
        tail stage a batch of `num_tokens` rows themselves (see
        `MEGAMOE_STAGED_INPUTS`); None when `prepare_megamoe_inputs` does.
        The norm, the router tail and `dispatch` all decide by this."""
        if (
            not (MEGAMOE_STAGED_INPUTS and self.stage_inputs)
            or num_tokens < MEGAMOE_MIN_TOKENS
        ):
            return None
        return self.mega.staged_inputs(num_tokens)

    def prefetch_weights(
        self, num_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The L1 weights and scales that the router tail L2-prefetches ahead
        of a launch of `num_tokens` rows (see `MEGAMOE_PREFETCH_EXPERTS`).
        Localized weights come as `[domains, experts, ...]`, one contiguous
        part per domain."""
        if not MEGAMOE_PREFETCH_EXPERTS or num_tokens < MEGAMOE_MIN_TOKENS:
            return None
        weight, scale = self.mega.l1_weights
        experts = min(MEGAMOE_PREFETCH_EXPERTS, scale.shape[0])
        if self.mega.localized:
            return weight[:, :experts], scale[:experts]
        return weight[:experts], scale[:experts]

    def load_bf16_experts(self, weight: torch.Tensor, shard_id: str) -> list[str]:
        """Quantize one stacked checkpoint shard (`[experts, rows, cols]`, `w1`
        gate, `w3` up or `w2` down) to MXFP8 into the MegaMoE copy; returns the
        parameter names it filled."""
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            _mxfp8_e4m3_quantize_torch,
        )

        if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(
                "ZAYA MegaMoE quantizes its MXFP8 experts from the BF16 "
                f"checkpoint, not from {weight.dtype}"
            )
        mega = self.mega
        param = "w2" if shard_id == "w2" else "w13"
        values = getattr(mega, f"{param}_weight")
        scales = getattr(mega, f"{param}_weight_scale")
        for expert_id, expert_weight in enumerate(weight):
            q, s = _mxfp8_e4m3_quantize_torch(expert_weight.to(values.device))
            for dst, src, name in (
                (values, q, f"{param}_weight"),
                (scales, s, f"{param}_weight_scale"),
            ):
                mega.weight_loader(dst, src, name, shard_id, expert_id)
        return [f"mega.{param}_weight", f"mega.{param}_weight_scale"]


def _zaya_megamoe(
    hidden_states: torch.Tensor, routing: torch.Tensor, layer_name: str
) -> torch.Tensor:
    layer = get_forward_context().no_compile_layers[layer_name]
    return layer.dispatch(hidden_states, routing)


def _zaya_megamoe_fake(
    hidden_states: torch.Tensor, routing: torch.Tensor, layer_name: str
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="zaya_megamoe",
    op_func=_zaya_megamoe,
    fake_impl=_zaya_megamoe_fake,
)


def _megamoe_staged_inputs(layer_name: str, num_tokens: int):
    megamoe = _megamoe_layer(layer_name)
    return None if megamoe is None else megamoe.staged_inputs(num_tokens)
