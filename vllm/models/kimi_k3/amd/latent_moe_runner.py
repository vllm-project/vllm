# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterMxfp4Experts,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
    MoERunner,
    _layer_name_type,
    _resolve_layer_name,
    get_layer_from_name,
)
from vllm.model_executor.layers.quantization.online.fp8 import Fp8PtpcOnlineLinearMethod
from vllm.model_executor.layers.quantization.online.mxfp4 import Mxfp4OnlineLinearMethod
from vllm.model_executor.utils import refill_derived
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.models.kimi_k3.amd.linear import KimiRoutedInputLinear

logger = init_logger(__name__)


class ROCmLatentMoERunner(MoERunner):
    """MoE runner for latent MoE with a replicated routed up-projection.

    Mirrors CUDA's LatentMoERunner, but currently only the up projection
    -sharded path is implemented. (Tier 2)

    Native path: the replicated up-proj produces the full hidden dim on every
    rank, so the base runner combines routed + shared correctly at any TP size.
    """

    merged_front_core: (
        Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None
    ) = None

    def __init__(
        self,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        transform = self.routed_output_transform
        up_proj = getattr(transform, "up_proj", None)
        tp_size = get_tensor_model_parallel_world_size()

        self._up_proj_preshard = bool(getattr(transform, "row_sharded", False))
        self._up_proj_shard_size = 0
        self._tail_shardable = (
            up_proj is not None
            and tp_size > 1
            and (self._up_proj_preshard or up_proj.weight.shape[0] % tp_size == 0)
            and self._shared_experts is not None
            and not self.moe_config.is_sequence_parallel
            and self.routed_scaling_factor == 1.0
        )
        if self._tail_shardable:
            assert up_proj is not None
            self._up_proj_shard_size = (
                up_proj.weight.shape[0]
                if self._up_proj_preshard
                else up_proj.weight.shape[0] // tp_size
            )
        else:
            logger.warning_once(
                "K3 latent-MoE tail is not shardable under this config, "
                "falling back to the replicated up-projection.",
                scope="global",
            )
        self._logged_sharded_tail = False
        self._quantized_routed_input: bool | None = None
        self._w_tail: torch.Tensor | None = None

    def fuse_shared_down_proj_into_tail(self, shared_mlp: torch.nn.Module) -> bool:
        """Run the shared-expert act + down proj and a K-sharded up proj as one GEMM.

        Each rank computes [act(gate_up) | latent[:, k0:k0+k]] @ [down | up_k].T,
        a full-width partial that the final all-reduce sums like the unfused
        shared partial + up-proj shard. Needs the full (not row-presharded)
        up-proj weight.
        """
        if not self._tail_shardable or self._up_proj_preshard:
            return False
        transform = self.routed_output_transform
        assert transform is not None
        up_proj = transform.up_proj
        down_proj = shared_mlp.down_proj
        latent_size = up_proj.weight.shape[1]
        tp_size = self.moe_config.tp_size
        if (
            latent_size % tp_size != 0
            or up_proj.weight.dtype != torch.bfloat16
            or down_proj.weight.dtype != torch.bfloat16
        ):
            return False
        k = latent_size // tp_size
        k0 = get_tensor_model_parallel_rank() * k
        act_fn = shared_mlp.act_fn
        n_down = down_proj.weight.shape[1]

        def pack_gate_up(gate_up: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
            return torch.cat(
                [act_fn.forward_native(gate_up), latent[:, k0 : k0 + k]], dim=-1
            )

        def pack_activated(x: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
            # The merged front's epilogue already applied the activation.
            return torch.cat([x.to(latent.dtype), latent[:, k0 : k0 + k]], dim=-1)

        # Refilled in place on reload so captured graphs keep the address;
        # down_proj's weight becomes a view so reloads write through it.
        w_tail = refill_derived(
            self,
            "_w_tail",
            torch.cat(
                [down_proj.weight.data, up_proj.weight.data[:, k0 : k0 + k]], dim=1
            ).contiguous(),
        )
        down_proj.weight.data = w_tail[:, :n_down]
        self._tail_n_down = n_down
        self._tail_pack = act_fn.maybe_compile(pack_gate_up)
        self._tail_pack_activated = act_fn.maybe_compile(pack_activated)
        shared_mlp.down_proj_fused_into_tail = True
        return True

    def _shard_up_proj_tail(
        self,
        fused_output: torch.Tensor,
        shared_output: torch.Tensor,
        trunc_size: int | None,
    ) -> torch.Tensor:
        """Tier 2: column-parallel up-projection folded into the final reduce."""
        if not self._logged_sharded_tail:
            self._logged_sharded_tail = True
            logger.info_once(
                "Kimi-K3 latent-MoE tail: up-projecting only this rank's "
                "hidden shard into the shared output.",
                scope="global",
            )

        transform = self.routed_output_transform
        assert transform is not None

        latent = tensor_model_parallel_all_reduce(fused_output)
        if transform.norm is not None:
            latent = transform.norm(latent)

        if self._w_tail is not None:
            pack = (
                self._tail_pack_activated
                if shared_output.shape[-1] == self._tail_n_down
                else self._tail_pack
            )
            a = pack(shared_output, latent)
            if rocm_aiter_ops.is_tgemm_enabled():
                from aiter.tuned_gemm import tgemm

                out = tgemm.mm(a, self._w_tail)
            else:
                out = torch.nn.functional.linear(a, self._w_tail)
            return self._maybe_reduce_final_output(
                out, trunc_size, output_is_reduced=False
            )

        shard_size = self._up_proj_shard_size
        shard_start = get_tensor_model_parallel_rank() * shard_size
        weight = transform.up_proj.weight
        up_proj_shard = (
            weight
            if self._up_proj_preshard
            else weight.narrow(0, shard_start, shard_size)
        )
        hidden_shard = shared_output.narrow(-1, shard_start, shard_size)

        # hidden_shard += latent @ up_proj_shard.T, accumulated in the GEMM's
        # beta-add epilogue so folding in the shared partial costs no kernel.
        hidden_shard.addmm_(latent, up_proj_shard.t())

        return self._maybe_reduce_final_output(
            shared_output, trunc_size, output_is_reduced=False
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._tail_shardable and not self._fused_output_is_reduced:
            return self._fused_forward(
                hidden_states, router_logits, input_ids, shared_experts_input
            )
        return super().forward(
            hidden_states, router_logits, input_ids, shared_experts_input
        )

    def _fused_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        # The modular kernel is selected after weight loading. Resolve its
        # compatible prepare adapter once, during warmup before graph capture.
        if self._quantized_routed_input is None:
            self._quantized_routed_input = enable_quantized_routed_input(self)
        transform = self.routed_input_transform
        defer_projection = (
            self._quantized_routed_input
            and shared_experts_input is None
            and transform is not None
            and transform._token_group is not None
            and hidden_states.shape[0] >= transform.min_sharded_tokens
            and hidden_states.dtype == torch.bfloat16
        )
        # When the caller pre-applies the routed input transform outside the
        # runner (e.g. to overlap it on a separate stream), it passes the
        # already-transformed routed input as ``hidden_states`` and the original
        # hidden states as ``shared_experts_input``; skip the transform then.
        if defer_projection:
            shared_experts_input = hidden_states
            og_hidden_dim_pre_xform: int | None = self.moe_config.hidden_dim
            og_hidden_dim_post_xform: int | None = hidden_states.shape[-1]
        elif shared_experts_input is None:
            hidden_states, shared_experts_input = self.apply_routed_input_transform(
                hidden_states
            )

        if not defer_projection:
            hidden_states, og_hidden_dim_pre_xform, og_hidden_dim_post_xform = (
                self._maybe_pad_hidden_states(
                    shared_experts_input,
                    hidden_states,
                )
            )

        result = self._forward_entry(
            hidden_states,
            router_logits,
            shared_experts_input,
            input_ids,
            self._encode_layer_name(),
            self.moe_config.hidden_dim_unpadded
            if defer_projection or self._quant_method.has_unpadded_output
            else 0,
        )

        shared_output, fused_output = cast(tuple[torch.Tensor, torch.Tensor], result)

        if og_hidden_dim_pre_xform is not None:
            fused_output = fused_output[..., :og_hidden_dim_pre_xform]

        result = self._shard_up_proj_tail(
            fused_output, shared_output, og_hidden_dim_post_xform
        )

        return self._maybe_add_zero_expert_output(result)

    def forward_merged_front(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shared_output, fused_output = torch.ops.vllm.kimi_k3_moe_front(
            hidden_states, self._encode_layer_name(), self.moe_config.hidden_dim
        )
        result = self._shard_up_proj_tail(fused_output, shared_output, None)
        return self._maybe_add_zero_expert_output(result)


class KimiLatentAiterExperts(AiterMxfp4Experts):
    def output_hidden_dim(self, hidden_dim: int) -> int:
        # Input may still be in model space when prepare owns the projection.
        return self.moe_config.hidden_dim

    def moe_problem_size(self, a1, w1, w2, topk_ids):
        experts, rows, intermediate, width, topk = super().moe_problem_size(
            a1, w1, w2, topk_ids
        )
        if a1.dtype == torch.float4_e2m1fn_x2:
            width *= 2
        return experts, rows, intermediate, width, topk


class KimiLatentPrepare(MoEPrepareAndFinalizeNoDPEPModular):
    def __init__(self, projection: "KimiRoutedInputLinear"):
        self.projection = projection

    def prepare(
        self,
        a1,
        topk_weights,
        topk_ids,
        num_experts,
        expert_map,
        apply_router_weight_on_input,
        quant_config,
        defer_input_quant=False,
    ):
        if a1.shape[-1] == self.projection.input_size:
            assert a1.shape[0] >= self.projection.min_sharded_tokens
            assert not apply_router_weight_on_input
            values, scales = self.projection.forward_quantized(a1)
            return values, scales, None, None, None
        return super().prepare(
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant,
        )


def enable_quantized_routed_input(runner) -> bool:
    """Use the existing modular prepare/scale interface for Kimi A4 prefill."""
    # linear.py imports this module, so import the layer class here.
    from vllm.models.kimi_k3.amd.linear import KimiRoutedInputLinear

    projection = runner.routed_input_transform
    if (
        not isinstance(projection, KimiRoutedInputLinear)
        or projection._token_group is None
        # These methods return BF16 activations. Their existing A4 quantization
        # can happen on the local token shard before gathering values/scales.
        or (
            projection.weight.dtype != torch.bfloat16
            and not isinstance(
                projection.quant_method,
                (Mxfp4OnlineLinearMethod, Fp8PtpcOnlineLinearMethod),
            )
        )
        or get_current_vllm_config().lora_config is not None
        or runner.routed_experts.activation != MoEActivation.SITU
        or not rocm_aiter_ops.is_fused_moe_situv2_enabled()
        or rocm_aiter_ops.is_fused_moe_situv2_gate_up_interleaved()
        or runner.routed_experts.apply_router_weight_on_input
    ):
        return False
    method = runner._quant_method
    kernel = getattr(method, "moe_kernel", None)
    if (
        kernel is None
        or type(kernel.fused_experts) is not AiterMxfp4Experts
        or type(kernel.prepare_finalize) is not MoEPrepareAndFinalizeNoDPEPModular
        or kernel.fused_experts.post_gemm2_hook is not None
        or runner.moe_config.hidden_dim != projection.output_size
        or runner.moe_config.hidden_dim_unpadded != projection.output_size
    ):
        return False
    method.moe_kernel = FusedMoEKernel(
        KimiLatentPrepare(projection),
        KimiLatentAiterExperts(
            kernel.fused_experts.moe_config, kernel.fused_experts.quant_config
        ),
    )
    return True


def _kimi_k3_moe_front(
    hidden_states: torch.Tensor, layer_name: _layer_name_type, latent_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    runner = get_layer_from_name(_resolve_layer_name(layer_name))
    assert isinstance(runner, ROCmLatentMoERunner)
    assert runner.merged_front_core is not None
    return runner.merged_front_core(hidden_states)


def _kimi_k3_moe_front_fake(
    hidden_states: torch.Tensor, layer_name: _layer_name_type, latent_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(hidden_states), hidden_states.new_empty(
        (hidden_states.shape[0], latent_size)
    )


direct_register_custom_op(
    op_name="kimi_k3_moe_front",
    op_func=_kimi_k3_moe_front,
    fake_impl=_kimi_k3_moe_front_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)
