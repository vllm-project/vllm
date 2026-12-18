# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU sequence-parallel MoE backed by DeepSymm ``SymmBuffer``."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
from vllm.utils.import_utils import has_deep_symm_moe_tp
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.experts.xpu_moe import XPUExperts


_SymmBufferKey = tuple[int, int, torch.dtype, torch.dtype, int | None]


class DeepSymmSPMoEManager:
    """TP-level allgather+permute / unpermute+reduce-scatter manager backed by
    DeepSymm ``SymmBuffer``.

    Shares a single ``SymmBuffer`` per ``(hidden_size, num_topk,
    combine_reduce_type, dispatch_scale_dtype, dispatch_group_size)`` across
    MoE layers on the same TP device group.
    """

    def __init__(self, tp_group: Any, max_tokens_per_rank: int = 4096) -> None:
        self._tp_group = tp_group
        self._max_tokens_per_rank = max_tokens_per_rank
        self._sbufs: dict[_SymmBufferKey, Any] = {}

    def get_sbuf(
        self,
        hidden_size: int,
        num_topk: int,
        combine_reduce_type: torch.dtype = torch.bfloat16,
        dispatch_scale_dtype: torch.dtype = torch.float32,
        dispatch_group_size: int | None = None,
    ) -> Any:
        key: _SymmBufferKey = (
            hidden_size,
            num_topk,
            combine_reduce_type,
            dispatch_scale_dtype,
            dispatch_group_size,
        )
        sbuf = self._sbufs.get(key)
        if sbuf is None:
            from deep_symm.moe_tp import SymmBuffer

            sbuf = SymmBuffer(
                group=self._tp_group,
                num_max_tokens_per_rank=self._max_tokens_per_rank,
                hidden=hidden_size,
                num_topk=num_topk,
                combine_reduce_type=combine_reduce_type,
                dispatch_scale_dtype=dispatch_scale_dtype,
                dispatch_group_size=dispatch_group_size,
            )
            self._sbufs[key] = sbuf
        return sbuf

    def destroy(self) -> None:
        for sbuf in self._sbufs.values():
            if hasattr(sbuf, "destroy"):
                sbuf.destroy()
        self._sbufs.clear()


# Shared per TP device_group so MoE layers reuse SymmBuffer instances.
_DEEPSYMM_SP_MOE_MANAGERS: dict[object, DeepSymmSPMoEManager] = {}


def _get_deepsymm_sp_moe_manager(
    max_tokens_per_rank: int,
) -> DeepSymmSPMoEManager:
    tp_group = get_tp_group()
    key = tp_group.device_group
    manager = _DEEPSYMM_SP_MOE_MANAGERS.get(key)
    if manager is None:
        manager = DeepSymmSPMoEManager(
            tp_group=tp_group.device_group,
            max_tokens_per_rank=max_tokens_per_rank,
        )
        _DEEPSYMM_SP_MOE_MANAGERS[key] = manager
    elif not manager._sbufs and max_tokens_per_rank > manager._max_tokens_per_rank:
        manager._max_tokens_per_rank = max_tokens_per_rank
    return manager


def destroy_deepsymm_sp_moe_manager(device_group: object | None = None) -> None:
    """Release cached DeepSymm SPMoE ``SymmBuffer`` instances."""
    if device_group is None:
        for manager in _DEEPSYMM_SP_MOE_MANAGERS.values():
            manager.destroy()
        _DEEPSYMM_SP_MOE_MANAGERS.clear()
        return
    manager = _DEEPSYMM_SP_MOE_MANAGERS.pop(device_group, None)
    if manager is not None:
        manager.destroy()


class DeepSymmSPMoE:
    """Sequence-parallel MoE forward for XPU steps with sharded residuals.

    * Routing runs on the local 1/TP chunk through the layer's own router.
    * Routed experts use DeepSymm fused allgather+permute,
      ``XPUExperts.apply_experts``, and fused unpermute+reduce-scatter.
    * Replicated shared experts overlap with the combine receive hook when
      supported.
    """

    def __init__(
        self,
        experts: MoERunner,
        shared_experts: Any = None,
        prefix: str = "",
    ) -> None:
        vllm_config = get_current_vllm_config()
        self.experts = experts
        self.shared_experts = shared_experts
        self.tp_size = get_tensor_model_parallel_world_size()
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.max_tokens_per_rank = -(-max_tokens // self.tp_size)
        self._manager: DeepSymmSPMoEManager | None = None
        self._fused_experts: XPUExperts | None = None
        self._combine_has_recv_hook = False

        self.layer_name = f"{prefix}.xpu_sp_moe"
        static_forward_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_forward_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_forward_context[self.layer_name] = self

    def _check_supported(self) -> None:
        experts = self.experts
        unsupported = []
        if self.tp_size <= 1:
            unsupported.append("tp_size <= 1")
        if experts.gate is None:
            unsupported.append("router gate not held by the MoE runner")
        if getattr(experts, "_fse_fuse_gate", False):
            unsupported.append("fused shared-expert gate")
        if experts.routed_experts.quant_method.is_monolithic:
            unsupported.append("monolithic MoE kernel")
        if (
            experts.routed_input_transform is not None
            or experts.routed_output_transform is not None
        ):
            unsupported.append("routed input/output transform")
        if isinstance(experts.router, ZeroExpertRouter):
            unsupported.append("zero experts")
        moe_config = experts.moe_config
        if moe_config.dp_size > 1 or moe_config.pcp_size > 1:
            unsupported.append("DP/PCP-sharded MoE")
        if moe_config.ep_size not in (1, self.tp_size):
            unsupported.append(f"EP size {moe_config.ep_size} != TP size")
        if unsupported:
            raise NotImplementedError(
                f"{self.layer_name}: XPU SP MoE does not support "
                + ", ".join(unsupported)
            )

    def process_weights_after_loading(self) -> None:
        """Bind the DeepSymm SPMoE manager and layer XPUExperts once ready."""
        if self._manager is not None:
            return
        if not has_deep_symm_moe_tp():
            raise ImportError(
                f"{self.layer_name}: XPU sequence-parallel MoE requires "
                "deep_symm.moe_tp (install DeepSymm from "
                "https://github.com/intel/DeepSymm)."
            )
        self._check_supported()
        from vllm.model_executor.layers.fused_moe.experts.xpu_moe import (
            XPUExperts,
        )

        moe_kernel = self.experts.routed_experts.quant_method.moe_kernel
        fused_experts = moe_kernel.fused_experts if moe_kernel is not None else None
        assert isinstance(fused_experts, XPUExperts), (
            f"{self.layer_name}: XPU SP MoE requires XPUExperts, "
            f"got {type(fused_experts).__name__}"
        )
        if fused_experts.quant_config.use_mxfp4_w4a16:
            raise NotImplementedError(
                "DeepSymm SP MoE does not support MXFP4 W4A16 experts"
            )
        self._manager = _get_deepsymm_sp_moe_manager(self.max_tokens_per_rank)
        self._fused_experts = fused_experts
        from deep_symm.moe_tp import SymmBuffer

        self._combine_has_recv_hook = (
            "return_recv_hook"
            in inspect.signature(SymmBuffer.unpermute_reducescatter_fusion).parameters
        )

    def __call__(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        return torch.ops.vllm.xpu_sp_moe(hidden_states, input_ids, self.layer_name)

    def forward_impl(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None
    ) -> torch.Tensor:
        experts = self.experts
        routed_experts = experts.routed_experts
        routed_experts._ensure_moe_quant_config_init()

        assert experts.gate is not None
        router_logits, _ = experts.gate(hidden_states)
        topk_weights, topk_ids = experts.router.select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            topk_indices_dtype=routed_experts.quant_method.topk_indices_dtype,
            input_ids=input_ids,
        )

        hidden_dim = hidden_states.shape[-1]
        routed_input = hidden_states
        moe_hidden_dim = experts.moe_config.hidden_dim
        if (
            not routed_experts.quant_method.skip_forward_padding
            and moe_hidden_dim != hidden_dim
        ):
            routed_input = F.pad(hidden_states, (0, moe_hidden_dim - hidden_dim))

        routed_output, shared_output = self._forward_deepsymm(
            routed_input, topk_weights, topk_ids, hidden_states
        )
        routed_output = routed_output[..., :hidden_dim]

        scale = experts.routed_scaling_factor
        if scale != 1.0:
            if routed_output.dtype != torch.float16 or shared_output is None:
                routed_output *= scale
            else:
                shared_output *= 1.0 / scale

        if shared_output is None:
            return routed_output
        return routed_output + shared_output

    def _dispatch_deepsymm(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ):
        assert self._manager is not None and self._fused_experts is not None
        routed_experts = self.experts.routed_experts
        quant_config = self._fused_experts.quant_config
        expert_map = routed_experts.expert_map

        a1 = hidden_states
        if routed_experts.apply_router_weight_on_input:
            assert topk_ids.size(1) == 1, (
                "apply_router_weight_on_input is only implemented for topk=1"
            )
            a1 = a1 * topk_weights.to(a1.dtype)

        num_rows, hidden_size = a1.shape
        n_experts_per_token = topk_ids.size(1)
        total_rows = num_rows * self.tp_size

        a1q_scale = None
        if quant_config.quant_dtype is not None:
            input_sf = (
                quant_config.a1_gscale
                if quant_config.use_nvfp4_w4a4
                else quant_config.a1_scale
            )
            a1, a1q_scale = moe_kernel_quantize_input(
                a1,
                input_sf,
                quant_dtype=quant_config.quant_dtype,
                per_act_token_quant=quant_config.per_act_token_quant,
                block_shape=quant_config.block_shape,
                is_scale_swizzled=False,
                mx_alignment=quant_config.mx_alignment,
            )

        dispatch_hidden_size = a1.size(1)
        if quant_config.use_mxfp4_w4a4 and (
            a1.dtype != torch.float4_e2m1fn_x2
            or a1q_scale is None
            or a1q_scale.dtype != torch.float8_e8m0fnu
            or dispatch_hidden_size * 2 != hidden_size
        ):
            raise ValueError(
                "DeepSymm W4A4 dispatch requires packed MXFP4 activations "
                "and E8M0 scales"
            )

        needs_scale_gather = a1q_scale is not None and a1q_scale.numel() > 1
        if needs_scale_gather:
            assert a1q_scale is not None
            dispatch_group_size = hidden_size // a1q_scale.shape[-1]
            dispatch_scale_dtype = a1q_scale.dtype
        else:
            dispatch_group_size = None
            dispatch_scale_dtype = torch.float32

        sbuf = self._manager.get_sbuf(
            hidden_size,
            n_experts_per_token,
            combine_reduce_type=hidden_states.dtype,
            dispatch_scale_dtype=dispatch_scale_dtype,
            dispatch_group_size=dispatch_group_size,
        )

        dispatch_num_experts = (
            self.experts.moe_config.num_local_experts
            if expert_map is not None
            else routed_experts.global_num_experts
        )

        remapped_hidden_states = torch.empty(
            (total_rows * n_experts_per_token, dispatch_hidden_size),
            dtype=a1.dtype,
            device=a1.device,
        )

        if needs_scale_gather:
            assert a1q_scale is not None
            _, a1q_scale, symm_handle = sbuf.allgather_local_permute_fusion_with_scale(
                hidden_shard=a1,
                topk_idx=topk_ids,
                topk_weights=topk_weights,
                num_experts=dispatch_num_experts,
                remap_hidden_states=remapped_hidden_states,
                scale=a1q_scale,
                expert_map=expert_map,
            )
        else:
            _, symm_handle = sbuf.allgather_local_permute_fusion(
                hidden_shard=a1,
                topk_idx=topk_ids,
                topk_weights=topk_weights,
                num_experts=dispatch_num_experts,
                remap_hidden_states=remapped_hidden_states,
                expert_map=expert_map,
            )

        return remapped_hidden_states, a1q_scale, sbuf, symm_handle

    def _forward_deepsymm(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts_input: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert self._manager is not None and self._fused_experts is not None, (
            f"{self.layer_name}: process_weights_after_loading was not called"
        )
        routed_experts = self.experts.routed_experts
        remapped_hidden_states, a1q_scale, sbuf, symm_handle = self._dispatch_deepsymm(
            hidden_states, topk_weights, topk_ids
        )
        expert_output_shape = (
            remapped_hidden_states.size(0),
            hidden_states.size(-1),
        )
        if is_workspace_manager_initialized():
            (expert_output,) = current_workspace_manager().get_simultaneous(
                (expert_output_shape, hidden_states.dtype),
            )
        else:
            expert_output = torch.empty(
                expert_output_shape,
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
        self._fused_experts.apply_experts(
            output=expert_output,
            hidden_states=remapped_hidden_states,
            w1=routed_experts.w13_weight,
            w2=routed_experts.w2_weight,
            rows_per_expert=symm_handle.rows_per_expert,
            num_tokens=hidden_states.size(0) * self.tp_size,
            topk=topk_ids.size(-1),
            activation=routed_experts.activation,
            expert_map=routed_experts.expert_map,
            a1q_scale=a1q_scale,
            a2_scale=self._fused_experts.a2_scale,
        )
        output = torch.empty_like(hidden_states)
        if not self._combine_has_recv_hook:
            sbuf.unpermute_reducescatter_fusion(
                expert_output=expert_output,
                handle=symm_handle,
                output=output,
            )
            return output, self._run_shared_experts(shared_experts_input)
        _, recv_hook = sbuf.unpermute_reducescatter_fusion(
            expert_output=expert_output,
            handle=symm_handle,
            output=output,
            return_recv_hook=True,
        )
        shared_output = self._run_shared_experts(shared_experts_input)
        recv_hook()
        return output, shared_output

    def _run_shared_experts(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if self.shared_experts is None:
            return None
        return self.shared_experts(hidden_states)


def _xpu_sp_moe(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor | None,
    layer_name: str,
) -> torch.Tensor:
    sidecar = get_forward_context().no_compile_layers[layer_name]
    assert isinstance(sidecar, DeepSymmSPMoE)
    return sidecar.forward_impl(hidden_states, input_ids)


def _xpu_sp_moe_fake(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor | None,
    layer_name: str,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="xpu_sp_moe",
    op_func=_xpu_sp_moe,
    fake_impl=_xpu_sp_moe_fake,
)


def init_sp_moes(model: torch.nn.Module) -> None:
    """Finalize every ``DeepSymmSPMoE`` held as ``sp_moe`` by a module."""
    for module in model.modules():
        sidecar = getattr(module, "sp_moe", None)
        if isinstance(sidecar, DeepSymmSPMoE):
            sidecar.process_weights_after_loading()
