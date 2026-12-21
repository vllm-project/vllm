# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo feed-forward layers: the dense ReLU² MLP and the MoE with a per-expert
output RMSNorm before the top-k sum, plus a shared expert."""

from collections.abc import Iterable

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed.communication_op import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.model_executor.layers.activation import ReLUSquaredActivation
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    MoERunner,
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    DeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    HummingGroupedExperts,
    HummingIndexedExperts,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
    TrtLlmMxfp4ExpertsModularBase,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.post_expert_norm import (
    fused_post_expert_finalize,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter
from vllm.utils.multi_stream_utils import maybe_execute_in_parallel
from vllm.utils.torch_utils import aux_stream

from ..configs import ErgoConfig
from .norm import ErgoNormScale
from .ops.sm90.tp8_fastpath import (
    clear_direct_w2_out,
    pack_routes_safe,
    set_direct_w2_out,
    tp8_direct_symm_buffers,
    tp8_fused_ar_finalize_residual_norm,
    tp8_fused_finalize_norm_enabled,
    tp8_shared_overlap_enabled,
    tp8_zerocopy_ar_enabled,
    tp8_zerocopy_ar_kth,
)


def non_expert_linear_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Pre-quantized Ergo MXFP8 checkpoints only quantize routed experts;
    attention, dense FFN and shared-expert linears stay BF16 even though
    `config.json` omits `ignored_layers`."""
    if isinstance(quant_config, ModelOptMxFp8Config):
        return None
    return quant_config


class ErgoSharedExpert(nn.Module):
    """The TP-sharded ReLU² shared expert of a MoE layer, before its output
    norm."""

    def __init__(
        self,
        config: ErgoConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        assert config.shared_intermediate_size is not None
        self.up_proj = ColumnParallelLinear(
            config.hidden_size,
            config.shared_intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up_proj",
        )
        self.down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            config.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = ReLUSquaredActivation()

    def forward(self, x: torch.Tensor | QuantizedActivation) -> torch.Tensor:
        up, _ = self.up_proj(x)
        act = self.act_fn(up)
        if getattr(self, "_sm90_sd_publish", False):
            sd_up = getattr(self, "_sm90_sd_unpooler", None)
            sd_sc = getattr(self, "_sm90_sd_scratch", None)
            if (
                sd_up is not None
                and sd_sc is not None
                and getattr(sd_up, "min_m", 1) <= act.shape[0] <= sd_up.max_m
                and act.dtype == torch.bfloat16
            ):
                out = sd_up.run(
                    act if act.is_contiguous() else act.contiguous(),
                    sd_sc[: act.shape[0]],
                )
                self._sm90_sd_was_published = True
                return out
        output, _ = self.down_proj(act)
        return output


class ErgoMLP(nn.Module):
    """Dense ReLU² FFN of the leading layers of MoE models."""

    def __init__(
        self,
        config: ErgoConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        assert config.first_dense_intermediate_size is not None
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            # Reduced at the block boundary, or reduce-scattered.
            reduce_results=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down",
        )
        self.act_fn = ReLUSquaredActivation()

    def forward(self, x: torch.Tensor, sequence_parallel: bool) -> torch.Tensor:
        """Under sequence parallelism `x` and the output are token shards;
        otherwise the output is TP-partial."""
        if sequence_parallel:
            x = sp_all_gather(x)
        up, _ = self.up(x)
        output, _ = self.down(self.act_fn(up))
        return sp_reduce_scatter(output) if sequence_parallel else output


class ErgoMoE(nn.Module):
    """Sigmoid-routed ReLU² experts plus a tensor-parallel shared expert.
    Each expert's output is RMS-normalized with its own scale before the
    weighted sum."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: ErgoConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        num_experts = config.num_experts
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        if not config.moe_expert_output_rms_norm:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=true")
        self.eps = config.rms_norm_eps
        parallel_config = vllm_config.parallel_config
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe
        enable_eplb = parallel_config.enable_eplb
        if parallel_config.enable_elastic_ep:
            # A reconfigured experts kernel would drop the per-expert norm hook.
            raise NotImplementedError("Ergo does not support elastic EP yet.")
        self.n_logical_experts = num_experts
        self.n_redundant_experts = (
            parallel_config.eplb_config.num_redundant_experts if enable_eplb else 0
        )
        self.n_physical_experts = num_experts + self.n_redundant_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor or 1.0
        is_prequant_experts = isinstance(
            vllm_config.quant_config, (Mxfp4Config, ModelOptMxFp8Config)
        )

        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.gate",
        )
        self.router_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        self.experts: MoERunner = FusedMoEFactory(
            num_experts=num_experts,
            top_k=self.top_k,
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=True,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.experts",
            scoring_func="sigmoid",
            e_score_correction_bias=self.router_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_scale_mode=RoutedScaleMode.ROUTER,
            activation="relu2_no_mul",
            is_sequence_parallel=self.is_sequence_parallel,
            ckpt_names=("up_proj", "down_proj", None),
            router_logits_dtype=torch.float32,
            enable_eplb=enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            # The reference runs its MXFP8 and MXFP4 experts on MXFP8
            # activations.
            qat_activation_key=kMxfp8Dynamic if is_prequant_experts else None,
            # Pre-quantized experts are stored `[E, out, in]`, others `[E, in, out]`.
            is_fused_checkpoint_transposed=not is_prequant_experts,
        )
        routed_experts = self.experts.routed_experts
        moe_parallel = routed_experts.moe_config.moe_parallel_config
        # Without EP the experts are TP-sharded and their rows partial: the
        # hook all-reduces them with the shared expert's before the norm.
        self.tp_experts = moe_parallel.tp_size > 1
        if self.tp_experts:
            if moe_parallel.dp_size > 1 or self.is_sequence_parallel:
                raise NotImplementedError(
                    "Ergo's TP-sharded experts need DP=1 without sequence "
                    "parallelism; enable expert parallelism instead."
                )
            routed_experts.moe_config.skip_final_all_reduce = True
        # Experts sharded over the TP group without all2all leave their sum, and
        # the shared expert's, to the block boundary.
        self.partial_outputs = (
            moe_parallel.use_ep
            and not moe_parallel.use_all2all_kernels
            and not self.is_sequence_parallel
        )
        if self.partial_outputs:
            routed_experts.moe_config.skip_final_all_reduce = True
        self._tp_shared: torch.Tensor | None = None
        self._tp_shared_pending: bool = False
        self._tp_boundary_ctx: tuple | None = None
        self._tp_boundary_out: tuple[torch.Tensor, torch.Tensor] | None = None
        self.n_local_physical_experts = routed_experts.local_num_experts
        # Logical expert of each local slot in the initial EPLB arrangement.
        physical_to_logical = EplbState.build_initial_global_physical_to_logical_map(
            num_experts, self.n_redundant_experts
        )
        expert_map = routed_experts.expert_map
        local_physical = (
            range(self.n_physical_experts)
            if expert_map is None
            # Remote experts (-1) sort first, then local slots in order.
            else expert_map.argsort()[-self.n_local_physical_experts :].tolist()
        )
        local_logical = [physical_to_logical[p] for p in local_physical]
        # One row per local expert slot, on the routed experts so that EPLB
        # moves it with the expert weights.
        expert_output_norm_scale = nn.Parameter(
            torch.empty(
                self.n_local_physical_experts, hidden_size, dtype=torch.float32
            ),
            requires_grad=False,
        )
        set_weight_attrs(
            expert_output_norm_scale,
            {
                "weight_loader": lambda param, weight: default_weight_loader(
                    param, weight[local_logical]
                )
            },
        )
        routed_experts.register_parameter(
            "expert_output_norm_scale", expert_output_norm_scale
        )
        # TP-sharded: its output is reduced before the norm, which needs
        # whole rows, together with the routes' when the experts are too.
        # Otherwise it overlaps the routed experts on the aux stream and is
        # reduced after them.
        self.shared_expert = ErgoSharedExpert(
            config,
            non_expert_linear_quant_config(vllm_config.quant_config),
            prefix=f"{prefix}.shared_expert",
            reduce_results=False,
        )
        self._aux_stream = (
            None if envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM else aux_stream()
        )
        self._events = (torch.cuda.Event(), torch.cuda.Event())
        self.shared_expert_output_norm = ErgoNormScale(hidden_size)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, weight in weights:
            if name.startswith(("up_proj", "down_proj")):
                # Stacked `[E, ...]` routed experts and their scales.
                experts_loaded = self.experts.load_weights([(name, weight)])
                loaded.update(f"experts.{n}" for n in experts_loaded)
                continue
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        return loaded

    def process_weights_after_loading(self) -> None:
        quant_method = self.experts.routed_experts.quant_method
        moe_kernel = getattr(quant_method, "moe_kernel", None)
        experts = None if moe_kernel is None else moe_kernel.fused_experts
        hookable = (
            DeepGemmExperts,
            HummingGroupedExperts,
            HummingIndexedExperts,
            MarlinExperts,
            TritonExperts,
            TrtLlmMxfp4ExpertsModularBase,
        )
        if not isinstance(experts, hookable):
            raise NotImplementedError(
                "Ergo normalizes every route before the top-k sum, which needs "
                "DeepGEMM, Humming, Marlin, Triton or TRTLLM-Gen MXFP4 experts; got "
                f"{type(experts).__name__} from {type(quant_method).__name__}."
            )
        experts.post_gemm2_hook = self._finalize_routes

    def _finalize_routes(
        self, unfinalized: UnfinalizedMoEOutput, output: torch.Tensor
    ) -> None:
        routed_experts = self.experts.routed_experts
        routed = unfinalized.gemm2_permuted
        permuted_idx: torch.Tensor | None = unfinalized.expanded_idx_to_permuted_idx
        if self.tp_experts:
            if self._tp_shared_pending:
                torch.cuda.current_stream().wait_event(self._events[1])
                self._tp_shared_pending = False
            assert self._tp_shared is not None
            if (
                self._tp_boundary_ctx is not None
                and tp8_fused_finalize_norm_enabled()
                and unfinalized.topk_ids is not None
            ):
                res_out = tp8_fused_ar_finalize_residual_norm(
                    routed,
                    permuted_idx,
                    self._tp_shared,
                    routed_experts.expert_output_norm_scale,
                    self.shared_expert_output_norm.scale,
                    unfinalized.expert_weights,
                    unfinalized.topk_ids,
                    *self._tp_boundary_ctx,
                )
                if res_out is not None:
                    self._tp_boundary_out = res_out
                    return
            zc_out = (
                tp8_zerocopy_ar_kth(
                    routed,
                    permuted_idx,
                    self._tp_shared,
                    self.top_k,
                    unfinalized.topk_ids,
                )
                if tp8_zerocopy_ar_enabled()
                else None
            )
            if zc_out is not None:
                routed, self._tp_shared = zc_out
                permuted_idx = None
            else:
                packed = pack_routes_safe(
                    routed,
                    permuted_idx,
                    self._tp_shared,
                    self.top_k,
                    unfinalized.topk_ids,
                )
                rows = tensor_model_parallel_all_reduce(packed)
                self._tp_shared = rows[-1]
                routed, permuted_idx = rows[:-1].transpose(0, 1), None
        fused_post_expert_finalize(
            routed,
            routed_experts.expert_output_norm_scale,
            unfinalized.expert_weights,
            self.eps,
            0.0,
            False,
            output,
            topk_ids=unfinalized.topk_ids,
            expert_map=routed_experts.expert_map,
            permuted_idx=permuted_idx,
            round_routes=True,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The routed output and the shared expert's output before its norm,
        which the block boundary applies; TP-partial with `partial_outputs`."""
        if self.tp_experts:
            # Overlap shared_expert on aux_stream, synced inside _finalize_routes.
            aux = self._aux_stream
            if (
                aux is not None
                and tp8_shared_overlap_enabled()
                and x.shape[0] <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
            ):
                from vllm.compilation.breakable_cudagraph import (
                    BreakableCUDAGraphCapture,
                )

                if BreakableCUDAGraphCapture.is_active():
                    aux = None
            else:
                aux = None
            symm_pair = (
                tp8_direct_symm_buffers(x.shape[0], self.top_k, x.shape[-1], x.dtype)
                if (
                    self._tp_boundary_ctx is not None
                    and tp8_fused_finalize_norm_enabled()
                )
                else None
            )
            symm_routed, symm_shared = (
                symm_pair if symm_pair is not None else (None, None)
            )
            if symm_shared is not None:
                self.shared_expert.down_proj._sm90_direct_out = symm_shared
            try:
                if aux is not None:
                    cur = torch.cuda.current_stream()
                    self._events[0].record(cur)
                    with torch.cuda.stream(aux):
                        self._events[0].wait(aux)
                        self._tp_shared = self.shared_expert(x)
                        self._tp_shared.record_stream(cur)
                        self._events[1].record(aux)
                    self._tp_shared_pending = True
                else:
                    self._tp_shared = self.shared_expert(x)
                    self._tp_shared_pending = False
            finally:
                if symm_shared is not None:
                    self.shared_expert.down_proj._sm90_direct_out = None
            if symm_routed is not None:
                set_direct_w2_out(symm_routed)
            try:
                routed = self._routed(x)
            finally:
                if symm_routed is not None:
                    clear_direct_w2_out()
            if self._tp_shared_pending:
                torch.cuda.current_stream().wait_event(self._events[1])
                self._tp_shared_pending = False
            shared, self._tp_shared = self._tp_shared, None
            return routed, shared
        overlap = x.shape[0] <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
        routed, shared = maybe_execute_in_parallel(
            lambda: self._routed(x),
            lambda: self.shared_expert(x),
            *self._events,
            self._aux_stream if overlap else None,
        )
        if self.partial_outputs:
            return routed, shared
        return routed, tensor_model_parallel_all_reduce(shared)

    def _routed(self, x: torch.Tensor) -> torch.Tensor:
        num_tokens = x.shape[0]
        routed_input = sequence_parallel_chunk(x) if self.is_sequence_parallel else x
        if not self.is_sequence_parallel:
            from .ops.sm90.router import try_sm90_fused_routed

            fused_routed = try_sm90_fused_routed(self, routed_input)
            if fused_routed is not None:
                return fused_routed
        router_logits, _ = self.gate(routed_input)
        routed = self.experts(hidden_states=routed_input, router_logits=router_logits)
        if self.is_sequence_parallel:
            routed = tensor_model_parallel_all_gather(routed, 0)[:num_tokens]
        return routed
