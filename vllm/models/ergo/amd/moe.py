# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo feed-forward layers: the dense ReLU² MLP and the MoE with a per-expert
output RMSNorm before the top-k sum, plus a shared expert."""

from collections.abc import Iterable
from dataclasses import replace
from functools import cache

import torch
from torch import nn

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import VllmConfig
from vllm.config.quantization import user_activation_override
from vllm.distributed.communication_op import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import ReLUSquaredActivation
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    MoERunner,
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterMxfp4Experts,
    AiterMxfp4Mxfp8Experts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.post_expert_norm import (
    fused_post_expert_finalize,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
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

from ..configs import ErgoConfig
from .norm import ErgoNormScale
from .ops.moe import (
    pack_routes,
    relu2_routes_config,
    rocm_aiter_relu2_mxfp4_routes,
    route_major_permuted_idx,
)

logger = init_logger(__name__)


def non_expert_linear_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Pre-quantized Ergo MXFP8 checkpoints only quantize routed experts;
    attention, dense FFN and shared-expert linears stay BF16 even though
    `config.json` omits `ignored_layers`."""
    if isinstance(quant_config, ModelOptMxFp8Config):
        return None
    return quant_config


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
            quant_config=quant_config,
            prefix=f"{prefix}.down",
        )
        self.act_fn = ReLUSquaredActivation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, _ = self.up(x)
        output, _ = self.down(self.act_fn(up))
        return output


@cache
def _ones(numel: int, device: torch.device) -> torch.Tensor:
    return torch.ones(numel, dtype=torch.float32, device=device)


class ErgoAiterMxfp4Experts(AiterMxfp4Experts):
    """AITER MXFP4 experts handing one unweighted GEMM2 row per route to the
    post-GEMM2 hook."""

    # Activation types of the split route stages; set by `ErgoMoE`.
    route_a_dtypes: tuple[str, ...] = ("bf16",)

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
        num_tokens, top_k = topk_ids.shape
        if not self._uses_post_gemm2_hook(num_tokens):
            return super().apply(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )
        assert not apply_router_weight_on_input
        if self._splits_routes(hidden_states, a1q_scale, expert_tokens_meta):
            logger.info_once(
                "Running ReLU² MXFP4 routes as split AITER stages on %s.",
                " or ".join(self.route_a_dtypes),
            )
            assert self.quant_config.w1_scale is not None
            assert self.quant_config.w2_scale is not None
            routes = rocm_aiter_relu2_mxfp4_routes(
                hidden_states,
                w1,
                w2,
                self.quant_config.w1_scale,
                self.quant_config.w2_scale,
                topk_ids,
                expert_map,
                self._unit_route_weights(num_tokens * top_k, topk_ids.device),
                a_dtypes=self.route_a_dtypes,
            )
        elif "bf16" not in self.route_a_dtypes:
            raise NotImplementedError(
                "MXFP8 ReLU² routes run only as split AITER stages (BF16, "
                "unpadded input)."
            )
        else:
            # AITER's stage 2 sums the top-k routes, so run every route as its
            # own top-1 row with weight 1.
            if (
                expert_tokens_meta is not None
                and expert_tokens_meta.expert_num_tokens is not None
            ):
                expert_tokens_meta = replace(
                    expert_tokens_meta,
                    expert_num_tokens=expert_tokens_meta.expert_num_tokens * top_k,
                )
            routes = output.new_empty(num_tokens * top_k, output.shape[-1])
            super().apply(
                routes,
                hidden_states.repeat_interleave(top_k, dim=0),
                w1,
                w2,
                self._unit_route_weights(num_tokens * top_k, topk_ids.device),
                topk_ids.reshape(-1, 1),
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                False,
            )
        # AITER takes the 0/1 expert mask, not the -1/local-slot map, and
        # leaves the rows of routes to other ranks zero.
        unfinalized = UnfinalizedMoEOutput(
            gemm2_permuted=routes,
            expert_weights=topk_weights,
            expanded_idx_to_permuted_idx=route_major_permuted_idx(topk_ids, expert_map),
            route_major=True,
            topk_ids=topk_ids,
        )
        self._run_post_gemm2_hook(unfinalized, output)

    def _unit_route_weights(
        self, num_routes: int, device: torch.device
    ) -> torch.Tensor:
        """`[num_routes, 1]` ones from one buffer shared by every layer."""
        moe = self.moe_config
        max_routes = moe.max_num_tokens * moe.dp_size * moe.experts_per_token
        assert num_routes <= max_routes
        return _ones(max_routes, device)[:num_routes].view(-1, 1)

    def _splits_routes(
        self,
        hidden_states: torch.Tensor,
        a1q_scale: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
    ) -> bool:
        """Whether `rocm_aiter_relu2_mxfp4_routes` can produce the per-route
        rows without expanding the input."""
        moe = self.moe_config
        quant_config = self.quant_config
        intermediate_is_unpadded = (
            moe.intermediate_size_per_partition
            == moe.intermediate_size_per_partition_unpadded
            if moe.intermediate_pad is None
            else moe.intermediate_pad == 0
        )
        return (
            quant_config.w1_bias is None
            and quant_config.w2_bias is None
            and a1q_scale is None
            and expert_tokens_meta is None
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[1] == moe.hidden_dim_unpadded
            and intermediate_is_unpadded
        )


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
        activation, activation_is_set = user_activation_override("moe", vllm_config)
        if activation not in (None, kMxfp8Dynamic):
            raise NotImplementedError(
                "Ergo's ROCm experts run on BF16 or MXFP8 activations; "
                "quantization_config.moe.activation must be null or mxfp8."
            )
        # AITER's route table picks BF16 or MXFP8 per token count, unless the
        # user set one.
        self.route_a_dtypes = (
            ("fp8",)
            if activation == kMxfp8Dynamic
            else ("bf16",)
            if activation_is_set
            else ("bf16", "fp8")
        )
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
            # Pre-quantized experts are stored `[E, out, in]`, others `[E, in, out]`.
            is_fused_checkpoint_transposed=not is_prequant_experts,
        )
        routed_experts = self.experts.routed_experts
        quant_method = routed_experts.quant_method
        # The MXFP8 variant is selected only on the user's request.
        if getattr(quant_method, "experts_cls", None) in (
            AiterMxfp4Experts,
            AiterMxfp4Mxfp8Experts,
        ):
            quant_method.experts_cls = ErgoAiterMxfp4Experts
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
        self._tp_shared: torch.Tensor | None = None
        self.n_local_physical_experts = routed_experts.local_num_experts
        # Logical expert of each local slot in the initial EPLB arrangement.
        physical_to_logical = EplbState.build_initial_global_physical_to_logical_map(
            num_experts, self.n_redundant_experts
        )
        expert_map = self._expert_slot_map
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
        linear_quant_config = non_expert_linear_quant_config(vllm_config.quant_config)
        self.shared_up_proj = ColumnParallelLinear(
            hidden_size,
            config.shared_intermediate_size,
            bias=False,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_up_proj",
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=not self.tp_experts,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_down_proj",
        )
        self.shared_act_fn = ReLUSquaredActivation()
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
        if not isinstance(experts, (ErgoAiterMxfp4Experts, TritonExperts)):
            raise NotImplementedError(
                "Ergo needs an expert backend with unweighted GEMM2 rows; got "
                f"{type(experts).__name__} from {type(quant_method).__name__}."
            )
        if isinstance(experts, ErgoAiterMxfp4Experts):
            if self.tp_experts:
                raise NotImplementedError(
                    "Ergo's AITER MXFP4 experts must use expert parallelism "
                    "when serving on multiple ranks."
                )
            if not experts.quant_config.use_mxfp4_w4a16:
                raise NotImplementedError(
                    "Ergo's AITER MXFP4 experts take BF16 inputs."
                )
            moe = experts.moe_config
            if "bf16" not in self.route_a_dtypes and (
                relu2_routes_config(
                    1,
                    moe.hidden_dim,
                    moe.intermediate_size_per_partition,
                    moe.num_local_experts,
                    moe.experts_per_token,
                    self.route_a_dtypes,
                )
                is None
            ):
                raise NotImplementedError(
                    "MXFP8 ReLU² routes need AITER's tuned FlyDSL route configs "
                    "(ROCm/aiter#9594) for these experts."
                )
            experts.route_a_dtypes = self.route_a_dtypes
        experts.post_gemm2_hook = self._finalize_routes

    @property
    def _expert_slot_map(self) -> torch.Tensor | None:
        # AITER consumes a mask, but expert RMSNorm needs the local slot IDs.
        return self.experts.routed_experts._expert_map

    def _finalize_routes(
        self, unfinalized: UnfinalizedMoEOutput, output: torch.Tensor
    ) -> None:
        routed_experts = self.experts.routed_experts
        routed = unfinalized.gemm2_permuted
        permuted_idx: torch.Tensor | None = unfinalized.expanded_idx_to_permuted_idx
        if self.tp_experts:
            assert self._tp_shared is not None
            rows = tensor_model_parallel_all_reduce(
                pack_routes(routed, permuted_idx, self._tp_shared)
            )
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
            expert_map=self._expert_slot_map,
            permuted_idx=permuted_idx,
            round_routes=True,
        )

    def _shared_expert(self, x: torch.Tensor) -> torch.Tensor:
        """The TP-sharded shared expert before its norm, on the rows of `x`."""
        up, _ = self.shared_up_proj(x)
        shared, _ = self.shared_down_proj(self.shared_act_fn(up))
        return shared

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The routed output and the shared expert's output before its norm,
        which the block boundary applies."""
        shared = self._shared_expert(x)
        # The hook swaps the partial shared row for the reduced one.
        self._tp_shared = shared if self.tp_experts else None
        num_tokens = x.shape[0]
        routed_input = sequence_parallel_chunk(x) if self.is_sequence_parallel else x
        router_logits, _ = self.gate(routed_input)
        routed = self.experts(hidden_states=routed_input, router_logits=router_logits)
        if self.is_sequence_parallel:
            routed = tensor_model_parallel_all_gather(routed, 0)[:num_tokens]
        if self.tp_experts:
            shared, self._tp_shared = self._tp_shared, None
        return routed, shared
