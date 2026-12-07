# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo feed-forward layers: the dense ReLU² MLP and the MoE with a per-expert
output RMSNorm before the top-k sum, plus a shared expert."""

from collections.abc import Iterable
from functools import lru_cache

import torch
from torch import nn

from vllm.config import VllmConfig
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
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterMxfp4Experts,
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
from vllm.triton_utils import tl, triton

from ..configs import ErgoConfig
from .norm import ErgoNormScale
from .ops.moe import pack_routes

logger = init_logger(__name__)


@triton.jit
def _map_rank_local_expert_ids(
    topk_ids_ptr,
    expert_map_ptr,
    out_ptr,
    num_routes,
    num_experts,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    is_route = offsets < num_routes
    ids = tl.load(topk_ids_ptr + offsets, mask=is_route, other=-1)
    local_ids = tl.load(
        expert_map_ptr + ids,
        mask=is_route & (ids >= 0) & (ids < num_experts),
        other=-1,
    )
    tl.store(out_ptr + offsets, local_ids.to(tl.int32), mask=is_route)


@lru_cache(maxsize=1)
def _amd_kernels_relu2_norm_experts():
    try:
        from amd_kernels.moe import mxfp4_relu2_norm_h8192_i4096_e32_top8
    except ImportError:
        return None
    return mxfp4_relu2_norm_h8192_i4096_e32_top8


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
        if not isinstance(experts, (AiterMxfp4Experts, TritonExperts)):
            raise NotImplementedError(
                "Ergo needs an expert backend with unweighted GEMM2 rows; got "
                f"{type(experts).__name__} from {type(quant_method).__name__}."
            )
        if isinstance(experts, AiterMxfp4Experts) and self.tp_experts:
            raise NotImplementedError(
                "Ergo's AITER MXFP4 experts must use expert parallelism "
                "when serving on multiple ranks."
            )
        experts.post_gemm2_hook = self._finalize_routes
        if (
            isinstance(experts, AiterMxfp4Experts)
            and experts.moe_config.qat_activation_key == kMxfp8Dynamic
        ):
            experts.fused_relu2_post_gemm2 = self._try_fused_relu2_rmsnorm

    @property
    def _expert_slot_map(self) -> torch.Tensor | None:
        # AITER consumes a mask, but expert RMSNorm needs the local slot IDs.
        return self.experts.routed_experts._expert_map

    def _try_fused_relu2_rmsnorm(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> bool:
        package = _amd_kernels_relu2_norm_experts()
        if package is None:
            return False
        host = package.host
        num_tokens, top_k = topk_ids.shape
        num_experts = w1.shape[0]
        norm_scale = self.experts.routed_experts.expert_output_norm_scale
        if not (
            1 <= num_tokens <= host.MAX_TOKENS
            and 1 <= num_experts <= host.NE_MAX
            and top_k == host.TOPK
            and hidden_states.shape == output.shape == (num_tokens, host.H)
            and w1.shape[1:] == (host.I, host.H // 2)
            and w2.shape == (num_experts, host.H, host.I // 2)
            and hidden_states.is_contiguous()
            and topk_weights.shape == topk_ids.shape
            and topk_weights.dtype == torch.float32
            and topk_weights.is_contiguous()
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and norm_scale.shape == (num_experts, host.H)
            and norm_scale.dtype == torch.float32
            and norm_scale.is_contiguous()
        ):
            return False

        local_map = self._expert_slot_map
        if local_map is None:
            local_ids = topk_ids.to(dtype=torch.int32).contiguous()
        else:
            local_ids = torch.empty(
                topk_ids.shape, device=topk_ids.device, dtype=torch.int32
            )
            num_routes = topk_ids.numel()
            block_size = 1024
            _map_rank_local_expert_ids[(triton.cdiv(num_routes, block_size),)](
                topk_ids.contiguous(),
                local_map,
                local_ids,
                num_routes,
                local_map.numel(),
                BLOCK=block_size,
            )

        weights = package.ExpertWeights.from_shuffled(w1, w1_scale, w2, w2_scale)
        logger.info_once("Using MXFP4 ReLU² experts with fused RMSNorm (amd-kernels).")
        package.mxfp4_experts(
            hidden_states,
            None,
            weights,
            topk_weights,
            local_ids,
            norm_scale,
            self.eps,
            out=output,
        )
        return True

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
