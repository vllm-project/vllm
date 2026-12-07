# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo feed-forward layers: the dense ReLU² MLP and the MoE with a per-expert
output RMSNorm before the top-k sum, plus a shared expert."""

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm.config import CompilationMode, CUDAGraphMode, VllmConfig
from vllm.distributed import get_dp_group, get_ep_group, get_node_count
from vllm.distributed.communication_op import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.forward_context import get_forward_context, is_forward_context_available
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
from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask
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
from .flat_router import (
    FLAT_ROUTER_MAX_ROWS,
    FLAT_ROUTER_NUM_EXPERTS,
    flat_routes_from_logits,
    warm_up_flat_router,
)
from .fused_ep import (
    ROUTES,
    amd_kernels_fused_ep,
    fused_ep_ready_on_all_ranks,
    fused_ep_rows_hint,
    get_fused_ep_workspace,
)
from .norm import ErgoNormScale
from .ops.moe import pack_routes

if TYPE_CHECKING:
    from .fused_ep import ExpertParallel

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
        self._fused_ep: ExpertParallel | None = None
        self._use_fused_ep = ROUTES.on("ergo_fused_ep8") and self._fused_ep_supported(
            vllm_config, config
        )
        self._use_flat_router = (
            self._use_fused_ep
            and ROUTES.on("ergo_flat_router")
            and num_experts == FLAT_ROUTER_NUM_EXPERTS
            and vllm_config.lora_config is None
        )

    def _fused_ep_supported(self, vllm_config: VllmConfig, config: ErgoConfig) -> bool:
        compilation = vllm_config.compilation_config
        if (
            compilation.mode == CompilationMode.STOCK_TORCH_COMPILE
            or compilation.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
            or vllm_config.model_config.enforce_eager
            or not isinstance(vllm_config.quant_config, Mxfp4Config)
            or vllm_config.model_config.dtype != torch.bfloat16
            or (config.hidden_size, config.moe_intermediate_size, self.top_k)
            != (8192, 4096, 8)
            or self.n_local_physical_experts != 32
        ):
            return False

        parallel = vllm_config.parallel_config
        moe_parallel = self.experts.routed_experts.moe_config.moe_parallel_config
        return (
            moe_parallel.use_ep
            and moe_parallel.ep_size == moe_parallel.dp_size == 8
            and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1
            and parallel.prefill_context_parallel_size == 1
            and parallel.decode_context_parallel_size == 1
            and not self.is_sequence_parallel
            and not parallel.enable_eplb
            and not parallel.use_ubatching
            and not parallel.enable_fault_tolerance
            and parallel.expert_placement_strategy == "linear"
            and parallel.all2all_backend == "allgather_reducescatter"
            and get_node_count() == 1
            and get_ep_group().ranks == get_dp_group().ranks
        )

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
        self._fused_ep = None
        if self._use_fused_ep and ROUTES.on("ergo_fused_ep8"):
            self._prepare_fused_ep(experts)

    def _prepare_fused_ep(self, experts: AiterMxfp4Experts | TritonExperts) -> None:
        kernel = amd_kernels_fused_ep()
        w1_scale = experts.quant_config.w1_scale
        w2_scale = experts.quant_config.w2_scale
        ready = (
            kernel is not None
            and isinstance(experts, AiterMxfp4Experts)
            and w1_scale is not None
            and w2_scale is not None
        )
        if not fused_ep_ready_on_all_ranks(ready):
            ROUTES.fail(
                "ergo_fused_ep8",
                "requires the Ergo kernel and AITER scales on all ranks",
            )
            return
        assert kernel is not None and w1_scale is not None and w2_scale is not None
        routed_experts = self.experts.routed_experts
        self._fused_ep_weights = kernel.ExpertWeights.from_shuffled(
            routed_experts.w13_weight,
            w1_scale,
            routed_experts.w2_weight,
            w2_scale,
        )
        self._fused_ep_norm_scale = get_ep_group().all_gather(
            routed_experts.expert_output_norm_scale.detach().contiguous(), dim=0
        )
        self._fused_ep_max_tokens = kernel.host.MAX_TOKENS
        self._fused_ep = get_fused_ep_workspace(kernel, self._fused_ep_weights)
        if self._use_flat_router:
            warm_up_flat_router(self.router_bias.device, self.routed_scaling_factor)
        logger.info_once("Using amd-kernels fused expert parallelism for Ergo decode.")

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
        if (
            self._fused_ep is not None
            and is_forward_context_available()
            and ROUTES.on("ergo_fused_ep8")
        ):
            routed = self.fused_ep_forward(routed_input, router_logits)
        else:
            routed = self.experts(
                hidden_states=routed_input, router_logits=router_logits
            )
        if self.is_sequence_parallel:
            routed = tensor_model_parallel_all_gather(routed, 0)[:num_tokens]
        if self.tp_experts:
            shared, self._tp_shared = self._tp_shared, None
        return routed, shared

    def fused_ep_forward(
        self, hidden_states: torch.Tensor, router_logits: torch.Tensor
    ) -> torch.Tensor:
        context = get_forward_context()
        dp_metadata = context.dp_metadata
        rows_hint = None
        use_flat_router = False
        if (
            dp_metadata is not None
            and context.cudagraph_runtime_mode == CUDAGraphMode.FULL
        ):
            counts = dp_metadata.num_tokens_across_dp_cpu.tolist()
            rows_hint = fused_ep_rows_hint(
                counts,
                self._fused_ep_max_tokens,
                context.cudagraph_runtime_mode,
            )
            use_flat_router = (
                self._use_flat_router and max(counts) <= FLAT_ROUTER_MAX_ROWS
            )
        if rows_hint is None:
            return self.experts(
                hidden_states=hidden_states, router_logits=router_logits
            )

        router = self.experts.router
        num_tokens = hidden_states.shape[0]
        if num_tokens:
            is_padding = get_moe_padding_mask(num_tokens)
            # Preserve the standard router's single-row graph path.
            if (
                use_flat_router
                and 1 < num_tokens <= FLAT_ROUTER_MAX_ROWS
                and router_logits.dtype == torch.float32
                and router_logits.is_contiguous()
                and getattr(router, "capture_fn", None) is None
            ):
                topk_weights, topk_ids = flat_routes_from_logits(
                    router_logits,
                    self.router_bias,
                    self.routed_scaling_factor,
                    is_padding,
                )
                logger.info_once("Using Ergo's flat router for fused EP decode graphs.")
            else:
                topk_weights, topk_ids = router.select_experts(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    topk_indices_dtype=torch.int32,
                )
                if is_padding is not None and not router.masks_padding:
                    topk_ids = topk_ids.masked_fill(is_padding.unsqueeze(1), -1)
        else:
            # Idle ranks still handle routes dispatched by their peers.
            topk_weights = hidden_states.new_empty((0, self.top_k), dtype=torch.float32)
            topk_ids = hidden_states.new_empty((0, self.top_k), dtype=torch.int32)
        assert self._fused_ep is not None
        return self._fused_ep(
            hidden_states.contiguous(),
            None,
            self._fused_ep_weights,
            topk_weights,
            topk_ids,
            self._fused_ep_norm_scale,
            self.eps,
            rows_hint=rows_hint,
        )
