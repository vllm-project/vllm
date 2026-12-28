# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo feed-forward layers: the dense ReLU² MLP and the MoE with a per-expert
output RMSNorm before the top-k sum, plus a shared expert."""

from collections.abc import Iterable

import regex as re
import torch
from torch import nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.kernel import FLASHINFER_MOE_EP_BACKENDS
from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_world_size,
)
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
from vllm.model_executor.layers.fused_moe.experts.flashinfer_moe_ep import (
    FlashInferMoeEpExperts,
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
from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
    TrtLlmNvFp4ExpertsBase,
    TrtLlmNvFp4ExpertsMonolithic,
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
from vllm.utils.math_utils import cdiv
from vllm.utils.multi_stream_utils import maybe_execute_in_parallel
from vllm.utils.torch_utils import aux_stream

from ..configs import ErgoConfig
from .norm import ErgoNormScale
from .ops.moe import pack_routes

_NVFP4_SLAB = re.compile(
    r"(up_proj|down_proj)(?:_(weight_scale_2|weight_scale|input_scale))?"
    r"\[(\d+):(\d+)\]"
)


def _nvfp4_expert_rows(
    name: str, weight: torch.Tensor, num_experts: int
) -> Iterable[tuple[str, torch.Tensor]]:
    slab = _NVFP4_SLAB.fullmatch(name)
    if slab is None:
        yield name, weight
        return
    proj, field, lo, hi = slab.groups()
    start, end = int(lo), int(hi)
    if (
        not 0 <= start < end <= num_experts
        or weight.ndim == 0
        or weight.shape[0] != end - start
    ):
        raise ValueError(f"Invalid expert range for {name}")
    # Logical IDs let RoutedExperts handle replicas and remote input scales.
    for i, row in enumerate(weight.unbind(), start):
        yield f"{i}.{proj}.{field or 'weight'}", row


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
        output, _ = self.down_proj(self.act_fn(up))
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
        sequence_parallel: bool = False,
        arep_max_tokens: int = 0,
    ) -> None:
        """With `sequence_parallel` (FlashInfer MoE-EP only), `forward` can
        take and return token shards: the routed experts run on the shard and
        the shared expert gathers its input and reduce-scatters its output.

        With `arep_max_tokens` (FlashInfer MoE-EP on Hopper MXFP4 only),
        `forward(..., arep_active=True)` runs all-reduce expert parallelism
        on replicated steps of at most that many tokens: each rank computes
        its own experts' routes of every token, and both outputs stay
        TP-partial for the block boundary to sum."""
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
        quant = vllm_config.quant_config
        mx_experts = isinstance(quant, (Mxfp4Config, ModelOptMxFp8Config))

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
            qat_activation_key=kMxfp8Dynamic if mx_experts else None,
            # Quantized checkpoints stack experts `[E, out, in]`, BF16 `[E, in, out]`.
            is_fused_checkpoint_transposed=not vllm_config.model_config.is_quantized,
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
        # `_finalize_routes` reduces every route after its norm.
        routed_experts.moe_config.reduce_routes_in_hook = True
        # The FlashInfer MoE-EP megakernel dispatches a rank's tokens and
        # returns them finished. Without DP the TP ranks hold the same tokens,
        # so each routes an even slice and the outputs are gathered.
        self.chunk_routes_over_tp = (
            vllm_config.kernel_config.moe_backend in FLASHINFER_MOE_EP_BACKENDS
            and moe_parallel.use_ep
            and moe_parallel.dp_size == 1
            and get_tensor_model_parallel_world_size() > 1
            and not self.is_sequence_parallel
        )
        if sequence_parallel and not self.chunk_routes_over_tp:
            raise ValueError(
                "Ergo's token-sharded residual needs FlashInfer MoE-EP experts "
                "with EP, TP > 1 and no DP."
            )
        self.arep_max_tokens = arep_max_tokens
        if arep_max_tokens and not self.chunk_routes_over_tp:
            raise ValueError(
                "Ergo's AR-EP needs FlashInfer MoE-EP experts with EP, TP > 1 "
                "and no DP."
            )
        # AR-EP: the experts kernel, and the output that the hook writes this
        # rank's routes into during an AR-EP call.
        self._arep_experts: FlashInferMoeEpExperts | None = None
        self._arep_routed: torch.Tensor | None = None
        if self.chunk_routes_over_tp:
            # A rank routes at most its slice (or token shard) of the batch;
            # the kernel sizes its symmetric workspace by this count.
            routed_experts.moe_config.max_num_tokens = cdiv(
                routed_experts.moe_config.max_num_tokens,
                get_tensor_model_parallel_world_size(),
            )
        # Experts sharded over the TP group without all2all leave their sum, and
        # the shared expert's, to the block boundary. FlashInfer MoE-EP returns
        # its routes finished.
        self.partial_outputs = (
            moe_parallel.use_ep
            and not moe_parallel.use_all2all_kernels
            and not self.is_sequence_parallel
            and not self.chunk_routes_over_tp
        )
        if self.partial_outputs:
            routed_experts.moe_config.skip_final_all_reduce = True
        self._tp_shared: torch.Tensor | None = None
        # Norm scale of every expert, by global id, for kernels that return
        # each route to its token's rank (set after loading).
        self._routes_norm_scale: torch.Tensor | None = None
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
            # compressed-tensors keeps the `experts.` module prefix.
            expert_name = name.removeprefix("experts.")
            if expert_name.startswith(("up_proj", "down_proj")):
                # Stacked `[E, ...]` routed experts and their scales, or slabs.
                rows = _nvfp4_expert_rows(expert_name, weight, self.n_logical_experts)
                experts_loaded = self.experts.load_weights(rows)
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
            FlashInferMoeEpExperts,
            HummingGroupedExperts,
            HummingIndexedExperts,
            MarlinExperts,
            TritonExperts,
            TrtLlmMxfp4ExpertsModularBase,
            TrtLlmNvFp4ExpertsBase,
        )
        if not isinstance(experts, hookable):
            raise NotImplementedError(
                "Ergo normalizes every route before the top-k sum, which needs "
                "DeepGEMM, FlashInfer MoE-EP, Humming, Marlin, Triton or TRTLLM-Gen "
                f"MXFP4/NVFP4; got {type(experts).__name__} from "
                f"{type(quant_method).__name__}."
            )
        if isinstance(experts, FlashInferMoeEpExperts):
            self._gather_routes_norm_scale()
            if self.arep_max_tokens:
                self._check_linear_expert_map()
                experts.enable_local_experts(self.arep_max_tokens)
                self._arep_experts = experts
        experts.post_gemm2_hook = self._finalize_routes
        if isinstance(experts, TrtLlmNvFp4ExpertsMonolithic):
            experts.include_topk_ids = True

    def _check_linear_expert_map(self) -> None:
        """AR-EP finalizes by `expert_map`; the local session holds the
        rank's linear slice of experts, as FlashInfer MoE-EP places them."""
        expert_map = self.experts.routed_experts.expert_map
        assert expert_map is not None
        num_local = self.n_local_physical_experts
        begin = get_ep_group().rank_in_group * num_local
        expected = torch.full_like(expert_map, -1)
        expected[begin : begin + num_local] = torch.arange(
            num_local, dtype=expert_map.dtype, device=expert_map.device
        )
        if not torch.equal(expert_map, expected):
            raise ValueError("Ergo's AR-EP needs linear expert placement")

    def _gather_routes_norm_scale(self) -> None:
        """All experts' norm scales on every rank, in global expert order.

        FlashInfer MoE-EP places experts linearly, so the EP ranks' local rows
        concatenate in order. Collective over the EP group. A rerun refills
        the first buffer, which captured CUDA graphs read.
        """
        assert self.n_redundant_experts == 0
        routed_experts = self.experts.routed_experts
        local = routed_experts.expert_output_norm_scale.data
        ep_group = get_ep_group()
        scale = (
            ep_group.all_gather(local.contiguous(), dim=0)
            if ep_group.world_size > 1
            else local.clone()
        )
        assert scale.shape == (self.n_logical_experts, local.shape[1]), scale.shape
        if self._routes_norm_scale is None:
            self._routes_norm_scale = scale
        else:
            self._routes_norm_scale.copy_(scale)

    def _finalize_routes(
        self, unfinalized: UnfinalizedMoEOutput, output: torch.Tensor
    ) -> None:
        if self._arep_routed is not None:
            # AR-EP: this rank's routes only. Other ranks' routes are masked
            # by the expert map, never read.
            routed_experts = self.experts.routed_experts
            out = self._arep_routed
            num_tokens, top_k = unfinalized.expert_weights.shape
            fused_post_expert_finalize(
                unfinalized.gemm2_permuted.view(num_tokens, top_k, out.shape[-1]),
                routed_experts.expert_output_norm_scale,
                unfinalized.expert_weights,
                self.eps,
                0.0,
                False,
                out,
                topk_ids=unfinalized.topk_ids,
                expert_map=routed_experts.expert_map,
                round_routes=True,
            )
            return
        if self._routes_norm_scale is not None:
            # Every route of the rank's tokens, remote experts included.
            num_tokens, top_k = unfinalized.expert_weights.shape
            fused_post_expert_finalize(
                unfinalized.gemm2_permuted.view(num_tokens, top_k, output.shape[-1]),
                self._routes_norm_scale,
                unfinalized.expert_weights,
                self.eps,
                0.0,
                False,
                output,
                topk_ids=unfinalized.topk_ids,
                round_routes=True,
            )
            return
        routed_experts = self.experts.routed_experts
        routed = unfinalized.gemm2_permuted
        permuted_idx: torch.Tensor | None = unfinalized.expanded_idx_to_permuted_idx
        if self.tp_experts:
            assert self._tp_shared is not None
            # A modular launch has no offset into the full shared output.
            if output.shape[0] != self._tp_shared.shape[0]:
                raise NotImplementedError(
                    "Chunked Ergo TP-sharded experts are unsupported; use EP."
                )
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
            expert_map=routed_experts.expert_map,
            permuted_idx=permuted_idx,
            round_routes=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        sequence_parallel: bool = False,
        arep_active: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The routed output and the shared expert's output before its norm,
        which the block boundary applies; TP-partial with `partial_outputs`
        or `arep_active`. Under sequence parallelism `x` and both outputs are
        token shards; with `arep_active`, `x` holds the replicated rows."""
        if arep_active:
            return self._forward_arep(x)
        if self.tp_experts:
            # The hook swaps the partial shared row for the reduced one.
            self._tp_shared = self.shared_expert(x)
            routed = self._routed(x, False)
            shared, self._tp_shared = self._tp_shared, None
            return routed, shared
        # The TP-sharded shared expert runs on every token of the step; its
        # collectives stay on the main stream, outside the overlap.
        shared_input = sp_all_gather(x) if sequence_parallel else x
        overlap = (
            shared_input.shape[0] <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
        )
        routed, shared = maybe_execute_in_parallel(
            lambda: self._routed(x, sequence_parallel),
            lambda: self.shared_expert(shared_input),
            *self._events,
            self._aux_stream if overlap else None,
        )
        if sequence_parallel:
            return routed, sp_reduce_scatter(shared)
        if self.partial_outputs:
            return routed, shared
        return routed, tensor_model_parallel_all_reduce(shared)

    def _forward_arep(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """AR-EP on the replicated rows `x`: this rank's routes and its shared
        expert's partial output, both left for the block boundary to sum."""
        assert self._arep_experts is not None
        experts = self._arep_experts

        def routed() -> torch.Tensor:
            router_logits, _ = self.gate(x)
            routed = torch.empty_like(x)
            self._arep_routed = routed
            experts.arep_active = True
            try:
                # The hook writes this rank's routes; the runner's output is
                # unused.
                self.experts(hidden_states=x, router_logits=router_logits)
            finally:
                experts.arep_active = False
                self._arep_routed = None
            return routed

        overlap = x.shape[0] <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
        return maybe_execute_in_parallel(
            routed,
            lambda: self.shared_expert(x),
            *self._events,
            self._aux_stream if overlap else None,
        )

    def _routed(self, x: torch.Tensor, sequence_parallel: bool) -> torch.Tensor:
        num_tokens = x.shape[0]
        # A token shard is already this rank's routes.
        chunked = not sequence_parallel and (
            self.is_sequence_parallel or self.chunk_routes_over_tp
        )
        routed_input = sequence_parallel_chunk(x) if chunked else x
        router_logits, _ = self.gate(routed_input)
        routed = self.experts(hidden_states=routed_input, router_logits=router_logits)
        if chunked:
            routed = tensor_model_parallel_all_gather(routed, 0)[:num_tokens]
        return routed
