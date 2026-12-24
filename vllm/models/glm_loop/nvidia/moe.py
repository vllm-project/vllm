# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 MoE layers at one or two decode tokens.

At one token the stock routed path is a chain of short kernels (activation
quant, routing, GEMM1, activation, GEMM2, finalize, shared add) on the critical
path of every MoE layer. Here the routing and both expert GEMMs run as one CuTe
kernel (`mega_moe`), the shared expert's two GEMVs run beside it on a side
stream, and one kernel finalizes the routes and adds the shared output.
"""

from typing import Any, cast

import torch

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe import (
    TrtLlmFp8ExpertsMonolithic,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEPrepareAndFinalizeMonolithic,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.utils import fi_moe_largest_bucket
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE
from vllm.models.glm_loop.common.ops.kernels import (
    _side_stream,
    finalize_routes,
    quant_moe_input,
    route_padding_like_real_rows,
)
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

from .attention import _prequantized_kernel
from .ops import gemv
from .ops.gemv import Fp8Gemv
from .ops.mega_moe import MegaExperts, finalize

# Two tokens need two waves of 16-CTA clusters (16 routes); at that size the
# kernel only ties the stock path (37.9 vs 40.3 us on GB300) before finalize.
MAX_TOKENS = 1
# The gate's single-kernel CuTe GEMM beats cuBLAS split-K plus its reduce up to
# here at hidden 6144 x 256 experts (32 tokens: 3.4 vs 4.9 us on GB300).
GATE_LL_BF16_MAX_TOKENS = 64
# Router logit of padding rows: sigmoid scores 0, so they route by the
# correction bias alone (the same experts every row) with zero weight.
PADDING_LOGIT = -1e4
# Gathered rows up to which padding rows are rerouted (decode-sized steps).
PADDING_REROUTE_MAX_ROWS = 1024


class _Plan:
    def __init__(
        self,
        moe: DeepseekV2MoE,
        mega: MegaExperts,
        gate_up: Fp8Gemv,
        down: Fp8Gemv,
        fused: TrtLlmFp8ExpertsMonolithic,
        shared: DeepseekV2MLP,
    ):
        self.mega, self.gate_up, self.down = mega, gate_up, down
        self.routed = moe.experts.routed_experts
        self.fused = fused
        self.shared = shared
        self.gate_up_kernel = _prequantized_kernel(self.shared.gate_up_proj)
        self.tune_max_num_tokens = fi_moe_largest_bucket(self.fused.moe_config)

    def process_weights_after_loading(self) -> None:
        self.mega.process_weights_after_loading()  # the linears own gate_up, down

    def routed_rows(
        self,
        codes: torch.Tensor,
        scale: torch.Tensor,
        logits: torch.Tensor,
        bias,
        output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """TRTLLM-Gen's routing and expert GEMMs as the stock path runs them,
        stopping before its finalize: GEMM2 rows in expert order, the routing
        weights `[tokens, top_k]` and each route's row.

        `output` (`[tokens, hidden]` BF16) is unused by the unfinalized
        call, but FlashInfer's autotuner keys tactics on its shape: with the
        finalized shape the call takes the stock call's tuned tactic instead
        of an untuned default.
        """
        import flashinfer
        from flashinfer.fused_moe import Fp8QuantizationType, WeightLayout

        routed, fused = self.routed, self.fused
        rows, weights, permute = flashinfer.fused_moe.trtllm_fp8_block_scale_moe(
            routing_logits=logits,
            routing_bias=bias,
            hidden_states=codes,
            hidden_states_scale=scale,
            gemm1_weights=routed.w13_weight,
            gemm1_weights_scale=fused.quant_config.w1_scale,
            gemm1_alpha=fused.gemm1_alpha,
            gemm1_beta=fused.gemm1_beta,
            gemm1_clamp_limit=fused.gemm1_clamp_limit,
            gemm2_weights=routed.w2_weight,
            gemm2_weights_scale=fused.quant_config.w2_scale,
            num_experts=routed.global_num_experts,
            top_k=fused.topk,
            n_group=routed.num_expert_group or 0,
            topk_group=routed.topk_group or 0,
            intermediate_size=fused.intermediate_size_per_partition,
            local_expert_offset=fused.ep_rank * fused.local_num_experts,
            local_num_experts=fused.local_num_experts,
            routed_scaling_factor=routed.routed_scaling_factor,
            routing_method_type=fused.routing_method_type,
            use_shuffled_weight=True,
            weight_layout=WeightLayout.BlockMajorK,
            fp8_quantization_type=Fp8QuantizationType.DeepSeekFp8,
            tune_max_num_tokens=self.tune_max_num_tokens,
            do_finalize=False,
            output=output,
        )
        return rows, weights.view(-1, fused.topk), permute.view(-1, fused.topk)

    def shared_expert(self, codes: torch.Tensor, words: torch.Tensor) -> torch.Tensor:
        shared = self.shared
        gate_up = gemv.prequant_linear(
            shared.gate_up_proj, self.gate_up_kernel, codes, words
        )
        return shared.down_proj(shared.act_fn(gate_up))[0]


def _build(moe: DeepseekV2MoE) -> _Plan | None:
    """The few-token kernels of `moe` when its stock path is TRTLLM-Gen
    block-FP8 routed experts with sigmoid top-k routing and a DeepGEMM shared
    expert; compiled and run once for every token count."""
    runner = moe.experts
    routed = runner.routed_experts
    shared = moe.shared_experts
    impl = getattr(getattr(routed.quant_method, "moe_kernel", None), "impl", None)
    fused = getattr(impl, "fused_experts", None)
    if (
        shared is None
        or moe.is_sequence_parallel
        or runner.gate is None
        or moe.gate.e_score_correction_bias is None
        or not isinstance(fused, TrtLlmFp8ExpertsMonolithic)
        or fused.quant_config.block_shape != [128, 128]
        or routed.activation != MoEActivation.SILU
        or routed.expert_map is not None
        or routed.global_num_experts % 32
        or (routed.num_expert_group or 1) != 1
        or not routed.renormalize
        or routed.scoring_func != "sigmoid"
        or routed.apply_router_weight_on_input
    ):
        return None
    gate_up = gemv.plan(shared.gate_up_proj, "linear")
    down = gemv.plan(shared.down_proj, "silu_down")
    if gate_up is None or down is None:
        return None
    if _prequantized_kernel(shared.gate_up_proj) is None:
        return None
    try:
        mega = MegaExperts(
            routed.w13_weight,
            routed.w13_weight_scale_inv,
            routed.w2_weight,
            routed.w2_weight_scale_inv,
            routed.top_k,
            float("inf"),
            routed.routed_scaling_factor,
            is_deep_gemm_e8m0_used(),
        )
    except AssertionError:
        return None
    logits_dtype = moe.gate.out_dtype or torch.bfloat16
    mega.prepare(list(range(1, MAX_TOKENS + 1)), logits_dtype)
    for tokens in range(1, MAX_TOKENS + 1):
        rows = torch.zeros(
            tokens * routed.top_k, mega.hidden, dtype=torch.bfloat16, device="cuda"
        )
        finalize(
            rows,
            torch.zeros(tokens, routed.top_k, device="cuda"),
            torch.zeros(tokens, mega.hidden, dtype=torch.bfloat16, device="cuda"),
        )
    return _Plan(moe, mega, gate_up, down, fused, shared)


def shared_expert_gemv(moe: DeepseekV2MoE) -> None:
    """The shared expert's two linears through `gemv.linear` (the few-token
    kernels), as the expert-parallel path runs it on each rank's own rows."""
    shared = moe.shared_experts
    if shared is None:
        return
    gemv.use(shared.gate_up_proj, "linear")
    gemv.use(shared.down_proj, "linear")

    def forward(x: torch.Tensor) -> torch.Tensor:
        return gemv.linear(
            shared.down_proj, shared.act_fn(gemv.linear(shared.gate_up_proj, x))
        )

    cast(Any, shared).forward = forward


class _DecodePlan:
    """The pieces the decode forward calls directly: MXFP8 TRTLLM-Gen experts
    behind the one-shot collectives."""

    def __init__(self, moe: DeepseekV2MoE, fused, manager):
        self.moe, self.fused, self.manager = moe, fused, manager
        self.routed = moe.experts.routed_experts
        self.oneshot = manager._glm_loop_oneshot

    @staticmethod
    def build(moe: DeepseekV2MoE) -> "_DecodePlan | None":
        from vllm.distributed import get_ep_group

        routed = moe.experts.routed_experts
        impl = getattr(getattr(routed.quant_method, "moe_kernel", None), "impl", None)
        fused = getattr(impl, "fused_experts", None)
        manager = getattr(get_ep_group().device_communicator, "all2all_manager", None)
        gate = moe.gate
        if (
            not isinstance(fused, TrtLlmFp8ExpertsMonolithic)
            or fused.quant_config.block_shape != [1, 32]
            or getattr(manager, "_glm_loop_oneshot", None) is None
            or gate.weight.dtype != torch.bfloat16
            or getattr(gate, "bias", None) is not None
            or routed.routing_sink is not None
            or routed.apply_router_weight_on_input
        ):
            return None
        return _DecodePlan(moe, fused, manager)

    def _padding(self, x: torch.Tensor) -> torch.Tensor | None:
        """The step's uint8 padding mask when it can take this path."""
        from .ops.moe_decode import supported

        tokens, hidden = x.shape
        padding = get_moe_padding_mask(tokens)
        dp_metadata = get_forward_context().dp_metadata
        if (
            dp_metadata is None
            or padding is None
            or x.dtype != torch.bfloat16
            or not supported(tokens, hidden, self.moe.gate.weight.shape[0])
            or bool((dp_metadata.num_tokens_across_dp_cpu != tokens).any())
        ):
            return None
        return padding.view(torch.uint8)

    def _shared(self, x: torch.Tensor) -> torch.Tensor:
        main = torch.cuda.current_stream()
        side = _side_stream(x.device)
        side.wait_stream(main)
        shared_experts = self.moe.shared_experts
        assert shared_experts is not None
        with torch.cuda.stream(side):
            out = shared_experts(x)
        out.record_stream(main)
        return out

    def __call__(self, x: torch.Tensor) -> torch.Tensor | None:
        from .ops.moe_decode import prologue

        padding = self._padding(x)
        if padding is None:
            return None
        x = x.contiguous()
        shared = self._shared(x)
        logits, codes, scales = prologue(
            x, self.moe.gate.weight, padding, PADDING_LOGIT
        )
        return self._experts(shared, codes, logits, scales)

    def norm(
        self,
        attn: torch.Tensor,
        residual: torch.Tensor,
        norm: torch.nn.Module,
        next_norm: torch.nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
        """The stock `norm(attn, residual)` then this MoE, with the add and
        RMSNorm in the router prologue: `(moe output, new residual, False)`.
        With `next_norm` (the next layer's input RMSNorm) the reduce-scatter
        also applies it: `(its normed output, new residual, True)`, the
        normed output's FP8 codes handed to the next `gemv.linear`."""
        from .ops.moe_decode import norm_prologue

        padding = self._padding(attn)
        if (
            padding is None
            or residual.dtype != torch.bfloat16
            or norm.weight.dtype != torch.bfloat16
            or getattr(norm, "has_weight", True) is False
        ):
            return None
        z, x, logits, codes, scales = norm_prologue(
            attn.contiguous(), residual.contiguous(), norm.weight.data,
            norm.variance_epsilon, self.moe.gate.weight, padding, PADDING_LOGIT,
        )  # fmt: skip
        shared = self._shared(x)
        rows = self._expert_rows(codes, logits, scales)
        if next_norm is not None and next_norm.weight.dtype == torch.bfloat16:
            fused = self.oneshot.reduce_scatter_norm(
                rows, shared, z, next_norm.weight.data, next_norm.variance_epsilon
            )
            if fused is not None:
                normed, z_next, codes_next, scales_next = fused
                gemv.set_prequantized(normed, codes_next, scales_next)
                return normed, z_next, True
        return self.oneshot.reduce_scatter(rows, add=shared), z, False

    def _experts(self, shared, codes, logits, scales) -> torch.Tensor | None:
        rows = self._expert_rows(codes, logits, scales)
        return self.oneshot.reduce_scatter(rows, add=shared)

    def _expert_rows(self, codes, logits, scales) -> torch.Tensor:
        """The gathered rows' routed-expert outputs (not yet reduce-scattered),
        with the main stream joined to the shared expert's side stream."""
        routed = self.routed
        main = torch.cuda.current_stream()
        side = _side_stream(codes.device)
        gathered = self.oneshot.all_gather([codes, logits, scales])
        if gathered is None:
            raise RuntimeError("one-shot gather refused a decode-sized step")
        codes, logits, scales = gathered
        route_padding_like_real_rows(logits, PADDING_LOGIT)
        rows = self.fused.apply(
            hidden_states=codes,
            w1=routed.w13_weight,
            w2=routed.w2_weight,
            router_logits=logits,
            activation=routed.activation,
            global_num_experts=routed.global_num_experts,
            expert_map=routed.expert_map,
            a1q_scale=scales,
            apply_router_weight_on_input=False,
            num_expert_group=routed.num_expert_group,
            e_score_correction_bias=routed.e_score_correction_bias,
            routed_scaling_factor=routed.routed_scaling_factor,
            topk_group=routed.topk_group,
        )
        main.wait_stream(side)
        return rows


def install_decode_moe(moe: DeepseekV2MoE) -> None:
    """Decode-sized DP + EP steps of `moe` through `_DecodePlan` (router,
    padding mask and MXFP8 quantization in one kernel, one-shot collectives,
    shared-expert add folded into the reduce-scatter); other steps, and
    layers it does not support, run the stock forward. Built on the first
    call outside graph capture."""
    stock_forward = moe.forward
    plan: list[_DecodePlan | None] = []

    def built() -> "_DecodePlan | None":
        if not plan and not torch.cuda.is_current_stream_capturing():
            _install_oneshot()
            plan.append(_DecodePlan.build(moe))
        return plan[0] if plan else None

    def norm_forward(attn, residual, norm, next_norm=None):
        p = built()
        return None if p is None else p.norm(attn, residual, norm, next_norm)

    moe._glm_loop_decode_norm = norm_forward

    def forward(
        hidden_states: torch.Tensor, already_sequence_parallel: bool = False
    ) -> torch.Tensor:
        p = built()
        if p is not None and not already_sequence_parallel:
            out = p(hidden_states.view(-1, hidden_states.shape[-1]))
            if out is not None:
                return out.view_as(hidden_states)
        return stock_forward(hidden_states, already_sequence_parallel)

    cast(Any, moe).forward = forward


def route_padding_rows(moe: DeepseekV2MoE) -> None:
    """Route `moe`'s CUDA-graph and DP padding rows to real rows' experts.

    The monolithic path can route from logits inside the kernel, so the
    routers' -1 expert ids for padding never reach it on that path, and
    under expert parallelism the experts run on every rank's gathered rows:
    each expert a padding row picks costs its full weights. The gate marks
    padding rows with a constant logit, and after the dispatch gathers the
    logits those rows take the logits of real rows (from any rank), so they
    only add rows to experts that real tokens load anyway. Their outputs are
    padding and discarded.
    """
    gate = moe.gate
    forward = gate.forward

    def masked(x: torch.Tensor):
        out = forward(x)
        logits = out[0] if isinstance(out, tuple) else out
        mask = get_moe_padding_mask(logits.shape[0])
        if mask is None or not _wrap_prepare(moe):
            return out
        logits = logits.masked_fill(mask[:, None], PADDING_LOGIT)
        return (logits, *out[1:]) if isinstance(out, tuple) else logits

    cast(Any, gate).forward = masked


def _install_oneshot() -> None:
    """One-shot NVLink gathers and reduce-scatters for decode-sized steps;
    collective, so it runs on the first MoE call, which every rank makes
    outside graph capture."""
    from vllm.distributed import get_ep_group
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager

    from .ops import oneshot

    communicator = get_ep_group().device_communicator
    manager = getattr(communicator, "all2all_manager", None)
    if not isinstance(manager, AgRsAll2AllManager):
        return
    oneshot.install(manager, manager._get_comm_group(False).device_group)


def _wrap_prepare(moe: DeepseekV2MoE) -> bool:
    if not torch.cuda.is_current_stream_capturing():
        _install_oneshot()
    kernel = moe.experts.routed_experts.quant_method.moe_kernel
    prepare_finalize = kernel.prepare_finalize if kernel is not None else None
    if not isinstance(prepare_finalize, FusedMoEPrepareAndFinalizeMonolithic):
        return False
    if getattr(prepare_finalize, "_glm_loop_padding", False):
        return True
    prepare = prepare_finalize.prepare

    def prepare_routing_padding(*args, **kwargs):
        a1q, a1q_scale, logits = prepare(*args, **kwargs)
        if (
            logits.shape[0] <= PADDING_REROUTE_MAX_ROWS
            and logits.dtype == torch.float32
            and logits.is_contiguous()
        ):
            route_padding_like_real_rows(logits, PADDING_LOGIT)
        return a1q, a1q_scale, logits

    cast(Any, prepare_finalize).prepare = prepare_routing_padding
    cast(Any, prepare_finalize)._glm_loop_padding = True
    return True


def install_mega_moe(moe: DeepseekV2MoE) -> None:
    """Route `moe`'s few-token calls through the fused kernels.

    The output is the stock one: shared plus routed experts, not yet
    all-reduced; layers the kernels do not support run the stock forward.
    """
    stock_forward = moe.forward
    slot = gemv.add_plan(moe, lambda: _build(moe))
    if moe.shared_experts is not None:
        gemv.use(moe.shared_experts.gate_up_proj, "linear", "prequant")
        gemv.use(moe.shared_experts.down_proj, "silu_down")
    moe.gate.LL_BF16_MAX_TOKENS = max(
        moe.gate.LL_BF16_MAX_TOKENS, GATE_LL_BF16_MAX_TOKENS
    )

    def forward(
        hidden_states: torch.Tensor, already_sequence_parallel: bool = False
    ) -> torch.Tensor:
        few = hidden_states.shape[0] <= MAX_TOKENS
        p = slot.plan
        if p is None:
            return stock_forward(hidden_states, already_sequence_parallel)
        x = hidden_states.contiguous()
        if not few:
            return _many_tokens(p, moe, x)
        tokens = x.shape[0]
        # The shared expert's output is allocated on the main stream, which
        # consumes it; the side stream only writes it.
        shared = torch.empty(
            tokens, p.down.weight.shape[0], dtype=torch.bfloat16, device=x.device
        )
        main = torch.cuda.current_stream()
        side = _side_stream(x.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            p.down("silu_down", p.gate_up("linear", x), out=shared)
        logits, _ = moe.gate(x)
        rows, _, weights = p.mega(x, logits, moe.gate.e_score_correction_bias)
        main.wait_stream(side)
        return finalize(rows, weights, shared)

    cast(Any, moe).forward = forward


def _many_tokens(p: _Plan, moe: DeepseekV2MoE, x: torch.Tensor) -> torch.Tensor:
    """The stock TRTLLM-Gen path with its glue folded: one quantization feeds
    both the routed and the shared experts, and one kernel finalizes the
    routes and adds the shared output, summed in FP32 and rounded once."""
    codes, scale, words = quant_moe_input(x)
    main = torch.cuda.current_stream()
    side = _side_stream(x.device)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        shared = p.shared_expert(codes, words)
    logits, _ = moe.gate(x)
    out = torch.empty_like(x)
    rows, weights, permute = p.routed_rows(
        codes, scale, logits, moe.gate.e_score_correction_bias, out
    )
    main.wait_stream(side)
    shared.record_stream(main)
    return finalize_routes(rows, permute, weights, shared, out=out)
