# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel wide-residual execution with fused SM100 GEMM+ReduceScatter (ML5).

On SM100-family GPUs with TP in {2, 4, 8, 16}, steps of at least
`VLLM_MISTRAL_SP_RESIDUAL_MIN_TOKENS` tokens keep ML5's wide residual streams
sharded across TP ranks (`ceil(T / tp)` rows per rank):
- wide-residual read, RMSNorm, and write run on local rows only;
- each sublayer input (mixer, FFN, MoE shortcut, final readout) is all-gathered
  in BF16 (`sp_all_gather`);
- row-parallel output projections fuse their GEMM with NVLink multicast
  reduce-scatter (`Sm100GemmRsAr`), returning local rows directly without a
  separate all-reduce or reduce-scatter;
- latent routed MoE outputs (and any row-parallel projection incompatible with
  `Sm100GemmRsAr`) skip their TP all-reduce and call `sp_reduce_scatter`.

Enabled by default for wide-residual (ML5) models on supported deployments
(`VLLM_MISTRAL_SP_RESIDUAL=0` disables it). Smaller steps (decode) run the
replicated wide-residual path unchanged.
"""

import contextlib
import os
from collections.abc import Callable, Iterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

import vllm.envs as envs
from vllm.config import CompilationMode, VllmConfig
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
    FlashInferCutedslMxfp8LinearKernel,
    FlashInferCutlassMxfp8LinearKernel,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
    CustomRoutingRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_VALUE_DTYPE,
    mxfp8_e4m3_quantize,
    swizzle_mxfp8_scale,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import GemmRsAr

logger = init_logger(__name__)

__all__ = [
    "ROUTER_MIN_ROWS",
    "LocalPrologue",
    "LocalRouting",
    "SPResidual",
    "call_row_parallel",
    "gather_mxfp8",
    "local_router_logits",
    "make_sp_residual",
    "maybe_scatter_sublayer",
    "sp_residual_ops",
    "sp_shard",
    "takes_gathered_mxfp8",
    "unsupported_reason",
]

_active_sp: ContextVar["SPResidual | None"] = ContextVar(
    "mistral_large5_active_sp_residual", default=None
)


def call_row_parallel(
    linear: RowParallelLinear,
    x: torch.Tensor | QuantizedActivation,
) -> tuple[torch.Tensor, nn.Parameter | None]:
    """Run `linear(x)`, or fused SM100 GEMM+RS when active in SP residual."""
    active = _active_sp.get()
    if active is not None and linear in active.fused_linears:
        if isinstance(x, torch.Tensor):
            if x.ndim > 2:
                x = x.reshape(-1, x.shape[-1])
            if not x.is_contiguous():
                x = x.contiguous()
        return active.gemm_rs.apply(x, linear), None
    return linear(x)


def maybe_scatter_sublayer(
    module: nn.Module,
    x: torch.Tensor,
    scatter: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Reduce-scatter `x` unless `module`'s output projection already fused GEMM+RS."""
    active = _active_sp.get()
    if active is not None and module in active.scattered_modules:
        return x
    return scatter(x)


def sp_residual_ops(
    num_tokens: int,
) -> tuple[
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], torch.Tensor],
]:
    """(gather, scatter) for an SP wide-residual step of `num_tokens` tokens."""

    def gather(x: torch.Tensor) -> torch.Tensor:
        return sp_all_gather(x)[:num_tokens]

    return gather, sp_reduce_scatter


@dataclass(frozen=True)
class LocalPrologue:
    """A block's SP-step local prologue: row-local work before a gather runs
    on this rank's rows. An input whose only reader is a FlashInfer MXFP8
    linear is quantized locally, then gathered (`gather_mxfp8`); a MoE block
    with a custom router runs its router and latent down-projection on the
    local rows and gathers the latent and top-k (`local_router_logits`,
    `LocalRouting`). Other inputs (e.g. GDN, where `w_decay_beta` also reads
    BF16) are gathered in BF16."""

    mxfp8_mixer: bool
    mxfp8_ffn: bool
    local_moe: bool = False
    min_tokens: int = 0


def takes_gathered_mxfp8(linear: nn.Module | None) -> bool:
    """Whether `linear` takes `gather_mxfp8`'s activation: FlashInfer's MXFP8
    GEMM, which reads activation scales in the F8_128x4 layout."""
    kernel = getattr(getattr(linear, "quant_method", None), "kernel", None)
    return (
        linear is not None
        and get_input_quant_key(linear) == kMxfp8Dynamic
        and type(kernel)
        in (FlashInferCutlassMxfp8LinearKernel, FlashInferCutedslMxfp8LinearKernel)
    )


def gather_mxfp8(x: torch.Tensor, num_tokens: int) -> QuantizedActivation:
    """The MXFP8 activation of the gathered `x` (this rank's rows), as a
    FlashInfer MXFP8 linear quantizes it: rows are quantized here with
    row-major scales, gathered, and swizzled once. A 128x4 scale tile spans
    128 rows: per-rank swizzled scales only concatenate when T / tp % 128 == 0."""
    data, scale = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=False)
    data = tensor_model_parallel_all_gather(data.view(torch.uint8), 0)[:num_tokens]
    scale = tensor_model_parallel_all_gather(scale, 0)[:num_tokens]
    return QuantizedActivation(
        data=data.view(MXFP8_VALUE_DTYPE),
        scale=swizzle_mxfp8_scale(scale, M=num_tokens, K=x.shape[-1]),
        orig_dtype=x.dtype,
        orig_shape=data.shape,
        quant_key=kMxfp8Dynamic,
    )


# cuBLAS splits K in the FP32 router GEMM at M <= 384, summing in another order
# than at M = T: pad local shards below this row count.
ROUTER_MIN_ROWS = 512


def local_router_logits(gate: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Router logits for this rank's rows `x`, matching the gathered input's
    rows."""
    rows = x.shape[0]
    if rows < ROUTER_MIN_ROWS:
        x = F.pad(x, (0, 0, 0, ROUTER_MIN_ROWS - rows))
    logits, _ = gate(x)
    return logits[:rows]


class LocalRouting:
    """A MoE runner's routing function for router logits of this rank's rows:
    routes them and all-gathers the top-k weights and ids (one packed gather).
    With logits for every row (decode / non-SP steps), it delegates to `route`."""

    def __init__(self, route: Callable[..., tuple[torch.Tensor, torch.Tensor]]) -> None:
        self.route = route

    def __call__(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = hidden_states.shape[0]
        if gating_output.shape[0] == num_tokens:
            return self.route(
                hidden_states=hidden_states,
                gating_output=gating_output,
                topk=topk,
                renormalize=renormalize,
            )
        is_padding = get_moe_padding_mask(num_tokens)
        if is_padding is not None:
            is_padding = sp_shard(is_padding)
        weights, ids = self.route(
            hidden_states=hidden_states,
            gating_output=gating_output,
            topk=topk,
            renormalize=renormalize,
            is_padding=is_padding,
        )
        packed = torch.cat([weights.float().view(torch.int32), ids.to(torch.int32)], 1)
        packed = tensor_model_parallel_all_gather(packed, 0)[:num_tokens]
        weights = packed[:, :topk].contiguous().view(torch.float32)
        return weights, packed[:, topk:].contiguous()


def unsupported_reason(vllm_config: VllmConfig, model: Any) -> str | None:
    """Why this deployment cannot run fused GEMM+RS SP residual, or None."""
    parallel_config = vllm_config.parallel_config
    tp_size = parallel_config.tensor_parallel_size
    reasons = {
        "not a wide-residual stack": getattr(model.config, "num_residual_streams", 1)
        <= 1,
        "tensor_parallel_size is not in {2, 4, 8, 16}": not (
            1 < tp_size <= 16 and 128 % tp_size == 0
        ),
        "pipeline parallelism": parallel_config.pipeline_parallel_size > 1,
        "data parallelism": parallel_config.data_parallel_size > 1,
        "prefill context parallelism": (
            parallel_config.prefill_context_parallel_size > 1
        ),
        "ubatching is enabled": parallel_config.use_ubatching,
        "LoRA": vllm_config.lora_config is not None,
        "VLLM_BATCH_INVARIANT is enabled": envs.VLLM_BATCH_INVARIANT,
        "torch.compile is enabled": (
            vllm_config.compilation_config.mode != CompilationMode.NONE
        ),
        "model dtype is not BF16": (vllm_config.model_config.dtype != torch.bfloat16),
        "hidden_size is not a multiple of 128": model.config.hidden_size % 128 != 0,
        "not an SM100-family CUDA device": not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
        ),
    }
    names = [name for name, hit in reasons.items() if hit]
    return ", ".join(names) or None


def _reducing_linear(
    module: nn.Module, what: str, *, deferred_ar: bool = False
) -> RowParallelLinear | str:
    expected_reduce = not deferred_ar
    linears = [
        m
        for m in module.modules()
        if isinstance(m, RowParallelLinear) and m.reduce_results is expected_reduce
    ]
    if len(linears) != 1:
        kind = "deferred-AR" if deferred_ar else "all-reducing"
        return f"{what} has {len(linears)} {kind} RowParallelLinear, not 1"
    return linears[0]


def _partial_sum_switches(
    model: Any,
) -> tuple[list[tuple[nn.Module, RowParallelLinear]], list[MoERunner]] | str:
    """Collect output projections and routed MoE runners managed by SP residual."""
    linears: list[tuple[nn.Module, RowParallelLinear]] = []
    runners: list[MoERunner] = []
    for layer in model.layers[model.start_layer : model.end_layer]:
        sublayers = [("self_attn", layer.self_attn)]
        if layer.mlp is not None:
            sublayers.append(
                ("shared_experts", layer.mlp.shared_experts)
                if layer.spec.is_moe
                else ("mlp", layer.mlp)
            )
        # The routed overlap's blocks all-reduce their mixer and shared experts
        # themselves, and its routed experts return partial sums.
        overlap = getattr(layer, "routed_moe_overlap", None) is not None
        deferred_ar = getattr(layer, "fuse_wide_ar", False) or overlap
        for what, module in sublayers:
            linear = _reducing_linear(
                module,
                f"layer {layer.layer_idx} {what}",
                deferred_ar=deferred_ar,
            )
            if isinstance(linear, str):
                return linear
            linears.append((module, linear))
        if layer.spec.is_moe and not overlap:
            moe_config = layer.mlp.experts.moe_config
            if moe_config.skip_final_all_reduce or moe_config.is_sequence_parallel:
                return f"layer {layer.layer_idx} experts do not all-reduce at the end"
            runners.append(layer.mlp.experts)
    return linears, runners


class SPResidual:
    """Token gate and sublayer switches for one wide-residual MistralModel."""

    def __init__(
        self,
        *,
        min_tokens: int,
        fused_linears: Sequence[tuple[nn.Module, RowParallelLinear]],
        unfused_linears: Sequence[RowParallelLinear],
        runners: Sequence[MoERunner],
        gemm_rs: "GemmRsAr",
        local_moe_layers: Sequence[Any] = (),
    ) -> None:
        self.min_tokens = min_tokens
        self.fused_linears: frozenset[RowParallelLinear] = frozenset(
            linear for _, linear in fused_linears
        )
        self.scattered_modules: frozenset[nn.Module] = frozenset(
            module for module, _ in fused_linears
        )
        self.unfused_linears = tuple(unfused_linears)
        # Only toggle reduce_results for projections that normally all-reduce;
        # layers with fuse_wide_ar already defer their all-reduce.
        self._toggle_linears = tuple(
            linear for linear in unfused_linears if linear.reduce_results
        )
        self.runners = tuple(runners)
        self.gemm_rs: GemmRsAr = gemm_rs
        self._local_moe_layers = list(local_moe_layers)
        self.enabled = True
        self._checked = False

    def applies(self, num_tokens: int) -> bool:
        """Whether a step of `num_tokens` tokens runs the SP wide-residual path."""
        if (
            not self.enabled
            or num_tokens <= 0
            or num_tokens < self.min_tokens
            or num_tokens > self.gemm_rs.max_M
        ):
            return False
        if not self._checked:
            # MoE kernels are finalized after weight loading.
            self._checked = True
            if self._local_moe_layers and any(
                layer.mlp.experts.is_monolithic for layer in self._local_moe_layers
            ):
                for layer in self._local_moe_layers:
                    prologue = layer.sp_residual_local_prologue
                    if prologue is not None:
                        layer.sp_residual_local_prologue = replace(
                            prologue, local_moe=False
                        )
                self._local_moe_layers.clear()
                logger.warning_once(
                    "SP residual local MoE routing off: monolithic MoE kernels "
                    "route router logits themselves"
                )
            reduced = [r for r in self.runners if r._fused_output_is_reduced]
            if reduced:
                self.enabled = False
                logger.warning_once(
                    "SP residual (gemm_rs) off: %d MoE kernels all-reduce their own "
                    "output, so SP residual cannot reduce-scatter it",
                    len(reduced),
                )
                return False
        return True

    @contextlib.contextmanager
    def active(self) -> Iterator[None]:
        """Switch sublayers to fused GEMM+RS / partial-sum mode for one step."""
        token = _active_sp.set(self)
        for linear in self._toggle_linears:
            linear.reduce_results = False
        for runner in self.runners:
            runner.moe_config.skip_final_all_reduce = True
        try:
            yield
        finally:
            _active_sp.reset(token)
            for linear in self._toggle_linears:
                linear.reduce_results = True
            for runner in self.runners:
                runner.moe_config.skip_final_all_reduce = False


def make_sp_residual(vllm_config: VllmConfig, model: Any) -> SPResidual | None:
    """Build SP residual for a wide-residual `MistralModel`, or None when
    disabled or unsupported on this deployment."""
    if getattr(model.config, "num_residual_streams", 1) <= 1 or not bool(
        int(os.getenv("VLLM_MISTRAL_SP_RESIDUAL", "1"))
    ):
        return None

    name = type(model).__name__
    min_tokens = int(os.getenv("VLLM_MISTRAL_SP_RESIDUAL_MIN_TOKENS", "1024"))
    reason = unsupported_reason(vllm_config, model)
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    if reason is None and max_tokens < min_tokens:
        reason = (
            f"max_num_batched_tokens ({max_tokens}) is below "
            f"VLLM_MISTRAL_SP_RESIDUAL_MIN_TOKENS ({min_tokens})"
        )
    switches = ([], []) if reason is not None else _partial_sum_switches(model)
    if isinstance(switches, str):
        reason = switches

    fused_linears: list[tuple[nn.Module, RowParallelLinear]] = []
    unfused_linears: list[RowParallelLinear] = []
    gemm_rs: GemmRsAr | None = None
    runners: list[MoERunner] = []
    if reason is None:
        assert not isinstance(switches, str)
        all_linears, runners = switches
        from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
            get_gemm_rs_ar,
            maybe_init_gemm_rs_ar,
        )

        if not maybe_init_gemm_rs_ar(
            vllm_config, N=model.config.hidden_size, all_reduce=False
        ):
            reason = "GEMM-RS is unavailable on this deployment"
        else:
            gemm_rs = get_gemm_rs_ar()
            for module, linear in all_linears:
                if linear.bias is None and gemm_rs.can_run(linear):
                    fused_linears.append((module, linear))
                else:
                    unfused_linears.append(linear)
            if not fused_linears:
                reason = "no row-parallel projection is compatible with GEMM-RS"
            elif unfused_linears:
                gemm_rs.warn_incompatible_projection()

    if reason is not None:
        if vllm_config.parallel_config.tensor_parallel_size > 1:
            logger.info_once("SP residual (gemm_rs) off for %s: %s", name, reason)
        return None

    assert gemm_rs is not None
    total_linears = len(fused_linears) + len(unfused_linears)
    logger.info_once(
        "SP residual (gemm_rs) on for %s: steps of >= %d tokens (%d/%d "
        "row-parallel projections fused GEMM+RS)",
        name,
        min_tokens,
        len(fused_linears),
        total_linears,
    )
    local_moe_layers: list[Any] = []
    if bool(int(os.getenv("VLLM_MISTRAL_SP_RESIDUAL_LOCAL_PROLOGUE", "1"))):
        local_prologue_min_tokens = int(
            os.getenv("VLLM_MISTRAL_SP_RESIDUAL_LOCAL_PROLOGUE_MIN_TOKENS", "2048")
        )
        if max_tokens < local_prologue_min_tokens:
            logger.info_once(
                "SP residual (gemm_rs) local prologue off for %s: "
                "max_num_batched_tokens (%d) is below "
                "VLLM_MISTRAL_SP_RESIDUAL_LOCAL_PROLOGUE_MIN_TOKENS (%d)",
                name,
                max_tokens,
                local_prologue_min_tokens,
            )
        else:
            local_moe_layers = _enable_local_prologue(
                model, name, min_tokens=local_prologue_min_tokens
            )
    return SPResidual(
        min_tokens=min_tokens,
        fused_linears=fused_linears,
        unfused_linears=unfused_linears,
        runners=runners,
        gemm_rs=gemm_rs,
        local_moe_layers=local_moe_layers,
    )


def _enable_local_prologue(model: Any, name: str, *, min_tokens: int) -> list[Any]:
    """Attach each block's `LocalPrologue` and wrap custom MoE routers in
    `LocalRouting`. Returns the layers with local MoE routing enabled."""
    mxfp8 = 0
    local_moe_layers: list[Any] = []
    for layer in model.layers[model.start_layer : model.end_layer]:
        mixer, ffn = layer.sp_residual_mxfp8_readers()
        local_moe = False
        if layer.spec.is_moe:
            router = getattr(layer.mlp.experts, "router", None)
            if isinstance(router, CustomRoutingRouter):
                router.custom_routing_function = LocalRouting(
                    router.custom_routing_function
                )
                local_moe = True
                local_moe_layers.append(layer)
        prologue = LocalPrologue(
            mxfp8_mixer=takes_gathered_mxfp8(mixer),
            mxfp8_ffn=takes_gathered_mxfp8(ffn),
            local_moe=local_moe,
            min_tokens=min_tokens,
        )
        if prologue.mxfp8_mixer or prologue.mxfp8_ffn or prologue.local_moe:
            layer.sp_residual_local_prologue = prologue
        mxfp8 += prologue.mxfp8_mixer + prologue.mxfp8_ffn
    if mxfp8 or local_moe_layers:
        logger.info_once(
            "SP residual (gemm_rs) local prologue on for %s: steps of >= %d tokens "
            "(%d sublayer inputs gathered in MXFP8, %d MoE routers on local rows)",
            name,
            min_tokens,
            mxfp8,
            len(local_moe_layers),
        )
    return local_moe_layers
