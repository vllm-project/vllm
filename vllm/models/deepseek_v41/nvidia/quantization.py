# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 quantization methods on NVIDIA GPUs before SM100.

`DeepseekV4FP8Config` asks this module, on CUDA only, for the methods of
the MXFP8 linear layers and of the MXFP4 routed experts:

- On A100 (SM80) the MXFP8 linear layers run as BF16 GEMMs on weights
  dequantized once at load, and decode steps of a few rows on an FP8 GEMV
  kernel that reads a packed copy of the FP8 weights.
- On A100 the Marlin MXFP4 experts pad the per-rank intermediate size to a
  multiple of 64 instead of 128, and leave their top-k reduction to the next
  mHC boundary.

Every other GPU gets the stock methods.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import torch

import vllm._custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
    MarlinExperts,
    fused_marlin_moe,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    get_marlin_workspace,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.utils.math_utils import round_up

from .sm80_prefill import use_marlin

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        ExpertTokensMetadata,
    )
    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod

logger = init_logger(__name__)


def mxfp8_linear_as_bf16() -> bool:
    """Whether the MXFP8 linear layers run as BF16 GEMMs: on A100 (SM80),
    whose MXFP8 kernel (Marlin) is slower than cuBLAS on the weights
    dequantized once at load at decode sizes, and whose attention reads the
    BF16 `wo_a` weight."""
    return current_platform.is_device_capability(80)


# Decode steps of at most this many rows run the MXFP8 linear layers on the
# FP8 GEMV kernel (``specialized_decode/ampere/gemv.py``), which reads the FP8
# weights, half the bytes of the BF16 copy. Larger steps and prefill keep
# cuBLAS on the BF16 copy. On H100 at TP8 a layer's dense GEMMs take 0.65x
# cuBLAS's time at 6 rows, 0.71x at 12 and 0.77x at 24, and about the same
# time at 48. The packed copy costs N x K bytes per layer (about 29 MB per
# decoder layer, 1.2 GB per GPU at TP8), taken from the KV cache.
GEMV_MAX_ROWS = 24


def pack_for_gemv(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The GEMV kernel's copy of an MXFP8 weight `[N, K]` with row-expanded
    UE8M0 scales `[N, K / 32]`, or None for a weight it cannot take: a
    shape that is not whole 32 x 32 blocks, scales that differ within a block's
    rows, or a scale above `2^7`."""
    from .specialized_decode.ampere.gemv import GROUP, MAX_SCALE_CODE, pack_weight

    n, k = weight.shape
    if weight.element_size() != 1 or n % GROUP or k % GROUP:
        return None
    codes = scales[:n, : k // GROUP].contiguous().view(torch.uint8)
    blocks = codes.view(n // GROUP, GROUP, k // GROUP)
    if not torch.equal(blocks, blocks[:, :1].expand_as(blocks)):
        return None
    if int(codes.max()) > MAX_SCALE_CODE:
        return None
    return pack_weight(weight, codes)


@functools.cache
def bf16_mxfp8_linear_method_cls() -> type[ModelOptLinearMethod]:
    """`ModelOptLinearMethod` with the MXFP8 weights dequantized to BF16 at
    load (the emulation kernel) instead of the platform's MXFP8 kernel, and
    decode steps of at most `GEMV_MAX_ROWS` rows on the FP8 GEMV kernel."""
    from vllm.model_executor.kernels.linear.mxfp8.emulation import (
        EmulationMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod,
    )

    from .specialized_decode.ampere.gemv import mxfp8_gemv

    class DecodeGemvMxfp8LinearKernel(EmulationMxfp8LinearKernel):
        """BF16 cuBLAS on the weights dequantized at load, and the FP8 GEMV
        on a packed copy of the FP8 weights for small decode steps."""

        # The packed weights, their scale factors and their own ticket
        # counters (one per 16 rows; projections of one layer run on several
        # streams at once), or None when the GEMV cannot take the weight.
        gemv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            weight, scales = layer.weight, layer.weight_scale
            assert isinstance(weight, torch.Tensor)
            assert isinstance(scales, torch.Tensor)
            packed = None
            if self.config.bmm_batch_size is None:
                packed = pack_for_gemv(weight.data, scales.data)
            super().process_weights_after_loading(layer)
            if self.gemv is not None:
                # A reload of the weights (reload_weights, a weight update in
                # RL) runs this again, and captured CUDA graphs read the first
                # packed copy by its address: write the new one into it. (A
                # reload in the kernel's own format copies only the layer's
                # parameters and leaves the packed copy as it was.)
                if packed is None:
                    raise RuntimeError(
                        "reloaded MXFP8 weights no longer fit the FP8 GEMV"
                    )
                self.gemv[0].copy_(packed[0])
                self.gemv[1].copy_(packed[1])
            elif packed is not None:
                blocks, factors = packed
                counters = torch.zeros(
                    blocks.shape[0], dtype=torch.int32, device=blocks.device
                )
                self.gemv = (blocks, factors, counters)

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if (
                self.gemv is not None
                and bias is None
                and x.dim() == 2
                and 0 < x.shape[0] <= GEMV_MAX_ROWS
                and x.dtype == torch.bfloat16
                and x.stride(1) == 1
                and x.stride(0) % 8 == 0
                and x.data_ptr() % 16 == 0
            ):
                blocks, factors, counters = self.gemv
                return mxfp8_gemv(x, blocks, factors, counters=counters)
            return super().apply_weights(layer, x, bias)

    class BF16Mxfp8LinearMethod(ModelOptLinearMethod):
        """The MXFP8 linear layer as a BF16 GEMM on dequantized weights."""

        # As declared by `ModelOptLinearMethod`, which holds any selected
        # kernel; mypy would otherwise type it from the assignment below.
        kernel: Any

        def create_weights(self, layer, *args, **kwargs) -> None:
            super().create_weights(layer, *args, **kwargs)
            logger.info_once(
                "DeepSeek-V4.1 MXFP8 linear layers: BF16 GEMMs on weights "
                "dequantized at load, FP8 GEMV up to %d rows, in place of %s",
                GEMV_MAX_ROWS,
                type(self.kernel).__name__,
            )
            self.kernel = DecodeGemvMxfp8LinearKernel(
                Mxfp8LinearLayerConfig(
                    weight_shape=self.fmt.kernel_weight_shape(layer),
                    bmm_batch_size=getattr(layer, "bmm_batch_size", None),
                )
            )

    return BF16Mxfp8LinearMethod


def mxfp8_linear_method_cls() -> type[ModelOptLinearMethod]:
    """The method of the MXFP8 linear layers (`mxfp8_linear_as_bf16`)."""
    if mxfp8_linear_as_bf16():
        return bf16_mxfp8_linear_method_cls()
    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod

    return ModelOptLinearMethod


@functools.cache
def _identity_index(device: torch.device, length: int) -> torch.Tensor:
    """`arange(length)` as INT32 on `device`, one copy per process: a
    weight reload rebuilds the experts, and the captured CUDA graphs keep
    reading this address."""
    return torch.arange(length, dtype=torch.int32, device=device)


class DeferringMarlinExperts(MarlinExperts):
    """Marlin's experts that can leave the top-k reduction to the next mHC
    boundary's fused all-reduce (`AllReduceMHC.finalize`), as SM100's
    TRT-LLM-Gen experts do: when the layer's config defers a call, GEMM2
    writes its rows unweighted, one per route, and the boundary weights and
    sums them and adds the shared output inside the all-reduce. The rows are
    in route order, so the boundary's row index is the identity: one copy
    per device (`_identity_index`) serves every deferred call (Marlin's
    `post_gemm2_hook` path would build it with a kernel per call)."""

    route_index: torch.Tensor | None = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Take the deferred calls' row index, outside any CUDA graph."""
        super().process_weights_after_loading(layer)
        if self.moe_config.use_deferred_moe_finalize:
            max_num_tokens = self.moe_config.defer_moe_finalize_max_num_tokens
            assert max_num_tokens > 0 and self.w1_scale is not None
            self.route_index = _identity_index(
                self.w1_scale.device, max_num_tokens * self.moe_config.experts_per_token
            )

    def _try_split_routes(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
    ) -> bool:
        """Run full TP8 prefill chunks with a second tile size for short tails.

        With 4096 x 6 routes over 384 experts, Marlin chooses a 64-row tile.
        An expert receiving 65 rows then computes 128. Send remainders of
        1..16 to a separate launch, retaining each route's original output
        address so both GEMMs share the same activation and reduction.
        """
        m, k, e, hidden, n = 4096, 6, 384, 5120, 320
        s1, s2 = self.w1_scale, self.w2_scale
        if (
            not self.quant_config.use_mxfp4_w4a16
            or s1 is None
            or s2 is None
            or not activation.is_gated
            or not hidden_states.is_cuda
            or hidden_states.shape != (m, hidden)
            or output.shape != (m, hidden)
            or topk_ids.shape != (m, k)
            or topk_ids.dtype not in (torch.int32, torch.int64)
            or topk_weights.shape != (m, k)
            or topk_weights.dtype != torch.float32
            or w1.shape != (e, hidden // 16, 4 * n)
            or w2.shape != (e, n // 16, 2 * hidden)
            or w1.dtype != torch.int32
            or w2.dtype != torch.int32
            or s1.shape != (e, hidden // 32, 2 * n)
            or s2.shape != (e, n // 32, hidden)
            or s1.dtype != torch.float8_e8m0fnu
            or s2.dtype != torch.float8_e8m0fnu
            or workspace2.numel() < m * k * hidden
            or workspace13.numel() < m * k * n
        ):
            return False
        buffers = (hidden_states, output, workspace13, workspace2)
        if any(x.dtype != torch.bfloat16 for x in buffers) or any(
            x.device != hidden_states.device or not x.is_contiguous()
            for x in (*buffers, w1, w2, s1, s2, topk_weights, topk_ids)
        ):
            return False

        ids, labels, padded = torch.ops._C.dsv41_sm80_routes(topk_ids)
        # Each expert has at most one short tile. Slice at the fixed
        # capacity boundary to avoid reading either count back to the CPU.
        schedules = (
            (64, ids[: -16 * e], labels[:-e], padded[:1]),
            (16, ids[-16 * e :], labels[-e:], padded[1:]),
        )
        workspace = get_marlin_workspace(hidden_states.device)
        # As in MarlinExperts.apply, the caller swaps the workspaces.
        first = _resize_cache(workspace2, (m * k, 2 * n))
        middle = _resize_cache(workspace13, (m * k, n))
        final = _resize_cache(workspace2, (m * k, hidden))

        def gemm(
            src: torch.Tensor,
            dst: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None,
            scale: torch.Tensor,
            top_k: int,
        ) -> None:
            for size, routes, experts, count in schedules:
                ops.moe_wna16_marlin_gemm(
                    src,
                    dst,
                    weight,
                    bias,
                    scale,
                    None,
                    None,
                    workspace,
                    routes,
                    experts,
                    count,
                    topk_weights,
                    moe_block_size=size,
                    top_k=top_k,
                    mul_topk_weights=top_k == 1,
                    b_q_type=scalar_types.float4_e2m1f,
                    size_m=src.size(0),
                    size_n=dst.size(1),
                    size_k=src.size(1),
                    use_atomic_add=False,
                    use_fp32_reduce=True,
                    is_zp_float=False,
                )

        gemm(
            self._maybe_emulate_act_quant(hidden_states), first, w1, self.w1_bias, s1, k
        )
        self.activation(activation, middle, first, topk_ids=topk_ids, expert_map=None)
        gemm(middle, final, w2, self.w2_bias, s2, 1)
        # The planner leaves skipped slots untouched. Never reduce a stale row
        # from the shared workspace, even when a padded route is out of range.
        valid_ids = topk_ids.masked_fill(topk_ids >= e, -1)
        ops.moe_sum(final.view(m, k, hidden), output, valid_ids)
        return True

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
        expert_tokens_meta: ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> UnfinalizedMoEOutput | None:
        # The layer routes the output by the same answer, so a call it defers
        # must defer.
        if not self.moe_config.should_defer_moe_finalize(hidden_states.shape[0]):
            if (
                hidden_states.shape[0] == 4096
                and use_marlin()
                and global_num_experts in (-1, 384)
                and expert_map is None
                and not apply_router_weight_on_input
                and self.post_gemm2_hook is None
                and self._lora_context is None
                and self._try_split_routes(
                    output,
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    activation,
                    workspace13,
                    workspace2,
                )
            ):
                return None
            super().apply(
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
            return None
        if (
            self.post_gemm2_hook is not None
            or self._lora_context is not None
            or apply_router_weight_on_input
            or expert_map is not None
        ):
            raise NotImplementedError(
                "A deferred Marlin call takes no post-GEMM2 hook, LoRA, router "
                "weights on the input or expert map."
            )
        assert self.w1_scale is not None and self.w2_scale is not None
        assert self.route_index is not None
        routes: list[torch.Tensor] = []
        # As MarlinExperts.apply, but GEMM2 leaves its rows unweighted and
        # moe_sum keeps them.
        fused_marlin_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            bias1=self.w1_bias,
            bias2=self.w2_bias,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            global_scale1=self.g1_alphas,
            global_scale2=self.g2_alphas,
            w1_zeros=self.w1_zp,
            w2_zeros=self.w2_zp,
            quant_type_id=self.quant_type_id,
            global_num_experts=global_num_experts,
            activation=activation,
            activation_func=self.activation,
            activation_config=self.activation_config,
            moe_sum=lambda rows, *_: routes.append(rows),
            output=output,
            # Swapped as in MarlinExperts.apply (see workspace_shapes).
            intermediate_cache13=workspace2,
            intermediate_cache2=workspace13,
            mul_topk_weights_in_gemm2=False,
        )
        num_routes = topk_ids.numel()
        return UnfinalizedMoEOutput(
            gemm2_permuted=routes[0].view(num_routes, -1),
            expert_weights=topk_weights,
            expanded_idx_to_permuted_idx=self.route_index[:num_routes].view_as(
                topk_ids
            ),
            route_major=True,
        )


class MarlinMxfp4MoEMethod(Mxfp4MoEMethod):
    """The MXFP4 routed experts on SM80: with the Marlin backend, the
    per-rank intermediate size is padded to a multiple of 64 instead of 128.

    Marlin's MXFP4 path rounds the intermediate size up to 128, but Marlin
    needs only 64, its smallest N tile of GEMM1 and K tile of GEMM2 (as
    `marlin_moe_padded_intermediate` states). At TP8 the 2304-wide experts
    leave 288 columns per rank: 384 with 128, so a quarter of every expert's
    bytes are zeros, and 320 with 64. The padded weights are zero, so the
    products are unchanged; only FP32 summation orders change (GEMM2's K
    split, and how the GEMMs split their work across SMs).

    The backend is vLLM's choice: Marlin on SM80."""

    def __init__(self, moe: FusedMoEConfig, activation_key: QuantKey | None = None):
        super().__init__(moe, activation_key=activation_key)
        if (
            current_platform.is_device_capability(80)
            and self.experts_cls is MarlinExperts
        ):
            # SM80 reduces at the mHC boundaries with its own kernel, which
            # can take the top-k reduction too.
            self.experts_cls = DeferringMarlinExperts

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> tuple[int, int]:
        """The stock sizes, except the Marlin intermediate size (class
        docstring)."""
        hidden_size, rounded = super().maybe_roundup_sizes(
            hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config
        )
        if self.mxfp4_backend == Mxfp4MoeBackend.MARLIN:
            rounded = round_up(intermediate_size_per_partition, 64)
        return hidden_size, rounded


def mxfp4_moe_method(moe: FusedMoEConfig) -> Mxfp4MoEMethod:
    """The method of the MXFP4 routed experts: `MarlinMxfp4MoEMethod`
    on A100 (SM80), the stock method elsewhere, with the checkpoint's MXFP8
    activation."""
    method_cls = (
        MarlinMxfp4MoEMethod
        if current_platform.is_device_capability(80)
        else Mxfp4MoEMethod
    )
    return method_cls(moe, activation_key=kMxfp8Dynamic)
