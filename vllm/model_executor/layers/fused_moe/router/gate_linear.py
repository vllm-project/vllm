# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from functools import cache

import torch
from torch.nn.parameter import Parameter

import vllm._custom_ops as ops
import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.linear import (
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.utils import refill_derived
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)


@PluggableLayer.register("gate_linear")
class GateLinear(ReplicatedLinear):
    """MoE gate linear layer with multi-tier GEMM dispatch:

    1. cuteDSL ll_bf16_gemm (SM90+; bf16 in, fp32 out, K divisible by 8;
       M<=16, or M<=32 on SM12x)
    2. fp32 specialized kernel (bf16/fp32 in, fp32 out; SM90+
       model-specific shapes and batch limits, gfx950 any shape with M<=32)
    3. cuteDSL ll_fp32w_gemm (SM90+; bf16/fp16/fp32 in, fp32 out, any shape;
       M<=32 on SM90/SM100, M<=16 bf16/fp16 and M<=4 fp32 on SM12x)
    4. bf16x3 CuteDSL kernel (SM90 or SM100, bf16 in, fp32 weight)
    5. ROCm bf16x3 router GEMM (gfx950, bf16 in, fp32 weight, fp32 out,
       M>=2048)
    6. cuBLAS bf16×bf16→fp32 (SM90+ + bf16 weight + fp32 out_dtype); gfx950
       routes low M through the tier 2 kernel
    7. F.linear via ReplicatedLinear (ultimate fallback)

    The `out_dtype` attribute is mutable and can be set after init
    (e.g. when the required dtype depends on the expert quantization
    method which is only known later).

    A `quant_config` that actually quantizes the gate disables every
    specialized tier, leaving plain `ReplicatedLinear` behavior.

    `VLLM_BATCH_INVARIANT` also disables tiers 1-5: they pick kernels and
    split-K from the token count and skip the batch-invariant linear path.
    """

    # (hidden_size, num_experts) pairs with an instantiated fp32 kernel.
    FP32_SUPPORTED_SHAPES = {
        (3072, 256),
        (6144, 128),
        (5120, 256),
        (4096, 352),
        (8192, 256),
    }
    FP32_MAX_TOKENS = 32
    # Largest batch for which tier 1 beats the cuBLAS epilogue. Subclasses
    # whose router shape stays ahead further up the range may raise it.
    LL_BF16_MAX_TOKENS = 16
    # On SM12x, ll_bf16 with the SM12x default split-K config beats cuBLAS
    # for every router shape measured up to M=32.
    SM120_LL_BF16_MAX_TOKENS = 32
    # Largest batch for which tier 3 (ll_fp32w) beats cuBLAS.
    LL_FP32W_MAX_TOKENS = 32
    # On SM12x, ll_fp32w beats cuBLAS across measured router shapes up to
    # M=16 for bf16/fp16 activations (wide shapes like K=7168, N=384 fall
    # behind cuBLAS at M=24-32) and up to M=4 for fp32 activations (where
    # cuBLAS pays no input-cast kernel).
    SM120_LL_FP32W_MAX_TOKENS = 16
    SM120_LL_FP32W_FP32_MAX_TOKENS = 4

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        out_dtype: torch.dtype | None = None,
        params_dtype: torch.dtype | None = None,
        force_fp32_compute: bool = False,
        skip_bias_add: bool = False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        return_bias: bool = True,
    ):
        is_hopper = current_platform.is_device_capability((9, 0))
        is_blackwell = current_platform.is_device_capability_family(100)
        is_sm120 = current_platform.is_cuda() and (
            current_platform.is_device_capability_family(120)
        )
        cdna_version = 0
        if current_platform.is_rocm():
            from vllm.platforms.rocm import get_cdna_version

            cdna_version = get_cdna_version()
        batch_invariant = envs.VLLM_BATCH_INVARIANT
        can_use_specialized_kernels = (
            current_platform.is_cuda()
            and (is_hopper or is_blackwell)
            and not bias
            and not batch_invariant
        )

        sm120_ll_bf16_router = is_sm120 and not bias and not batch_invariant
        if sm120_ll_bf16_router:
            from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
                is_available as is_ll_bf16_gemm_available,
            )

            sm120_ll_bf16_router = is_ll_bf16_gemm_available()

        # If fp32 compute is required and no specialized kernel is available,
        # store weights in fp32 so the fallback linear path computes in fp32.
        # The bf16 kernels accumulate in fp32, so they keep the bf16 weight.
        if force_fp32_compute and not (
            can_use_specialized_kernels or sm120_ll_bf16_router
        ):
            params_dtype = torch.float32

        super().__init__(
            input_size,
            output_size,
            bias=bias,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
            return_bias=return_bias,
        )
        self.out_dtype = out_dtype
        self.is_hopper = is_hopper
        self.cdna_version = cdna_version

        # A quantized gate exposes no plain ``weight``, so every specialized
        # tier below is disabled and forward falls back to ReplicatedLinear.
        self.is_unquantized = isinstance(self.quant_method, UnquantizedLinearMethod)
        can_use_specialized_kernels &= self.is_unquantized

        self.allow_specialized_router_gemm = can_use_specialized_kernels
        self._sm120_ll_bf16_router = sm120_ll_bf16_router and self.is_unquantized
        self._sm120_ll_fp32w_router = (
            is_sm120 and self.is_unquantized and not bias and not batch_invariant
        )

        # fp32 specialized kernel eligibility (exact dims, fp32 weight)
        self.allow_fp32_router_gemm = (
            self.is_unquantized
            and not batch_invariant
            and not bias
            and self.weight.dtype == torch.float32
            and (
                (
                    current_platform.is_cuda()
                    and (is_hopper or is_blackwell)
                    and (input_size, output_size) in self.FP32_SUPPORTED_SHAPES
                )
                # FP32 weights: gfx950 only. The gfx1250 path needs BF16 weights.
                or cdna_version == 4
            )
        )
        self.allow_bf16x3_router_gemm = (
            self.is_unquantized
            and not batch_invariant
            and not bias
            and self.weight.dtype == torch.float32
            and current_platform.is_cuda()
            and (is_hopper or is_blackwell)
            and input_size % 8 == 0
        )

        # Fused bf16 x bf16 -> fp32 GEMM eligibility. torch.mm's out_dtype
        # epilogue folds the fp32 cast into the GEMM, removing the standalone
        # bf16->fp32 copy kernel that otherwise runs before grouped_topk. This is
        # the plain cuBLAS (CUDA) / hipBLASLt (ROCm) out_dtype epilogue, so it
        # applies on any CUDA-alike device (no bias, since torch.mm has no bias
        # term). The specialized-kernel gate above excludes family-120 Blackwell
        # (GB10 / DGX Spark), which this tier still covers. See #49921.
        self._router_gemm_no_bias = self.is_unquantized and not bias
        self._router_gemm_cublas_capable = (
            (current_platform.is_cuda() or current_platform.is_rocm())
            and self._router_gemm_no_bias
            and not batch_invariant
        )
        self.allow_cublas_router_gemm = (
            self._router_gemm_cublas_capable
            and self.weight.dtype == torch.bfloat16
            and self.out_dtype == torch.float32
        )

        # ROCm bf16x3 router GEMM eligibility. out_dtype may still be None here
        # and is folded in by set_out_dtype; the split itself is only built
        # once the tier is known to be on (see _GateLinearMethod).
        from vllm.model_executor.layers.fused_moe.router import (
            bf16x3_router_gemm_rocm,
        )

        self._rocm_bf16x3_weight_eligible = (
            self._router_gemm_no_bias
            and not batch_invariant
            and self.weight.dtype == torch.float32
            and bf16x3_router_gemm_rocm.platform_supported()
        )
        self.allow_rocm_bf16x3_router_gemm = (
            self._rocm_bf16x3_weight_eligible and self.out_dtype == torch.float32
        )
        # Filled in by process_weights_after_loading. Not persistent: it is
        # derived from `weight` rather than loaded from a checkpoint.
        self.register_buffer("_bf16x3_weight", None, persistent=False)
        if self._rocm_bf16x3_weight_eligible:
            # Safe to swap after create_weights() because
            # UnquantizedLinearMethod holds no per-layer state. Asserted
            # because the swap would silently drop quantization if a
            # quant_config were ever plumbed into this layer.
            assert isinstance(self.quant_method, UnquantizedLinearMethod)
            self.quant_method = _GateLinearMethod()
            logger.info_once("Enabled ROCm BF16x3 router GEMM.")

        # cuteDSL ll_bf16_gemm/ll_fp32w_gemm eligibility. Any dims supported, but
        # SM90+ required because:
        # 1. PDL support. Both dot-product and split-K kernels.
        # 2. Thread Block Clusters. Split-K kernel for cross-CTA reduction.
        # SM12x supports ll_bf16_gemm for bf16 router weights and ll_fp32w_gemm
        # (dot-product only, no clusters) for fp32 router weights, any router
        # shape. Batch limits: SM120_LL_BF16_MAX_TOKENS,
        # SM120_LL_FP32W_MAX_TOKENS (bf16/fp16 activations) and
        # SM120_LL_FP32W_FP32_MAX_TOKENS (fp32 activations).
        self.allow_ll_bf16_gemm = False
        self.allow_ll_fp32w_gemm = False
        self._ll_fp32w_max_tokens = self.LL_FP32W_MAX_TOKENS
        self._ll_fp32w_fp32_max_tokens = self.LL_FP32W_MAX_TOKENS
        if can_use_specialized_kernels:
            from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
                is_available as is_ll_bf16_gemm_available,
            )
            from vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w import (
                is_available as is_ll_fp32w_gemm_available,
            )

            self.allow_ll_bf16_gemm = (
                is_ll_bf16_gemm_available()
                and self.weight.dtype == torch.bfloat16
                and self.out_dtype == torch.float32
            )
            self.allow_ll_fp32w_gemm = (
                is_ll_fp32w_gemm_available()
                and self.weight.dtype == torch.float32
                and self.out_dtype == torch.float32
            )
        if self._sm120_ll_bf16_router:
            self.allow_ll_bf16_gemm = (
                self.weight.dtype == torch.bfloat16 and self.out_dtype == torch.float32
            )
            self.LL_BF16_MAX_TOKENS = self.SM120_LL_BF16_MAX_TOKENS
        if self._sm120_ll_fp32w_router:
            from vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w import (
                is_available as is_ll_fp32w_gemm_available,
            )

            self.allow_ll_fp32w_gemm = (
                is_ll_fp32w_gemm_available()
                and self.weight.dtype == torch.float32
                and self.out_dtype == torch.float32
            )
            if not any(
                "LL_FP32W_MAX_TOKENS" in cls.__dict__
                for cls in type(self).__mro__[: type(self).__mro__.index(GateLinear)]
            ):
                self._ll_fp32w_max_tokens = self.SM120_LL_FP32W_MAX_TOKENS
            self._ll_fp32w_fp32_max_tokens = min(
                self._ll_fp32w_max_tokens, self.SM120_LL_FP32W_FP32_MAX_TOKENS
            )

        self._register_ll_fp32w_warmup()
        if self.allow_bf16x3_router_gemm and is_hopper:
            self._register_sm90_bf16x3_warmup()

    def _register_sm90_bf16x3_warmup(self) -> None:
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None:
            return

        from vllm.model_executor.layers.fused_moe.router.bf16x3_router_gemm_sm90 import (  # noqa: E501
            _SM90_BF16X3_ROUTER_GEMM_KERNEL,
        )

        _SM90_BF16X3_ROUTER_GEMM_KERNEL.register_warmup(
            K=self.weight.shape[1],
            E=self.weight.shape[0],
            max_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
        )

    def _register_ll_fp32w_warmup(self) -> None:
        # Based on multi-tier GEMM dispatch. See above.
        # This avoids compiling LL_FP32W_GEMM_KERNEL if not used.
        if not self.allow_ll_fp32w_gemm or self.allow_fp32_router_gemm:
            return

        from vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w import (
            LL_FP32W_GEMM_KERNEL,
        )

        # FP16 remains runtime-supported; JIT monitoring reports unexpected use.
        # The kernel supports it, but there is no FP16 activation use case yet.
        shapes = ((self.weight.shape[1], self.weight.shape[0]),)
        if self._ll_fp32w_max_tokens == self._ll_fp32w_fp32_max_tokens:
            LL_FP32W_GEMM_KERNEL.register_warmup(
                shapes=shapes,
                m_values=range(1, self._ll_fp32w_max_tokens + 1),
                a_dtypes=(torch.bfloat16, torch.float32),
            )
        else:
            LL_FP32W_GEMM_KERNEL.register_warmup(
                shapes=shapes,
                m_values=range(1, self._ll_fp32w_max_tokens + 1),
                a_dtypes=(torch.bfloat16,),
            )
            LL_FP32W_GEMM_KERNEL.register_warmup(
                shapes=shapes,
                m_values=range(1, self._ll_fp32w_fp32_max_tokens + 1),
                a_dtypes=(torch.float32,),
            )

    def set_out_dtype(self, out_dtype: torch.dtype) -> None:
        """Set output dtype for the router logits after init.

        Useful when the required dtype depends on the expert quantization
        method which is only known after the gate is constructed.
        """
        if self.out_dtype is not None:
            raise ValueError("out_dtype has already been set")
        self.out_dtype = out_dtype

        if (
            not self.allow_cublas_router_gemm
            and self._router_gemm_cublas_capable
            and out_dtype == torch.float32
        ):
            self.allow_cublas_router_gemm = self.weight.dtype == torch.bfloat16

        # out_dtype may start as None -> recompute eligibility here
        self.allow_rocm_bf16x3_router_gemm = (
            self._rocm_bf16x3_weight_eligible and out_dtype == torch.float32
        )

        if self.allow_specialized_router_gemm or self._sm120_ll_bf16_router:
            from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
                is_available as is_ll_bf16_gemm_available,
            )

            self.allow_ll_bf16_gemm = (
                is_ll_bf16_gemm_available()
                and self.weight.dtype == torch.bfloat16
                and out_dtype == torch.float32
            )
        if self.allow_specialized_router_gemm or self._sm120_ll_fp32w_router:
            from vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w import (
                is_available as is_ll_fp32w_gemm_available,
            )

            self.allow_ll_fp32w_gemm = (
                is_ll_fp32w_gemm_available()
                and self.weight.dtype == torch.float32
                and out_dtype == torch.float32
            )
            self._register_ll_fp32w_warmup()

    def _return(
        self, output: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        return output if not self.return_bias else (output, None)

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        # Tier 1: cuteDSL ll_bf16_gemm (SM90+ and SM12x; bf16 in, fp32 out,
        # K divisible by 8). Wrapped in a custom op so torch.compile / CUDA-graph
        # capture does not freeze the runtime num_tokens branch.
        if self.allow_ll_bf16_gemm and x.dtype == torch.bfloat16:
            output = torch.ops.vllm.ll_bf16_router_gemm_dispatch(
                x, self.weight, self.LL_BF16_MAX_TOKENS
            )
            return self._return(output)

        # Tier 5: ROCm bf16x3 router GEMM. Checked before tier 2 because both
        # tiers claim the same gfx950 shapes and tier 2 returns
        # unconditionally; the custom op below picks between them on the
        # runtime num_tokens.
        if self.allow_rocm_bf16x3_router_gemm and x.dtype == torch.bfloat16:
            if self._bf16x3_weight is None:
                logger.warning_once(
                    "ROCm BF16x3 router GEMM is enabled for %s but its weight "
                    "split is missing; falling back to fp32.",
                    self.prefix,
                )
            else:
                output = torch.ops.vllm.rocm_bf16x3_router_gemm_dispatch(
                    x, self.weight, self._bf16x3_weight
                )
                return self._return(output)

        # Tier 2: fp32 specialized kernel (model-specific shapes, M<=32)
        # Dispatch is wrapped in a custom op so that torch.compile/CUDA-graph
        # capture does not freeze the runtime num_tokens branch.
        if self.allow_fp32_router_gemm and x.dtype in (
            torch.float32,
            torch.bfloat16,
        ):
            output = torch.ops.vllm.fp32_router_gemm_dispatch(
                x, self.weight, self.allow_bf16x3_router_gemm
            )
            return self._return(output)

        # Tier 3: cuteDSL ll_fp32w_gemm (SM90+ and SM12x; bf16/fp16/fp32 in,
        # fp32 out). Wrapped in a custom op so torch.compile / CUDA-graph
        # capture does not freeze the runtime num_tokens branch.
        if self.allow_ll_fp32w_gemm and x.dtype in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
        ):
            output = torch.ops.vllm.ll_fp32w_router_gemm_dispatch(
                x,
                self.weight,
                self._ll_fp32w_max_tokens,
                self._ll_fp32w_fp32_max_tokens,
                self.allow_bf16x3_router_gemm,
            )
            return self._return(output)

        # Tier 4: bf16x3 CuteDSL kernel for fp32 router weights. The arch comes
        # from __init__: a device query here breaks fullgraph torch.compile.
        if self.allow_bf16x3_router_gemm and x.dtype == torch.bfloat16:
            if self.is_hopper:
                from vllm.model_executor.layers.fused_moe.router.bf16x3_router_gemm_sm90 import (  # noqa: E501
                    bf16x3_router_gemm as sm90_bf16x3_router_gemm,
                )

                output = sm90_bf16x3_router_gemm(x, self.weight)
            else:
                from vllm.model_executor.layers.fused_moe.router.bf16x3_router_gemm_sm100 import (  # noqa: E501
                    bf16x3_router_gemm,
                )

                output = bf16x3_router_gemm(x, self.weight)
            return self._return(output)

        # Tier 6: cuBLAS bf16→fp32
        if self.allow_cublas_router_gemm and x.dtype == torch.bfloat16:
            if self.cdna_version >= 4:
                output = torch.ops.vllm.fp32_router_gemm_dispatch(x, self.weight, False)
            else:
                output = torch.mm(x, self.weight.T, out_dtype=torch.float32)
            return self._return(output)

        # Tier 7: F.linear (ReplicatedLinear)
        if (
            self.out_dtype is not None
            and self.is_unquantized
            and x.dtype != self.weight.dtype
        ):
            x = x.to(self.weight.dtype)
        base_output = super().forward(x)
        output_bias: Parameter | None = None
        if isinstance(base_output, tuple):
            output, output_bias = base_output
        else:
            output = base_output
        if self.out_dtype is not None and output.dtype != self.out_dtype:
            output = output.to(self.out_dtype)
        return output if not self.return_bias else (output, output_bias)


class _GateLinearMethod(UnquantizedLinearMethod):
    """UnquantizedLinearMethod plus the ROCm bf16x3 weight split.

    Building the split here rather than lazily in forward() charges it to the
    weights memory pool ahead of KV cache profiling, and rebuilds it on weight
    reload. The latter matters because an in-place `param.data.copy_()`
    leaves both `data_ptr()` and `_version` untouched, so a stale split
    cannot be detected from inside forward().

    `allow_rocm_bf16x3_router_gemm` is final by the time this runs: the only
    caller of `set_out_dtype` does so during model construction.
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # The base CPU branch may delete layer.weight, so it must run first;
        # nothing breaks today only because platform_supported() is False on
        # CPU.
        super().process_weights_after_loading(layer)
        if not layer.allow_rocm_bf16x3_router_gemm:
            return
        try:
            from vllm.model_executor.layers.fused_moe.router import (
                bf16x3_router_gemm_rocm,
            )

            # refilled in place: a reload reruns this, and captured graphs read it
            refill_derived(
                layer,
                "_bf16x3_weight",
                bf16x3_router_gemm_rocm.split_bf16x3(layer.weight),
            )
        except ValueError as exc:
            layer.allow_rocm_bf16x3_router_gemm = False
            logger.warning_once(
                "Disabling ROCm BF16x3 router GEMM for %s: %s", layer.prefix, exc
            )


_FP32_ROUTER_GEMM_MAX_TOKENS = GateLinear.FP32_MAX_TOKENS
# H200: BF16x3 overtakes the fp32 kernel at 18-28 tokens depending on the
# shape; 24 keeps every instantiated shape within 1.5 us of the faster one.
_SM90_FP32_ROUTER_GEMM_MAX_TOKENS = 24


@cache
def _is_hopper() -> bool:
    return current_platform.is_device_capability((9, 0))


@cache
def bf16x3_router_gemm_module():
    """The CuteDSL bf16x3 router GEMM module for this device (SM90 or SM100).

    Only for code that Dynamo does not trace, such as custom op bodies: Dynamo
    ignores `@cache` and would trace the device query.
    """
    if _is_hopper():
        from vllm.model_executor.layers.fused_moe.router import (
            bf16x3_router_gemm_sm90,
        )

        return bf16x3_router_gemm_sm90
    from vllm.model_executor.layers.fused_moe.router import (
        bf16x3_router_gemm_sm100,
    )

    return bf16x3_router_gemm_sm100


@cache
def _aiter_gemm_a16w32():
    """AITER's gemm_a16w32, or None when the installed AITER does not have it."""
    try:
        from aiter.ops.triton.gemm.basic.gemm_a16w32 import gemm_a16w32
    except ImportError:
        return None
    logger.info_once("ROCm router GEMM: AITER gemm_a16w32 below 2048 tokens.")
    return gemm_a16w32


def rocm_bf16x3_router_gemm_dispatch_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_split: torch.Tensor,
) -> torch.Tensor:
    """Run the ROCm bf16x3 router GEMM, or fall back for small batches.

    This must be a custom op because our torch.compile integration does not
    support runtime dispatching on num_tokens: models carrying fp32 router
    weights (MiniMax-M2, HunYuan-V3) call the gate from
    `@support_torch_compile` model code and vLLM drops all Dynamo guards, so
    a plain Python branch on `x.shape[0]` would be frozen at first trace.
    """
    from vllm.model_executor.layers.fused_moe.router import (
        bf16x3_router_gemm_rocm,
    )

    if bf16x3_router_gemm_rocm.is_supported(x, weight):
        return bf16x3_router_gemm_rocm.bf16x3_router_gemm(x, weight_split)
    # Below MIN_TOKENS: AITER's gemm_a16w32 (fp32 FMA at small M, bf16x3 MFMA
    # above), one launch for every M, when AITER is enabled and has it.
    from vllm._aiter_ops import rocm_aiter_ops

    aiter_gemm = _aiter_gemm_a16w32() if rocm_aiter_ops.is_enabled() else None
    if (
        aiter_gemm is not None
        and x.shape[0] > 0
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.float32
        and x.device == weight.device
    ):
        return aiter_gemm(x, weight, weight_split)
    # Without AITER's kernel, hand back to the low-M gfx950 kernel this tier
    # is checked ahead of.
    if x.shape[0] <= _FP32_ROUTER_GEMM_MAX_TOKENS:
        from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (  # noqa: E501
            can_use_rocm_fp32_router_gemm,
            rocm_fp32_router_gemm,
        )

        x = x.contiguous()
        if can_use_rocm_fp32_router_gemm(x, weight):
            return rocm_fp32_router_gemm(x, weight)
    return torch.nn.functional.linear(x.float(), weight)


def rocm_bf16x3_router_gemm_dispatch_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_split: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)


direct_register_custom_op(
    op_name="rocm_bf16x3_router_gemm_dispatch",
    op_func=rocm_bf16x3_router_gemm_dispatch_impl,
    fake_impl=rocm_bf16x3_router_gemm_dispatch_fake,
)


def fp32_router_gemm_dispatch_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    allow_bf16x3_router_gemm: bool,
) -> torch.Tensor:
    """Run the FP32 kernel for small batches, with shape-specific limits.

    Larger SM90/SM100 BF16 batches use BF16x3; other inputs fall back to
    F.linear.
    This must be wrapped in a custom op because our torch.compile integration
    does not support runtime dispatching on num_tokens.
    """
    if current_platform.is_rocm():
        from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (  # noqa: E501
            can_use_rocm_fp32_router_gemm,
            rocm_fp32_router_gemm,
        )
        from vllm.platforms.rocm import get_cdna_version

        # gfx1250's path (aiter tgemm) has no token limit.
        if x.shape[0] <= _FP32_ROUTER_GEMM_MAX_TOKENS or get_cdna_version() >= 5:
            x = x.contiguous()
            if can_use_rocm_fp32_router_gemm(x, weight):
                return rocm_fp32_router_gemm(x, weight)
        if weight.dtype == torch.bfloat16:
            return torch.mm(x, weight.T, out_dtype=torch.float32)
        return torch.nn.functional.linear(x.float(), weight)
    max_tokens = _FP32_ROUTER_GEMM_MAX_TOKENS
    if allow_bf16x3_router_gemm and x.dtype == torch.bfloat16:
        if _is_hopper():
            max_tokens = _SM90_FP32_ROUTER_GEMM_MAX_TOKENS
        elif weight.shape == (256, 5120):
            # GB200: four token groups win through 48 for multiples of eight.
            max_tokens = 48 if x.shape[0] % 8 == 0 else 16
        elif weight.shape == (352, 4096):
            # Step-5 on B300: BF16x3 becomes competitive at M=12.
            max_tokens = 11
    if weight.shape == (256, 8192):
        # Muse Spark on B300: the FP32 kernel's grid starves the main stream
        # when it runs on the routing stream.
        max_tokens = 16
    if x.shape[0] <= max_tokens:
        return ops.fp32_router_gemm(x, weight)

    if allow_bf16x3_router_gemm and x.dtype == torch.bfloat16:
        return bf16x3_router_gemm_module()._bf16x3_router_gemm(x, weight)

    return torch.nn.functional.linear(x.float(), weight)


def fp32_router_gemm_dispatch_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    allow_bf16x3_router_gemm: bool,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)


direct_register_custom_op(
    op_name="fp32_router_gemm_dispatch",
    op_func=fp32_router_gemm_dispatch_impl,
    fake_impl=fp32_router_gemm_dispatch_fake,
)


def ll_bf16_router_gemm_dispatch_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    max_tokens: int,
) -> torch.Tensor:
    """Run cuteDSL ll_bf16 for small batches, falling back to cuBLAS bf16->fp32.

    A custom op for the same reason as `ll_fp32w_router_gemm_dispatch`. Every
    router that allows ll_bf16 also meets the conditions of the cuBLAS tier.
    """
    if x.numel() == 0:
        return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32)

    if x.shape[0] <= max_tokens:
        from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm

        return ll_bf16_gemm(x.contiguous(), weight)

    return torch.mm(x, weight.T, out_dtype=torch.float32)


def ll_bf16_router_gemm_dispatch_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    max_tokens: int,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32)


direct_register_custom_op(
    op_name="ll_bf16_router_gemm_dispatch",
    op_func=ll_bf16_router_gemm_dispatch_impl,
    fake_impl=ll_bf16_router_gemm_dispatch_fake,
)


def ll_fp32w_router_gemm_dispatch_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    max_tokens: int,
    fp32_input_max_tokens: int,
    allow_bf16x3_router_gemm: bool,
) -> torch.Tensor:
    """Run cuteDSL ll_fp32w for small batches, falling back to bf16x3/F.linear.

    Wrapped in a custom op because vLLM drops Dynamo guards during model
    compilation, so a Python branch on `x.shape[0]` would freeze at trace time
    and Dynamo cannot trace into the CuTeDSL kernel wrapper.
    """
    if x.numel() == 0:
        return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32)

    limit = fp32_input_max_tokens if x.dtype == torch.float32 else max_tokens
    if x.dim() == 2 and x.shape[0] <= limit:
        from vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w import (
            LL_FP32W_GEMM_KERNEL,
        )

        return LL_FP32W_GEMM_KERNEL(x.contiguous(), weight)

    if x.dim() == 2 and allow_bf16x3_router_gemm and x.dtype == torch.bfloat16:
        return bf16x3_router_gemm_module()._bf16x3_router_gemm(x.contiguous(), weight)

    return torch.nn.functional.linear(x.float(), weight)


def ll_fp32w_router_gemm_dispatch_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    max_tokens: int,
    fp32_input_max_tokens: int,
    allow_bf16x3_router_gemm: bool,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32)


direct_register_custom_op(
    op_name="ll_fp32w_router_gemm_dispatch",
    op_func=ll_fp32w_router_gemm_dispatch_impl,
    fake_impl=ll_fp32w_router_gemm_dispatch_fake,
)
