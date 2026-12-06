# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from collections.abc import Sequence

import torch

from vllm import _custom_ops as ops
from vllm._aiter_ops import (
    rocm_aiter_ops,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _upcast_e8m0_to_fp32,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    kFp8DynamicTokenSym,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform

from .BlockScaledMMLinearKernel import (
    FP8BlockParams,
    Fp8BlockScaledMMLinearKernel,
)
from .cutlass import CutlassInt8ScaledMMLinearKernel
from .rocm import ROCmFP8ScaledMMLinearKernel
from .ScaledMMLinearKernel import (
    FP8ScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
    Int8ScaledMMLinearLayerConfig,
)

logger = init_logger(__name__)


class AiterInt8ScaledMMLinearKernel(CutlassInt8ScaledMMLinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "Requires ROCm."

        if compute_capability is not None and compute_capability < 90:
            return False, "requires compute capability 90 and above."

        try:
            import aiter  # noqa: F401 # deliberately attempt to import aiter
        except Exception:
            return False, "requires `aiter` to be installed."

        if not rocm_aiter_ops.is_linear_enabled():
            return (
                False,
                (
                    "requires setting `VLLM_ROCM_USE_AITER=1` "
                    "and `VLLM_ROCM_USE_AITER_LINEAR=1`. "
                    "`VLLM_ROCM_USE_AITER_LINEAR` default is True."
                ),
            )
        return True, None

    @classmethod
    def can_implement(cls, c: Int8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        if not c.input_symmetric:
            return False, "supports symmetric quantization only."
        # AITER actually supports only per-token-per-channel GEMM.
        # Fused per-tensor weight scales become per-channel after loading
        # (see CutlassInt8ScaledMMLinearKernel).
        weight_per_channel = c.is_channelwise or c.is_fused_module
        if c.is_static_input_scheme or not weight_per_channel:
            return (
                False,
                "supports only per-token activations with per-channel weights.",
            )
        return True, None

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`AiterInt8ScaledMMLinearKernel` implements a fused version of
            `output = torch.mm((scale_a * a), (scale_b * b)).to(out_dtype)`
        where scale_a * a and scale_b * b are implemented using numpy-style
        broadcasting.
        Currently only supports per-token-per-channel GEMM through AITER
        w8a8 scaled gemm. `AiterInt8ScaledMMLinearKernel` also does not support
        AITER block scaled GEMM and mix-precision GEMM.
        """
        w_q, w_s, i_s, i_zp, azp_adj = self._get_layer_params(layer)

        # ops.scaled_int8_quant supports both dynamic and static quant:
        # * dynamic, i_s is None and x_s computed from x.
        # * static, i_s is scalar and x_s is i_s.
        symmetric = azp_adj is None
        assert symmetric, (
            "AiterInt8ScaledMMLinearKernel only supports symmetric quantization."
        )
        x_q, x_s, x_zp = ops.scaled_int8_quant(x, i_s, i_zp, symmetric=symmetric)

        assert x_zp is None, (
            "AiterInt8ScaledMMLinearKernel only supports symmetric quantization."
        )
        out_dtype = x.dtype

        assert w_q.shape[0] % 16 == 0 and w_q.shape[1] % 16 == 0
        assert out_dtype is torch.bfloat16 or out_dtype is torch.float16
        assert bias is None or bias.shape[0] == w_q.shape[1] and bias.dtype == out_dtype

        m = x_q.shape[0]  # a
        n = w_q.shape[1]  # b

        per_token_scale_a = x_s.numel() == m
        per_channel_scale_b = w_s.numel() == n
        assert per_token_scale_a and per_channel_scale_b, (
            "Currently only support per-token-per-channel GEMM through AITER"
            " w8a8 scaled gemm."
        )

        # gemm_a8w8_CK(a, b, scale_a, scale_b, bias) expects
        # a to be [M, K]
        # b to be [N, K]
        # CutlassInt8ScaledMMLinearKernel prepare weight `w_q` in [K, N] format
        return rocm_aiter_ops.w8a8_gemm(x_q, w_q.t(), x_s, w_s, bias, out_dtype)


class AiterPreshuffledPerTokenFp8ScaledMMLinearKernel(FP8ScaledMMLinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "requires ROCm."
        if not rocm_aiter_ops.is_linear_fp8_enabled():
            return (
                False,
                (
                    "requires setting `VLLM_ROCM_USE_AITER=1` "
                    "and `VLLM_ROCM_USE_AITER_LINEAR=1`. "
                    "`VLLM_ROCM_USE_AITER_LINEAR` default is True."
                ),
            )
        try:
            import aiter  # noqa: F401
        except Exception:
            return False, "requires aiter library to be installed."
        return True, None

    def input_quant_key(self) -> QuantKey | None:
        # Does not call get_output_padding() - torch fallbacks
        # resolve padding from compilation_config, which is unset in
        # profile_run. This kernel does not pad activations.
        return kFp8DynamicTokenSym

    @classmethod
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        is_ptpc = (
            c.activation_quant_key.scale.group_shape.is_per_token()
            and c.weight_quant_key.scale.group_shape.is_per_channel()
        )
        if c.weight_shape is None:
            return False, "weight_shape is required for Aiter kernels"
        N, K = c.weight_shape
        fp8_dtype = current_platform.fp8_dtype()

        if c.out_dtype is not torch.bfloat16:
            return False, "requires bfloat16 output dtype."

        if not is_ptpc:
            return (
                False,
                "requires per token activation scales and per channel weight scales.",
            )

        if not (N % 16 == 0 and K % 16 == 0):
            return (
                False,
                (
                    f"requires N and K dimensions divisible by 16, received "
                    f"N={N} and K={K}."
                ),
            )

        # Aiter's shuffled per-token Gemm performs better than torch only when its
        # tuned.
        if not rocm_aiter_ops.is_shuffled_per_token_w8a8_gemm_tuned(N, K, fp8_dtype):
            return (
                False,
                (
                    f"requires a tuned configuration for N: {N} and K: {K} "
                    f"and fp8 dtype {fp8_dtype}."
                ),
            )

        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_name, w_s_name, *_ = self.layer_param_names
        w, w_s, *_ = self._get_layer_params(layer)

        replace_parameter(
            layer,
            w_name,
            torch.nn.Parameter(
                rocm_aiter_ops.shuffle_weight(w.t().contiguous()).data,
                requires_grad=False,
            ),
        )
        if w_s.ndim == 1:
            replace_parameter(
                layer,
                w_s_name,
                torch.nn.Parameter(
                    w_s.reshape(-1, 1).contiguous(), requires_grad=False
                ),
            )

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        output_shape[-1] = B.shape[0]
        return rocm_aiter_ops.preshuffled_per_token_w8a8_gemm(
            A, B, As, Bs, bias, out_dtype
        ).view(*output_shape)


class AiterHipbMMPerTokenFp8ScaledMMLinearKernel(FP8ScaledMMLinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "requires ROCm."

        if not rocm_aiter_ops.is_linear_hipbmm_enabled():
            return (
                False,
                (
                    "requires setting `VLLM_ROCM_USE_AITER=1`, "
                    "`VLLM_ROCM_USE_AITER_LINEAR=1`, "
                    "and `VLLM_ROCM_USE_AITER_LINEAR_HIPBMM=1`."
                ),
            )
        try:
            import aiter  # noqa: F401
        except Exception:
            return False, "requires aiter library to be installed."

        if not hasattr(aiter, "hipb_mm"):
            return False, "requires aiter hipb_mm support."

        return True, None

    def input_quant_key(self) -> QuantKey | None:
        # Same per-token FP8 consume path as
        # AiterPreshuffledPerTokenFp8ScaledMMLinearKernel.
        return kFp8DynamicTokenSym

    @classmethod
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        is_ptpc = (
            c.activation_quant_key.scale.group_shape.is_per_token()
            and c.weight_quant_key.scale.group_shape.is_per_channel()
        )
        if c.weight_shape is None:
            return False, "weight_shape is required for Aiter kernels"
        N, K = c.weight_shape

        if c.out_dtype is not torch.bfloat16:
            return False, "requires bfloat16 output dtype."

        if not is_ptpc:
            return (
                False,
                "requires per token activation scales and per channel weight scales.",
            )

        if not (N >= 16 and N % 16 == 0 and K % 16 == 0):
            return (
                False,
                (
                    "requires N >= 16 and both N and K divisible by 16, "
                    f"received N={N} and K={K}."
                ),
            )

        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_name, w_s_name, *_ = self.layer_param_names
        w, w_s, *_ = self._get_layer_params(layer)

        # Pre-apply the transposes that used to live in
        # _rocm_aiter_hipb_mm_fp8_impl so the kernel can consume B/Bs directly.
        # The `.t()` on the shuffled weight is kept as a non-contiguous view —
        # materializing it with `.contiguous()` would re-arrange the bytes and
        # break the `bpreshuffle` layout.
        shuffled_w = rocm_aiter_ops.shuffle_weight(w.t().contiguous())
        replace_parameter(
            layer,
            w_name,
            torch.nn.Parameter(shuffled_w.t(), requires_grad=False),
        )

        replace_parameter(
            layer,
            w_s_name,
            torch.nn.Parameter(w_s.reshape(1, -1).contiguous(), requires_grad=False),
        )

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        output_shape[-1] = B.shape[1]
        return rocm_aiter_ops.hipb_mm_fp8(A, B, As, Bs, bias, out_dtype).view(
            *output_shape
        )


class AiterPerTokenFp8ScaledMMLinearKernel(FP8ScaledMMLinearKernel):
    """Per-token FP8 activations x per-channel FP8 weights on AITER: the CK
    `gemm_a8w8` for (N, K) with tuned CSV rows, else the Triton
    `gemm_a8w8_per_token_scale` for (N, K) with tuned configs up to TRITON_MAX_M
    (`torch._scaled_mm` above). Both take the weight as `[N, K]`."""

    # Largest batch sent to the Triton GEMM; larger batches run on row-wise
    # torch._scaled_mm.
    TRITON_MAX_M = 256

    def __init__(
        self, c: FP8ScaledMMLinearLayerConfig, layer_param_names: Sequence[str]
    ) -> None:
        super().__init__(c, layer_param_names)
        assert c.weight_shape is not None
        n, k = c.weight_shape
        self.use_triton = not self._ck_tuned(n, k)
        logger.info_once(
            "AITER per-token FP8 GEMM for N=%d K=%d: %s",
            n,
            k,
            "Triton gemm_a8w8_per_token_scale" if self.use_triton else "CK gemm_a8w8",
        )

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return AiterPreshuffledPerTokenFp8ScaledMMLinearKernel.is_supported(
            compute_capability
        )

    def input_quant_key(self) -> QuantKey | None:
        return kFp8DynamicTokenSym

    @staticmethod
    def _ck_tuned(n: int, k: int) -> bool:
        return rocm_aiter_ops.is_per_token_w8a8_gemm_tuned(
            n, k, current_platform.fp8_dtype()
        )

    @classmethod
    def _triton_tuned(cls, c: FP8ScaledMMLinearLayerConfig, n: int, k: int) -> bool:
        return (
            not current_platform.is_fp8_fnuz()
            and c.out_dtype is torch.bfloat16
            and not c.activation_quant_key.scale.static
            and rocm_aiter_ops.is_triton_gemm_a8w8_per_token_tuned(
                n, k, cls.TRITON_MAX_M
            )
        )

    @classmethod
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        is_ptpc = (
            c.activation_quant_key.scale.group_shape.is_per_token()
            and c.weight_quant_key.scale.group_shape.is_per_channel()
        )
        if c.weight_shape is None:
            return False, "weight_shape is required for Aiter kernels"
        N, K = c.weight_shape
        fp8_dtype = current_platform.fp8_dtype()

        if not is_ptpc:
            return (
                False,
                "requires per token activation scales and per channel weight scales.",
            )

        # Aiter's per-token Gemms perform better than torch only when tuned: CK
        # for (N, K), or Triton (OCP FP8, dynamic activation scales, bfloat16
        # output) for (N, K) at every M up to TRITON_MAX_M.
        if not (cls._ck_tuned(N, K) or cls._triton_tuned(c, N, K)):
            return (
                False,
                (
                    f"requires a tuned configuration for N: {N} and K: {K} "
                    f"and fp8 dtype {fp8_dtype}."
                ),
            )
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_name, w_s_name, *_ = self.layer_param_names
        w, w_s, *_ = self._get_layer_params(layer)

        replace_parameter(
            layer,
            w_name,
            torch.nn.Parameter(w.t(), requires_grad=False),
        )
        if w_s.ndim == 1:
            replace_parameter(
                layer,
                w_s_name,
                torch.nn.Parameter(
                    w_s.reshape(-1, 1).contiguous(), requires_grad=False
                ),
            )

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        output_shape[-1] = B.shape[0]
        if self.use_triton:
            return rocm_aiter_ops.triton_per_token_fp8_gemm(
                A, B, out_dtype, As, Bs, bias, self.TRITON_MAX_M
            ).view(*output_shape)
        return rocm_aiter_ops.w8a8_gemm(A, B, As, Bs, bias, out_dtype).view(
            *output_shape
        )


class AiterTritonPerTensorFp8ScaledMMLinearKernel(ROCmFP8ScaledMMLinearKernel):
    # Largest batch sent to Triton; larger batches run on hipBLASLt.
    MAX_M = 256

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "requires ROCm."
        if current_platform.is_fp8_fnuz():
            return False, "requires OCP FP8, FNUZ is not supported."
        if not rocm_aiter_ops.is_linear_fp8_enabled():
            return (
                False,
                (
                    "requires setting `VLLM_ROCM_USE_AITER=1` "
                    "and `VLLM_ROCM_USE_AITER_LINEAR=1`. "
                    "`VLLM_ROCM_USE_AITER_LINEAR` default is True."
                ),
            )
        try:
            import aiter  # noqa: F401
        except Exception:
            return False, "requires aiter library to be installed."
        # Batches outside the Triton range run on ROCmFP8ScaledMMLinearKernel.
        return ROCmFP8ScaledMMLinearKernel.is_supported(compute_capability)

    @classmethod
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        if c.weight_shape is None:
            return False, "weight_shape is required for Aiter kernels"
        N, K = c.weight_shape

        if c.out_dtype is not torch.bfloat16:
            return False, "requires bfloat16 output dtype."

        can_implement, reason = ROCmFP8ScaledMMLinearKernel.can_implement(c)
        if not can_implement:
            return can_implement, reason

        if not c.activation_quant_key.scale.static:
            return False, "requires static activation scales."

        # Aiter's Triton Gemm performs better than torch only when it's tuned.
        if not rocm_aiter_ops.is_triton_gemm_a8w8_tuned(N, K, cls.MAX_M):
            return (
                False,
                (
                    f"requires a tuned configuration for N: {N} and K: {K} "
                    f"up to M: {cls.MAX_M}."
                ),
            )
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        w, w_s, x_s, _ = self._get_layer_params(layer)
        assert x_s is not None

        # gemm_a8w8 reads one scale per row of x and per column of w, so the
        # static per-tensor scales are expanded once here.
        layer.register_buffer(
            "aiter_x_scale_vec",
            x_s.reshape(1).float().expand(self.MAX_M).contiguous(),
            persistent=False,
        )
        layer.register_buffer(
            "aiter_w_scale_vec",
            w_s.reshape(1).float().expand(w.shape[1]).contiguous(),
            persistent=False,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w, w_s, x_s, x_s_ub = self._get_layer_params(layer)

        x_2d = x.view(-1, x.shape[-1])
        x_2d_q, x_s = self.quant_fp8(x_2d, x_s, x_s_ub)
        output = rocm_aiter_ops.triton_per_tensor_fp8_gemm(
            x_2d_q,
            w,
            self.config.out_dtype,
            x_s,
            w_s,
            bias,
            layer.aiter_x_scale_vec,
            layer.aiter_w_scale_vec,
            self.MAX_M,
        )
        return output.view(*x.shape[:-1], w.shape[1])


class AiterFp8BlockScaledMMKernel(Fp8BlockScaledMMLinearKernel):
    def __init__(self, config: FP8ScaledMMLinearLayerConfig):
        super().__init__(config)
        n, k = config.weight_shape

        _on_gfx1250 = False
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx1250

            _on_gfx1250 = on_gfx1250()

        self.use_triton = not current_platform.is_fp8_fnuz() and (
            rocm_aiter_ops.is_triton_gemm_w8a8_tuned(n, k) or _on_gfx1250
        )

        self.use_bpreshuffle = (
            _on_gfx1250
            and n % 16 == 0
            and k % 128 == 0
            and bool(rocm_aiter_ops.is_triton_blockscale_bpreshuffle_gemm_tuned(n, k))
        )
        if self.use_bpreshuffle:
            # The tuned preshuffle configs expect a column-major group scale.
            act_scale_descriptor = config.activation_quant_key.scale
            self.quant_fp8 = QuantFP8(
                static=act_scale_descriptor.static,
                group_shape=act_scale_descriptor.group_shape,
                num_token_padding=self.get_output_padding(),
                use_ue8m0=False,
                column_major_scales=True,
            )
            logger.info_once(
                "Using aiter A8W8 blockscale B-preshuffle GEMM for N=%d K=%d", n, k
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)

        params = FP8BlockParams.from_layer(layer)
        if params.weight_scale_inv is not None:
            ws, attr = params.weight_scale_inv, params.WEIGHT_SCALE_INV
        else:
            ws, attr = params.weight_scale, params.WEIGHT_SCALE
        if ws is not None and ws.dtype == torch.float8_e8m0fnu:
            replace_parameter(layer, attr, _upcast_e8m0_to_fp32(ws).contiguous())

        if getattr(layer, "is_bmm", False):
            self.use_bpreshuffle = False

        if self.use_bpreshuffle:
            w = FP8BlockParams.from_layer(layer).weight
            replace_parameter(
                layer,
                FP8BlockParams.WEIGHT,
                rocm_aiter_ops.shuffle_weight(w.data, layout=(16, 16)),
            )
            layer.aiter_bpreshuffled = True

    @classmethod
    def is_supported(cls, compute_capability=None):
        if (
            rocm_aiter_ops.is_linear_enabled()
            or rocm_aiter_ops.is_rdna_linear_enabled()
        ):
            return True, None
        return (
            False,
            "Only supported on ROCm platform with aiter package installed.",
        )

    @classmethod
    def can_implement(cls, config: FP8ScaledMMLinearLayerConfig):
        can_implement_base, reason = super().can_implement(config)
        if not can_implement_base:
            return can_implement_base, reason

        act_quant_desc = config.activation_quant_key.scale
        if act_quant_desc.group_shape != GroupShape(1, 128):
            return (
                False,
                (
                    "Supports only dynamic per token group activation "
                    "quantization with group_shape=(1,128)."
                ),
            )

        # RDNA only has the aiter Triton blockscale backend, which needs a
        # per-(N,K) tune. Reject untuned shapes so the dispatcher falls through
        # to the generic backend.
        if rocm_aiter_ops.is_rdna_linear_enabled():
            n, k = config.weight_shape
            if not rocm_aiter_ops.is_triton_gemm_w8a8_tuned(n, k):
                return (
                    False,
                    f"(N={n}, K={k}) is not in the aiter Triton blockscale tuned list.",
                )
        return True, None

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        if As.dtype != Bs.dtype:
            if As.dtype == torch.float8_e8m0fnu:
                As = _upcast_e8m0_to_fp32(As).contiguous()
            else:
                As = As.to(torch.float32)

            Bs = Bs.to(torch.float32)

        out_dtype = self.config.out_dtype
        if self.use_bpreshuffle:
            gemm_a8w8_blockscale_op = (
                rocm_aiter_ops.triton_gemm_a8w8_blockscale_preshuffle
            )
        elif self.use_triton:
            gemm_a8w8_blockscale_op = rocm_aiter_ops.triton_gemm_a8w8_blockscale
        else:
            gemm_a8w8_blockscale_op = rocm_aiter_ops.gemm_a8w8_blockscale

        return gemm_a8w8_blockscale_op(
            A, B, As, Bs, list(self.weight_group_shape), output_dtype=out_dtype
        )


class AiterPreshuffledFp8BlockScaledMMKernel(AiterFp8BlockScaledMMKernel):
    """AITER CK FP8 block-scaled GEMM on a (16, 16) pre-shuffled weight.

    Opt-in: a model sets `QuantizationConfig.allow_weight_preshuffle` once its
    linears only reach their weight through the kernel, else selection gives
    the parent kernel.

    TODO: fold the parent's gfx1250 Triton preshuffle (`use_bpreshuffle`) into
    this class.
    """

    def __init__(self, config: FP8ScaledMMLinearLayerConfig) -> None:
        # can_implement rules out both parent Triton paths, so the parent
        # resolves to its CK `gemm_a8w8_blockscale`.
        super().__init__(config)
        # gemm_a8w8_blockscale_bpreshuffle reads the activation scale
        # column-major.
        act_scale_descriptor = config.activation_quant_key.scale
        self.quant_fp8 = QuantFP8(
            static=act_scale_descriptor.static,
            group_shape=act_scale_descriptor.group_shape,
            num_token_padding=self.get_output_padding(),
            use_ue8m0=False,
            column_major_scales=True,
        )

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return AiterPreshuffledPerTokenFp8ScaledMMLinearKernel.is_supported(
            compute_capability
        )

    @classmethod
    def can_implement(cls, config: FP8ScaledMMLinearLayerConfig):
        can_implement_base, reason = super().can_implement(config)
        if not can_implement_base:
            return can_implement_base, reason

        # Measured on gfx950 only.
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            return False, "only enabled on gfx950."

        if not config.allow_weight_preshuffle:
            return False, "the model has not opted in to a shuffled weight."

        # bpreshuffle GEMM requires aiter fp8 linear to be enabled and an fp8
        # 2D weight. shuffle_weight(layout=(16, 16)) tiles N by 16, and the
        # block scales need K % 128 == 0.
        if not rocm_aiter_ops.is_linear_fp8_enabled():
            return (
                False,
                (
                    "requires setting `VLLM_ROCM_USE_AITER=1` "
                    "and `VLLM_ROCM_USE_AITER_LINEAR=1`."
                ),
            )

        n, k = config.weight_shape
        if not (n % 16 == 0 and k % 128 == 0):
            return (
                False,
                (
                    f"requires N divisible by 16 and K divisible by 128, "
                    f"received N={n} and K={k}."
                ),
            )

        # A shape needs at least one tuned bpreshuffle row; an M without its
        # own row runs CK's default bpreshuffle instance.
        if not rocm_aiter_ops.is_blockscale_bpreshuffle_tuned(n, k):
            return (
                False,
                (
                    f"requires a tuned aiter blockscale bpreshuffle config for "
                    f"N={n} and K={k}."
                ),
            )

        # The plain blockscale GEMM keeps the checkpoint layout, so it wins
        # whenever its own table covers the shape.
        if rocm_aiter_ops.prefers_plain_blockscale(n, k):
            return (
                False,
                f"the plain aiter blockscale GEMM is tuned for N={n} and K={k}.",
            )
        # So does the plain Triton GEMM the parent runs for a shape it has
        # tuned.
        if rocm_aiter_ops.is_triton_gemm_w8a8_tuned(n, k):
            return (
                False,
                f"the plain Triton blockscale GEMM is tuned for N={n} and K={k}.",
            )

        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Block strategy and the e8m0 scale upcast.
        super().process_weights_after_loading(layer)

        params = FP8BlockParams.from_layer(layer)
        weight = params.weight
        # runtime safety net
        assert (
            weight.dim() == 2
            and weight.dtype == current_platform.fp8_dtype()
            and weight.shape[0] % 16 == 0
            and weight.shape[1] % 128 == 0
        ), (
            "AiterPreshuffledFp8BlockScaledMMKernel requires a 2D fp8 weight "
            "with N divisible by 16 and K divisible by 128."
        )

        shuffled_weight = rocm_aiter_ops.shuffle_weight(
            weight.contiguous(), layout=(16, 16)
        )
        replace_parameter(
            layer,
            params.WEIGHT,
            torch.nn.Parameter(shuffled_weight.data, requires_grad=False),
        )
        # Model code that shuffles weights by hand checks this tag.
        layer.aiter_bpreshuffled = True

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        """`As` must be column-major, as `quant_fp8` writes it. A row-major
        one will not raise, it just returns wrong numbers for M > 1.
        """
        return rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
            A, B, As, Bs, output_dtype=self.config.out_dtype
        )
