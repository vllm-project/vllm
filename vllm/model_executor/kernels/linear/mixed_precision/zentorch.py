# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zentorch int4 weight-quantized linear kernels for AMD Zen CPUs.

Selected by `choose_mp_linear_kernel` ahead of the generic oneDNN-backed
`CPUWNA16LinearKernel`. When `can_implement` rejects a layer, the selector
falls through to the next kernel in `_POSSIBLE_KERNELS[PlatformEnum.CPU]`.

The DA8W4 weight is prepacked into ZenDNN's blocked layout at load time, so
the matmul does not reorder it on every call. `VLLM_ZENTORCH_WEIGHT_PREPACK=0`
keeps the plain s4 weight.
"""

import torch
from torch.nn import Parameter

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.zentorch_utils import (
    has_zentorch_op,
    zentorch_layer_is_reloading,
    zentorch_weight_prepack_enabled,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

from .cpu import _CPUWNA16_SUPPORTED_QUANT_TYPES, CPUWNA16LinearKernel
from .MPLinearKernel import MPLinearLayerConfig

logger = init_logger(__name__)


def _store_in_param(layer: torch.nn.Module, attr: str, name: str | None) -> None:
    """Back kernel tensor `layer.<attr>` by the storage of loaded param `name`."""
    tensor = getattr(layer, attr)
    if name is None or tensor is None:
        return
    if not isinstance(getattr(layer, name, None), Parameter):
        return
    replace_parameter(layer, name, tensor)
    setattr(layer, attr, getattr(layer, name).data)


def _import_unpack_from_int32():
    """Import compressed-tensors' `unpack_from_int32` across versions."""
    try:
        from compressed_tensors.compressors.pack_quantized.helpers import (
            unpack_from_int32,
        )
    except ImportError:
        from compressed_tensors.compressors.quantized_compressors.pack_quantized import (  # type: ignore[import-not-found]  # noqa: E501
            unpack_from_int32,
        )
    return unpack_from_int32


class ZentorchWNA16LinearKernel(CPUWNA16LinearKernel):
    """Int4 kernel backed by `zentorch_dynamic_qlinear` (DA8W4) or
    `zentorch_woq_linear` (W4A16)."""

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_zen_cpu():
            return False, "ZentorchWNA16 requires an AMD Zen CPU."

        # Not super(): its N/K multiple-of-32 rule is a oneDNN packing
        # constraint the zentorch repack does not share.
        if c.weight_type not in _CPUWNA16_SUPPORTED_QUANT_TYPES:
            return (
                False,
                (
                    f"Quant type ({c.weight_type}) not supported by "
                    "CPUWNA16, supported types are: "
                    f"{_CPUWNA16_SUPPORTED_QUANT_TYPES}"
                ),
            )

        # -1 is per-channel, one group spanning K. Anything else has to divide
        # K, which is stricter than the parent's multiple-of-2 rule.
        if c.group_size != -1:
            in_features = c.partition_weight_shape[0]
            if c.group_size <= 0 or in_features % c.group_size != 0:
                return (
                    False,
                    (
                        f"Group size ({c.group_size}) must divide input size "
                        f"({in_features})"
                    ),
                )

        if not has_zentorch_op(["zentorch_woq_repack_weight", "zentorch_woq_linear"]):
            return (
                False,
                (
                    "torch.ops.zentorch.{zentorch_woq_repack_weight, "
                    "zentorch_woq_linear} are not registered."
                ),
            )

        return True, None

    def _zentorch_woq_eligible(self, layer: torch.nn.Module) -> bool:
        """Eligibility predicate for the zentorch W4A16 GPTQ fast path.

        Constraints (any failure -> `cpu_gemm_wna16` path via `super()`
        with `layer` untouched).
        """
        weight_packed = getattr(layer, self.w_q_name, None)
        weight_scale = getattr(layer, self.w_s_name, None)
        if weight_packed is None or weight_scale is None:
            return False

        bits = self.config.weight_type.mantissa
        pack_factor = torch.iinfo(weight_packed.dtype).bits // bits
        # 4-bit -> 8 values per int32;
        if pack_factor != 8:
            return False

        # GPTQ-only. AWQ packs along the output dim instead.
        in_dim = getattr(weight_packed, "input_dim", None)
        pk_dim = getattr(weight_packed, "packed_dim", None)
        if in_dim is None or pk_dim is None or in_dim != pk_dim:
            return False

        is_ct_format = in_dim == pk_dim == 1
        if not is_ct_format:
            return False

        if weight_packed.dim() != 2 or weight_scale.dim() != 2:
            return False

        # 4-bit -> 8 values per int32; in_features must be divisible by num_groups.
        in_features = weight_packed.shape[1] * 8
        num_groups = weight_scale.shape[1]
        return num_groups > 0 and in_features % num_groups == 0

    def _maybe_process_da8w4_weights(self, layer: torch.nn.Module) -> bool:
        """Repack `layer` into the DA8W4 layout, or leave it untouched.

        Returns False without mutating the layer when it is not eligible, so
        the caller falls through to the W4A16 paths.
        """
        if not envs.VLLM_CPU_INT4_W4A8:
            return False

        if not has_zentorch_op(["zentorch_dynamic_qlinear"]):
            return False

        # DA8W4 is symmetric-only, and the kernel rejects f32 activations.
        if self.config.zero_points or self.config.weight_type == scalar_types.uint4:
            return False
        if self.config.act_type != torch.bfloat16:
            return False

        if not self._zentorch_woq_eligible(layer):
            return False

        weight_q = getattr(layer, self.w_q_name)
        weight_s = getattr(layer, self.w_s_name)
        weight_packed = weight_q.data if hasattr(weight_q, "data") else weight_q
        weight_scale = weight_s.data if hasattr(weight_s, "data") else weight_s

        bits = self.config.weight_type.mantissa
        pack_factor = torch.iinfo(weight_packed.dtype).bits // bits
        out_features, num_groups = weight_scale.shape[0], weight_scale.shape[1]
        in_features = weight_packed.shape[1] * pack_factor

        # AOCL sym_quant requires K/G to be a multiple of 4; K must be even to
        # pack two s4 values per byte.
        if (in_features // num_groups) % 4 != 0 or in_features % 2 != 0:
            return False

        self._retire_unused_zp(layer)

        unpack_from_int32 = _import_unpack_from_int32()

        weight_unpacked = unpack_from_int32(
            weight_packed,
            bits,
            torch.Size([out_features, in_features]),
            packed_dim=weight_q.packed_dim,
        )
        # The WOQ repack packs 8 int4 per int32, which on little-endian is the
        # same byte stream as s4 [N, K/2]; the kernel takes either view, and
        # the prepack op takes the int32 [N, K/8] one.
        layer._zentorch_da8w4_packed = (
            torch.ops.zentorch.zentorch_woq_repack_weight.default(
                weight_unpacked.to(torch.int8).contiguous()
            )
        )
        # CT stores scales as [N, G]; DA8W4 wants per-group {G, N}.
        layer._zentorch_da8w4_scale = weight_scale.t().to(torch.bfloat16).contiguous()

        _store_in_param(layer, "_zentorch_da8w4_packed", self.w_q_name)
        _store_in_param(layer, "_zentorch_da8w4_scale", self.w_s_name)

        layer._zentorch_kind = "compressed_tensors_w4a8_da8w4"
        layer._zentorch_da8w4 = True
        layer._zentorch_processed_weights = True
        logger.info_once(
            "[zen_cpu] Using zentorch_dynamic_qlinear for DA8W4 (W4A8) "
            "(weight_type=%s, group_size=%d)",
            self.config.weight_type,
            in_features // num_groups,
        )
        return True

    def _prepack_da8w4_weights(self, layer: torch.nn.Module) -> None:
        """Prepack the DA8W4 weight of `layer` into ZenDNN's blocked layout.

        Runs only on a layer `_maybe_process_da8w4_weights` just repacked, and
        does nothing when the prepack is off or the op is missing.
        """
        if not zentorch_weight_prepack_enabled(
            ["zentorch_weight_prepack_for_s4_linear"]
        ):
            return

        packed = layer._zentorch_da8w4_packed
        # The scale is [G, N], so one group spans K / G.
        group_size = (packed.size(1) * 8) // layer._zentorch_da8w4_scale.size(0)
        prepacked = torch.ops.zentorch.zentorch_weight_prepack_for_s4_linear(
            packed, group_size
        )
        # The blocked result is larger than its [N, K/8] view, so rebind
        # `.data`: `replace_parameter` would copy only that view.
        param = getattr(layer, self.w_q_name, None)
        if isinstance(param, Parameter) and param.data_ptr() == packed.data_ptr():
            param.data = prepacked
            prepacked = param.data
        layer._zentorch_da8w4_packed = prepacked
        layer._zentorch_weight_prepacked = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Repack CT GPTQ weights into the zentorch DA8W4 or WOQ layout.

        Falls back to `CPUWNA16LinearKernel.process_weights_after_loading`
        via `super()` when the layer doesn't satisfy
        `_zentorch_woq_eligible`.

        On success, `layer._zentorch_processed_weights` is set to `True`
        """
        if getattr(layer, "_zentorch_weight_prepacked", False) and (
            zentorch_layer_is_reloading(layer)
        ):
            raise RuntimeError(
                "Layerwise reload is not supported for a zentorch-prepacked "
                "DA8W4 weight. Set VLLM_ZENTORCH_WEIGHT_PREPACK=0 before "
                "loading the model to reload its weights."
            )
        if getattr(layer, "_zentorch_processed_weights", False):
            return

        if self._maybe_process_da8w4_weights(layer):
            self._prepack_da8w4_weights(layer)
            return

        if not self._zentorch_woq_eligible(layer):
            logger.info_once(
                "[zen_cpu] ZentorchWNA16 fast path not eligible for this "
                "layer (AWQ pack layout or non-int32 storage); "
                "falling back to CPUWNA16LinearKernel (cpu_gemm_wna16)."
            )
            super().process_weights_after_loading(layer)
            return

        if not self.config.zero_points:
            self._retire_unused_zp(layer)

        weight_q = getattr(layer, self.w_q_name)
        weight_s = getattr(layer, self.w_s_name)
        weight_packed = weight_q.data if hasattr(weight_q, "data") else weight_q
        weight_scale = weight_s.data if hasattr(weight_s, "data") else weight_s

        bits = self.config.weight_type.mantissa
        pack_factor = torch.iinfo(weight_packed.dtype).bits // bits
        out_features, num_groups = weight_scale.shape[0], weight_scale.shape[1]
        in_features = weight_packed.shape[1] * pack_factor
        original_shape = torch.Size([out_features, in_features])
        unpack_from_int32 = _import_unpack_from_int32()
        repack_op = torch.ops.zentorch.zentorch_woq_repack_weight.default

        weight_unpacked = unpack_from_int32(
            weight_packed,
            bits,
            original_shape,
            packed_dim=weight_q.packed_dim,
        )

        zp_param = (
            getattr(layer, self.w_zp_name, None) if self.w_zp_name is not None else None
        )
        needs_unsigned_offset = self.config.weight_type == scalar_types.uint4

        if needs_unsigned_offset:
            weight_unpacked = (weight_unpacked.to(torch.int32) + 8).clamp(0, 15)
        repacked = repack_op(weight_unpacked.to(torch.int8).contiguous())

        if zp_param is None:
            zp_tc = None
        else:
            zp_tensor = zp_param.data if hasattr(zp_param, "data") else zp_param
            zp = unpack_from_int32(
                zp_tensor,
                bits,
                (out_features, num_groups),
                packed_dim=zp_param.packed_dim,
            )
            if needs_unsigned_offset:
                zp = (zp.to(torch.int32) + 8).clamp(0, 15)
            zp_tc = zp.to(torch.int8).t().contiguous()

        layer._zentorch_woq_packed = repacked.t()
        layer._zentorch_woq_scale = weight_scale.t().contiguous()
        layer._zentorch_woq_zero_point = zp_tc

        _store_in_param(layer, "_zentorch_woq_packed", self.w_q_name)
        _store_in_param(layer, "_zentorch_woq_scale", self.w_s_name)
        _store_in_param(layer, "_zentorch_woq_zero_point", self.w_zp_name)

        layer._zentorch_kind = "compressed_tensors_w4a16_gptq"
        layer._zentorch_processed_weights = True
        logger.info_once(
            "[zen_cpu] Using zentorch_woq_linear for W4A16 GPTQ "
            "(weight_type=%s, has_zp=%s)",
            self.config.weight_type,
            zp_tc is not None,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if getattr(layer, "_zentorch_da8w4", False):
            # The kernel reads bias through a raw pointer, so it must be
            # contiguous; the weight and scales already are. It also rejects a
            # non-contiguous input.
            extra = (
                {"is_weight_prepacked": True}
                if getattr(layer, "_zentorch_weight_prepacked", False)
                else {}
            )
            x = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
            return torch.ops.zentorch.zentorch_dynamic_qlinear.default(
                x.contiguous(),
                layer._zentorch_da8w4_packed,
                layer._zentorch_da8w4_scale,
                bias.contiguous() if bias is not None else None,
                **extra,
            )

        if getattr(layer, "_zentorch_processed_weights", False):
            return torch.ops.zentorch.zentorch_woq_linear.default(
                x,
                layer._zentorch_woq_packed,
                layer._zentorch_woq_scale,
                layer._zentorch_woq_zero_point,
                bias,
            )
        return super().apply_weights(layer, x, bias)


__all__ = ["ZentorchWNA16LinearKernel"]
