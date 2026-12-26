# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from types import ModuleType

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.b12x import (
    B12xWarmupUnit,
    get_b12x_mxfp8_linear,
    get_b12x_wo_mxfp8,
    reuse_packed_weight_storage,
)
from vllm.utils.torch_utils import current_stream, direct_register_custom_op

from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig

_B12X_BMM_K_ALIGNMENT = 128


def _get_b12x_wo_mxfp8() -> tuple[ModuleType | None, ModuleType | None]:
    return get_b12x_mxfp8_linear(), get_b12x_wo_mxfp8()


@dataclass(frozen=True, slots=True)
class PackedB12xMxfp8BmmWeight:
    """Contiguous backing tensors for L-grouped b12x MXFP8 BMM."""

    values_grd: torch.Tensor
    scale_rows: torch.Tensor
    scale_mma_base: torch.Tensor
    groups: int
    out_per_group: int
    in_features: int


def _reconstruct_mxfp8_rows(
    wo_shared: ModuleType,
    values_grd: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma_base: torch.Tensor,
):
    groups = int(values_grd.shape[0])
    values = values_grd[0] if groups == 1 else values_grd.permute(1, 2, 0)
    scale_mma = scale_mma_base.permute(3, 4, 1, 5, 2, 0)
    return wo_shared.MXFP8Rows(
        values=values,
        scale_rows=scale_rows,
        scale_mma=scale_mma,
    )


def _b12x_mxfp8_bmm_fake(
    x: torch.Tensor,
    values_grd: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma_base: torch.Tensor,
) -> torch.Tensor:
    del scale_rows, scale_mma_base
    return x.new_empty((x.shape[0], values_grd.shape[0], values_grd.shape[1]))


def _b12x_mxfp8_bmm(
    x: torch.Tensor,
    values_grd: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma_base: torch.Tensor,
) -> torch.Tensor:
    tokens, groups, _ = map(int, x.shape)
    out_per_group = int(values_grd.shape[1])
    if tokens == 0:
        return x.new_empty((0, groups, out_per_group))
    _, wo_shared = _get_b12x_wo_mxfp8()
    assert wo_shared is not None
    wo_a_rows = _reconstruct_mxfp8_rows(
        wo_shared, values_grd, scale_rows, scale_mma_base
    )
    x_q = wo_shared.quantize_wo_a_input_mxfp8(x)
    out_trg = wo_shared.wo_a_dense_gemm_mxfp8(
        x_q,
        wo_a_rows,
        expected_m=tokens,
        stream=current_stream().cuda_stream,
    )
    return out_trg.permute(0, 2, 1).contiguous()


def _b12x_mxfp8_bmm_inv_rope_fake(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    values_grd: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma_base: torch.Tensor,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
) -> torch.Tensor:
    del (
        positions,
        cos_sin_cache,
        scale_rows,
        scale_mma_base,
        heads_per_group,
        nope_dim,
        rope_dim,
    )
    return o.new_empty((o.shape[0], values_grd.shape[0], values_grd.shape[1]))


def _b12x_mxfp8_bmm_inv_rope(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    values_grd: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma_base: torch.Tensor,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
) -> torch.Tensor:
    tokens = int(o.shape[0])
    groups, out_per_group, in_features = map(int, values_grd.shape)
    if tokens == 0:
        return o.new_empty((0, groups, out_per_group))
    if in_features == 4096 and ops.dsv41_fused_inv_rope_wo_a_sm120_supported(
        tokens,
        groups,
        out_per_group,
        heads_per_group,
        nope_dim,
        rope_dim,
        o.device.index,
    ):
        return ops.dsv41_fused_inv_rope_wo_a_sm120(
            o,
            positions,
            cos_sin_cache,
            values_grd,
            scale_rows,
            heads_per_group,
            nope_dim,
            rope_dim,
        )
    _, wo_shared = _get_b12x_wo_mxfp8()
    assert wo_shared is not None
    wo_a_rows = _reconstruct_mxfp8_rows(
        wo_shared, values_grd, scale_rows, scale_mma_base
    )
    x_q = wo_shared.quantize_wo_a_input_inv_rope_mxfp8(
        o,
        positions,
        cos_sin_cache,
        groups=groups,
        heads_per_group=heads_per_group,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
    )
    out_trg = wo_shared.wo_a_dense_gemm_mxfp8(
        x_q,
        wo_a_rows,
        expected_m=tokens,
        stream=current_stream().cuda_stream,
    )
    return out_trg.permute(0, 2, 1).contiguous()


direct_register_custom_op(
    "b12x_mxfp8_bmm",
    _b12x_mxfp8_bmm,
    fake_impl=_b12x_mxfp8_bmm_fake,
)
direct_register_custom_op(
    "b12x_mxfp8_bmm_inv_rope",
    _b12x_mxfp8_bmm_inv_rope,
    fake_impl=_b12x_mxfp8_bmm_inv_rope_fake,
)


class B12xMxfp8BmmLinearKernel(Mxfp8LinearKernel):
    """Grouped MXFP8 BMM on SM12x through b12x L-grouped dense GEMM."""

    backend = "b12x"

    @classmethod
    def is_supported(
        cls,
        compute_capability: int | None = None,
    ) -> tuple[bool, str | None]:
        del compute_capability
        if not current_platform.is_cuda():
            return False, "b12x MXFP8 BMM kernels are only available on CUDA"
        if not current_platform.is_device_capability_family(120):
            return False, "b12x MXFP8 BMM kernels require a Blackwell 12x device"
        mxfp8, wo_shared = _get_b12x_wo_mxfp8()
        if mxfp8 is None or wo_shared is None:
            return False, "The b12x backend requires flashinfer-python>=0.7.2"
        if not mxfp8.is_supported():
            return False, "b12x.gemm.mxfp8_linear is not supported"
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        if c is None or c.bmm_batch_size is None or c.bmm_batch_size <= 0:
            return False, "b12x MXFP8 BMM requires a positive bmm_batch_size"
        out_features, in_features = c.weight_shape
        if out_features <= 0 or in_features <= 0:
            return False, f"Invalid MXFP8 weight shape {c.weight_shape}"
        if in_features % _B12X_BMM_K_ALIGNMENT != 0:
            reason = (
                "b12x MXFP8 BMM requires input features divisible by "
                f"{_B12X_BMM_K_ALIGNMENT}, got {in_features}"
            )
            return False, reason
        if out_features % c.bmm_batch_size != 0:
            reason = (
                f"b12x MXFP8 BMM output features ({out_features}) must be "
                f"divisible by bmm_batch_size ({c.bmm_batch_size})"
            )
            return False, reason
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data
        assert weight.dtype == MXFP8_VALUE_DTYPE, (
            f"b12x MXFP8 BMM requires {MXFP8_VALUE_DTYPE}, got {weight.dtype}"
        )
        assert weight.ndim == 2, f"b12x MXFP8 BMM weight must be 2D, got {weight.ndim}D"
        assert hasattr(layer, "weight_scale"), (
            "b12x MXFP8 BMM linear requires weight_scale"
        )

        out_features, in_features = map(int, weight.shape)
        assert in_features % _B12X_BMM_K_ALIGNMENT == 0, (
            "b12x MXFP8 BMM requires input features divisible by "
            f"{_B12X_BMM_K_ALIGNMENT}, got {in_features}"
        )
        weight_scale = layer.weight_scale.data
        assert weight_scale.dtype == MXFP8_SCALE_DTYPE, (
            f"b12x MXFP8 BMM requires {MXFP8_SCALE_DTYPE} weight_scale, "
            f"got {weight_scale.dtype}"
        )
        assert weight_scale.ndim == 2, (
            f"b12x MXFP8 BMM weight_scale must be 2D, got {weight_scale.ndim}D"
        )

        bmm_batch_size = getattr(
            getattr(self, "config", None), "bmm_batch_size", None
        ) or getattr(layer, "bmm_batch_size", None)
        assert bmm_batch_size is not None and int(bmm_batch_size) > 0
        groups = int(bmm_batch_size)
        assert out_features % groups == 0, (
            f"b12x MXFP8 BMM output features ({out_features}) must be "
            f"divisible by bmm_batch_size ({groups})"
        )
        out_per_group = out_features // groups
        scale_k = in_features // MXFP8_BLOCK_SIZE

        _, wo_shared = _get_b12x_wo_mxfp8()
        assert wo_shared is not None

        values_grd = (
            weight[:out_features, :in_features]
            .detach()
            .contiguous()
            .view(groups, out_per_group, in_features)
        )
        scale_rows = (
            weight_scale[:out_features, :scale_k]
            .detach()
            .contiguous()
            .view(groups, out_per_group, scale_k)
            .view(torch.float8_e8m0fnu)
        )
        scale_mma = wo_shared.pack_mxfp8_scales_for_dense_gemm(
            scale_rows,
            m=out_per_group,
            k=in_features,
            num_groups=groups,
        )
        scale_mma_base = scale_mma.permute(5, 2, 4, 0, 1, 3)
        if not scale_mma_base.is_contiguous():
            scale_mma_base = scale_mma_base.contiguous()

        packed = PackedB12xMxfp8BmmWeight(
            values_grd=values_grd,
            scale_rows=scale_rows,
            scale_mma_base=scale_mma_base,
            groups=groups,
            out_per_group=out_per_group,
            in_features=in_features,
        )
        packed = reuse_packed_weight_storage(
            getattr(layer, "b12x_mxfp8_bmm_weight", None),
            packed,
        )
        layer.b12x_mxfp8_bmm_weight = packed
        layer.b12x_mxfp8_bmm_inv_rope = partial(self.apply_inv_rope, layer)
        replace_parameter(layer, "weight", weight.new_empty((0,)))
        replace_parameter(layer, "weight_scale", weight_scale.new_empty((0,)))
        layer.b12x_warmup_provider = self

    def get_b12x_warmup_unit(
        self,
        layer: torch.nn.Module,
        token_counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> B12xWarmupUnit:
        packed: PackedB12xMxfp8BmmWeight = layer.b12x_mxfp8_bmm_weight
        device = torch.device(packed.values_grd.device)

        def compile() -> None:
            for tokens in token_counts:
                m = max(1, int(tokens))
                source = torch.zeros(
                    (m, packed.groups, packed.in_features),
                    dtype=output_dtype,
                    device=device,
                )
                torch.ops.vllm.b12x_mxfp8_bmm(
                    source,
                    packed.values_grd,
                    packed.scale_rows,
                    packed.scale_mma_base,
                )

        return B12xWarmupUnit(
            name="MXFP8_BMM",
            key=(
                type(self),
                device,
                packed.groups,
                packed.in_features,
                packed.out_per_group,
                output_dtype,
            ),
            compile=compile,
        )

    def apply_inv_rope(
        self,
        layer: torch.nn.Module,
        o: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        *,
        heads_per_group: int,
        nope_dim: int,
        rope_dim: int,
    ) -> torch.Tensor:
        packed: PackedB12xMxfp8BmmWeight = layer.b12x_mxfp8_bmm_weight
        return torch.ops.vllm.b12x_mxfp8_bmm_inv_rope(
            o,
            positions,
            cos_sin_cache,
            packed.values_grd,
            packed.scale_rows,
            packed.scale_mma_base,
            heads_per_group,
            nope_dim,
            rope_dim,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert x.ndim == 3, f"b12x MXFP8 BMM expects 3D [T, G, K] input, got {x.shape}"
        packed: PackedB12xMxfp8BmmWeight = layer.b12x_mxfp8_bmm_weight
        assert int(x.shape[1]) == packed.groups, (
            f"b12x MXFP8 BMM group mismatch: got {x.shape[1]}, expected {packed.groups}"
        )
        op = torch.ops.vllm.b12x_mxfp8_bmm if x.is_cuda else _b12x_mxfp8_bmm
        output = op(
            x,
            packed.values_grd,
            packed.scale_rows,
            packed.scale_mma_base,
        )
        if bias is not None:
            output = output + bias.view(1, packed.groups, packed.out_per_group)
        return output
