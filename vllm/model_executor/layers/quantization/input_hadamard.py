# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block Hadamard rotation of linear-layer inputs, independent of the weight
format.

Rotating each contiguous block of the input dimension by an orthonormal
Hadamard matrix `H` on both operands leaves the product unchanged,
`(x H)(w H)^T = x w^T`, while spreading outliers across each block, which
shrinks the error of block-scaled quantization (MXFP4, MXFP8, ...).
"""

import functools
from collections.abc import Callable

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    WEIGHT_LOADER_V2_SUPPORTED,
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform

logger = init_logger(__name__)

_FWHT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# QuACK 0.6.5 needs more shared memory above this than SM80/86/89/120 have.
_FWHT_MAX_SIZE = 1 << 14


@functools.cache
def hadamard_matrix(size: int, device: torch.device) -> torch.Tensor:
    """Orthonormal Sylvester Hadamard matrix, `scipy.linalg.hadamard(size)`
    scaled by `1 / sqrt(size)`, in fp32. `size` must be a power of two."""
    if size <= 0 or size & (size - 1):
        raise ValueError(f"Hadamard size must be a power of two, got {size}")
    h = torch.ones(1, 1, dtype=torch.float32, device=device)
    while h.shape[0] < size:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / size**0.5


@functools.cache
def quack_hadamard_transform(
    size: int, dtype: torch.dtype, device: torch.device
) -> Callable[..., torch.Tensor] | None:
    """QuACK's fast Walsh-Hadamard kernel if one call shows that it rotates
    `size`-wide `dtype` blocks on `device`, else None."""
    if (
        not current_platform.is_cuda()
        or device.type != "cuda"
        or dtype not in _FWHT_DTYPES
        or size > _FWHT_MAX_SIZE
    ):
        return None
    try:
        from quack.transform.hadamard import hadamard_transform_fwd

        probe = torch.zeros(1, size, dtype=dtype, device=device)
        probe[0, -1] = 1
        rotated = hadamard_transform_fwd(probe, scale=size**-0.5)
        want = hadamard_matrix(size, device)[-1:]
        torch.testing.assert_close(rotated.float(), want, rtol=1e-2, atol=0)
    except Exception as e:
        logger.warning(
            "QuACK's Hadamard kernel is not usable, rotating linear inputs in "
            "PyTorch instead: %r",
            e,
        )
        return None
    return hadamard_transform_fwd


def block_hadamard_rotate(
    x: torch.Tensor,
    hadamard: torch.Tensor,
    fwht: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Rotate each contiguous `hadamard.shape[0]`-wide block of the last
    dimension of `x` by `hadamard`, computed in fp32 and returned in
    `x.dtype`. `fwht` (`quack_hadamard_transform`) replaces the fp32 copy
    and matmul for the inputs it supports: 16-byte aligned fp16, bf16 or fp32
    on CUDA. The alignment cannot be checked while compiling."""
    size = hadamard.shape[0]
    if (
        fwht is not None
        and x.is_cuda
        and x.dtype in _FWHT_DTYPES
        and size <= _FWHT_MAX_SIZE
        and (torch.compiler.is_compiling() or x.data_ptr() % 16 == 0)
    ):
        return fwht(x.reshape(-1, size), scale=size**-0.5).view(x.shape)
    rotated = x.float().unflatten(-1, (-1, size)) @ hadamard
    return rotated.flatten(-2).to(x.dtype)


class InputHadamardFusable:
    """Mixin for a linear method that can take over the input rotation of
    `InputHadamardLinearMethod`, for example inside its activation quant."""

    def fuse_input_hadamard(self, layer: torch.nn.Module, size: int) -> bool:
        """Called after `process_weights_after_loading`. Return True only if
        `apply` will now rotate each contiguous `size`-wide block of the input
        by the orthonormal Sylvester Hadamard matrix itself."""
        raise NotImplementedError


@register_weight_loader_v2_supported_method
class InputHadamardLinearMethod(LinearMethodBase):
    """Wraps a linear method and rotates the layer input by an orthonormal
    block Hadamard matrix before the wrapped `apply`, in the manner of
    `CompressedTensorsLinearTransformMethod`.

    With `rotate_weight`, the weight (`[out, in]`) is rotated the same way
    right before the wrapped method processes it, for example before online
    quantization. Otherwise the checkpoint stores the weight already rotated,
    together with an int8 `input_rotation` tensor holding the unnormalized
    (+-1) Sylvester matrix, which is checked and then dropped.

    Unless the wrapped method takes the activation rotation over through
    `InputHadamardFusable`, it runs in QuACK's Walsh-Hadamard kernel where
    available and in PyTorch otherwise.
    """

    def __init__(
        self, quant_method: LinearMethodBase, size: int, rotate_weight: bool
    ) -> None:
        self.quant_method = quant_method
        self.size = size
        self.rotate_weight = rotate_weight
        self.fwht: Callable[..., torch.Tensor] | None = None

    @property
    def uses_meta_device(self) -> bool:  # type: ignore[override]
        return self.quant_method.uses_meta_device

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.params_dtype = params_dtype
        if input_size_per_partition % self.size != 0:
            raise ValueError(
                f"Input size per partition {input_size_per_partition} is not "
                f"divisible by the Hadamard size {self.size}."
            )
        # This class is registered for weight_loader_v2; hand v1 to wrapped
        # methods that are not, as CompressedTensorsLinearTransformMethod does.
        if self.quant_method.__class__.__name__ not in WEIGHT_LOADER_V2_SUPPORTED:
            extra_weight_attrs["weight_loader"] = layer.weight_loader
        self.quant_method.create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        if not self.rotate_weight:
            input_rotation = torch.nn.Parameter(
                torch.zeros(self.size, self.size, dtype=torch.int8),
                requires_grad=False,
            )
            set_weight_attrs(
                input_rotation, {"weight_loader": self._load_input_rotation}
            )
            layer.register_parameter("input_rotation", input_rotation)

    def _load_input_rotation(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, *args, **kwargs
    ) -> None:
        """Every shard of a fused layer carries the same rotation, and it must
        be the Sylvester matrix `apply` rotates by."""
        hadamard = hadamard_matrix(self.size, loaded_weight.device)
        if not torch.equal(loaded_weight.float(), (hadamard * self.size**0.5).round()):
            raise NotImplementedError(
                "Only the Sylvester Hadamard input rotation is supported; random "
                "or trained rotations are not."
            )
        param.data.copy_(loaded_weight)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Online methods may be called again after quantizing; rotate once.
        weight: torch.Tensor = layer.weight
        if not getattr(layer, "_already_called_process_weights_after_loading", False):
            if self.rotate_weight:
                hadamard = hadamard_matrix(self.size, weight.device)
                weight.data.copy_(block_hadamard_rotate(weight.data, hadamard))
            else:
                input_rotation: torch.Tensor = layer.input_rotation
                if not input_rotation.any():
                    raise ValueError(
                        "The checkpoint did not provide the input_rotation of an "
                        "online-rotated layer."
                    )
                del layer.input_rotation
        self.quant_method.process_weights_after_loading(layer)
        layer.input_hadamard_fused = isinstance(
            self.quant_method, InputHadamardFusable
        ) and self.quant_method.fuse_input_hadamard(layer, self.size)
        if layer.input_hadamard_fused:
            logger.info_once(
                "%s rotates its input by the %d-wide Hadamard matrix itself.",
                type(self.quant_method).__name__,
                self.size,
            )
        else:
            device = layer.weight.device
            layer.input_hadamard = hadamard_matrix(self.size, device)
            # None, without a warning, while the weight is on the meta device;
            # every call resolves it again.
            self.fwht = quack_hadamard_transform(self.size, self.params_dtype, device)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not layer.input_hadamard_fused:
            hadamard: torch.Tensor = layer.input_hadamard
            # The kernel was only tried on params_dtype.
            fwht = self.fwht if x.dtype == self.params_dtype else None
            x = block_hadamard_rotate(x, hadamard, fwht)
        return self.quant_method.apply(layer, x, bias)
