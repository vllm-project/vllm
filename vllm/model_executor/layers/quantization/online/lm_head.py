# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online lm_head quantization: the lm_head-only methods on the mixed-precision
linear kernel, and quantized copies of a loaded lm_head for speculative-decoding
drafters."""

from abc import abstractmethod
from itertools import chain
from math import lcm
from typing import TYPE_CHECKING, ClassVar
from weakref import WeakKeyDictionary

import torch
from torch.nn import Module, Parameter

from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import (
    MPLinearKernel,
    MPLinearLayerConfig,
    NoLinearKernelError,
    choose_mp_linear_kernel,
    override_linear_backend,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE,
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info
from vllm.model_executor.parameter import (
    BasevLLMParameter,
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    ModelWeightParameter,
    PackedvLLMParameter,
)
from vllm.model_executor.utils import (
    register_or_replace_parameter,
    replace_parameter,
    set_weight_attrs,
)
from vllm.scalar_type import ScalarType
from vllm.utils.torch_utils import set_default_torch_dtype

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

logger = init_logger(__name__)


def _quantized_at_load(param: Parameter, loaded_weight: torch.Tensor) -> None:
    raise RuntimeError(
        "This lm_head parameter is quantized at load time; a checkpoint cannot load it."
    )


class OnlineLMHeadMethodBase(OnlineLinearBase):
    """Base of the lm_head-only online methods. They run on the platform's
    mixed-precision linear kernel (`choose_mp_linear_kernel`), so they quantize
    weights only.

    A subclass sets the weight format and implements `quantize`. An untied
    head loads its fp16/bf16 weight like any online linear layer and replaces
    it with the quantized copy. A tied head shares the input embeddings'
    weight, which stays unchanged: the quantized copy is added next to it.
    """

    supports_lm_head = True
    scheme: ClassVar[str]
    """The weight name in `QUANT_KEY_NAMES`, for logs and errors."""
    weight_type: ClassVar[ScalarType]
    group_size: ClassVar[int]
    """Input channels per scale; -1 for one scale per output channel."""
    zero_points: ClassVar[bool]
    n_align: ClassVar[int] = 1
    """Required divisor of the vocab shard (output rows)."""
    k_align: ClassVar[int] = 1
    """Required divisor of the hidden size (input columns)."""

    @classmethod
    def resolve_activation_quant_key(
        cls, activation_quant_key: QuantKey | None, explicit: bool
    ) -> QuantKey | None:
        # Weight-only: an explicit `activation: null` restates the default.
        if activation_quant_key is not None:
            raise NotImplementedError(
                f"online {cls.__name__} is weight-only, use `activation: null` "
                f"or omit it, got activation={activation_quant_key}"
            )
        return None

    @abstractmethod
    def quantize(
        self, weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Quantize `weight` [N, K] into the `MPLinearKernel` layout.

        Returns the weight packed along K, the scales [N, K // group_size]
        ([N, 1] per channel) and the zero points packed along N, or None
        without zero points.
        """
        raise NotImplementedError

    def create_weights(
        self,
        layer: Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        # Fail before loading the checkpoint, not after.
        if params_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                f"lm_head quantization {self.scheme!r} needs an fp16/bf16 "
                f"lm_head, got {params_dtype}."
            )
        if (
            input_size_per_partition % self.k_align
            or output_size_per_partition % self.n_align
        ):
            raise ValueError(
                f"lm_head quantization {self.scheme!r} needs a hidden size "
                f"divisible by {self.k_align} and a vocab shard divisible by "
                f"{self.n_align}, got {output_size_per_partition} x "
                f"{input_size_per_partition}."
            )
        self.mp_config = MPLinearLayerConfig(
            full_weight_shape=(input_size, output_size),
            partition_weight_shape=(
                input_size_per_partition,
                output_size_per_partition,
            ),
            weight_type=self.weight_type,
            act_type=params_dtype,
            group_size=self.group_size,
            zero_points=self.zero_points,
        )
        # Raises if no kernel on this platform can run the layer.
        self.kernel_cls: type[MPLinearKernel] = choose_mp_linear_kernel(self.mp_config)
        self.kernel: MPLinearKernel | None = None
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

    def tie_weights(self, layer: Module, embed_tokens: Module) -> Module:
        # The head reads the embeddings' loaded weight. Nothing is loaded into
        # the head itself, so it leaves layerwise loading; the model loader's
        # process_weights_after_loading pass quantizes it.
        layer.weight = embed_tokens.weight
        get_layerwise_info(layer).reset()
        layer.online_lm_head_tied_weight = True
        return layer

    def process_weights_after_loading(self, layer: Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        tied = getattr(layer, "online_lm_head_tied_weight", False)
        weight = self.get_weight_for_quantization(layer)
        n, k = weight.shape
        packed, scales, zero_points = self.quantize(weight)
        pack_factor = 32 // self.weight_type.size_bits
        if tied:
            # `weight` is the input embeddings' parameter, which they keep: the
            # head drops it, since kernels may re-register their packed weight
            # under that name.
            del layer.weight
            layer.register_parameter(
                "weight",
                PackedvLLMParameter(
                    data=packed,
                    input_dim=1,
                    output_dim=0,
                    packed_dim=1,
                    packed_factor=pack_factor,
                    weight_loader=_quantized_at_load,
                ),
            )
            added = packed.nbytes + scales.nbytes
            if zero_points is not None:
                added += zero_points.nbytes
            logger.info_once(
                "The lm_head is tied to the input embeddings, which keep their "
                "%s weight: the %s lm_head adds %.2f GiB per rank instead of "
                "saving memory.",
                weight.dtype,
                self.scheme,
                added / 2**30,
            )
        else:
            # The loaded parameter already reports input_dim=1, output_dim=0.
            set_weight_attrs(packed, {"packed_dim": 1})
            replace_parameter(layer, "weight", packed)
        w_q_name = "weight"
        if self.group_size == -1:
            scale_param: BasevLLMParameter = ChannelQuantScaleParameter(
                data=scales, output_dim=0, weight_loader=_quantized_at_load
            )
        else:
            scale_param = GroupQuantScaleParameter(
                data=scales,
                input_dim=1,
                output_dim=0,
                weight_loader=_quantized_at_load,
            )
        register_or_replace_parameter(layer, "weight_scale", scale_param)
        w_zp_name = None
        if zero_points is not None:
            w_zp_name = "weight_zero_point"
            register_or_replace_parameter(
                layer,
                w_zp_name,
                PackedvLLMParameter(
                    data=zero_points,
                    input_dim=1,
                    output_dim=0,
                    packed_dim=0,
                    packed_factor=pack_factor,
                    weight_loader=_quantized_at_load,
                ),
            )

        self.kernel = self.kernel_cls(
            self.mp_config,
            w_q_param_name=w_q_name,
            w_s_param_name="weight_scale",
            w_zp_param_name=w_zp_name,
        )
        self.kernel.process_weights_after_loading(layer)
        self.release_requantization_source_weights(layer)
        logger.info_once(
            "Quantized the lm_head to %s (%d x %d per rank) with %s.",
            self.scheme,
            n,
            k,
            self.kernel_cls.__name__,
        )
        layer._already_called_process_weights_after_loading = True

    def apply(
        self, layer: Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        assert self.kernel is not None
        return self.kernel.apply_weights(layer, x, bias)


def lm_head_quant_config(quantization: QuantSpec) -> "OnlineQuantizationConfig":
    """The quantization config of a drafter lm_head built outside the model's
    own config: a copy of the target lm_head, or a head the drafter builds."""
    # Local import: `online.base` imports this module.
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

    return OnlineQuantizationConfig(QuantizationConfigArgs(lm_head=quantization))


def lm_head_padding_size(tp_size: int) -> int:
    """The vocabulary padding of a quantized lm_head sharded over `tp_size`
    ranks: its GEMM kernels need a multiple of 16 output columns per rank."""
    return lcm(DEFAULT_VOCAB_PADDING_SIZE, 16 * tp_size)


def _quantize_copy(
    lm_head: ParallelLMHead, quantization: QuantSpec, linear_backend: str | None
) -> ParallelLMHead:
    if (
        not isinstance(
            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        )
        or getattr(lm_head, "bias", None) is not None
        or lm_head.weight.dtype not in (torch.float16, torch.bfloat16)
    ):
        raise ValueError(
            "Quantizing an lm_head copy needs an unquantized fp16/bf16 lm_head "
            "without bias."
        )
    # Online methods take their output dtype from the default dtype, which is
    # only the model dtype while the model itself is being built.
    dtype = lm_head.weight.dtype
    # Kernels are selected when the head is built and may be reselected when
    # its weights are processed, so both run under the drafter's backend.
    with override_linear_backend(linear_backend):
        try:
            with set_default_torch_dtype(dtype):
                head = ParallelLMHead(
                    lm_head.num_embeddings,
                    lm_head.embedding_dim,
                    params_dtype=dtype,
                    org_num_embeddings=lm_head.org_vocab_size,
                    padding_size=lm_head.padding_size,
                    prefix=lm_head.prefix,
                    disable_tp=lm_head.disable_tp,
                    quant_config=lm_head_quant_config(quantization),
                )
        except NoLinearKernelError as err:
            raise _no_kernel_for_copy(err, quantization, linear_backend) from err
        # Never loaded: the weight reads the source storage, never a copy of it.
        head.weight = ModelWeightParameter(
            data=lm_head.weight.data,
            input_dim=1,
            output_dim=0,
            weight_loader=_quantized_at_load,
        )
        try:
            head.quant_method.process_weights_after_loading(head)
        except NoLinearKernelError as err:
            raise _no_kernel_for_copy(err, quantization, linear_backend) from err
    # The copy is never loaded. The online loader wrapper captures the layer,
    # so keeping it would leave each copy to the cycle collector.
    for param in head.parameters(recurse=False):
        if hasattr(param, "weight_loader"):
            del param.weight_loader
    return head


def _no_kernel_for_copy(
    err: NoLinearKernelError, quantization: QuantSpec, linear_backend: str | None
) -> Exception:
    """The error for a draft lm_head copy that no kernel of the selected linear
    backend can run. Only kernel selection failures get here: other errors,
    such as NVFP4's width check, keep their own message."""
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    kernel_config = None if config is None else config.kernel_config
    per_quant = (
        None if kernel_config is None else kernel_config.linear_backend_per_quant
    )
    if per_quant and err.quantization and (entry := per_quant.get(err.quantization)):
        # The entry takes precedence over the drafter's backend, so naming
        # speculative_config would point at an option that cannot fix it.
        return ValueError(
            f"linear backend {entry!r} from linear_backend_per_quant"
            f"[{err.quantization!r}] cannot build the {quantization} draft "
            f"lm_head copy: {err}\nThat entry takes precedence over "
            "speculative_config.linear_backend. Change or remove it."
        )
    backend = linear_backend
    if backend is None:
        backend = "auto" if kernel_config is None else kernel_config.linear_backend
    if backend == "auto":
        return err
    # The copy is not in the checkpoint, so --linear-backend (chosen for the
    # checkpoint's layers) may have no kernel for it, e.g. b12x's FP8 kernel
    # needs static activation scales and the fp8 copy quantizes per token.
    return ValueError(
        f"linear backend {backend!r} cannot run the {quantization} draft "
        f"lm_head copy: {err}\nSet speculative_config.linear_backend (for "
        "example to 'auto') to choose the drafter's linear backend"
        + (
            ", or change --linear-backend if target_lm_head_quantization is set "
            "(the target computes its logits on this copy with its own backend)."
            if linear_backend is None
            else "."
        )
    )


# Each quantized copy maps to the head it is derived from. Weak keys, and no
# module attribute, so the copy never owns the source as a submodule.
_SOURCES: WeakKeyDictionary[Module, tuple[ParallelLMHead, QuantSpec, str | None]] = (
    WeakKeyDictionary()
)


def quantized_lm_head_copy(
    lm_head: ParallelLMHead,
    quantization: QuantSpec,
    linear_backend: str | None = None,
) -> ParallelLMHead:
    """A ParallelLMHead holding this rank's shard of `lm_head`, quantized.

    `lm_head` is left unchanged and no bf16 copy of its weight is made. The copy
    is derived state: `refresh_quantized_lm_heads` re-derives it after `lm_head`
    changes. `linear_backend`, if set, replaces --linear-backend for the copy's
    kernel (`linear_backend_per_quant` still applies).
    """
    head = _quantize_copy(lm_head, quantization, linear_backend)
    # Keep it out of layerwise reload, which would re-run
    # process_weights_after_loading on the already-quantized weight.
    get_layerwise_info(head).reset()
    _SOURCES[head] = (lm_head, quantization, linear_backend)
    logger.info(
        "Quantized a copy of the lm_head (%d x %d per rank) to %s with %s.",
        head.output_size_per_partition,
        head.input_size_per_partition,
        quantization,
        type(head.quant_method).__name__,
    )
    return head


@torch.no_grad()
def refresh_quantized_lm_heads(model: Module) -> None:
    """Re-derive the quantized lm_head copies in `model` from their source heads.

    Copies in place, so CUDA graphs keep pointing at valid tensors.
    """
    for module in model.modules():
        if module not in _SOURCES:
            continue
        fresh = _quantize_copy(*_SOURCES[module])
        for name, tensor in chain(
            fresh.named_parameters(recurse=False), fresh.named_buffers(recurse=False)
        ):
            getattr(module, name).copy_(tensor)


# (parent, attribute, copy) for each copy swapped out by share_source_lm_heads.
_SWAPPED: dict[Module, list[tuple[Module, str, Module]]] = {}


def share_source_lm_heads(model: Module) -> None:
    """Replace each quantized copy in `model` with its source head.

    `model` then loads weights like a drafter sharing the unquantized head,
    until `restore_quantized_lm_heads` swaps the copies back in.
    """
    swapped = [
        (module, name, child)
        for module in model.modules()
        for name, child in module.named_children()
        if child in _SOURCES
    ]
    for module, name, child in swapped:
        setattr(module, name, _SOURCES[child][0])
    _SWAPPED[model] = swapped


def restore_quantized_lm_heads(model: Module, refresh: bool = True) -> None:
    """Undo `share_source_lm_heads`, then re-derive the copies in `model`.

    Args:
        model: The model passed to `share_source_lm_heads`, if any.
        refresh: Whether to re-derive the copies; False when the source heads
            may be mid-reload.

    """
    for module, name, head in _SWAPPED.pop(model, ()):
        setattr(module, name, head)
    if refresh:
        refresh_quantized_lm_heads(model)
