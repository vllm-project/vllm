# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online lm_head quantization: weight-only methods for the model's own
lm_head, selected by a `quantization_config.targets` pattern naming it, and
private quantized copies of an already-loaded lm_head for speculative-decoding
drafters (`draft_lm_head_quantization`)."""

from abc import abstractmethod
from dataclasses import dataclass
from itertools import chain
from math import lcm
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast
from weakref import WeakKeyDictionary

import torch
from torch.nn import Module, Parameter

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import (
    MPLinearKernel,
    MPLinearLayerConfig,
    choose_mp_linear_kernel,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PtpcOnlineLinearMethod,
    OnlineLinearBase,
)
from vllm.model_executor.layers.quantization.online.nvfp4 import (
    Nvfp4WeightOnlyOnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE,
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType
from vllm.utils.torch_utils import set_default_torch_dtype

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

logger = init_logger(__name__)


class OnlineLMHeadMethodBase(OnlineLinearBase):
    """Weight-only lm_head quantized at load time and run on the platform's
    mixed-precision linear kernel (`choose_mp_linear_kernel`).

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
        set_weight_attrs(packed, {"packed_dim": 1})
        set_weight_attrs(scales, {"input_dim": 1, "output_dim": 0})
        if tied:
            # `weight` is the input embeddings' parameter, which they keep: the
            # head drops it, since kernels may re-register their packed weight
            # under that name.
            del layer.weight
            w_q = Parameter(packed, requires_grad=False)
            set_weight_attrs(w_q, {"input_dim": 1, "output_dim": 0, "packed_dim": 1})
            layer.register_parameter("weight", w_q)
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
            replace_parameter(layer, "weight", packed)
        w_q_name = "weight"
        replace_parameter(layer, "weight_scale", scales)
        w_zp_name = None
        if zero_points is not None:
            set_weight_attrs(
                zero_points, {"input_dim": 1, "output_dim": 0, "packed_dim": 0}
            )
            w_zp_name = "weight_zero_point"
            replace_parameter(layer, w_zp_name, zero_points)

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


# The name a drafter's lm_head copy takes in `quantization_config.targets`. It is
# fixed, whatever prefix the drafter's own modules carry, so one key selects the
# copy of every drafter that shares the target's head. Shell-style patterns such
# as `*draft_model.*.lm_head` do not match it.
DRAFT_LM_HEAD_PREFIX = "draft_model.lm_head"

# `draft_lm_head_quantization` values, as the online shorthands they stand for.
_DRAFT_LM_HEAD_ALIASES = {"fp8": "fp8_per_channel", "nvfp4": "nvfp4_weight_only"}


@dataclass(frozen=True)
class LMHeadCopySpec:
    """How to quantize a private copy of an lm_head: an online method class and
    the activation key it runs with. `build` makes a fresh method each time, as
    one method instance holds the kernel of one layer."""

    method_cls: type[OnlineLinearBase]
    activation_quant_key: QuantKey | None
    name: str
    explicit_activation: bool = False

    def build(self) -> OnlineLinearBase:
        method_cls = cast(Any, self.method_cls)
        if not method_cls.accepts_activation_override:
            return method_cls()
        activation_quant_key = self.activation_quant_key
        if (
            issubclass(method_cls, Fp8PtpcOnlineLinearMethod)
            and not self.explicit_activation
            and not current_platform.supports_fp8()
        ):
            # No FP8 GEMM (e.g. SM80/SM86): keep the FP8 weights, which carry
            # the bandwidth saving when decoding, and run weight-only (W8A16).
            activation_quant_key = None
        return method_cls(activation_quant_key=activation_quant_key)


def _check_copy_method(method_cls: type, name: str) -> None:
    # The copy is built from a loaded shard, so it does not need a method that
    # loads (the check `supports_lm_head` makes), but it runs on one kernel layout.
    if not issubclass(
        method_cls,
        (
            Fp8PtpcOnlineLinearMethod,
            Nvfp4WeightOnlyOnlineLinearMethod,
            OnlineLMHeadMethodBase,
        ),
    ):
        raise NotImplementedError(
            f"{name}: {method_cls.__name__} cannot quantize a drafter lm_head "
            "copy; use `fp8_per_channel`, `nvfp4_weight_only` or an lm_head-only "
            "weight such as `int4_per_group_32_asym`."
        )


def _copy_spec(
    online_config: "OnlineQuantizationConfig",
) -> tuple[LMHeadCopySpec, str] | None:
    """The copy `online_config` selects for `DRAFT_LM_HEAD_PREFIX`, and the
    `targets` pattern that selects it."""
    if online_config.args.targets is None:
        return None
    resolved = online_config.resolve_quant_method_cls(
        ParallelLMHead, DRAFT_LM_HEAD_PREFIX, lm_head_copy=True
    )
    if resolved is None:
        return None
    _, key, pattern, spec, method_cls = resolved
    assert pattern is not None
    _check_copy_method(method_cls, f"quantization_config.targets[{pattern!r}]")
    target = online_config.args.targets[pattern]
    explicit = not isinstance(target, str) and "activation" in target.fields_set
    return LMHeadCopySpec(method_cls, spec.activation, key, explicit), pattern


def _alias_copy_spec(quantization: str) -> LMHeadCopySpec:
    """The copy a `draft_lm_head_quantization` value selects: the same as its
    `targets` key."""
    # Imported here: online/base.py imports this module.
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

    shorthand = _DRAFT_LM_HEAD_ALIASES.get(quantization)
    if shorthand is None:
        raise ValueError(
            f"Unsupported draft_lm_head_quantization {quantization!r}; supported "
            f"formats: {sorted(_DRAFT_LM_HEAD_ALIASES)}"
        )
    resolved = _copy_spec(
        OnlineQuantizationConfig(
            QuantizationConfigArgs(targets={DRAFT_LM_HEAD_PREFIX: shorthand})
        )
    )
    assert resolved is not None
    return resolved[0]


def resolve_draft_lm_head_copy(
    vllm_config: "VllmConfig",
    target_lm_head: Module | None,
) -> LMHeadCopySpec | None:
    """The quantized copy a drafter that shares the target's lm_head gets, or
    None to share the head itself.

    The copy is requested by a `quantization_config.targets` pattern matching
    `DRAFT_LM_HEAD_PREFIX`, or by the older `draft_lm_head_quantization`; both
    must agree. A pattern that also names the target's own head, such as
    `re:.*lm_head$`, quantizes that head instead and the drafter shares it.
    """
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.model_loader.base_loader import (
        _get_online_quantization_config,
    )

    speculative_config = vllm_config.speculative_config
    alias_name = (
        speculative_config.draft_lm_head_quantization
        if speculative_config is not None
        else None
    )
    alias = _alias_copy_spec(alias_name) if alias_name is not None else None
    online_config = _get_online_quantization_config(vllm_config)
    if online_config is None:
        # An unquantized target has no quantization config of its own; the
        # `targets` the user passed are still on the model config.
        args = getattr(vllm_config.model_config, "quantization_config", None)
        if isinstance(args, QuantizationConfigArgs) and args.targets is not None:
            online_config = OnlineQuantizationConfig(args)
    resolved = _copy_spec(online_config) if online_config is not None else None
    if resolved is None:
        return alias
    assert online_config is not None
    from_targets, pattern = resolved
    if envs.VLLM_RELOAD_MODE == "direct":
        raise ValueError(
            f"quantization_config.targets[{pattern!r}] asks for a quantized "
            "drafter lm_head copy, which does not support VLLM_RELOAD_MODE=direct."
        )
    if alias is not None:
        if (alias.method_cls, alias.activation_quant_key) != (
            from_targets.method_cls,
            from_targets.activation_quant_key,
        ):
            raise ValueError(
                f"draft_lm_head_quantization={alias_name!r} ({alias.name}) "
                f"disagrees with quantization_config.targets[{pattern!r}] "
                f"({from_targets.name}) for the drafter lm_head; set one."
            )
        return from_targets
    if target_lm_head is not None and not isinstance(
        target_lm_head.quant_method,
        (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
    ):
        target = online_config.resolve_quant_method_cls(
            ParallelLMHead, target_lm_head.prefix, lm_head_copy=True
        )
        if target is not None and target[2] == pattern:
            # One pattern names both heads: the target head is quantized and
            # the drafter shares it, as without a drafter key.
            return None
        raise ValueError(
            f"quantization_config.targets[{pattern!r}] asks for a quantized copy "
            "of the drafter lm_head, which needs an unquantized target lm_head; "
            f"the target's is {type(target_lm_head.quant_method).__name__}."
        )
    return from_targets


def lm_head_quant_method(quantization: Literal["fp8", "nvfp4"]) -> OnlineLinearBase:
    """The online method of a `quantization` lm_head, for a drafter that builds
    its own head quantized (`ParallelLMHead(..., quant_method=...)`) instead of
    sharing the target's."""
    return _alias_copy_spec(quantization).build()


def lm_head_padding_size(tp_size: int) -> int:
    """The vocabulary padding of a quantized lm_head sharded over `tp_size`
    ranks: its GEMM kernels need a multiple of 16 output columns per rank."""
    return lcm(DEFAULT_VOCAB_PADDING_SIZE, 16 * tp_size)


def _quantize_copy(lm_head: ParallelLMHead, spec: LMHeadCopySpec) -> ParallelLMHead:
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
    with set_default_torch_dtype(dtype):
        head = ParallelLMHead(
            lm_head.num_embeddings,
            lm_head.embedding_dim,
            params_dtype=dtype,
            org_num_embeddings=lm_head.org_vocab_size,
            padding_size=lm_head.padding_size,
            prefix=lm_head.prefix,
            disable_tp=lm_head.disable_tp,
            quant_method=spec.build(),
        )
    # Never loaded: a new param sharing the source storage, never a copy of it.
    head.weight = torch.nn.Parameter(lm_head.weight.data, requires_grad=False)
    head.quant_method.process_weights_after_loading(head)
    # The copy is never loaded. The online loader wrapper captures the layer,
    # so keeping it would leave each copy to the cycle collector.
    for param in head.parameters(recurse=False):
        if hasattr(param, "weight_loader"):
            del param.weight_loader
    return head


# Each quantized copy maps to the head it is derived from. Weak keys, and no
# module attribute, so the copy never owns the source as a submodule.
_SOURCES: WeakKeyDictionary[Module, tuple[ParallelLMHead, LMHeadCopySpec]] = (
    WeakKeyDictionary()
)


def quantized_lm_head_copy(
    lm_head: ParallelLMHead, quantization: LMHeadCopySpec | str
) -> ParallelLMHead:
    """A ParallelLMHead holding this rank's shard of `lm_head`, quantized.

    `quantization` is a `LMHeadCopySpec`, or a `draft_lm_head_quantization`
    value: "fp8" uses per-row weight and per-token activation scales on the
    platform's FP8 linear kernel, or is weight-only (W8A16) on GPUs without FP8
    GEMMs; "nvfp4" is weight-only on the platform's W4A16 kernel. `lm_head` is left
    unchanged and no bf16 copy of its weight is made. The copy is derived state:
    `refresh_quantized_lm_heads` re-derives it after `lm_head` changes.
    """
    spec = (
        _alias_copy_spec(quantization)
        if isinstance(quantization, str)
        else quantization
    )
    head = _quantize_copy(lm_head, spec)
    # Keep it out of layerwise reload, which would re-run
    # process_weights_after_loading on the already-quantized weight.
    get_layerwise_info(head).reset()
    _SOURCES[head] = (lm_head, spec)
    logger.info(
        "Quantized a %s copy of the lm_head (%d x %d per rank).",
        spec.name,
        head.output_size_per_partition,
        head.input_size_per_partition,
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
