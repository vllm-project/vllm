# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online lm_head quantization: weight-only methods for the model's own
lm_head, selected by a `quantization_config.targets` pattern naming it, and
private quantized copies of an already-loaded lm_head for speculative-decoding
drafters (`draft_lm_head_quantization`)."""

from abc import abstractmethod
from dataclasses import dataclass, field
from itertools import chain
from math import lcm
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast
from weakref import WeakKeyDictionary

import torch
from torch.nn import Module, Parameter

import vllm.envs as envs
from vllm.config.quantization import DRAFT_LM_HEAD_PREFIX, QuantizationConfigArgs
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import (
    MPLinearKernel,
    MPLinearLayerConfig,
    choose_mp_linear_kernel,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
    should_ignore_layer,
)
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
from vllm.scalar_type import ScalarType
from vllm.utils.torch_utils import set_default_torch_dtype

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.quantization import QuantSpec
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


_DRAFT_LM_HEAD_ALIASES = {"fp8": "fp8_per_channel", "nvfp4": "nvfp4_weight_only"}


@dataclass(frozen=True)
class LMHeadCopySpec:
    """How to quantize a private copy of an lm_head: an online method class and
    the activation key it runs with. `build` makes a fresh method each time, as
    one method instance holds the kernel of one layer."""

    method_cls: type[OnlineLinearBase]
    activation_quant_key: QuantKey | None
    name: str = field(compare=False)

    def build(self) -> OnlineLinearBase:
        method_cls = cast(Any, self.method_cls)
        if method_cls.accepts_activation_override:
            return method_cls(activation_quant_key=self.activation_quant_key)
        return method_cls()


def _target_copy_request(
    online_config: "OnlineQuantizationConfig", target_lm_head: Module | None
) -> tuple[str, LMHeadCopySpec] | None:
    """Resolve a targets pattern that selects only the draft role."""
    if online_config.args.targets is None:
        return None
    metadata = online_config._resolve_targets_quant_method_metadata(
        DRAFT_LM_HEAD_PREFIX, ParallelLMHead
    )
    if metadata is None:
        return None
    if (verify_prefix := getattr(target_lm_head, "prefix", None)) is not None:
        verify = online_config._resolve_targets_quant_method_metadata(
            verify_prefix, ParallelLMHead
        )
        if verify is not None and verify[2] == metadata[2]:
            # A verify pattern must not create a second copy just because it
            # also happens to match the draft role's synthetic name.
            return None
    _, name, pattern, recipe, _ = metadata
    if recipe.weight is None:
        return None
    source = f"quantization_config.targets[{pattern!r}]"
    return source, _recipe_copy_spec(recipe, source, name)


def _recipe_copy_spec(
    recipe: "QuantSpec", source: str, name: str | None = None
) -> LMHeadCopySpec:
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

    spec, method_cls = OnlineQuantizationConfig.resolve_lm_head_copy_recipe(
        recipe, DRAFT_LM_HEAD_PREFIX
    )
    # Only methods that can pack a borrowed weight without modifying it.
    if not issubclass(
        method_cls,
        (
            Fp8PtpcOnlineLinearMethod,
            Nvfp4WeightOnlyOnlineLinearMethod,
            OnlineLMHeadMethodBase,
        ),
    ):
        raise NotImplementedError(
            f"{source}: {method_cls.__name__} cannot quantize a drafter lm_head "
            "copy; use `fp8_per_channel`, `nvfp4_weight_only` or "
            "`int4_per_group_32_asym`."
        )
    return LMHeadCopySpec(method_cls, spec.activation, name or str(recipe))


def _legacy_copy_spec(quantization: str) -> LMHeadCopySpec:
    from vllm.config.quantization import _ONLINE_SHORTHANDS

    shorthand = _DRAFT_LM_HEAD_ALIASES.get(quantization)
    if shorthand is None:
        raise ValueError(
            f"Unsupported draft_lm_head_quantization {quantization!r}; supported "
            f"formats: {sorted(_DRAFT_LM_HEAD_ALIASES)}"
        )
    recipe = _ONLINE_SHORTHANDS[shorthand].linear
    assert recipe is not None
    return _recipe_copy_spec(recipe, "draft_lm_head_quantization", quantization)


def resolve_draft_lm_head_copy(
    vllm_config: "VllmConfig",
    target_lm_head: Module | None,
    *,
    target_reloads_directly: bool = False,
    quantizes_own_lm_head: bool = False,
) -> LMHeadCopySpec | None:
    """Resolve an explicit private draft copy, or leave the sharing unchanged.

    A single pattern that selects both roles quantizes only the verify head.
    Independently selected draft copies require the original FP16/BF16 weights.
    """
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
    online_config = _get_online_quantization_config(vllm_config)
    if online_config is None:
        # Legacy and programmatic requests may not have a loaded online config.
        args = getattr(vllm_config.model_config, "quantization_config", None)
        if not isinstance(args, QuantizationConfigArgs):
            args = QuantizationConfigArgs()
        if args.targets is not None:
            online_config = OnlineQuantizationConfig(args)
    else:
        args = online_config.args
    from_targets = (
        _target_copy_request(online_config, target_lm_head) if online_config else None
    )
    recipe = args.draft_lm_head
    source = from_targets[0] if from_targets is not None else None
    if recipe is not None:
        source = "quantization_config.draft_lm_head"
    if alias_name is not None and source is not None:
        raise ValueError(
            f"draft_lm_head_quantization and {source} are mutually exclusive."
        )
    if quantizes_own_lm_head:
        if source is not None:
            raise NotImplementedError(
                "This drafter builds its own quantized lm_head; use "
                "speculative_config.draft_lm_head_quantization for this drafter."
            )
        return None  # Its loader already consumed the legacy option.

    if recipe is not None:
        assert source is not None
        if should_ignore_layer(DRAFT_LM_HEAD_PREFIX, args.ignore, use_fnmatch=True):
            raise ValueError(f"{source} conflicts with quantization_config.ignore.")
        spec = _recipe_copy_spec(recipe, source)
    elif from_targets is not None:
        source, spec = from_targets
    elif alias_name is not None:
        source, spec = "draft_lm_head_quantization", _legacy_copy_spec(alias_name)
    else:
        return None
    if envs.VLLM_RELOAD_MODE == "direct" or target_reloads_directly:
        raise NotImplementedError(
            f"{source}: a quantized draft lm_head copy does not support direct "
            "reload (including VLLM_RELOAD_MODE=direct)."
        )
    draft = getattr(speculative_config, "draft_model_config", None)
    if draft is not None and draft.head_dtype != draft.dtype:
        raise ValueError(f"{source} requires the draft lm_head to run in model dtype.")
    if target_lm_head is not None:
        target_method = getattr(target_lm_head, "quant_method", None)
        if (
            not isinstance(
                target_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
            )
            and get_unquantized_draft_head(target_lm_head) is None
        ):
            raise NotImplementedError(
                f"{source}: creating a private draft copy from a quantized "
                f"target lm_head ({type(target_method).__name__}) is not supported."
            )
    return spec


def check_lm_head_weight_reload(config: "VllmConfig") -> None:
    """Reject online LM-head weight updates before starting a reload session."""
    model_config = getattr(config, "model_config", None)
    args = getattr(model_config, "quantization_config", None)
    spec = getattr(config, "speculative_config", None)
    if getattr(spec, "draft_lm_head_quantization", None) is not None or (
        isinstance(args, QuantizationConfigArgs)
        and (
            args.lm_head is not None
            or args.draft_lm_head is not None
            or any(
                "lm_head" in pattern
                and (isinstance(recipe, str) or recipe.weight is not None)
                for pattern, recipe in (args.targets or {}).items()
            )
        )
    ):
        raise NotImplementedError(
            "Weight reload is not supported with online lm_head or draft_lm_head "
            "quantization. Restart the model to load new weights."
        )


def lm_head_quant_method(quantization: Literal["fp8", "nvfp4"]) -> OnlineLinearBase:
    """The online method of a `quantization` lm_head, for a drafter that builds
    its own head quantized (`ParallelLMHead(..., quant_method=...)`) instead of
    sharing the target's."""
    return _legacy_copy_spec(quantization).build()


def lm_head_padding_size(tp_size: int) -> int:
    """The vocabulary padding of a quantized lm_head sharded over `tp_size`
    ranks: its GEMM kernels need a multiple of 16 output columns per rank."""
    return lcm(DEFAULT_VOCAB_PADDING_SIZE, 16 * tp_size)


# The draft may borrow the original precision when only the verifier is
# quantized. Do not register it as a verifier submodule or checkpoint weight.
_UNQUANTIZED_DRAFT_HEADS: WeakKeyDictionary[Module, ParallelLMHead] = (
    WeakKeyDictionary()
)


def mark_verifier_only_lm_head(layer: Module) -> None:
    from vllm.config.vllm import get_current_vllm_config_or_none
    from vllm.model_executor.model_loader.reload.direct import direct_reload_enabled

    config = get_current_vllm_config_or_none()
    spec = config.speculative_config if config is not None else None
    if spec is None or (
        spec.method != "dflash"
        and "draft_lm_head_quantization" not in spec.speculator_config.supported_options
    ):
        return
    if direct_reload_enabled():
        raise NotImplementedError(
            "VLLM_RELOAD_MODE=direct is not supported with separate verifier "
            "and draft lm_heads."
        )
    layer.keep_unquantized_draft_head = True


@torch.no_grad()
def save_unquantized_draft_head(layer: Module, weight: torch.Tensor) -> None:
    """Keep the checkpoint shard before the verifier's online method packs it."""
    assert isinstance(layer, ParallelLMHead)
    if layer in _UNQUANTIZED_DRAFT_HEADS:
        return
    if layer.bias is not None:
        raise NotImplementedError(
            "Keeping an unquantized draft lm_head with bias is not supported."
        )
    with torch.device("meta"):
        head = ParallelLMHead(
            layer.num_embeddings,
            layer.embedding_dim,
            params_dtype=weight.dtype,
            org_num_embeddings=layer.org_vocab_size,
            padding_size=layer.padding_size,
            prefix=layer.prefix,
            disable_tp=layer.disable_tp,
        )
    replace_parameter(head, "weight", weight.detach())
    set_weight_attrs(head.weight, {"input_dim": 1, "output_dim": 0})
    head.quant_method.process_weights_after_loading(head)
    _UNQUANTIZED_DRAFT_HEADS[layer] = head


def get_unquantized_draft_head(layer: Module | None) -> ParallelLMHead | None:
    if layer is None or not getattr(layer, "keep_unquantized_draft_head", False):
        return None
    head = _UNQUANTIZED_DRAFT_HEADS.get(layer)
    if head is None:
        raise RuntimeError("Failed to preserve the original-precision draft lm_head.")
    return head


def discard_unquantized_draft_head(layer: Module) -> None:
    _UNQUANTIZED_DRAFT_HEADS.pop(layer, None)
    layer.keep_unquantized_draft_head = False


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
    # Borrow the loaded source only for quantization. The copy's method
    # replaces this parameter; it must not mutate the source (which can also
    # be tied to the target's input embedding).
    head.weight = torch.nn.Parameter(lm_head.weight.detach(), requires_grad=False)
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
    lm_head: ParallelLMHead,
    quantization: LMHeadCopySpec | str,
    *,
    retain_source: bool = True,
) -> ParallelLMHead:
    """A ParallelLMHead holding this rank's shard of `lm_head`, quantized.

    `quantization` is a `LMHeadCopySpec`, or a `draft_lm_head_quantization`
    value: "fp8" uses per-row weight and per-token activation scales on the
    platform's FP8 linear kernel; "nvfp4" is weight-only on the platform's
    W4A16 kernel. `lm_head` is left unchanged and no BF16 weight is cloned.
    Set `retain_source=False` when the caller can release the full-precision
    source and will not refresh the copy.
    """
    spec = (
        _legacy_copy_spec(quantization)
        if isinstance(quantization, str)
        else quantization
    )
    head = _quantize_copy(lm_head, spec)
    # Keep it out of layerwise reload, which would re-run
    # process_weights_after_loading on the already-quantized weight.
    get_layerwise_info(head).reset()
    if retain_source:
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
