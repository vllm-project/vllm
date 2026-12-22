# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial, wraps
from types import MethodType
from typing import TYPE_CHECKING, Any, Literal, cast
from weakref import proxy

import regex as re
import torch
from compressed_tensors.config import CompressionFormat, SparsityCompressionConfig
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)
from compressed_tensors.transform import TransformConfig

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention, MLAAttention
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_embedding import (  # noqa: E501
    CompressedTensorsEmbeddingWNA16Int,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsScheme,
    CompressedTensorsW4A4Fp4,
    CompressedTensorsW4A4Mxfp4,
    CompressedTensorsW4A8Fp8,
    CompressedTensorsW4A8Int,
    CompressedTensorsW4A8Mxfp4,
    CompressedTensorsW6A8Mxfp6,
    CompressedTensorsW8A8Fp8,
    CompressedTensorsW8A8Int8,
    CompressedTensorsW8A8Mxfp8,
    CompressedTensorsW8A16Fp8,
    CompressedTensorsWNA4Int,
    CompressedTensorsWNA8Int,
    CompressedTensorsWNA8O8Int,
    CompressedTensorsWNA16,
)
from vllm.model_executor.layers.quantization.compressed_tensors.transform.linear import (  # noqa: E501
    CompressedTensorsLinearTransformMethod,
    get_linear_transform_schemes,
)
from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
    ProjectionResolver,
    is_activation_quantization_format,
)
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.layers.quantization.utils.config_utils import (
    get_fused_shard_names,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    create_fp8_quant_key,
    kMxfp8Dynamic,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.utils import (
    check_weight_dtype,
    is_plain_float,
    is_weights_pre_processed,
)
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper

logger = init_logger(__name__)

__all__ = ["CompressedTensorsLinearMethod"]


def _literal_in_regex_source(literal: str) -> str:
    """Match `literal` as it is written inside a regex pattern string.

    Metacharacters may appear raw or backslash-escaped, so both
    `.*mlp.fc1.*` and `^model\\.mlp\\.fc1\\Z` contain `.mlp.fc1.`.
    """
    parts: list[str] = []
    for char in literal:
        if char == ".":
            parts.append(r"(?:\\\.|\.)")
            continue
        escaped = re.escape(char)
        if escaped == char:
            parts.append(char)
            continue
        parts.append(f"(?:{escaped}|{re.escape(escaped)})")
    return "".join(parts)


def _render_literal(literal: str, escaped: bool) -> str:
    return re.escape(literal) if escaped else literal


def _replace_literal(pattern: str, literal: str, replacement: str | None) -> str | None:
    """Replace the first copy of `literal` in a regex pattern.

    A replacement of None drops the whole pattern, matching WeightsMapper
    dropping a weight whose name hits a rule mapped to None.
    """
    if literal == "":
        return pattern
    match = re.search(_literal_in_regex_source(literal), pattern)
    if match is None:
        return pattern
    if replacement is None:
        return None
    rendered = _render_literal(replacement, "\\" in match.group(0))
    return pattern[: match.start()] + rendered + pattern[match.end() :]


def _split_regex_anchors(pattern: str) -> tuple[str, str, str]:
    start = ""
    end = ""
    body = pattern
    if body.startswith("^"):
        start = "^"
        body = body[1:]
    for anchor in (r"\Z", r"\z", "$"):
        if body.endswith(anchor):
            end = anchor
            body = body[: -len(anchor)]
            break
    return start, body, end


def _apply_regex_prefix(
    pattern: str, prefix: str, replacement: str | None
) -> str | None:
    start, body, end = _split_regex_anchors(pattern)
    if prefix == "":
        # startswith("") is true for every concrete name. Only patterns that
        # begin with a literal correspond to those names. ".*" already matches
        # a prefix that was prepended.
        if (
            replacement is None
            or replacement == ""
            or not body
            or not (body[0].isalnum() or body[0] == "\\")
        ):
            return pattern
        rendered = _render_literal(replacement, "\\" in body)
        if body.startswith(rendered):
            return pattern
        return start + rendered + body + end

    match = re.match(_literal_in_regex_source(prefix), body)
    if match is None:
        return pattern
    if replacement is None:
        return None
    rendered = _render_literal(replacement, "\\" in match.group(0))
    return start + rendered + body[match.end() :] + end


def _apply_regex_suffix(
    pattern: str, suffix: str, replacement: str | None
) -> str | None:
    if suffix == "":
        return pattern
    start, body, end = _split_regex_anchors(pattern)
    match = re.search(_literal_in_regex_source(suffix) + r"\Z", body)
    if match is None:
        return pattern
    if replacement is None:
        return None
    rendered = _render_literal(replacement, "\\" in match.group(0))
    return start + body[: match.start()] + rendered + end


def _map_regex_target(pattern: str, mapper: "WeightsMapper") -> str | None:
    """Rename literals inside a compressed-tensors `re:` body.

    Uses the same prefix, substring, and suffix rules as
    `WeightsMapper._map_name`. Stacked maps stay unused: fused q/k/v and
    gate/up modules are matched through `packed_modules_mapping`, and MoE
    looks up `{module}.0.{proj}`. Mapper regexes are not applied to these
    patterns either.
    """
    for substr, repl in mapper.orig_to_new_substr.items():
        updated = _replace_literal(pattern, substr, repl)
        if updated is None:
            return None
        pattern = updated
    for prefix, repl in mapper.orig_to_new_prefix.items():
        updated = _apply_regex_prefix(pattern, prefix, repl)
        if updated is None:
            return None
        pattern = updated
    for suffix, repl in mapper.orig_to_new_suffix.items():
        updated = _apply_regex_suffix(pattern, suffix, repl)
        if updated is None:
            return None
        pattern = updated
    return pattern


SPARSITY_CONFIG_NAME: Literal["sparsity_config"] = "sparsity_config"
QUANTIZATION_SCHEME_MAP_TYPE = dict[str, dict[str, QuantizationArgs] | None]


class CompressedTensorsConfig(QuantizationConfig):
    def __init__(
        self,
        target_scheme_map: dict[str, Any],
        ignore: list[str],
        quant_format: str,
        kv_cache_scheme: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        transform_config: dict[str, Any] | None = None,
        total_num_heads: int | None = None,
        total_num_kv_heads: int | None = None,
        moe_sparsity_config: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.ignore = ignore
        self.quant_format = quant_format
        # Map from [target -> scheme]
        self.target_scheme_map = target_scheme_map
        self.checkpoint_projections: set[str] = set()
        self.kv_cache_scheme = kv_cache_scheme
        self.config = config
        self.total_num_heads = total_num_heads
        self.total_num_kv_heads = total_num_kv_heads
        # Preserve MoNE pruning metadata when a text sub-model's HF config
        # lacks the outer checkpoint's quantization_config.
        self.moe_sparsity_config = moe_sparsity_config

        if transform_config:
            self.transform_config = TransformConfig.model_validate(transform_config)
        else:
            self.transform_config = None

    def get_linear_method(self) -> "CompressedTensorsLinearMethod":
        return CompressedTensorsLinearMethod(self)

    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.float32, torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    def get_name(self) -> QuantizationMethods:
        return "compressed-tensors"

    def maybe_update_config(
        self, model_name: str, hf_config=None, revision: str | None = None
    ) -> None:
        # A fused module may already be fused in the checkpoint. Read only
        # the index or tensor headers, and only for path-dependent schemes.
        self.checkpoint_projections.clear()
        if not any(
            "." in rule or rule.startswith("re:")
            for rule in (*self.target_scheme_map, *self.ignore)
        ):
            return
        from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

        from vllm.transformers_utils.config import get_safetensors_params_metadata
        from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

        index = get_hf_file_to_dict(SAFE_WEIGHTS_INDEX_NAME, model_name, revision)
        names = (index or {}).get("weight_map") or get_safetensors_params_metadata(
            model_name, revision=revision
        )
        # Scales can be split even when the weights are stacked. Only the
        # source weights determine which projections share a buffer.
        for name in names:
            name = name.replace(".base_layer.", ".")
            module, _, field = name.rpartition(".")
            if field in ("weight", "weight_packed"):
                self.checkpoint_projections.add(module)
            elif module.rsplit(".", 1)[-1] == "experts":
                # Some models register the stacked matrix itself as a parameter.
                self.checkpoint_projections.add(name)

    def apply_vllm_mapper(self, hf_to_vllm_mapper: "WeightsMapper"):
        """Transform layer paths in config targets to match vLLM's naming.

        The WeightsMapper is designed for weight paths, but some backends
        (e.g. transformers) use broad prefix mappings like "" -> "model."
        which would incorrectly transform non-path targets.

        compressed-tensors targets can be:
        - Layer paths: "layers.0.self_attn.q_proj" -> transformed
        - Module class names: "Linear" -> preserved (no ".")
        - Regex patterns: "re:^layers\\.0\\.mlp\\.gate\\Z" -> literals are
          rewritten with the rename mapper's prefix, substring, and suffix
          rules. Stacked fusion (q_proj -> qkv_proj) is not applied.
        """

        def _map_target(target: str) -> str | None:
            if target.startswith("re:"):
                mapped = _map_regex_target(
                    target.removeprefix("re:"), hf_to_vllm_mapper
                )
                if mapped is None:
                    return None
                return "re:" + mapped
            if "." in target:
                return hf_to_vllm_mapper._map_name(target)
            return target

        def _apply_dict(d: dict) -> dict:
            return {k: v for t, v in d.items() if (k := _map_target(t)) is not None}

        def _apply_list(lst: list) -> list:
            return [t for x in lst if (t := _map_target(x)) is not None]

        self.target_scheme_map = _apply_dict(self.target_scheme_map)
        self.ignore = _apply_list(self.ignore)
        if self.checkpoint_projections:
            self.checkpoint_projections = set(
                hf_to_vllm_mapper.apply_list(list(self.checkpoint_projections))
            )
        if self.kv_cache_scheme is not None:
            self.kv_cache_scheme = _apply_dict(self.kv_cache_scheme)

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> "QuantizeMethodBase | None":
        if isinstance(layer, LinearBase):
            # collect schemes
            quant_scheme = self.get_scheme(layer=layer, layer_name=prefix)
            input_tfms, output_tfms = get_linear_transform_schemes(
                layer, prefix, self.transform_config, self.packed_modules_mapping
            )

            # choose quantization method
            quant_method: LinearMethodBase = UnquantizedLinearMethod()
            if quant_scheme is not None:
                layer.scheme = quant_scheme
                quant_method = CompressedTensorsLinearMethod(self)

            # choose transform method
            if any((input_tfms, output_tfms)):
                return CompressedTensorsLinearTransformMethod.from_schemes(
                    quant_method, quant_scheme, input_tfms, output_tfms
                )

            else:
                return quant_method

        if isinstance(layer, ParallelLMHead):
            try:
                quant_scheme = self.get_scheme(layer=layer, layer_name=prefix)
            except ValueError:
                quant_scheme = None
            if quant_scheme is not None:
                layer.scheme = quant_scheme
                return CompressedTensorsLinearMethod(self)

        # ParallelLMHead subclasses VocabParallelEmbedding but is handled above as
        # a linear; only true embedding lookups land here.
        if isinstance(layer, VocabParallelEmbedding):
            scheme_dict = self.get_scheme_dict(layer, layer_name=prefix)
            weight_quant = scheme_dict.get("weights") if scheme_dict else None
            if weight_quant is None:
                return None  # unquantized embedding
            if not (
                isinstance(weight_quant, QuantizationArgs)
                and self._is_wNa16_group_channel(weight_quant, None)
                and weight_quant.type == QuantizationType.INT
            ):
                raise ValueError(
                    "compressed-tensors embeddings only support weight-only INT "
                    f"group/channel (WNA16) quantization, got: {weight_quant}"
                )
            return CompressedTensorsEmbeddingWNA16Int(weight_quant)

        if isinstance(layer, (Attention, MLAAttention)):
            return CompressedTensorsKVCacheMethod(self)
        if isinstance(layer, RoutedExperts):
            return CompressedTensorsMoEMethod.get_moe_method(
                self, layer, layer_name=prefix
            )
        return None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "CompressedTensorsConfig":
        # We keep only config groups which are not doing Attention quantization
        # because Attention quantization on its own is not supported by vLLM.
        # It is coupled with KV-cache quantization, and if scales are present in the
        # checkpoint, they will be used properly.
        if "config_groups" in config:
            grps_without_attn_quant = {}
            for k, v in config["config_groups"].items():
                # e.g. LlamaAttention, Qwen3Attention, etc.
                if len(v["targets"]) == 1 and v["targets"][0].endswith("Attention"):
                    logger.warning(
                        "Skipping CompressedTensors config group for %s. Attention "
                        "quant is coupled with KV-cache quantization in vLLM.",
                        v["targets"][0],
                    )
                    continue
                grps_without_attn_quant[k] = v
            config["config_groups"] = grps_without_attn_quant

        ignore: list[str] = cast(list[str], config.get("ignore", []))
        quant_format = cast(str, config.get("format"))
        target_scheme_map = cls._quantization_scheme_map_from_config(config=config)

        # Check for deprecated sparsity config
        cls._parse_sparsity_config(config=config)

        return cls(
            target_scheme_map=target_scheme_map,
            ignore=ignore,
            quant_format=quant_format,
            config=config,
            transform_config=config.get("transform_config"),
            kv_cache_scheme=config.get("kv_cache_scheme"),
            total_num_heads=config.get("total_num_heads"),
            total_num_kv_heads=config.get("total_num_kv_heads"),
            moe_sparsity_config=config.get("moe_sparsity_config"),
        )

    @classmethod
    def _parse_sparsity_config(
        cls, config: dict[str, Any]
    ) -> tuple[dict[str, SparsityCompressionConfig], list[str]]:
        """Args:
            config: The `quantization_config` dictionary from config.json

        Returns:
            A tuple with two elements
            1. A dictionary mapping target layer names to their corresponding
                sparsity_config
            2. A list of layer names to ignore for sparsity

        """
        if not (sparsity_config := config.get(SPARSITY_CONFIG_NAME)):
            return dict(), []

        sparsity_config = SparsityCompressionConfig.model_validate(sparsity_config)
        sparse_scheme_map: dict[str, SparsityCompressionConfig] = {
            target: sparsity_config for target in sparsity_config.targets or list()
        }
        sparsity_ignore_list = sparsity_config.ignore or list()

        # Raise DeprecationError if non-empty sparse_scheme_map is detected
        if sparse_scheme_map:
            raise DeprecationWarning(
                "Sparsity support has been removed from compressed-tensors. "
                "Please use a model without sparsity configuration."
            )

        return sparse_scheme_map, sparsity_ignore_list

    @classmethod
    def _quantization_scheme_map_from_config(
        cls, config: dict[str, Any]
    ) -> QUANTIZATION_SCHEME_MAP_TYPE:
        """Args:
            config: The `quantization_config` dictionary from config.json

        Returns:
            A dictionary mapping target layer names to their corresponding
            quantization_args for weights and input activations

        """
        target_scheme_map: dict[str, Any] = dict()
        quant_format = cast(str, config.get("format"))

        # The quant_config has multiple config_groups, each containing
        # an input_activations key with details about how the activations are
        # quantized, a weights key indicating how the weights are quantized,
        # and a list of targets under the `targets` key, dictating which
        # layers are impacted by the quantization details. The quantization
        # details follow the structure defined by the QuantizationArgs
        # pydantic model, which is used to verify the structure of the
        # quant_config and also store the details for later use.

        config_groups = config.get("config_groups", dict())
        for _, quant_config in config_groups.items():
            targets = quant_config.get("targets")
            for target in targets:
                target_scheme_map[target] = {}
                weight_quant = QuantizationArgs.model_validate(
                    quant_config.get("weights")
                )
                target_scheme_map[target]["weights"] = weight_quant

                target_scheme_map[target]["input_activations"] = None
                target_scheme_map[target]["format"] = quant_config.get("format")
                format = target_scheme_map[target].get("format")
                # If no per-config format defined, use global format in config
                act_quant_format = (
                    is_activation_quantization_format(format)
                    if format is not None
                    else is_activation_quantization_format(quant_format)
                )
                # w4a8fp8 is in packed-quantized format
                # but needs input activation quantization
                input_activations = quant_config.get("input_activations")
                if act_quant_format or input_activations:
                    # The only case where we have activation quant supported
                    # but no input_activations provided in the config
                    # should be w8a16fp8 w8a16fp8 can also run for cases where
                    # there is an input_quant but it is ignored
                    if not input_activations:
                        assert (
                            target_scheme_map[target]["weights"].type
                            == QuantizationType.FLOAT
                        )
                    else:
                        target_scheme_map[target]["input_activations"] = (
                            QuantizationArgs.model_validate(
                                quant_config.get("input_activations")
                            )
                        )

                # Static output-activation quant is applied as a float fake-quant
                # on the layer output; capture it when present.
                target_scheme_map[target]["output_activations"] = None
                output_activations = quant_config.get("output_activations")
                if output_activations:
                    target_scheme_map[target]["output_activations"] = (
                        QuantizationArgs.model_validate(output_activations)
                    )
        return target_scheme_map

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @staticmethod
    def _check_scheme_supported(
        min_capability: int, error: bool = True, match_exact: bool = False
    ) -> bool:
        capability_tuple = current_platform.get_device_capability()

        if capability_tuple is not None:
            capability = capability_tuple.to_int()
            if match_exact:
                supported = capability == min_capability
                if error and not supported:
                    raise RuntimeError(
                        "Quantization scheme is not supported for the current GPU. "
                        f"Required capability: {min_capability}. "
                        f"Current capability: {capability}."
                    )
            else:
                supported = capability >= min_capability
                if error and not supported:
                    raise RuntimeError(
                        "Quantization scheme is not supported for the current GPU. "
                        f"Min capability: {min_capability}. "
                        f"Current capability: {capability}."
                    )
            return supported
        else:
            return not match_exact

    @staticmethod
    def _is_nvfp4_format(quant_args: QuantizationArgs):
        if quant_args is None:
            return False
        is_tensor_group_quant = (
            quant_args.strategy == QuantizationStrategy.TENSOR_GROUP.value
        )
        is_symmetric = quant_args.symmetric

        is_group_size_16 = quant_args.group_size == 16
        is_float_type = quant_args.type == QuantizationType.FLOAT
        is_4_bits = quant_args.num_bits == 4
        return (
            is_tensor_group_quant
            and is_float_type
            and is_4_bits
            and is_group_size_16
            and is_symmetric
        )

    @staticmethod
    def _is_mxfp4(quant_args: QuantizationArgs) -> bool:
        if quant_args is None:
            return False

        is_group_quant = quant_args.strategy == QuantizationStrategy.GROUP.value
        is_symmetric = quant_args.symmetric
        is_group_size_32 = quant_args.group_size == 32
        is_float_type = quant_args.type == QuantizationType.FLOAT
        is_4_bits = quant_args.num_bits == 4

        return (
            is_group_quant
            and is_float_type
            and is_4_bits
            and is_group_size_32
            and is_symmetric
        )

    @classmethod
    def _is_mxfp4_w4a8_fp8(
        cls, weight_quant: QuantizationArgs, input_quant: QuantizationArgs
    ) -> bool:
        if not cls._is_mxfp4(weight_quant) or input_quant is None:
            return False

        is_float_type = input_quant.type == QuantizationType.FLOAT
        is_8_bits = input_quant.num_bits == 8
        is_static_weight = not weight_quant.dynamic
        is_dynamic_input = bool(input_quant.dynamic)
        is_token_or_group = input_quant.strategy in (
            QuantizationStrategy.TOKEN,
            QuantizationStrategy.GROUP,
        )

        return (
            is_float_type
            and is_8_bits
            and is_static_weight
            and is_dynamic_input
            and is_token_or_group
            and input_quant.symmetric
        )

    @staticmethod
    def _fp8_dynamic_input_key(input_quant: QuantizationArgs) -> QuantKey:
        if input_quant.strategy == QuantizationStrategy.GROUP:
            group_shape = GroupShape(1, input_quant.group_size)
        else:
            group_shape = GroupShape.PER_TOKEN
        return create_fp8_quant_key(static=False, group_shape=group_shape)

    @staticmethod
    def _is_mxfp6(quant_args: QuantizationArgs) -> bool:
        return (
            quant_args is not None
            and quant_args.strategy == QuantizationStrategy.GROUP.value
            and quant_args.symmetric
            and quant_args.group_size == 32
            and quant_args.type == QuantizationType.FLOAT
            and quant_args.num_bits == 6
        )

    @staticmethod
    def _is_mxfp8(quant_args: QuantizationArgs) -> bool:
        if quant_args is None:
            return False

        is_group_quant = quant_args.strategy == QuantizationStrategy.GROUP.value
        is_symmetric = quant_args.symmetric
        is_group_size_32 = quant_args.group_size == 32
        is_float_type = quant_args.type == QuantizationType.FLOAT
        is_8_bits = quant_args.num_bits == 8
        is_mxfp8_scale_dtype = quant_args.scale_dtype == torch.uint8

        return (
            is_group_quant
            and is_float_type
            and is_8_bits
            and is_group_size_32
            and is_symmetric
            and is_mxfp8_scale_dtype
        )

    @staticmethod
    def _is_static_tensor_w8a8(
        weight_quant: QuantizationArgs, input_quant: QuantizationArgs
    ) -> bool:
        is_8_bits = weight_quant.num_bits == input_quant.num_bits == 8
        weight_strategy = (
            weight_quant.strategy == QuantizationStrategy.TENSOR.value
            or weight_quant.strategy == QuantizationStrategy.CHANNEL.value
        )
        is_tensor = (
            weight_strategy
            and input_quant.strategy == QuantizationStrategy.TENSOR.value
        )
        is_static = not weight_quant.dynamic and not input_quant.dynamic

        # Both symmetric and asymmetric input quantization supported.
        # Only symmetric weight quantization supported.
        return is_8_bits and is_tensor and weight_quant.symmetric and is_static

    @staticmethod
    def _is_dynamic_token_w8a8(
        weight_quant: QuantizationArgs, input_quant: QuantizationArgs
    ) -> bool:
        is_8_bits = weight_quant.num_bits == input_quant.num_bits == 8
        weight_strategy = (
            weight_quant.strategy == QuantizationStrategy.TENSOR.value
            or weight_quant.strategy == QuantizationStrategy.CHANNEL.value
        )
        is_token = (
            weight_strategy and input_quant.strategy == QuantizationStrategy.TOKEN.value
        )
        is_dynamic = not weight_quant.dynamic and input_quant.dynamic

        # Both symmetric and asymmetric input quantization supported.
        # Only symmetric weight quantization supported.
        return is_8_bits and is_token and weight_quant.symmetric and is_dynamic

    @staticmethod
    def _is_dynamic_token_w4a8_int(
        weight_quant: QuantizationArgs, input_quant: QuantizationArgs
    ) -> bool:
        if not weight_quant or not input_quant:
            return False
        if (
            weight_quant.type != QuantizationType.INT
            or input_quant.type != QuantizationType.INT
        ):
            return False
        is_weight_4_bits = weight_quant.num_bits == 4
        is_activation_8_bits = input_quant.num_bits == 8
        weight_strategy = (
            weight_quant.strategy == QuantizationStrategy.GROUP.value
            or weight_quant.strategy == QuantizationStrategy.CHANNEL.value
        )
        is_token = (
            weight_strategy and input_quant.strategy == QuantizationStrategy.TOKEN.value
        )
        is_dynamic = not weight_quant.dynamic and input_quant.dynamic

        # Both symmetric and asymmetric input quantization supported.
        # Only symmetric weight quantization supported.
        return (
            is_weight_4_bits
            and is_activation_8_bits
            and is_token
            and weight_quant.symmetric
            and is_dynamic
        )

    @staticmethod
    def _is_fp8_w8a8(
        weight_quant: QuantizationArgs, input_quant: QuantizationArgs
    ) -> bool:
        # Confirm weights and activations quantized.
        if weight_quant is None or input_quant is None:
            return False

        # Confirm weight scheme is supported.
        is_floating_point = (
            weight_quant.type == QuantizationType.FLOAT
            and input_quant.type == QuantizationType.FLOAT
        )
        is_symmetric_weight = weight_quant.symmetric
        is_static_weight = not weight_quant.dynamic
        is_tensor_or_channel_or_block_weight = weight_quant.strategy in [
            QuantizationStrategy.TENSOR,
            QuantizationStrategy.CHANNEL,
            QuantizationStrategy.BLOCK,
        ]
        if not (
            is_floating_point
            and is_symmetric_weight
            and is_static_weight
            and is_tensor_or_channel_or_block_weight
        ):
            return False

        # Dynamic quantization is always supported if weights supported.
        if input_quant.dynamic:
            return True

        # Confirm activation scheme is supported.
        is_symmetric_activation = input_quant.symmetric
        is_per_tensor_activation = input_quant.strategy == QuantizationStrategy.TENSOR
        return is_symmetric_activation and is_per_tensor_activation

    @staticmethod
    def _is_fp8_w4a8(
        weight_quant: QuantizationArgs, input_quant: QuantizationArgs
    ) -> bool:
        if not weight_quant or not input_quant:
            return False
        if (
            weight_quant.type != QuantizationType.INT
            or input_quant.type != QuantizationType.FLOAT
        ):
            return False
        is_weight_4_bits = weight_quant.num_bits == 4
        is_activation_8_bits = input_quant.num_bits == 8
        weight_strategy = weight_quant.strategy == QuantizationStrategy.GROUP.value
        is_token = (
            weight_strategy and input_quant.strategy == QuantizationStrategy.TOKEN.value
        )
        is_dynamic = not weight_quant.dynamic and input_quant.dynamic
        is_symmetric = weight_quant.symmetric and input_quant.symmetric
        # Only per-group symmetric weight (4bit)
        # + per-tok symmetric activation (8bit) quantization supported.
        return (
            is_weight_4_bits
            and is_activation_8_bits
            and is_token
            and is_symmetric
            and is_dynamic
        )

    @classmethod
    def _is_fp8_w4a8_sm90(
        cls, weight_quant: QuantizationArgs, input_quant: QuantizationArgs
    ) -> bool:
        return cls._check_scheme_supported(
            90, error=False, match_exact=True
        ) and cls._is_fp8_w4a8(weight_quant, input_quant)

    @classmethod
    def _is_fp8_w8a8_sm90(
        cls, weight_quant: QuantizationArgs, input_quant: QuantizationArgs
    ) -> bool:
        return cls._check_scheme_supported(
            90, error=False, match_exact=True
        ) and cls._is_fp8_w8a8(weight_quant, input_quant)

    @classmethod
    def _is_fp8_w8a8_sm100(
        cls, weight_quant: QuantizationArgs, input_quant: QuantizationArgs
    ) -> bool:
        return cls._check_scheme_supported(
            100, error=False, match_exact=True
        ) and cls._is_fp8_w8a8(weight_quant, input_quant)

    @staticmethod
    def _is_fp8_w8a16(
        weight_quant: QuantizationArgs, input_quant: QuantizationArgs
    ) -> bool:
        # Confirm weights quantized.
        if weight_quant is None:
            return False

        # Confirm we have floating points.
        if weight_quant.type != QuantizationType.FLOAT:
            return False

        # Confirm weight scheme is supported.
        is_symmetric_weight = weight_quant.symmetric
        is_static_weight = not weight_quant.dynamic
        is_tensor_or_channel_or_block_weight = weight_quant.strategy in [
            QuantizationStrategy.TENSOR,
            QuantizationStrategy.CHANNEL,
            QuantizationStrategy.BLOCK,
        ]
        return (
            is_symmetric_weight
            and is_static_weight
            and is_tensor_or_channel_or_block_weight
        )

    @staticmethod
    def _is_wNa16_group_channel(
        weight_quant: QuantizationArgs, input_quant: QuantizationArgs
    ) -> bool:
        input_quant_none = input_quant is None
        is_channel_group = (
            weight_quant.strategy == QuantizationStrategy.CHANNEL.value
            or weight_quant.strategy == QuantizationStrategy.GROUP.value
        )
        is_static = not weight_quant.dynamic

        return is_channel_group and input_quant_none and is_static

    @staticmethod
    def _is_wNa8o8_int(
        weight_quant: QuantizationArgs,
        input_quant: QuantizationArgs | None,
        output_quant: QuantizationArgs | None,
        format: str | None,
    ) -> bool:
        """Weight N-bit INT (pack-quantized for sub-byte, int-quantized for 8-bit)
        with static per-tensor INT8 input/output activation quant, applied as a float
        fake-quant around a weight-only matmul."""
        is_int_pack_format = format in (
            CompressionFormat.pack_quantized.value,
            CompressionFormat.int_quantized.value,
        )
        is_channel_group = weight_quant.strategy in (
            QuantizationStrategy.CHANNEL.value,
            QuantizationStrategy.GROUP.value,
        )
        is_static_int = (
            weight_quant.type == QuantizationType.INT and not weight_quant.dynamic
        )
        is_intN_weight = is_static_int and is_channel_group and is_int_pack_format
        is_static_int8_in = (
            input_quant is not None
            and input_quant.type == QuantizationType.INT
            and input_quant.strategy == QuantizationStrategy.TENSOR.value
            and input_quant.num_bits == 8
            and not input_quant.dynamic
        )
        is_static_int8_out = (
            output_quant is not None
            and output_quant.type == QuantizationType.INT
            and output_quant.strategy == QuantizationStrategy.TENSOR.value
            and output_quant.num_bits == 8
            and not output_quant.dynamic
        )
        return is_intN_weight and (is_static_int8_in and is_static_int8_out)

    @staticmethod
    def _is_wNaM_int(
        weight_quant: QuantizationArgs,
        input_quant: QuantizationArgs | None,
        format: str | None,
    ) -> bool:
        """Weight N-bit INT with symmetric dynamic INT activation quant
        via Humming kernel."""
        if input_quant is None:
            return False
        is_pack_format = format == CompressionFormat.pack_quantized.value
        is_channel_group = weight_quant.strategy in (
            QuantizationStrategy.CHANNEL.value,
            QuantizationStrategy.GROUP.value,
        )
        is_int_N_weight = (
            weight_quant.type == QuantizationType.INT and not weight_quant.dynamic
        )
        is_int_input = input_quant.type == QuantizationType.INT
        is_symmetric_input = input_quant.symmetric
        is_dynamic_input = input_quant.dynamic
        is_per_token_or_group_input = input_quant.strategy in (
            QuantizationStrategy.TOKEN.value,
            QuantizationStrategy.GROUP.value,
        )
        return (
            is_int_N_weight
            and is_channel_group
            and is_pack_format
            and is_int_input
            and is_symmetric_input
            and is_dynamic_input
            and is_per_token_or_group_input
        )

    def _get_scheme_from_parts(
        self,
        weight_quant: QuantizationArgs,
        input_quant: QuantizationArgs,
        output_quant: QuantizationArgs | None = None,
        format: str | None = None,
        layer_name: str | None = None,
    ) -> "CompressedTensorsScheme":
        # use the per-layer format if defined, otherwise, use global format
        format = format if format is not None else self.quant_format

        # Detect If Mixed Precision
        if self._is_nvfp4_format(weight_quant):
            if input_quant is None:
                return CompressedTensorsW4A4Fp4(use_a16=True)

            if not self._is_nvfp4_format(input_quant):
                raise ValueError(
                    "For NVFP4 weights, input quantization must also be NVFP4 "
                    "format, None for NVFP4A16"
                )
            return CompressedTensorsW4A4Fp4()

        if self._is_mxfp4_w4a8_fp8(weight_quant, input_quant):
            return CompressedTensorsW4A8Mxfp4(
                activation_quant_key=self._fp8_dynamic_input_key(input_quant)
            )

        if self._is_mxfp4(weight_quant):
            # Weight-only checkpoints keep 16-bit activations on ROCm GPUs
            # without native MX, where MXFP4 activations are only emulated.
            if (
                input_quant is None
                and current_platform.is_rocm()
                and not current_platform.supports_mx()
            ):
                return CompressedTensorsW4A4Mxfp4(activation_quant_key=None)
            return CompressedTensorsW4A4Mxfp4()

        if self._is_mxfp6(weight_quant):
            if input_quant is None:
                return CompressedTensorsW6A8Mxfp6(activation_quant_key=None)
            if self._is_mxfp8(input_quant) and input_quant.dynamic:
                return CompressedTensorsW6A8Mxfp6(activation_quant_key=kMxfp8Dynamic)
            raise ValueError(
                "MXFP6 weights require 16-bit or dynamic MXFP8 activations, "
                f"got {input_quant}"
            )

        if self._is_mxfp8(weight_quant):
            return CompressedTensorsW8A8Mxfp8()

        if self._is_fp8_w4a8_sm90(weight_quant, input_quant):
            return CompressedTensorsW4A8Fp8(
                num_bits=weight_quant.num_bits,
                strategy=weight_quant.strategy,
                symmetric=weight_quant.symmetric,
                group_size=weight_quant.group_size,
            )

        # Must come before the WNA16 check; standard 4/8-bit weight-only (no
        # output-activation scale) still falls through to WNA16.
        if self._is_wNa8o8_int(weight_quant, input_quant, output_quant, format):
            return CompressedTensorsWNA8O8Int(
                num_bits=weight_quant.num_bits,
                strategy=weight_quant.strategy,
                group_size=weight_quant.group_size,
                has_input_act=input_quant is not None,
                has_output_act=output_quant is not None,
                layer_name=layer_name,
                quant_format=format,
            )

        if (
            self._is_wNaM_int(weight_quant, input_quant, format)
            and input_quant.num_bits == 8
        ):
            return CompressedTensorsWNA8Int(
                num_bits=weight_quant.num_bits,
                strategy=weight_quant.strategy,
                group_size=weight_quant.group_size,
                symmetric=weight_quant.symmetric,
                input_quant=input_quant,
                layer_name=layer_name,
                quant_format=format,
            )
        if (
            self._is_wNaM_int(weight_quant, input_quant, format)
            and input_quant.num_bits == 4
        ):
            return CompressedTensorsWNA4Int(
                num_bits=weight_quant.num_bits,
                strategy=weight_quant.strategy,
                group_size=weight_quant.group_size,
                symmetric=weight_quant.symmetric,
                input_quant=input_quant,
                layer_name=layer_name,
                quant_format=format,
            )

        if self._is_wNa16_group_channel(weight_quant, input_quant) and (
            format == CompressionFormat.pack_quantized.value
        ):
            return CompressedTensorsWNA16(
                num_bits=weight_quant.num_bits,
                strategy=weight_quant.strategy,
                symmetric=weight_quant.symmetric,
                group_size=weight_quant.group_size,
                layer_name=layer_name,
            )

        act_quant_format = is_activation_quantization_format(format)
        if act_quant_format:
            if self._is_fp8_w8a8(weight_quant, input_quant):
                is_fp8_w8a8_supported = self._check_scheme_supported(
                    CompressedTensorsW8A8Fp8.get_min_capability(), error=False
                )
                if is_fp8_w8a8_supported:
                    return CompressedTensorsW8A8Fp8(
                        weight_quant=weight_quant,
                        is_static_input_scheme=(
                            input_quant and not input_quant.dynamic
                        ),
                    )
                else:
                    # note: input_quant will be present for converted models;
                    # will be ignored during inference post loading
                    return CompressedTensorsW8A16Fp8(
                        weight_quant=weight_quant,
                        is_static_input_scheme=not input_quant.dynamic,
                    )

            # note: input_quant can be None
            if self._is_fp8_w8a16(weight_quant, input_quant):
                is_static_input_scheme = input_quant and not input_quant.dynamic
                return CompressedTensorsW8A16Fp8(
                    weight_quant=weight_quant,
                    is_static_input_scheme=is_static_input_scheme,
                )

            if self._is_static_tensor_w8a8(weight_quant, input_quant):
                return CompressedTensorsW8A8Int8(
                    strategy=weight_quant.strategy,
                    is_static_input_scheme=True,
                    input_symmetric=input_quant.symmetric,
                )

            if self._is_dynamic_token_w8a8(weight_quant, input_quant):
                return CompressedTensorsW8A8Int8(
                    strategy=weight_quant.strategy,
                    is_static_input_scheme=False,
                    input_symmetric=input_quant.symmetric,
                )

            if self._is_dynamic_token_w4a8_int(weight_quant, input_quant):
                is_static_input_scheme = input_quant and not input_quant.dynamic
                return CompressedTensorsW4A8Int(
                    num_bits=weight_quant.num_bits,
                    strategy=weight_quant.strategy,
                    group_size=weight_quant.group_size,
                    is_static_input_scheme=is_static_input_scheme,
                    input_symmetric=input_quant.symmetric,
                )

        raise NotImplementedError(
            f"No compressed-tensors compatible scheme was found for {layer_name=}, "
            f"{weight_quant=}, {input_quant=}, {output_quant=}, {format=}"
        )

    def get_scheme(
        self, layer: torch.nn.Module, layer_name: str | None = None
    ) -> "CompressedTensorsScheme | None":
        """compressed-tensors supports non uniform in the following way:

        targets of config_groups: There can be N config_groups which each
            have a quantization scheme. Each config_group has a list of targets
            which can be a full layer_name, a regex for a layer_name, or
            an nn.Module name.

        Detect whether a layer_name is found in any target and
        use the quantization scheme corresponding to the matched target
        to select the CompressedTensorsScheme used for inference.
        """
        # Use the new get_quant_args method to extract QuantizationArgs
        scheme_dict = self.get_scheme_dict(layer, layer_name)

        weight_quant = None
        input_quant = None
        output_quant = None
        format = None
        if scheme_dict:
            weight_quant = scheme_dict.get("weights")
            input_quant = scheme_dict.get("input_activations")
            output_quant = scheme_dict.get("output_activations")
            format = scheme_dict.get("format")

        if weight_quant is None:
            # Falling back to UnquantizedLinearMethod
            return None

        else:
            # Find the quant_scheme
            scheme = self._get_scheme_from_parts(
                weight_quant=weight_quant,
                input_quant=input_quant,
                output_quant=output_quant,
                format=format,
                layer_name=layer_name,
            )

        # Raise error if device does not support the scheme
        # (e.g. fp8 needs ada lovelace)
        self._check_scheme_supported(scheme.get_min_capability())
        logger.debug("Using scheme: %s for %s", scheme.__class__.__name__, layer_name)
        return scheme

    def _fused_scheme_key(self, scheme: dict[str, Any] | None) -> tuple | None:
        """Compare what the fused layer loads, keeping the original config intact."""
        if scheme is None:
            return None
        fmt = scheme.get("format")
        if fmt is None:
            fmt = self.quant_format

        def runtime_args(name: str):
            args = scheme.get(name)
            if not isinstance(args, QuantizationArgs):
                return args

            # Observers and preordering only affect calibration. Symmetric
            # checkpoints omit zero points, regardless of their declared dtype.
            args = args.model_copy(
                update={"observer": None, "observer_kwargs": {}, "actorder": None}
            )
            if args.symmetric:
                args.zp_dtype = None
            if (
                args.strategy == QuantizationStrategy.CHANNEL
                and args.group_size is None
            ):
                args.group_size = -1

            # Numeric scales are cast to the layer's scale parameter dtype.
            # Encoded scales and implicit MX/NV encodings affect the layout.
            if args.scale_dtype is not None and is_plain_float(args.scale_dtype):
                args.scale_dtype = None
            elif name == "weights" and args.scale_dtype is None:
                if self._is_nvfp4_format(args):
                    args.scale_dtype = torch.float8_e4m3fn
                elif self._is_mxfp4(args) or self._is_mxfp6(args):
                    args.scale_dtype = torch.uint8
            return args

        return (
            fmt,
            runtime_args("weights"),
            runtime_args("input_activations"),
            runtime_args("output_activations"),
        )

    def _scheme_for_target(
        self, target: str
    ) -> dict[str, QuantizationArgs | str | None]:
        scheme = self.target_scheme_map[target]
        if scheme.get("format") is None:
            return {**scheme, "format": self.quant_format}
        return scheme

    def _projection_resolver(self, layer: torch.nn.Module) -> ProjectionResolver:
        return ProjectionResolver(
            layer,
            self.target_scheme_map,
            self.ignore,
            lambda rule: self._fused_scheme_key(self.target_scheme_map[rule]),
            self.checkpoint_projections,
        )

    def get_scheme_dict(
        self, layer: torch.nn.Module, layer_name: str | None = None
    ) -> dict[str, QuantizationArgs | str | None] | None:
        """Extract the QuantizationArgs for a given layer.

        Returns:
            dict with {
                "weights": QuantizationArgs,
                "input_activations": QuantizationArgs | None,
                "format": str | None
            } | None

        """
        name = layer_name or ""
        resolver = self._projection_resolver(layer)
        shards = get_fused_shard_names(name, self.packed_modules_mapping)
        target = resolver.linear(name, shards)
        return self._scheme_for_target(target) if target is not None else None

    def has_blocked_weights(self) -> bool:
        for scheme in self.target_scheme_map.values():
            weight_quant = scheme.get("weights")
            if (
                weight_quant is not None
                and weight_quant.strategy == QuantizationStrategy.BLOCK
            ):
                return True
        return False


class CompressedTensorsLinearMethod(LinearMethodBase):
    def __init__(self, quantization_config: CompressedTensorsConfig):
        self.quantization_config = quantization_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.scheme.process_weights_after_loading(layer)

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
        """Use the CompressedTensorsScheme associated with each layer to create
        the necessary parameters for the layer. See LinearMethodBase for param
        details
        """
        weight_loader = extra_weight_attrs.get("weight_loader")
        if weight_loader is not None and len(output_partition_sizes) > 1:
            # Reload metadata unbinds methods to release their layer. Wrap
            # the underlying function so __wrapped__ cannot retain the layer.
            is_bound = (
                isinstance(weight_loader, MethodType)
                and weight_loader.__self__ is layer
            )
            loader = weight_loader.__func__ if is_bound else weight_loader
            config = self.quantization_config
            shards = get_fused_shard_names(layer.prefix, config.packed_modules_mapping)
            incompatible: set[str] = set()
            if shards and len(config.target_scheme_map) > 1:
                resolver = config._projection_resolver(layer)
                selected = resolver.linear(layer.prefix, shards)
                incompatible = {
                    name
                    for name in (layer.prefix, *shards)
                    if resolver.conflicts(resolver.resolve(name), selected)
                }

            def checked_weight_loader(owner, param, loaded_weight, *args, **kwargs):
                # Only the matrix identifies the checkpoint layout. Scales and
                # zero points can be stored separately or shared across shards.
                is_weight = param is getattr(owner, "weight", None) or param is getattr(
                    owner, "weight_packed", None
                )
                if is_weight and incompatible:
                    shard = args[0] if args else kwargs.get("loaded_shard_id")
                    names = shards if shard is not None else [owner.prefix]
                    for name in names:
                        if name in incompatible:
                            raise ValueError(
                                f"Incompatible quantization scheme for {name} "
                                f"in {owner.prefix}"
                            )
                if is_weight and loaded_weight.dtype != param.dtype:
                    check_weight_dtype(owner.prefix, loaded_weight.dtype, param.dtype)
                if is_bound:
                    return loader(owner, param, loaded_weight, *args, **kwargs)
                return loader(param, loaded_weight, *args, **kwargs)

            if is_bound:
                weight_loader = MethodType(wraps(loader)(checked_weight_loader), layer)
            else:
                weight_loader = wraps(loader)(
                    partial(checked_weight_loader, proxy(layer))
                )

        layer.scheme.create_weights(
            layer=layer,
            input_size=input_size,
            input_size_per_partition=input_size_per_partition,
            output_partition_sizes=output_partition_sizes,
            output_size=output_size,
            params_dtype=params_dtype,
            weight_loader=weight_loader,
        )
        self.supports_pre_processed_weights = (
            layer.scheme.supports_pre_processed_weights
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ):
        """Use the output of create_weights and the CompressedTensorsScheme
        associated with the layer to apply the forward pass with the
        layer input.  See LinearMethodBase for param details

        """
        scheme = layer.scheme
        if scheme is None:
            raise ValueError("A scheme must be defined for each layer")
        return scheme.apply_weights(layer, x, bias=bias)


class CompressedTensorsKVCacheMethod(BaseKVCacheMethod):
    """Supports loading kv-cache scaling factors from compressed-tensors
    checkpoints.
    """

    def __init__(self, quant_config: CompressedTensorsConfig):
        self.validate_kv_cache_scheme(quant_config.kv_cache_scheme)
        super().__init__(quant_config)

    @staticmethod
    def validate_kv_cache_scheme(kv_cache_scheme: dict[str, Any] | None):
        """Validator for the kv cache scheme. Useful for controlling the
        kv cache quantization schemes, that are being supported in vLLM

        Args:
            kv_cache_scheme: the compressed-tensors kv cache scheme

        """
        if kv_cache_scheme is None:
            return

        type_ = kv_cache_scheme.get("type")
        num_bits = kv_cache_scheme.get("num_bits")

        if type_ != "float" or num_bits != 8:
            raise NotImplementedError(
                "Currently supported kv cache quantization is "
                "num_bits=8, type=float, however "
                f"received num_bits={num_bits}, type={type_}"
            )

        strategy = QuantizationStrategy(kv_cache_scheme.get("strategy"))
        supported_strategies = (
            QuantizationStrategy.TENSOR,
            QuantizationStrategy.ATTN_HEAD,
        )
        if strategy not in supported_strategies:
            raise NotImplementedError(
                "Invalid strategy for compressed-tensors KV cache. "
                f"Expected strategies: {supported_strategies}, found strategy:"
                f" {strategy}"
            )

        is_symmetric = kv_cache_scheme.get("symmetric")
        if not is_symmetric:
            raise NotImplementedError(
                "Only support symmetric scaling factor "
                "for compressed-tensors KV cache. "
                f"However found symmetric: {is_symmetric}"
            )

    def create_weights(self, layer: torch.nn.Module):
        """Initialize placeholder scales and zero points to enable loading of
        quantized params from compressed-tensors checkpoints.
        """
        strategy = None  # for backward compatibility
        if (
            hasattr(self.quant_config, "kv_cache_scheme")
            and self.quant_config.kv_cache_scheme is not None
        ):
            strategy = QuantizationStrategy(
                self.quant_config.kv_cache_scheme["strategy"]
            )

        n_scales = int(layer.num_kv_heads) if strategy == "attn_head" else 1

        layer.k_scale = torch.nn.Parameter(
            torch.ones(n_scales, requires_grad=False, dtype=torch.float32)
        )
        layer.v_scale = torch.nn.Parameter(
            torch.ones(n_scales, requires_grad=False, dtype=torch.float32)
        )
        # -1.0 marks a q_scale the checkpoint does not provide.
        layer.q_scale = torch.nn.Parameter(
            torch.full((n_scales,), -1.0, requires_grad=False, dtype=torch.float32)
        )

        # Zero points are not used in vLLM as currently only symmetric quantization is
        # supported. We need to create them here to enable loading of llm-compressor
        # checkpoints which contain them irrespective of the symmetric/asymmetric
        # scheme used during quantization.
        layer.k_zero_point = torch.nn.Parameter(
            torch.zeros(n_scales, requires_grad=False)
        )
        layer.v_zero_point = torch.nn.Parameter(
            torch.zeros(n_scales, requires_grad=False)
        )
        layer.q_zero_point = torch.nn.Parameter(
            torch.zeros(n_scales, requires_grad=False)
        )

        # TP-aware loading for attn_head strategy follows attention head partitioning:
        # - q_scale is partitioned over query heads.
        # - k/v_scale is partitioned over kv heads when total_kv_heads >= tp_size,
        #   and replicated when total_kv_heads < tp_size.
        if strategy == QuantizationStrategy.ATTN_HEAD:

            def _tp_aware_loader(
                param: torch.Tensor,
                loaded_weight: torch.Tensor,
                kind: Literal["q", "k", "v"],
                param_type: Literal["scale", "zero_point"],
            ):
                # Zero-points are not used as vLLM only supports symmetric quantization
                if param_type == "zero_point":
                    return

                # LLM-Compressor stores scales as 3D tensors of shape [num_heads, 1, 1]
                loaded_weight = loaded_weight.flatten()

                # FlashAttn expects [num_kv_heads] instead of [num_heads] for q_scale.
                # We reduce by taking the max scale in each attention head group.
                if kind == "q":
                    reduction_factor = (
                        self.quant_config.total_num_heads  # type: ignore[attr-defined]
                        // self.quant_config.total_num_kv_heads  # type: ignore[attr-defined]
                    )
                    loaded_weight = torch.amax(
                        loaded_weight.view(-1, reduction_factor), dim=1
                    )

                tp_rank = get_tensor_model_parallel_rank()
                tp_size = get_tensor_model_parallel_world_size()

                if layer.num_kv_heads * tp_size == self.quant_config.total_num_kv_heads:  # type: ignore[attr-defined]
                    # heads evenly distributed
                    loaded_weight = loaded_weight[
                        tp_rank * layer.num_kv_heads : (tp_rank + 1)
                        * layer.num_kv_heads
                    ]
                else:
                    # heads replicated to match TP size
                    assert layer.num_kv_heads == 1
                    replicas = tp_size // self.quant_config.total_num_kv_heads  # type: ignore[attr-defined]
                    shard_rank = tp_rank // replicas
                    loaded_weight = loaded_weight[shard_rank : shard_rank + 1]

                param.data.copy_(loaded_weight.to(dtype=param.dtype))

            layer.q_scale.weight_loader = partial(
                _tp_aware_loader, kind="q", param_type="scale"
            )
            layer.k_scale.weight_loader = partial(
                _tp_aware_loader, kind="k", param_type="scale"
            )
            layer.v_scale.weight_loader = partial(
                _tp_aware_loader, kind="v", param_type="scale"
            )

            layer.q_zero_point.weight_loader = partial(
                _tp_aware_loader, kind="q", param_type="zero_point"
            )
            layer.k_zero_point.weight_loader = partial(
                _tp_aware_loader, kind="k", param_type="zero_point"
            )
            layer.v_zero_point.weight_loader = partial(
                _tp_aware_loader, kind="v", param_type="zero_point"
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Override the default vLLM placeholder scales with the llm-compressor loaded
        scales. Zero points are not used as only symmetric quantization is supported.
        """
        if is_weights_pre_processed():
            super().process_weights_after_loading(layer)
            return

        # k/v scales default to 1.0, so only a configured scheme means they were loaded.
        fnuz_factor = (
            2.0
            if current_platform.is_fp8_fnuz()
            and is_quantized_kv_cache(layer.kv_cache_dtype)
            and getattr(self.quant_config, "kv_cache_scheme", None) is not None
            else 1.0
        )
        q_loaded = bool((layer.q_scale > 0).all())

        # Buffers, not Parameters: updates don't rewrite them, so level-2 sleep
        # must keep them. ATTN_HEAD changes shape.
        def _set_scale(name: str, value: torch.Tensor) -> None:
            buf = getattr(layer, name, None)
            if isinstance(buf, torch.Tensor) and buf.shape == value.shape:
                buf.copy_(value)
            else:
                layer.register_buffer(name, value)

        _set_scale("_k_scale", layer.k_scale.detach() * fnuz_factor)
        _set_scale("_v_scale", layer.v_scale.detach() * fnuz_factor)
        _set_scale(
            "_q_scale",
            layer.q_scale.detach() * fnuz_factor
            if q_loaded
            else torch.ones_like(layer.q_scale),
        )

        # Set the _float variants that the attention backend uses.
        def _to_scalar(tensor: torch.Tensor) -> float:
            # For n_scales > 1 (e.g., ATTN_HEAD strategy), take max
            if tensor.numel() > 1:
                return tensor.max().item()
            return tensor.item()

        layer._k_scale_float = _to_scalar(layer._k_scale)
        layer._v_scale_float = _to_scalar(layer._v_scale)
        layer._q_scale_float = _to_scalar(layer._q_scale)

        # Sync host (cpu) scale copies read by AITER fused kernels.
        layer._k_scale_cpu.fill_(layer._k_scale_float)
        layer._v_scale_cpu.fill_(layer._v_scale_float)
