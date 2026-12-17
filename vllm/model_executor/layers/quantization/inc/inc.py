# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from fractions import Fraction
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import (
    QuantizationConfig,
    QuantizationMethods,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

from .config_parser import INCConfigParser

if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper

logger = init_logger(__name__)


class INCConfig(QuantizationConfig):
    """Config class for Intel Neural Compressor (INC).
    Repo: https://github.com/intel/neural-compressor
    """

    SUPPORTED_BITS = {2, 3, 4, 5, 6, 7, 8}
    DEFAULT_INT_PACKING_FORMAT = "auto_round:auto_gptq"
    SUPPORTED_DTYPES = {"int", "mx_fp", "fp"}
    SUPPORTED_FORMATS = {
        "auto_round:auto_gptq",
        "auto_round:auto_awq",
        "auto_round:fp8",
        "auto_round:llm_compressor",
    }
    SUPPORTED_BACKENDS = {
        "auto",
        "gptq",
        "gptq:marlin",
        "awq",
        "awq:marlin",
        "marlin",
    }

    FP8_BLOCK_BITS = 8
    FP8_BLOCK_DATA_TYPE = "fp"
    FP8_BLOCK_PACKING_FORMAT = "auto_round:fp8"
    FP8_BLOCK_FMT = "e4m3"
    FP8_BLOCK_ACTIVATION_SCHEME = "dynamic"

    MXFP8_BITS = 8
    MXFP8_GROUP_SIZE = 32
    MXFP8_DATA_TYPE = "mx_fp"
    MXFP8_PACKING_FORMAT = "auto_round:llm_compressor"

    @staticmethod
    def _normalize_data_type(data_type: str) -> str:
        # Keep a small alias for branches that already experimented with "fp8".
        return "fp" if data_type == "fp8" else data_type

    def __init__(
        self,
        weight_bits: int,
        group_size: int | tuple[int, int],
        sym: bool = True,
        packing_format: str = DEFAULT_INT_PACKING_FORMAT,
        block_name_to_quantize: str | list[str] | None = None,
        extra_config: dict[str, Any] | None = None,
        data_type: str = "int",
        backend: str = "auto",
        act_bits: int | None = None,
    ) -> None:
        super().__init__()

        data_type = self._normalize_data_type(data_type)
        group_size = INCConfigParser._normalize_group_size(group_size)

        if weight_bits not in self.SUPPORTED_BITS:
            raise ValueError(
                f"Unsupported weight_bits: {weight_bits}, "
                f"currently only support {self.SUPPORTED_BITS}."
            )
        # auto-round mxfp data_type is e.g. "mx_fp4" / "mx_fp4e2m1"; match the
        # "mx_fp" family by substring like auto_round.compressors.is_mx_fp.
        is_mxfp = "mx_fp" in data_type
        if data_type not in self.SUPPORTED_DTYPES and not is_mxfp:
            raise ValueError(
                f"Unsupported data_type: {data_type}, "
                f"currently only support {self.SUPPORTED_DTYPES}."
            )
        if packing_format not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported packing_format: {packing_format}, "
                f"currently only support {self.SUPPORTED_FORMATS}."
            )
        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported backend: {backend}, "
                f"currently only support {self.SUPPORTED_BACKENDS}."
            )

        self.weight_bits = weight_bits
        self.group_size = group_size
        self.sym = sym
        self.packing_format = packing_format
        self.block_name_to_quantize = (
            block_name_to_quantize.split(",")
            if isinstance(block_name_to_quantize, str)
            else block_name_to_quantize
        )
        self.extra_config = extra_config
        self.data_type = data_type
        self.backend = backend
        # AutoRound omits activation metadata for weight-only exports.
        self.act_bits = 16 if act_bits is None else act_bits
        self.pack_factor = Fraction(32, weight_bits)
        self.config_parser = INCConfigParser(self)
        # Modules the checkpoint stores only as a floating-point `weight`;
        # filled by maybe_update_config().
        self.checkpoint_unquantized_modules: set[str] = set()

        self._validate_supported_quantization()

    def __repr__(self) -> str:
        return (
            f"INCConfig(weight_bits={self.weight_bits}, "
            f"group_size={self.group_size}, sym={self.sym})"
        )

    @property
    def is_mxfp(self) -> bool:
        # auto-round mxfp data_type is the "mx_fp" family (e.g. "mx_fp",
        # "mx_fp4e2m1"); match by substring like auto_round.compressors.is_mx_fp.
        return "mx_fp" in self.data_type

    @property
    def is_mxfp8(self) -> bool:
        # MXFP4 and MXFP8 share data_type "mx_fp" and differ only by bit width.
        return self.is_mxfp and self.weight_bits == self.MXFP8_BITS

    @classmethod
    def _check_expected(
        cls,
        values: dict[str, Any],
        expected_fields: dict[str, Any],
        quantization_name: str,
    ) -> None:
        for field_name, expected_value in expected_fields.items():
            actual_value = cls.get_from_keys_or(values, [field_name], expected_value)
            assert actual_value == expected_value, (
                f"{quantization_name} only supports "
                f"{field_name}={expected_value!r}, "
                f"but found {field_name}={actual_value!r}."
            )

    def _validate_int_quantization(self) -> None:
        int_packing_formats = {
            self.DEFAULT_INT_PACKING_FORMAT,
            "auto_round:auto_awq",
        }
        assert isinstance(self.group_size, int), (
            "INC int quantization requires scalar group_size, "
            f"but found group_size={self.group_size!r}."
        )
        assert self.packing_format in int_packing_formats, (
            "INC int quantization only supports "
            f"packing_format in {sorted(int_packing_formats)!r}, "
            f"but found packing_format={self.packing_format!r}."
        )

    def _validate_fp8_block_quantization(self) -> None:
        assert self.weight_bits == self.FP8_BLOCK_BITS, (
            "INC block-wise FP8 only supports bits=8, "
            f"but found bits={self.weight_bits}."
        )
        assert isinstance(self.group_size, tuple), (
            "INC block-wise FP8 requires a 2-D group_size, "
            f"but found group_size={self.group_size!r}."
        )
        assert self.sym, "INC block-wise FP8 only supports symmetric weights."
        assert self.packing_format == self.FP8_BLOCK_PACKING_FORMAT, (
            "INC block-wise FP8 only supports "
            f"packing_format={self.FP8_BLOCK_PACKING_FORMAT!r}, "
            f"but found {self.packing_format!r}."
        )
        assert self.backend == "auto", (
            "INC block-wise FP8 only supports backend='auto', "
            f"but found backend={self.backend!r}."
        )

    def _validate_mxfp_quantization(self) -> None:
        assert self.weight_bits in {4, self.MXFP8_BITS}, (
            "INC MXFP only supports bits=4 or bits=8, "
            f"but found bits={self.weight_bits}."
        )
        assert self.group_size == self.MXFP8_GROUP_SIZE, (
            "INC MXFP only supports group_size=32, "
            f"but found group_size={self.group_size}."
        )
        assert self.sym, "INC MXFP only supports symmetric weights."
        assert self.packing_format == self.MXFP8_PACKING_FORMAT, (
            "INC MXFP only supports "
            f"packing_format={self.MXFP8_PACKING_FORMAT!r}, "
            f"but found {self.packing_format!r}."
        )
        assert self.backend == "auto", (
            "INC MXFP only supports backend='auto', "
            f"but found backend={self.backend!r}."
        )

    def _validate_supported_quantization(self) -> None:
        if self.data_type == "int":
            self._validate_int_quantization()
        elif self.data_type == self.FP8_BLOCK_DATA_TYPE:
            self._validate_fp8_block_quantization()
        elif self.data_type == self.MXFP8_DATA_TYPE:
            self._validate_mxfp_quantization()

    def _validate_raw_config(self, config: dict[str, Any]) -> None:
        if self.data_type == self.FP8_BLOCK_DATA_TYPE:
            assert isinstance(self.group_size, tuple), (
                "INC block-wise FP8 group_size must be a tuple."
            )

            expected_fields = {
                "act_bits": self.FP8_BLOCK_BITS,
                "act_group_size": self.group_size[0],
                "act_data_type": self.FP8_BLOCK_DATA_TYPE,
                "act_sym": True,
                "act_dynamic": True,
                "activation_scheme": self.FP8_BLOCK_ACTIVATION_SCHEME,
                "fmt": self.FP8_BLOCK_FMT,
            }
            self._check_expected(
                config,
                expected_fields,
                "INC block-wise FP8",
            )
        elif self.is_mxfp8:
            expected_fields = {
                "act_bits": self.MXFP8_BITS,
                "act_data_type": self.MXFP8_DATA_TYPE,
                "act_group_size": self.MXFP8_GROUP_SIZE,
                "act_sym": True,
                "act_dynamic": True,
            }
            self._check_expected(
                config,
                expected_fields,
                "INC MXFP8",
            )

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "inc"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["quantization_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "INCConfig":
        data_type = cls._normalize_data_type(
            cls.get_from_keys_or(config, ["data_type"], "int")
        )
        weight_bits = cls.get_from_keys(config, ["bits"])
        group_size = INCConfigParser._normalize_group_size(
            cls.get_from_keys(config, ["group_size"])
        )
        packing_format = cls.get_from_keys_or(config, ["packing_format"], None)

        if packing_format is None:
            if (
                data_type == cls.FP8_BLOCK_DATA_TYPE
                and weight_bits == cls.FP8_BLOCK_BITS
                and isinstance(group_size, tuple)
            ):
                packing_format = cls.FP8_BLOCK_PACKING_FORMAT
            elif "mx_fp" in data_type:
                packing_format = cls.MXFP8_PACKING_FORMAT
            else:
                packing_format = cls.DEFAULT_INT_PACKING_FORMAT

        quant_config = cls(
            weight_bits=weight_bits,
            group_size=group_size,
            sym=cls.get_from_keys_or(config, ["sym"], True),
            packing_format=packing_format,
            block_name_to_quantize=cls.get_from_keys_or(
                config, ["block_name_to_quantize", "to_quant_block_names"], None
            ),
            extra_config=cls.get_from_keys_or(config, ["extra_config"], None),
            data_type=data_type,
            backend=cls.get_from_keys_or(config, ["backend", "vllm_backend"], "auto"),
            act_bits=config.get("act_bits"),
        )
        quant_config._validate_raw_config(config)
        return quant_config

    def get_layer_config(self, layer, layer_name: str):
        return self.config_parser.get_layer_config(layer, layer_name)

    def apply_vllm_mapper(self, hf_to_vllm_mapper: "WeightsMapper"):
        if self.block_name_to_quantize is not None:
            self.block_name_to_quantize = hf_to_vllm_mapper.apply_list(
                self.block_name_to_quantize
            )
        if self.extra_config is not None:
            self.extra_config = hf_to_vllm_mapper.apply_dict(self.extra_config)
        if self.checkpoint_unquantized_modules:
            self.checkpoint_unquantized_modules = set(
                hf_to_vllm_mapper.apply_list(
                    sorted(self.checkpoint_unquantized_modules)
                )
            )

    def maybe_update_config(
        self,
        model_name: str,
        hf_config: Any = None,
        revision: str | None = None,
    ):
        """Record linear modules that the checkpoint keeps in 16 bit.

        AutoRound can leave a module inside a quantized block unquantized
        without listing it in `extra_config` (for example the routed MoE gate
        of Intel/Qwen3.5-35B-A3B-int4-AutoRound), while other exports quantize
        the same module (Intel/Qwen3-Coder-Next-int4-AutoRound). Only the
        safetensors headers say which one applies.
        """
        from vllm.transformers_utils.config import get_safetensors_params_metadata

        try:
            metadata = get_safetensors_params_metadata(model_name, revision=revision)
        except Exception as e:  # metadata is an optimization hint only
            logger.debug("INC: could not read safetensors metadata: %s", e)
            return
        float_dtypes = ("F16", "BF16", "F32")
        float_weight_modules: set[str] = set()
        packed_modules: set[str] = set()
        for param_name, info in metadata.items():
            module, _, param = param_name.rpartition(".")
            if param == "qweight":
                packed_modules.add(module)
            elif param == "weight" and info.get("dtype") in float_dtypes:
                float_weight_modules.add(module)
        self.checkpoint_unquantized_modules = float_weight_modules - packed_modules

    def _is_checkpoint_unquantized(self, prefix: str) -> bool:
        modules = self.checkpoint_unquantized_modules
        proj_name = prefix.rpartition(".")[2]
        # Any shard decides, as fused layers may not store every shard (Gemma 4's
        # `attention_k_eq_v` layers have no `v_proj`).
        names = [prefix] + [
            prefix.replace(proj_name, shard)
            for shard in self.packed_modules_mapping.get(proj_name, [])
        ]
        return any(name in modules or f"model.{name}" in modules for name in names)

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from .schemes.factory import resolve_scheme

        if prefix and self.extra_config:
            for layer_name in self.extra_config:
                if (
                    layer_name == prefix or layer_name == f"model.{prefix}"
                ) and self.extra_config[layer_name].get("bits", 16) >= 16:
                    if isinstance(layer, (LinearBase, ParallelLMHead)):
                        return UnquantizedLinearMethod()
                    if isinstance(layer, RoutedExperts):
                        return UnquantizedFusedMoEMethod(layer.moe_config)
                    return None

        if (
            prefix
            and isinstance(layer, LinearBase)
            and self._is_checkpoint_unquantized(prefix)
        ):
            return UnquantizedLinearMethod()

        layer_config = self.config_parser.resolve(layer, prefix)
        if not layer_config.quantized:
            if isinstance(layer, (LinearBase, ParallelLMHead)):
                return UnquantizedLinearMethod()
            if isinstance(layer, RoutedExperts):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            return None

        logger.debug(
            "[%s] Type: %s, Bits: %s, Group Size: %s, Sym: %s",
            prefix,
            layer.__class__.__name__,
            layer_config.bits,
            layer_config.group_size,
            layer_config.sym,
        )

        scheme = resolve_scheme(layer_config)
        if isinstance(layer, (LinearBase, ParallelLMHead)):
            return scheme.get_linear_method(self, layer, prefix, layer_config)
        if isinstance(layer, RoutedExperts):
            return scheme.get_moe_method(self, layer, prefix, layer_config)
        return None

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg, user_quant, hf_config=None
    ) -> "QuantizationMethods | None":
        """Override the `auto-round` method to `inc`."""
        is_auto_round_format = hf_quant_cfg.get("quant_method", None) == "auto-round"
        if is_auto_round_format:
            return cls.get_name()
        return None
