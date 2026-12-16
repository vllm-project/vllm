# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-resident Qwen4Exp n-gram embeddings."""

from collections.abc import Iterable

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.utils.math_utils import round_up

from ..common.ngram_embedding import (
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLEFp8EmbeddingMethod,
    Qwen4ExpPLENvFp4EmbeddingMethod,
    Qwen4ExpPLEUnquantizedEmbeddingMethod,
)
from ..common.ple import PLEVocabParallelEmbedding
from .ops.ple import ple_ngram_ids

logger = init_logger(__name__)

# MXFP8 stores E4M3 values with one E8M0 (power-of-two) scale per 32 values.
_MXFP8_BLOCK_SIZE = 32


class Qwen4ExpPLEMxfp8EmbeddingMethod(Qwen4ExpPLEEmbeddingMethod):
    """MXFP8 PLE embedding: rows stay quantized and a lookup decodes only the
    selected rows to the activation dtype."""

    def create_weights(
        self,
        layer: "Qwen4ExpPLEEmbedding",
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size, params_dtype
        if input_size_per_partition % _MXFP8_BLOCK_SIZE:
            raise ValueError(
                "MXFP8 PLE embedding dimension must be divisible by "
                f"{_MXFP8_BLOCK_SIZE}, got {input_size_per_partition}"
            )
        num_rows = sum(output_partition_sizes)
        for name, width, dtype in (
            ("weight", input_size_per_partition, torch.float8_e4m3fn),
            (
                "weight_scale",
                input_size_per_partition // _MXFP8_BLOCK_SIZE,
                torch.uint8,
            ),
        ):
            data = layer.allocate_embedding_weight(num_rows, width, dtype)
            parameter = ModelWeightParameter(
                data=data,
                input_dim=1,
                output_dim=0,
                weight_loader=extra_weight_attrs.get("weight_loader"),
            )
            layer.register_embedding_weight(name, parameter, data)

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        rows = layer.weight[input_].float().unflatten(-1, (-1, _MXFP8_BLOCK_SIZE))
        rows = rows * torch.exp2(layer.weight_scale[input_].float() - 127).unsqueeze(-1)
        return rows.flatten(-2).to(layer.params_dtype)

    def dequantize(
        self,
        layer: nn.Module,
        embeddings: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        del layer
        return embeddings.to(output_dtype)


def _embedding_method(
    quant_config: QuantizationConfig | None,
    prefix: str,
    embedding_dtype: str | None,
) -> Qwen4ExpPLEEmbeddingMethod:
    """The shared PLE format selection, plus CPU-only MXFP8 tables."""
    if isinstance(quant_config, CompressedTensorsConfig):
        scheme = quant_config.get_scheme_dict(None, layer_name=prefix) or {}
        if CompressedTensorsConfig._is_mxfp8(scheme.get("weights")):
            return Qwen4ExpPLEMxfp8EmbeddingMethod()
    return Qwen4ExpPLEEmbeddingMethod.from_quant_config(
        quant_config, prefix, embedding_dtype
    )


class Qwen4ExpPLEEmbedding(PLEVocabParallelEmbedding):
    """TP-replicated, CPU-resident PLE embedding table."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        params_dtype: torch.dtype,
        padding_size: int,
        prefix: str,
        embedding_method: Qwen4ExpPLEEmbeddingMethod,
    ) -> None:
        self.embedding_method = embedding_method
        super().__init__(
            num_embeddings,
            embedding_dim,
            params_dtype=params_dtype,
            padding_size=padding_size,
            prefix=prefix,
            quant_method=embedding_method,
            disable_tp=True,
        )

    def allocate_embedding_weight(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return torch.empty(num_embeddings, embedding_dim, dtype=dtype)

    def dequantize(
        self,
        embeddings: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Dequantize only rows selected by the embedding lookup."""
        return self.embedding_method.dequantize(self, embeddings, output_dtype)


class Qwen4ExpNGramEmbedding(nn.Module):
    _MASK64 = (1 << 64) - 1
    _SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
    _SPLITMIX_M1 = 0xBF58476D1CE4E5B9
    _SPLITMIX_M2 = 0x94D049BB133111EB
    _PLE_LAYER_PRIME = 10007

    @classmethod
    def _splitmix64(cls, value: int) -> int:
        value = (value + cls._SPLITMIX_GAMMA) & cls._MASK64
        value = ((value ^ (value >> 30)) * cls._SPLITMIX_M1) & cls._MASK64
        value = ((value ^ (value >> 27)) * cls._SPLITMIX_M2) & cls._MASK64
        return (value ^ (value >> 31)) & cls._MASK64

    @staticmethod
    def _is_prime_64(value: int) -> bool:
        if value < 2:
            return False
        for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            if value % prime == 0:
                return value == prime
        exponent = value - 1
        shifts = 0
        while exponent % 2 == 0:
            exponent //= 2
            shifts += 1
        for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
            if base % value == 0:
                continue
            witness = pow(base, exponent, value)
            if witness in (1, value - 1):
                continue
            for _ in range(shifts - 1):
                witness = pow(witness, 2, value)
                if witness == value - 1:
                    break
            else:
                return False
        return True

    @classmethod
    def _nth_prime_after(cls, start: int, count: int) -> int:
        prime = int(start)
        for _ in range(count):
            candidate = prime + 1
            if candidate <= 2:
                prime = 2
                continue
            if candidate % 2 == 0:
                candidate += 1
            while not cls._is_prime_64(candidate):
                candidate += 2
            prime = candidate
        return prime

    @classmethod
    def _make_layer_multipliers(
        cls,
        *,
        ngram_size: int,
        unigram_vocab_size: int,
        seed: int,
        ple_dense_layer_id: int,
    ) -> list[int]:
        max_multiplier = ((1 << 63) - 1) // unigram_vocab_size
        half_bound = max(1, max_multiplier // 2)
        base_seed = seed + cls._PLE_LAYER_PRIME * ple_dense_layer_id
        return [
            2
            * (
                cls._splitmix64(base_seed + cls._SPLITMIX_GAMMA * (index + 1))
                % half_bound
            )
            + 1
            for index in range(ngram_size)
        ]

    @classmethod
    def _make_vocab_layout(
        cls,
        *,
        ngram_vocab_size_base: int,
        ngram_heads: int,
        ple_dense_layer_id: int,
    ) -> tuple[list[int], list[int], int]:
        sizes: list[int] = []
        offsets: list[int] = []
        offset = 0
        for local_head in range(ngram_heads):
            global_head = ple_dense_layer_id * ngram_heads + local_head
            size = cls._nth_prime_after(ngram_vocab_size_base - 1, global_head + 1)
            sizes.append(size)
            offsets.append(offset)
            offset += size
        return sizes, offsets, offset

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_dense_layer_id: int,
        *,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
        params_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(f"heads_per_ngram must be > 0, got {self.heads_per_ngram}")
        if embedding_dim % self.ngram_heads:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{embedding_dim} % {self.ngram_heads} != 0"
            )
        self.head_dim = embedding_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.unigram_vocab_size = int(config.vocab_size)
        self.split_ngram_parts = int(getattr(config, "split_ngram_parts", 512))
        if self.split_ngram_parts <= 0:
            raise ValueError("split_ngram_parts must be positive")

        self.register_buffer(
            "layer_multipliers",
            torch.tensor(
                self._make_layer_multipliers(
                    ngram_size=self.ngram_size,
                    unigram_vocab_size=self.unigram_vocab_size,
                    seed=int(getattr(config, "seed", 1234)),
                    ple_dense_layer_id=ple_dense_layer_id,
                ),
                dtype=torch.long,
            ),
            persistent=True,
        )
        sizes, offsets, total_vocab_size = self._make_vocab_layout(
            ngram_vocab_size_base=int(config.ngram_vocab_size_base),
            ngram_heads=self.ngram_heads,
            ple_dense_layer_id=ple_dense_layer_id,
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(offsets, dtype=torch.long),
            persistent=True,
        )
        divisor = int(config.make_ngram_vocab_size_divisible_by)
        padded_vocab_size = round_up(total_vocab_size, divisor)
        embedding_prefix = f"{prefix}.ngram_embedding"
        embedding_method = _embedding_method(
            quant_config,
            embedding_prefix,
            getattr(config, "ple_embedding_dtype", None),
        )
        if isinstance(embedding_method, Qwen4ExpPLENvFp4EmbeddingMethod):
            raise NotImplementedError(
                "CPU Qwen4Exp PLE does not support NVFP4 embeddings."
            )
        self.ngram_embedding = Qwen4ExpPLEEmbedding(
            padded_vocab_size,
            self.head_dim,
            params_dtype=params_dtype or torch.get_default_dtype(),
            padding_size=divisor,
            prefix=embedding_prefix,
            embedding_method=embedding_method,
        )
        weight = self.ngram_embedding.weight
        logger.info(
            "Initialized CPU PLE embedding %s: quantization_method=%s, "
            "weight_dtype=%s, weight_device=%s",
            embedding_prefix,
            type(embedding_method).__name__,
            weight.dtype,
            weight.device,
        )

    def compute_ngram_ids(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute n-gram embedding indices for the current request layout."""
        return ple_ngram_ids(
            input_ids=input_ids.reshape(-1),
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
            layer_multipliers=self.layer_multipliers,
            ngram_heads_vocab_sizes=self.ngram_heads_vocab_sizes,
            ngram_heads_offsets=self.ngram_heads_offsets,
            eos_token_id=self.eos_token_id,
            heads_per_ngram=self.heads_per_ngram,
            output=output,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        ngram_ids = self.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
        return self.ngram_embedding(ngram_ids).flatten(-2)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        persistent_buffers = {
            "layer_multipliers": self.layer_multipliers,
            "ngram_heads_offsets": self.ngram_heads_offsets,
            "ngram_heads_vocab_sizes": self.ngram_heads_vocab_sizes,
        }
        loaded: set[str] = set()
        regular_weights: list[tuple[str, torch.Tensor]] = []
        shard_prefix = "ngram_embedding.shard_"

        for name, loaded_weight in weights:
            leaf_name = name.rsplit(".", 1)[-1]
            if leaf_name.startswith("hashstats_") or leaf_name == "token_lookup":
                continue
            if name in persistent_buffers:
                buffer = persistent_buffers[name]
                if buffer.shape != loaded_weight.shape:
                    raise ValueError(
                        f"Shape mismatch for {name}: expected "
                        f"{tuple(buffer.shape)}, got {tuple(loaded_weight.shape)}"
                    )
                buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
                loaded.add(name)
                continue
            shard_text, _, param_name = name.removeprefix(shard_prefix).partition(".")
            if (
                name.startswith(shard_prefix)
                and shard_text.isdigit()
                and param_name in ("weight", "weight_scale")
            ):
                shard_index = int(shard_text)
                if shard_index >= self.split_ngram_parts:
                    raise ValueError(
                        f"PLE embedding shard index {shard_index} exceeds "
                        f"split_ngram_parts={self.split_ngram_parts}"
                    )
                embedding = self.ngram_embedding
                param = getattr(embedding, param_name, None)
                if param is None:
                    raise ValueError(
                        f"{name} does not match the "
                        f"{type(embedding.embedding_method).__name__} format"
                    )
                shard_size = (
                    embedding.org_vocab_size + self.split_ngram_parts - 1
                ) // self.split_ngram_parts
                checkpoint_start = shard_index * shard_size
                expected_rows = max(
                    0,
                    min(shard_size, embedding.org_vocab_size - checkpoint_start),
                )
                expected_shape = (expected_rows, param.shape[1])
                if tuple(loaded_weight.shape) != expected_shape:
                    raise ValueError(
                        f"Shape mismatch for PLE embedding shard {shard_index} "
                        f"{param_name}: expected {expected_shape}, got "
                        f"{tuple(loaded_weight.shape)}"
                    )
                param.weight_loader(
                    param,
                    loaded_weight,
                    checkpoint_start=checkpoint_start,
                )
                loaded.add(f"ngram_embedding.{param_name}")
                continue
            regular_weights.append((name, loaded_weight))

        if regular_weights:
            loaded.update(AutoWeightsLoader(self).load_weights(regular_weights))
        return loaded


__all__ = [
    "Qwen4ExpNGramEmbedding",
    "Qwen4ExpPLEEmbedding",
    "Qwen4ExpPLEEmbeddingMethod",
    "Qwen4ExpPLEFp8EmbeddingMethod",
    "Qwen4ExpPLEUnquantizedEmbeddingMethod",
]
