# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared Qwen4Exp n-gram embedding storage with device and pinned-host backends.

Both the NVIDIA and AMD Qwen4Exp implementations use these classes so the (large)
n-gram embedding table can be kept in pinned host memory and looked up through
Unified Virtual Addressing on any CUDA-alike platform.
"""

import math
import mmap
import threading
import weakref
from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import get_current_vllm_config
from vllm.distributed import (
    get_dp_group,
    get_engram_dp_group,
    get_etp_group,
    get_tp_group,
)
from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.forward_context import DPMetadata, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.inc import INCConfig
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMixedPrecisionConfig,
    ModelOptQuantConfigBase,
)
from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    create_fp8_scale_parameter,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    _e2m1_inline,
    _e4m3_inline,
    dequantize_to_dtype,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
)
from vllm.model_executor.parameter import (
    ModelWeightParameter,
    PerTensorScaleParameter,
)
from vllm.model_executor.utils import (
    copy_weight_,
    is_weights_pre_processed,
    set_weight_attrs,
)
from vllm.models.deepseek_v41.common.engram import DPSharedEngramStorage
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import is_uva_available

from .ple import PLEVocabParallelEmbedding

logger = init_logger(__name__)


class Qwen4ExpPLEEmbedding(PLEVocabParallelEmbedding, ABC):
    """ETP-sharded PLE table shared by device and pinned-host backends."""

    supports_prefetch: ClassVar[bool] = False

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        params_dtype: torch.dtype,
        padding_size: int,
        prefix: str,
        embedding_method: "Qwen4ExpPLEEmbeddingMethod",
        num_ngram_heads: int = 1,
        max_total_tokens: int = 0,
        data_parallel_rank: int = 0,
        reduce_results: bool = True,
    ) -> None:
        del num_ngram_heads, max_total_tokens
        super().__init__(
            num_embeddings,
            embedding_dim,
            params_dtype=params_dtype,
            padding_size=padding_size,
            prefix=prefix,
            quant_method=embedding_method,
            parallel_group=get_etp_group(),
            reduce_results=reduce_results,
        )
        self.embedding_method = embedding_method
        self.data_parallel_rank = data_parallel_rank
        tp_size = get_tp_group().world_size
        if self.tp_size % tp_size:
            raise ValueError(
                "ETP size must be divisible by TP size, but got "
                f"ETP={self.tp_size} and TP={tp_size}"
            )
        self.etp_data_parallel_size = self.tp_size // tp_size

    @abstractmethod
    def allocate_embedding_weight(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Allocate storage for the complete embedding weight."""
        raise NotImplementedError

    def dequantize(
        self,
        embeddings: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Delegate storage-format conversion to the embedding method."""
        return self.embedding_method.dequantize(self, embeddings, output_dtype)

    def _get_dp_gather_slot(self, local_num_tokens: int) -> tuple[int, int]:
        """Return the per-DP slot size and this rank's slot offset."""
        if self.etp_data_parallel_size == 1:
            return local_num_tokens, 0
        dp_metadata: DPMetadata | None = get_forward_context().dp_metadata
        if dp_metadata is None:
            raise RuntimeError("ETP spanning DP requires DP token metadata")
        group_start = (self.data_parallel_rank // self.etp_data_parallel_size) * (
            self.etp_data_parallel_size
        )
        group_end = group_start + self.etp_data_parallel_size
        token_counts = dp_metadata.num_tokens_across_dp_cpu.tolist()
        group_counts = token_counts[group_start:group_end]
        slot_size = max(group_counts)
        dp_rank = get_dp_group().rank_in_group
        return slot_size, dp_rank * slot_size

    def _gather_dp_ids(
        self,
        ngram_ids: torch.Tensor,
        slot_size: int,
    ) -> torch.Tensor:
        """Gather DP-local IDs that share one ETP-sharded PLE table."""
        if self.etp_data_parallel_size == 1:
            return ngram_ids
        if ngram_ids.shape[0] < slot_size:
            padding = ngram_ids.new_zeros(
                slot_size - ngram_ids.shape[0], ngram_ids.shape[1]
            )
            ngram_ids = torch.cat((ngram_ids, padding), dim=0)
        return get_dp_group().all_gather(ngram_ids, dim=0)

    def _select_embeddings(
        self,
        embeddings: torch.Tensor,
        local_num_tokens: int,
        slot_offset: int,
    ) -> torch.Tensor:
        """Select this DP rank's rows from the ETP-reduced embeddings."""
        if self.etp_data_parallel_size == 1:
            return embeddings
        return embeddings.narrow(0, slot_offset, local_num_tokens)

    def bind_file_shards(self) -> None:
        """Bind the checkpoint files of a disk-offloaded table after loading."""
        return None

    def _reduce_etp_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Combine host-table lookup results owned by different ETP ranks."""
        if self.tp_size == 1:
            return embeddings
        assert self.parallel_group is not None
        if embeddings.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            # Each vocabulary row has one owner, so reduce the raw FP8 bytes.
            reduced = self.parallel_group.all_reduce(embeddings.view(torch.int8))
            return reduced.view(embeddings.dtype)
        return self.parallel_group.all_reduce(embeddings)

    @abstractmethod
    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
        """Start an asynchronous lookup when supported."""
        raise NotImplementedError

    @abstractmethod
    def finalize_prefetch(self, total_tokens: int) -> torch.Tensor:
        """Return prefetched embeddings for the full input token set."""
        raise NotImplementedError


class Qwen4ExpPLEEmbeddingMethod(QuantizeMethodBase):
    """Quantization interface shared by resident and pinned PLE tables."""

    supports_pre_processed_weights: bool = True

    # Scale validation and UVA binding both operate on the final storage.
    requires_device_loading: bool = False

    @staticmethod
    def from_quant_config(
        quant_config: QuantizationConfig | None,
        prefix: str,
        embedding_dtype: str | None = None,
    ) -> "Qwen4ExpPLEEmbeddingMethod":
        """Select the concrete PLE embedding format for a layer."""
        if embedding_dtype == "nvfp4":
            return Qwen4ExpPLENvFp4EmbeddingMethod()
        if embedding_dtype == "float8_e4m3fn":
            return Qwen4ExpPLEFp8EmbeddingMethod()
        if embedding_dtype is not None:
            raise ValueError(
                "ple_embedding_dtype must be 'nvfp4' or 'float8_e4m3fn', "
                f"got {embedding_dtype!r}"
            )
        if quant_config is None:
            return Qwen4ExpPLEUnquantizedEmbeddingMethod()
        if isinstance(quant_config, ModelOptQuantConfigBase):
            if quant_config.is_layer_excluded(prefix):
                return Qwen4ExpPLEUnquantizedEmbeddingMethod()
            if isinstance(quant_config, ModelOptMixedPrecisionConfig):
                quant_algo = quant_config._resolve_quant_algo(prefix)
                if quant_algo == "FP8":
                    return Qwen4ExpPLEFp8EmbeddingMethod()
                if quant_algo == "NVFP4":
                    return Qwen4ExpPLENvFp4EmbeddingMethod()
                if quant_algo is not None:
                    raise ValueError(
                        f"Unsupported quant_algo {quant_algo!r} for the PLE embedding "
                        f"{prefix!r}; expected FP8 or NVFP4"
                    )
                return Qwen4ExpPLEUnquantizedEmbeddingMethod()
        if (
            isinstance(quant_config, CompressedTensorsConfig)
            and quant_config.get_scheme_dict(None, layer_name=prefix) is None
        ):
            return Qwen4ExpPLEUnquantizedEmbeddingMethod()
        if (
            isinstance(quant_config, INCConfig)
            and not quant_config.config_parser.resolve(None, prefix).quantized
        ):
            return Qwen4ExpPLEUnquantizedEmbeddingMethod()
        # Quark quantizes only Linear and MoE layers; PLE tables stay BF16.
        if isinstance(quant_config, QuarkConfig):
            return Qwen4ExpPLEUnquantizedEmbeddingMethod()
        if isinstance(quant_config, Fp8Config):
            ignored_layers = quant_config.ignored_layers
            if is_layer_skipped(
                prefix,
                ignored_layers,
                quant_config.packed_modules_mapping,
                match_mode=quant_config.ignored_layers_match_mode,
            ):
                return Qwen4ExpPLEUnquantizedEmbeddingMethod()
            # PLE checkpoint shards form one runtime embedding parameter.
            shard_prefix = f"{prefix}.shard_"
            if any(name.startswith(shard_prefix) for name in ignored_layers):
                return Qwen4ExpPLEUnquantizedEmbeddingMethod()
            if quant_config.is_checkpoint_fp8_serialized:
                return Qwen4ExpPLEFp8EmbeddingMethod()
            raise NotImplementedError(
                "Qwen4Exp PLE embedding only supports serialized FP8 checkpoints"
            )

        logger.warning(
            "Falling back to unquantized PLE embedding for %s "
            "with quantization config %s.",
            prefix,
            type(quant_config).__name__,
        )
        return Qwen4ExpPLEUnquantizedEmbeddingMethod()

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError("PLE weights only support embedding lookup")

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_, layer.weight)

    def lookup_dtype(self, layer: nn.Module) -> torch.dtype:
        """Return the dtype of rows that a pinned-host lookup writes."""
        return layer.weight.dtype

    def lookup_from_pinned(
        self,
        layer: "Qwen4ExpPLEPinnedHostEmbedding",
        ids: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Copy the ETP-owned rows for `ids` from pinned host memory."""
        row_bytes = layer.embedding_dim * layer.weight.element_size()
        _lookup_ple_embedding_from_pinned_kernel[(ids.numel(),)](
            layer._uva_weight,
            layer._device_weight if layer._device_rows else layer._uva_weight,
            ids,
            output,
            row_bytes,
            layer.shard_indices.org_vocab_start_index,
            layer.shard_indices.org_vocab_end_index,
            layer._device_rows,
            BLOCK_D=triton.next_power_of_2(row_bytes),
        )

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Bind embedding views to the final table storage."""
        if (
            isinstance(layer, Qwen4ExpPLEPinnedHostEmbedding)
            and is_weights_pre_processed()
        ):
            if layer.weight.numel() and not layer.weight.is_pinned():
                raise ValueError(
                    "A cached host PLE table must be pinned for UVA lookup."
                )
            layer._uva_weight = current_platform.get_accelerator_view_from_cpu_tensor(
                layer.weight
            )
        if isinstance(layer, Qwen4ExpPLEEmbedding):
            layer.bind_file_shards()

    @abstractmethod
    def dequantize(
        self,
        layer: nn.Module,
        embeddings: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Convert looked-up PLE rows to the activation dtype."""
        raise NotImplementedError


class Qwen4ExpPLEUnquantizedEmbeddingMethod(Qwen4ExpPLEEmbeddingMethod):
    """Unquantized PLE embedding storage and lookup semantics."""

    def create_weights(
        self,
        layer: Qwen4ExpPLEEmbedding,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size
        data = layer.allocate_embedding_weight(
            sum(output_partition_sizes),
            input_size_per_partition,
            params_dtype,
        )
        weight = nn.Parameter(data, requires_grad=False)
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(weight, extra_weight_attrs)
        layer.register_embedding_weight("weight", weight, data)

    def dequantize(
        self,
        layer: nn.Module,
        embeddings: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        del layer, output_dtype
        return embeddings


class Qwen4ExpPLEFp8EmbeddingMethod(Qwen4ExpPLEEmbeddingMethod):
    """FP8 PLE embedding with one global checkpoint scale."""

    def create_weights(
        self,
        layer: Qwen4ExpPLEEmbedding,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size, params_dtype
        weight_loader = extra_weight_attrs.get("weight_loader")
        data = layer.allocate_embedding_weight(
            sum(output_partition_sizes),
            input_size_per_partition,
            torch.float8_e4m3fn,
        )
        weight = ModelWeightParameter(
            data=data,
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_embedding_weight("weight", weight, data)

        weight_scale = create_fp8_scale_parameter(
            PerTensorScaleParameter,
            output_partition_sizes,
            input_size_per_partition,
            None,
            weight_loader,
            scale_dtype=torch.float32,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Reject FP8 PLE checkpoints without a global scale."""
        sentinel = torch.finfo(torch.float32).min
        if torch.any(layer.weight_scale == sentinel):
            raise ValueError("FP8 PLE checkpoint is missing its global scale")
        super().process_weights_after_loading(layer)

    def dequantize(
        self,
        layer: nn.Module,
        embeddings: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        weight_scale = getattr(layer, "weight_scale", None)
        if weight_scale is None:
            raise RuntimeError("FP8 PLE embedding is missing its global scale")
        if weight_scale.device != embeddings.device:
            raise RuntimeError("FP8 PLE embedding scale must be on the output device")
        return embeddings.to(output_dtype) * weight_scale.to(output_dtype)


# NVFP4 packs two E2M1 values per byte and shares one E4M3 scale per block.
_NVFP4_VALUES_PER_BYTE = 2
_NVFP4_BLOCK_SIZE = 16


class Qwen4ExpPLENvFp4EmbeddingMethod(Qwen4ExpPLEEmbeddingMethod):
    """NVFP4 PLE embedding: packed E2M1 rows, block scales, one global scale.

    Rows stay packed in storage. A lookup decodes only the selected rows to
    the activation dtype, before the ETP reduction.
    """

    _uva_weight_scale: torch.Tensor

    def create_weights(
        self,
        layer: Qwen4ExpPLEEmbedding,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size, params_dtype
        if input_size_per_partition % _NVFP4_BLOCK_SIZE:
            raise ValueError(
                "NVFP4 PLE embedding dimension must be divisible by "
                f"{_NVFP4_BLOCK_SIZE}, got {input_size_per_partition}"
            )
        weight_loader = extra_weight_attrs.get("weight_loader")
        num_rows = sum(output_partition_sizes)
        for name, width, dtype in (
            (
                "weight",
                input_size_per_partition // _NVFP4_VALUES_PER_BYTE,
                torch.uint8,
            ),
            (
                "weight_scale",
                input_size_per_partition // _NVFP4_BLOCK_SIZE,
                torch.float8_e4m3fn,
            ),
        ):
            data = layer.allocate_embedding_weight(num_rows, width, dtype)
            parameter = ModelWeightParameter(
                data=data,
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            layer.register_embedding_weight(name, parameter, data)
        weight_scale_2 = create_fp8_scale_parameter(
            PerTensorScaleParameter,
            output_partition_sizes,
            input_size_per_partition,
            None,
            weight_loader,
            scale_dtype=torch.float32,
        )
        layer.register_parameter("weight_scale_2", weight_scale_2)
        if layer.weight_scale.is_pinned():
            self._uva_weight_scale = (
                current_platform.get_accelerator_view_from_cpu_tensor(
                    layer.weight_scale
                )
            )

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Reject NVFP4 PLE checkpoints without a global scale."""
        sentinel = torch.finfo(torch.float32).min
        if torch.any(layer.weight_scale_2 == sentinel):
            raise ValueError("NVFP4 PLE checkpoint is missing its global scale")
        if (
            isinstance(layer, Qwen4ExpPLEPinnedHostEmbedding)
            and is_weights_pre_processed()
        ):
            if layer.weight_scale.numel() and not layer.weight_scale.is_pinned():
                raise ValueError(
                    "A cached host PLE weight scale must be pinned for UVA lookup."
                )
            self._uva_weight_scale = (
                current_platform.get_accelerator_view_from_cpu_tensor(
                    layer.weight_scale
                )
            )
        super().process_weights_after_loading(layer)

    def lookup_dtype(self, layer: nn.Module) -> torch.dtype:
        return layer.params_dtype

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        ids = input_.reshape(-1)
        if not input_.is_cuda:
            rows = dequantize_to_dtype(
                F.embedding(ids, layer.weight),
                F.embedding(ids, layer.weight_scale),
                layer.weight_scale_2,
                layer.params_dtype,
                swizzle=False,
            )
            return rows.reshape(*input_.shape, layer.embedding_dim)
        output = torch.empty(
            (*input_.shape, layer.embedding_dim),
            dtype=layer.params_dtype,
            device=input_.device,
        )
        # Device rows are already local, so every ID in range is owned.
        self.decode_rows(
            layer.weight,
            layer.weight_scale,
            layer.weight_scale_2,
            ids,
            output,
            0,
            layer.weight.shape[0],
        )
        return output

    @staticmethod
    def decode_rows(
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
        ids: torch.Tensor,
        output: torch.Tensor,
        vocab_start: int,
        vocab_end: int,
    ) -> None:
        """Decode the rows of `ids` in `[vocab_start, vocab_end)` into `output`."""
        if ids.numel():
            _lookup_nvfp4_ple_embedding_kernel[(ids.numel(),)](
                weight,
                weight_scale.view(torch.uint8),
                weight_scale_2,
                ids,
                output,
                output.shape[-1],
                vocab_start,
                vocab_end,
                BLOCK_D=triton.next_power_of_2(output.shape[-1]),
            )

    def lookup_from_pinned(
        self,
        layer: "Qwen4ExpPLEPinnedHostEmbedding",
        ids: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        self.decode_rows(
            layer._uva_weight,
            self._uva_weight_scale,
            layer.weight_scale_2,
            ids,
            output,
            layer.shard_indices.org_vocab_start_index,
            layer.shard_indices.org_vocab_end_index,
        )

    def dequantize(
        self,
        layer: nn.Module,
        embeddings: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        del layer
        # The lookup already decoded the rows to the activation dtype.
        return embeddings.to(output_dtype)


@triton.jit
def _lookup_nvfp4_ple_embedding_kernel(
    weight_ptr,
    scale_ptr,
    global_scale_ptr,
    ids_ptr,
    output_ptr,
    embedding_dim,
    vocab_start,
    vocab_end,
    BLOCK_D: tl.constexpr,
):
    """Decode owned NVFP4 PLE rows; write zeros for rows another rank owns."""
    row = tl.program_id(0).to(tl.int64)
    idx = tl.load(ids_ptr + row).to(tl.int64)
    owned = (idx >= vocab_start) & (idx < vocab_end)
    local_idx = tl.where(owned, idx - vocab_start, 0)
    offsets = tl.arange(0, BLOCK_D)
    in_row = offsets < embedding_dim
    mask = owned & in_row
    packed = tl.load(
        weight_ptr + local_idx * (embedding_dim // 2) + offsets // 2,
        mask=mask,
        other=0,
    )
    # The low nibble holds the even element and the high nibble the odd one.
    codes = (packed >> ((offsets % 2) * 4)) & 0xF
    scales = _e4m3_inline(
        tl.load(
            scale_ptr + local_idx * (embedding_dim // 16) + offsets // 16,
            mask=mask,
            other=0,
        )
    )
    global_scale = tl.load(global_scale_ptr).to(tl.float32)
    values = _e2m1_inline(codes) * scales * global_scale
    tl.store(output_ptr + row * embedding_dim + offsets, values, mask=in_row)


class Qwen4ExpPLEDeviceEmbedding(Qwen4ExpPLEEmbedding):
    """PLE table allocated on the active model device."""

    def allocate_embedding_weight(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Allocate the complete PLE weight on the active device."""
        return torch.empty(num_embeddings, embedding_dim, dtype=dtype)

    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
        """Resident embedding prefetch is a no-op."""
        return None

    def finalize_prefetch(self, total_tokens: int) -> torch.Tensor:
        """Reject prefetch finalization for resident embeddings."""
        raise RuntimeError("Device PLE embedding does not support prefetch")

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        """Gather ETP IDs, optionally reduce lookup results, and select local rows."""
        slot_size, slot_offset = self._get_dp_gather_slot(ngram_ids.shape[0])
        gathered_ids = self._gather_dp_ids(ngram_ids, slot_size)
        embeddings = super().forward(gathered_ids)
        return self._select_embeddings(
            embeddings,
            ngram_ids.shape[0],
            slot_offset,
        )


@triton.jit
def _lookup_ple_embedding_from_pinned_kernel(
    weight_ptr: tl.pointer_type(tl.uint8),  # type: ignore[valid-type]
    device_weight_ptr: tl.pointer_type(tl.uint8),  # type: ignore[valid-type]  # ty: ignore[invalid-type-form]
    ids_ptr,
    output_ptr: tl.pointer_type(tl.uint8),  # type: ignore[valid-type]
    row_bytes,
    tp_vocab_start,
    tp_vocab_end,
    device_rows,
    BLOCK_D: tl.constexpr,
):
    """Copy TP-owned PLE rows as raw bytes from a CUDA view of pinned host memory.

    Local rows below `device_rows` are read from `device_weight_ptr` instead,
    and `weight_ptr` starts at local row `device_rows`.
    Byte pointers keep the storage dtype out of the kernel signature, so
    dtypes Triton cannot lower on the GPU (FP8 E4M3FN before SM89) still work.
    """
    row_id = tl.program_id(0).to(tl.int64)
    global_idx = tl.load(ids_ptr + row_id)
    in_range = (global_idx >= tp_vocab_start) & (global_idx < tp_vocab_end)
    local_idx = tl.where(in_range, global_idx - tp_vocab_start, 0)
    on_device = in_range & (local_idx < device_rows)
    on_host = in_range & (local_idx >= device_rows)
    host_idx = tl.where(on_host, local_idx - device_rows, 0)
    device_idx = tl.where(on_device, local_idx, 0)
    offsets = tl.arange(0, BLOCK_D)
    store_mask = offsets < row_bytes
    host_values = tl.load(
        weight_ptr + host_idx * row_bytes + offsets,
        mask=store_mask & on_host,
        other=0,
    )
    device_values = tl.load(
        device_weight_ptr + device_idx * row_bytes + offsets,
        mask=store_mask & on_device,
        other=0,
    )
    tl.store(
        output_ptr + row_id * row_bytes + offsets,
        tl.where(on_device, device_values, host_values),
        mask=store_mask,
    )


def _unregister_host_table(
    cudart: CudaRTLibrary, mapping: mmap.mmap, pointer: int
) -> None:
    # Holds the mapping until CUDA has released the registration.
    if cudart.cudaHostUnregister(pointer) != 0:
        cudart.cudaGetLastError()
        logger.warning("cudaHostUnregister of the PLE table failed")


def _registered_host_table(
    num_embeddings: int, embedding_dim: int, dtype: torch.dtype
) -> torch.Tensor | None:
    """Exact-size registered host table, or None to fall back to pin_memory=True.

    The mapping is unregistered once the table and every view of it, including
    the UVA view, are gone.
    """
    num_bytes = num_embeddings * embedding_dim * dtype.itemsize
    if num_bytes == 0 or not current_platform.is_cuda():
        return None
    try:
        cudart = CudaRTLibrary()
        mapping = mmap.mmap(-1, num_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        # A fork must not copy-on-write the pinned pages into the child.
        mapping.madvise(mmap.MADV_DONTFORK)
    except (AssertionError, AttributeError, OSError) as exc:
        logger.warning_once("PLE table mapping failed (%s); using pin_memory.", exc)
        return None
    owner = np.frombuffer(mapping, dtype=np.uint8)
    pointer = owner.ctypes.data
    # Register, drain and unregister through one runtime handle.
    if (result := cudart.cudaHostRegister(pointer, num_bytes)) != 0:
        cudart.cudaGetLastError()
        logger.warning_once(
            "cudaHostRegister of the PLE table failed (error %d); using pin_memory.",
            result,
        )
        return None
    # Tensor views retain owner; its finalizer retains mapping until unregister.
    finalizer = weakref.finalize(
        owner, _unregister_host_table, cudart, mapping, pointer
    )
    finalizer.atexit = False  # type: ignore[misc]
    table = torch.from_numpy(owner)
    # The UVA view would otherwise silently use a private pinned copy.
    if not table.is_pinned():
        logger.warning_once("CUDA did not pin the PLE table; using pin_memory.")
        return None
    return table.view(dtype).view(num_embeddings, embedding_dim)


class Qwen4ExpPLEPinnedHostEmbedding(Qwen4ExpPLEEmbedding):
    """PLE table loaded into pinned CPU memory and looked up through UVA."""

    supports_prefetch: ClassVar[bool] = True
    # Leading local rows held in `_device_weight` instead of host memory.
    _device_rows: int = 0
    _device_weight: torch.Tensor | None = None

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        params_dtype: torch.dtype,
        padding_size: int,
        prefix: str,
        embedding_method: Qwen4ExpPLEEmbeddingMethod,
        num_ngram_heads: int = 1,
        max_total_tokens: int = 0,
        data_parallel_rank: int = 0,
        reduce_results: bool = True,
    ) -> None:
        if not is_uva_available():
            raise RuntimeError("Engram CPU offload requires UVA support")
        super().__init__(
            num_embeddings,
            embedding_dim,
            params_dtype=params_dtype,
            padding_size=padding_size,
            prefix=prefix,
            embedding_method=embedding_method,
            num_ngram_heads=num_ngram_heads,
            max_total_tokens=max_total_tokens,
            data_parallel_rank=data_parallel_rank,
            reduce_results=reduce_results,
        )
        if not self.weight.is_meta:
            self._uva_weight = current_platform.get_accelerator_view_from_cpu_tensor(
                self._pinned_rows()
            )
        self._prefetch_stream: torch.cuda.Stream | None = None
        self._prefetch_buffer: torch.Tensor | None = None
        self._prefetch_alloc_lock = threading.Lock()
        self._prefetch_rows = max_total_tokens * self.etp_data_parallel_size
        self._num_ngram_heads = num_ngram_heads
        self._output_dim = num_ngram_heads * self.embedding_dim

    def _pinned_rows(self) -> torch.Tensor:
        """The pinned host rows that the UVA view covers."""
        return self.weight

    def allocate_embedding_weight(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Allocate pinned host storage, or meta storage during IPC construction."""
        if torch.get_default_device().type == "meta":
            return torch.empty(
                num_embeddings, embedding_dim, dtype=dtype, device="meta"
            )
        table = _registered_host_table(num_embeddings, embedding_dim, dtype)
        if table is not None:
            return table
        return torch.empty(
            num_embeddings,
            embedding_dim,
            dtype=dtype,
            device="cpu",
            pin_memory=True,
        )

    def _lookup(
        self,
        input_ids: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Look up local ETP rows in the embedding method's lookup dtype."""
        expected_shape = (*input_ids.shape, self.embedding_dim)
        lookup_dtype = self.embedding_method.lookup_dtype(self)
        if output is None:
            output = torch.empty(
                expected_shape,
                dtype=lookup_dtype,
                device=input_ids.device,
            )
        elif (
            tuple(output.shape) != expected_shape
            or output.dtype != lookup_dtype
            or output.device != input_ids.device
        ):
            raise ValueError(
                "PLE prefetch output must match the input shape, lookup dtype, "
                "and input device"
            )

        flat_ids = input_ids.reshape(-1).long()
        if flat_ids.numel():
            self.embedding_method.lookup_from_pinned(self, flat_ids, output)
        return output

    def sync_lookup(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        """Synchronous UVA lookup for platforms without prefetch wiring."""
        slot_size, slot_offset = self._get_dp_gather_slot(ngram_ids.shape[0])
        gathered_ids = self._gather_dp_ids(ngram_ids, slot_size)
        embeddings = self._lookup(gathered_ids)
        if self.reduce_results:
            embeddings = self._reduce_etp_embeddings(embeddings)
        else:
            # The outer TP reduce-scatter requires ETP=TP.
            assert self.etp_data_parallel_size == 1
        return self._select_embeddings(
            embeddings,
            ngram_ids.shape[0],
            slot_offset,
        )

    @eager_break_during_capture
    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
        """Gather ETP IDs and launch their UVA lookup on the side stream."""
        buffer = self._prefetch_buffer
        if buffer is None:
            # First use allocates. The eager profile run always precedes
            # cudagraph capture, so allocation never happens mid-capture;
            # the lock keeps concurrent first callers from tearing the
            # stream/buffer pair.
            with self._prefetch_alloc_lock:
                buffer = self._prefetch_buffer
                if buffer is None:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "pinned PLE prefetch buffer must be allocated "
                            "eagerly, before cudagraph capture"
                        )
                    self._prefetch_stream = torch.cuda.Stream(
                        device=self._uva_weight.device
                    )
                    buffer = torch.empty(
                        self._prefetch_rows,
                        self._num_ngram_heads,
                        self.embedding_dim,
                        dtype=self.embedding_method.lookup_dtype(self),
                        device=self._uva_weight.device,
                    )
                    self._prefetch_buffer = buffer
        prefetch_stream = self._prefetch_stream
        if prefetch_stream is None:
            raise RuntimeError("pinned PLE prefetch stream was not allocated")
        slot_size, _ = self._get_dp_gather_slot(ngram_ids.shape[0])
        gathered_ids = self._gather_dp_ids(ngram_ids, slot_size)
        if gathered_ids.shape[0] > buffer.shape[0]:
            raise ValueError(
                f"pinned PLE prefetch buffer holds {buffer.shape[0]} rows, "
                f"but the batch needs {gathered_ids.shape[0]}"
            )
        active_output = buffer[: gathered_ids.shape[0]]
        prefetch_stream.wait_stream(torch.cuda.current_stream())
        # Prevent ID storage reuse until the prefetch stream finishes reading it.
        gathered_ids.record_stream(prefetch_stream)
        with torch.cuda.stream(prefetch_stream):
            self._lookup(gathered_ids, output=active_output)

    @eager_break_during_capture
    def _finalize_prefetch(
        self,
        prefetch_output: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Join the side stream, optionally reduce ETP shards, and select rows."""
        prefetch_stream = self._prefetch_stream
        if prefetch_stream is None:
            raise RuntimeError("pinned PLE finalize requires a prior start_prefetch")
        torch.cuda.current_stream().wait_stream(prefetch_stream)
        slot_size, slot_offset = self._get_dp_gather_slot(output.shape[0])
        embeddings = prefetch_output[: slot_size * self.etp_data_parallel_size]
        if self.reduce_results:
            embeddings = self._reduce_etp_embeddings(embeddings)
        else:
            # The outer TP reduce-scatter requires ETP=TP.
            assert self.etp_data_parallel_size == 1
        embeddings = self._select_embeddings(
            embeddings,
            output.shape[0],
            slot_offset,
        )
        output.copy_(embeddings.flatten(-2))

    def finalize_prefetch(self, total_tokens: int) -> torch.Tensor:
        """Finalize the full-token pinned lookup with optional ETP reduction."""
        buffer = self._prefetch_buffer
        if buffer is None:
            raise RuntimeError("pinned PLE lookup requires a prior start_prefetch")
        # total_tokens counts this DP rank's tokens before SP sharding.
        output = buffer.new_empty((total_tokens, self._output_dim))
        self._finalize_prefetch(buffer, output)
        return output

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        raise RuntimeError(
            "Pinned-host PLE embedding requires "
            "start_prefetch() and finalize_prefetch()."
        )


# The host rows start on a huge-page boundary so they can be backed by THP.
_HUGE_PAGE_BYTES = 2 << 20


class Qwen4ExpPLESplitHostEmbedding(Qwen4ExpPLEPinnedHostEmbedding):
    """Pinned-host PLE table whose leading rows live in GPU memory.

    With `EngramConfig.gpu_resident_gib`, local rows below `_device_rows` are
    loaded into a device tensor. The full-shape host weight is an anonymous
    mapping whose pages for those rows are never touched, so they take no host
    memory; only the remaining rows are registered with CUDA, at their exact
    size.
    """

    def __init__(
        self, *args, embedding_method: Qwen4ExpPLEEmbeddingMethod, **kwargs
    ) -> None:
        if (
            type(embedding_method).lookup_from_pinned
            is not Qwen4ExpPLEEmbeddingMethod.lookup_from_pinned
        ):
            raise NotImplementedError(
                "gpu_resident_gib does not support "
                f"{type(embedding_method).__name__} PLE tables"
            )
        super().__init__(*args, embedding_method=embedding_method, **kwargs)

    def allocate_embedding_weight(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if torch.get_default_device().type == "meta":
            return super().allocate_embedding_weight(
                num_embeddings, embedding_dim, dtype
            )
        engram_config = get_current_vllm_config().engram_config
        assert engram_config is not None
        row_bytes = embedding_dim * dtype.itemsize
        align = math.lcm(row_bytes, _HUGE_PAGE_BYTES) // row_bytes
        # At least one aligned block of rows stays on the host.
        device_rows = min(
            int(engram_config.gpu_resident_gib * 2**30) // row_bytes,
            num_embeddings - 1,
        )
        device_rows = device_rows // align * align
        num_bytes = num_embeddings * row_bytes
        offset = device_rows * row_bytes
        mapping = mmap.mmap(-1, num_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        mapping.madvise(mmap.MADV_HUGEPAGE, offset, num_bytes - offset)
        owner = np.frombuffer(mapping, dtype=np.uint8)
        # Fault the host pages in before CUDA pins them, so they can be huge.
        owner[offset :: mmap.PAGESIZE] = 0
        pointer = owner.ctypes.data + offset
        result = torch.cuda.cudart().cudaHostRegister(pointer, num_bytes - offset, 0)
        if result.value != 0:
            raise RuntimeError(f"cudaHostRegister of the PLE table failed: {result}")
        finalizer = weakref.finalize(
            owner, DPSharedEngramStorage._unregister, mapping, pointer
        )
        finalizer.atexit = False  # type: ignore[misc]
        # Its own storage, so that `is_pinned` sees the registered address.
        self._host_weight = (
            torch.from_numpy(owner[offset:]).view(dtype).view(-1, embedding_dim)
        )
        if not self._host_weight.is_pinned():
            raise RuntimeError("CUDA did not pin the registered PLE table rows")
        self._device_rows = device_rows
        self._device_weight = torch.empty(device_rows, embedding_dim, dtype=dtype)
        logger.info(
            "PLE table: %.2f GiB of rows in %s memory, %.2f GiB pinned in host memory",
            offset / 2**30,
            self._device_weight.device,
            (num_bytes - offset) / 2**30,
        )
        return torch.from_numpy(owner).view(dtype).view(num_embeddings, embedding_dim)

    def _pinned_rows(self) -> torch.Tensor:
        return self._host_weight

    def weight_loader(
        self,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        checkpoint_start: int | None = None,
    ) -> None:
        if param is not self.weight:
            super().weight_loader(param, loaded_weight, checkpoint_start)
            return
        overlap = self._compute_shard_overlap(
            checkpoint_start=checkpoint_start or 0,
            checkpoint_rows=loaded_weight.shape[0],
        )
        if overlap is None:
            return
        start, rows = overlap.destination_start, overlap.row_count
        source = loaded_weight.narrow(0, overlap.source_start, rows)
        device_rows = min(max(self._device_rows - start, 0), rows)
        assert self._device_weight is not None
        with torch.no_grad():
            if device_rows:
                copy_weight_(
                    self._device_weight.narrow(0, start, device_rows),
                    source[:device_rows],
                )
            if device_rows < rows:
                copy_weight_(
                    param.narrow(0, start + device_rows, rows - device_rows),
                    source[device_rows:],
                )


class Qwen4ExpPLESharedHostEmbedding(Qwen4ExpPLEPinnedHostEmbedding):
    """Pinned-host PLE tables mapped once per node for co-located DP replicas.

    With `EngramConfig.dp_shared_memory`, the node-local Engram DP group maps
    each table from one /dev/shm file (as DeepSeek V4.1's Engram does), so
    lookups are the pinned backend's; only the group leader loads it. A table
    that cannot be shared stays per rank.
    """

    def __init__(self, *args, **kwargs) -> None:
        group = get_engram_dp_group()
        assert group is not None, "dp_shared_memory requires the Engram DP group"
        self._shared_group = group
        super().__init__(*args, **kwargs)

    def allocate_embedding_weight(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if torch.get_default_device().type == "meta":
            return super().allocate_embedding_weight(
                num_embeddings, embedding_dim, dtype
            )
        num_bytes = num_embeddings * embedding_dim * dtype.itemsize
        try:
            table, _, backing = DPSharedEngramStorage.share_shm_file(
                num_bytes, self._shared_group
            )
        except RuntimeError as exc:
            # Raised on every rank of the group, so all of them fall back.
            logger.warning_once("Keeping one PLE table per DP replica: %s", exc)
            return super().allocate_embedding_weight(
                num_embeddings, embedding_dim, dtype
            )
        weight = table.view(dtype).view(num_embeddings, embedding_dim)
        set_weight_attrs(weight, {"shared_host_file": backing})
        return weight

    def weight_loader(
        self,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        checkpoint_start: int | None = None,
    ) -> None:
        if not hasattr(param, "shared_host_file"):
            super().weight_loader(param, loaded_weight, checkpoint_start)
            return
        if self._shared_group.rank_in_group == 0:
            super().weight_loader(param, loaded_weight, checkpoint_start)
        # Read order may differ across ranks. Equal load counts ensure all shared
        # tables are ready after the last weight-loader call returns.
        torch.distributed.barrier(group=self._shared_group.cpu_group)
