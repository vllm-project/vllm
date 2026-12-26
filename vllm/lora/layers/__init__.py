# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.lora.layers.classifier import (
    BaseClassificationHeadWithLoRA,
    ClassificationHeadWithLoRA,
    TokenClassificationHeadWithLoRA,
)
from vllm.lora.layers.column_parallel_linear import (
    ColumnParallelLinearWithLoRA,
    ColumnParallelLinearWithShardedLoRA,
    MergedColumnParallelLinearVariableSliceWithLoRA,
    MergedColumnParallelLinearVariableSliceWithShardedLoRA,
    MergedColumnParallelLinearWithLoRA,
    MergedColumnParallelLinearWithShardedLoRA,
    MergedQKVParallelLinearWithLoRA,
    MergedQKVParallelLinearWithShardedLoRA,
    QKVParallelLinearWithLoRA,
    QKVParallelLinearWithShardedLoRA,
)
from vllm.lora.layers.custom_layer import (
    DeepseekV4CompressorKVScoreWithLoRA,
    DeepseekV4GroupedWoAWithLoRA,
    Glm5NextIndexerWkWeightsWithLoRA,
    MLAKVBProjWithLoRA,
    MLAKVBProjWithShardedLoRA,
    MuseSparkQKVOGateWithLoRA,
    MuseSparkQKVOGateWithShardedLoRA,
    Step5FusedQKVIndexerWithLoRA,
    Step5SparseIndexerWWithLoRA,
)
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.layers.logits_processor import LogitsProcessorWithLoRA
from vllm.lora.layers.replicated_linear import ReplicatedLinearWithLoRA
from vllm.lora.layers.row_parallel_linear import (
    RowParallelLinearWithLoRA,
    RowParallelLinearWithShardedLoRA,
)
from vllm.lora.layers.utils import LoRAMapping, LoRAMappingType
from vllm.lora.layers.vocab_parallel_embedding import VocabParallelEmbeddingWithLoRA

__all__ = [
    "BaseLayerWithLoRA",
    "DeepseekV4CompressorKVScoreWithLoRA",
    "DeepseekV4GroupedWoAWithLoRA",
    "Step5FusedQKVIndexerWithLoRA",
    "Step5SparseIndexerWWithLoRA",
    "Glm5NextIndexerWkWeightsWithLoRA",
    "MLAKVBProjWithLoRA",
    "MLAKVBProjWithShardedLoRA",
    "MuseSparkQKVOGateWithLoRA",
    "MuseSparkQKVOGateWithShardedLoRA",
    "VocabParallelEmbeddingWithLoRA",
    "LogitsProcessorWithLoRA",
    "ColumnParallelLinearWithLoRA",
    "ColumnParallelLinearWithShardedLoRA",
    "MergedColumnParallelLinearWithLoRA",
    "MergedColumnParallelLinearWithShardedLoRA",
    "MergedColumnParallelLinearVariableSliceWithLoRA",
    "MergedColumnParallelLinearVariableSliceWithShardedLoRA",
    "MergedQKVParallelLinearWithLoRA",
    "MergedQKVParallelLinearWithShardedLoRA",
    "QKVParallelLinearWithLoRA",
    "QKVParallelLinearWithShardedLoRA",
    "RowParallelLinearWithLoRA",
    "RowParallelLinearWithShardedLoRA",
    "ReplicatedLinearWithLoRA",
    "LoRAMapping",
    "LoRAMappingType",
    "FusedMoEWithLoRA",
    "FusedMoE3DWithLoRA",
    "ClassificationHeadWithLoRA",
    "BaseClassificationHeadWithLoRA",
    "TokenClassificationHeadWithLoRA",
]
