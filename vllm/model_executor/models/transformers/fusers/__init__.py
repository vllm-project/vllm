# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Concrete fusers for the Transformers modeling backend."""

from vllm.model_executor.models.transformers.fusers.attention import AttentionFuser
from vllm.model_executor.models.transformers.fusers.base import (
    BaseFuser,
    RewriteFuser,
    StackedFuser,
)
from vllm.model_executor.models.transformers.fusers.glu import GLUFuser
from vllm.model_executor.models.transformers.fusers.kv_compressor import (
    KVCompressor,
    KVCompressorFuser,
)
from vllm.model_executor.models.transformers.fusers.merged_column import (
    MergedColumnParallelFuser,
)
from vllm.model_executor.models.transformers.fusers.mla import MLAFuser
from vllm.model_executor.models.transformers.fusers.mm_encoder_attention import (
    MMEncoderAttentionFuser,
)
from vllm.model_executor.models.transformers.fusers.moe import MoEBlockFuser
from vllm.model_executor.models.transformers.fusers.packed_qkv import PackedQKVFuser
from vllm.model_executor.models.transformers.fusers.qkv import QKVFuser
from vllm.model_executor.models.transformers.fusers.rms_norm import RMSNormFuser

__all__ = [
    "AttentionFuser",
    "BaseFuser",
    "RewriteFuser",
    "StackedFuser",
    "GLUFuser",
    "KVCompressor",
    "KVCompressorFuser",
    "MergedColumnParallelFuser",
    "MLAFuser",
    "MMEncoderAttentionFuser",
    "MoEBlockFuser",
    "PackedQKVFuser",
    "QKVFuser",
    "RMSNormFuser",
]
